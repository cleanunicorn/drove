package main

import (
	"bytes"
	"fmt"
	"io"
	"strings"
	"testing"
	"time"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/x/term"
	"github.com/muesli/cancelreader"
)

type inputSpy struct {
	keys  []tea.KeyMsg
	mouse []tea.MouseMsg
	other []tea.Msg
}

func (s *inputSpy) Init() tea.Cmd { return nil }
func (s *inputSpy) View() string  { return "" }
func (s *inputSpy) Update(msg tea.Msg) (tea.Model, tea.Cmd) {
	switch v := msg.(type) {
	case tea.KeyMsg:
		if v.Type == tea.KeyCtrlQ {
			return s, tea.Quit
		}
		s.keys = append(s.keys, v)
	case tea.MouseMsg:
		s.mouse = append(s.mouse, v)
	default:
		s.other = append(s.other, msg)
	}
	return s, nil
}

func runThroughBubbleTea(t *testing.T, r io.Reader) *inputSpy {
	t.Helper()
	spy := &inputSpy{}
	p := tea.NewProgram(
		spy,
		tea.WithInput(r),
		tea.WithOutput(io.Discard),
		tea.WithoutRenderer(),
		tea.WithoutSignals(),
	)
	if _, err := p.Run(); err != nil {
		t.Fatalf("bubbletea program failed: %v", err)
	}
	return spy
}

func TestFramedInputPreventsSGRDragLeakOver256Bytes(t *testing.T) {
	var raw strings.Builder
	// Press on border, 40 drag events (>480 bytes, crossing Bubble Tea's 256-byte read buffer), then release.
	raw.WriteString("\x1b[<0;96;10M")
	for i := 0; i < 40; i++ {
		fmt.Fprintf(&raw, "\x1b[<32;%d;10M", 95-i)
	}
	raw.WriteString("\x1b[<0;56;10m")
	raw.WriteByte(0x11) // Ctrl+Q

	fi := newFramedInput(bytes.NewReader([]byte(raw.String())), 10*time.Millisecond, nil)
	defer fi.Close()

	spy := runThroughBubbleTea(t, fi)
	if len(spy.keys) != 0 {
		t.Fatalf("expected zero leaked keys during mouse drag burst, got %+v", spy.keys)
	}
	if len(spy.mouse) < 3 {
		t.Fatalf("expected press + drag + release mouse events, got %+v", spy.mouse)
	}
	first, lastDrag, release := spy.mouse[0], spy.mouse[len(spy.mouse)-2], spy.mouse[len(spy.mouse)-1]
	if first.Action != tea.MouseActionPress || first.X != 95 {
		t.Fatalf("unexpected press event: %+v", first)
	}
	if lastDrag.Action != tea.MouseActionMotion || lastDrag.Button != tea.MouseButtonLeft || lastDrag.X != 55 {
		t.Fatalf("unexpected final drag event: %+v", lastDrag)
	}
	if release.Action != tea.MouseActionRelease || release.X != 55 {
		t.Fatalf("unexpected release event: %+v", release)
	}
}

func TestFramedInputPreservesNonCoalescableMouseBurstOver256Bytes(t *testing.T) {
	var raw strings.Builder
	const pairs = 20 // 40 events (~460 bytes), alternating press/release so none coalesce.
	for i := 0; i < pairs; i++ {
		fmt.Fprintf(&raw, "\x1b[<0;%d;12M\x1b[<0;%d;12m", 20+i, 20+i)
	}
	raw.WriteByte(0x11)

	fi := newFramedInput(bytes.NewReader([]byte(raw.String())), 10*time.Millisecond, nil)
	defer fi.Close()

	spy := runThroughBubbleTea(t, fi)
	if len(spy.keys) != 0 {
		t.Fatalf("expected zero leaked keys, got %+v", spy.keys)
	}
	if len(spy.mouse) != pairs*2 {
		t.Fatalf("expected %d mouse events, got %d", pairs*2, len(spy.mouse))
	}
}

func TestFramedInputReassemblesSplitSGRReads(t *testing.T) {
	seq := "\x1b[<32;54;51M"
	pr, pw := io.Pipe()
	fi := newFramedInput(pr, 40*time.Millisecond, func() { _ = pr.Close() })
	defer fi.Close()

	go func() {
		defer pw.Close()
		// Split at every single byte offset to simulate ConPTY/SSH chunk boundaries.
		for split := 1; split < len(seq); split++ {
			_, _ = pw.Write([]byte(seq[:split]))
			time.Sleep(2 * time.Millisecond)
			_, _ = pw.Write([]byte(seq[split:]))
			time.Sleep(2 * time.Millisecond)
		}
		_, _ = pw.Write([]byte{0x11})
	}()

	spy := runThroughBubbleTea(t, fi)
	if len(spy.keys) != 0 {
		t.Fatalf("expected zero leaked keys on split SGR reads, got %+v", spy.keys)
	}
	if len(spy.mouse) == 0 {
		t.Fatal("expected mouse events from split SGR reads")
	}
	for _, ev := range spy.mouse {
		if ev.Action != tea.MouseActionMotion || ev.Button != tea.MouseButtonLeft || ev.X != 53 || ev.Y != 50 {
			t.Fatalf("corrupted split SGR mouse event: %+v", ev)
		}
	}
}

func TestFramedInputDeliversEscAltAndSpecialSequences(t *testing.T) {
	pr, pw := io.Pipe()
	fi := newFramedInput(pr, 15*time.Millisecond, func() { _ = pr.Close() })
	defer fi.Close()

	go func() {
		defer pw.Close()
		// Lone Esc waits escTimeout and flushes as KeyEscape.
		_, _ = pw.Write([]byte("\x1b"))
		time.Sleep(35 * time.Millisecond)
		// Split Kitty CSI-u Shift+Enter -> normalized to Ctrl+J.
		_, _ = pw.Write([]byte("\x1b[13;"))
		time.Sleep(2 * time.Millisecond)
		_, _ = pw.Write([]byte("2u"))
		// Split X10 mouse event.
		_, _ = pw.Write([]byte("\x1b[M "))
		time.Sleep(2 * time.Millisecond)
		_, _ = pw.Write([]byte("!\""))
		// Split UTF-8 emoji.
		emoji := []byte("🚀")
		_, _ = pw.Write(emoji[:2])
		time.Sleep(2 * time.Millisecond)
		_, _ = pw.Write(emoji[2:])
		// Split Linux console F1 and urxvt Shift+Home.
		_, _ = pw.Write([]byte("\x1b[["))
		time.Sleep(2 * time.Millisecond)
		_, _ = pw.Write([]byte("A\x1b[7$"))
		_, _ = pw.Write([]byte{0x11})
	}()

	spy := runThroughBubbleTea(t, fi)
	if len(spy.mouse) != 1 || spy.mouse[0].X != 0 || spy.mouse[0].Y != 1 {
		t.Fatalf("unexpected X10 mouse event: %+v", spy.mouse)
	}
	var got []string
	for _, k := range spy.keys {
		got = append(got, k.String())
	}
	want := []string{"esc", "ctrl+j", "🚀", "f1", "shift+home"}
	if strings.Join(got, ",") != strings.Join(want, ",") {
		t.Fatalf("keys = %v, want %v", got, want)
	}
}

func TestFramedInputPreservesLargeBracketedPasteVerbatim(t *testing.T) {
	// Include literal SGR motion lookalikes and multi-byte UTF-8 over >400 bytes
	// to ensure paste content is neither coalesced nor split mid-rune.
	body := strings.Repeat("hello 🚀 ", 35) + "\x1b[<32;1;1M\x1b[<32;2;1M" + strings.Repeat("tail ", 25)
	payload := "\x1b[200~" + body + "\x1b[201~\x11"

	fi := newFramedInput(bytes.NewReader([]byte(payload)), 10*time.Millisecond, nil)
	defer fi.Close()

	spy := runThroughBubbleTea(t, fi)
	if len(spy.mouse) != 0 {
		t.Fatalf("unexpected mouse events inside paste: %+v", spy.mouse)
	}
	if len(spy.keys) != 1 || !spy.keys[0].Paste || string(spy.keys[0].Runes) != body {
		t.Fatalf("paste mismatch: len=%d got=%+v", len(spy.keys), spy.keys)
	}
}

func TestTTYFramedInputImplementsTermFileOnly(t *testing.T) {
	var v any = (*ttyFramedInput)(nil)
	if _, ok := v.(term.File); !ok {
		t.Fatal("ttyFramedInput must implement term.File so Bubble Tea configures raw mode")
	}
	if _, ok := v.(cancelreader.File); ok {
		t.Fatal("ttyFramedInput must not implement cancelreader.File or cancelreader will bypass framed Read")
	}
}

func TestFilterMotionSkipsNoOpResizeDrag(t *testing.T) {
	m := &client{width: 140, height: 35, resizing: true}
	// Default pane width is 34 (divider at X=106). Vertical move at X=106 changes nothing.
	if got := filterMotion(m, tea.MouseMsg{X: 106, Y: 12, Button: tea.MouseButtonLeft, Action: tea.MouseActionMotion}); got != nil {
		t.Fatalf("expected no-op vertical resize drag to be filtered, got %+v", got)
	}
	// Moving X to 90 changes width to 50 -> must pass through.
	drag := tea.MouseMsg{X: 90, Y: 12, Button: tea.MouseButtonLeft, Action: tea.MouseActionMotion}
	if got := filterMotion(m, drag); got != drag {
		t.Fatalf("expected resizing drag to pass through, got %+v", got)
	}
	m.mouse(drag)
	if m.paneCols != 50 {
		t.Fatalf("paneCols = %d, want 50", m.paneCols)
	}
	// Clamped drag past width/2 (70): first reaches 70, subsequent drags past clamp are dropped.
	clamp := tea.MouseMsg{X: 40, Y: 12, Button: tea.MouseButtonLeft, Action: tea.MouseActionMotion}
	if got := filterMotion(m, clamp); got != clamp {
		t.Fatalf("expected drag reaching clamp to pass through, got %+v", got)
	}
	m.mouse(clamp)
	if m.paneCols != 70 {
		t.Fatalf("paneCols = %d, want 70", m.paneCols)
	}
	if got := filterMotion(m, tea.MouseMsg{X: 30, Y: 12, Button: tea.MouseButtonLeft, Action: tea.MouseActionMotion}); got != nil {
		t.Fatalf("expected clamped resize drag to be filtered, got %+v", got)
	}
	// Release must always pass through to end resizing.
	rel := tea.MouseMsg{X: 30, Y: 12, Button: tea.MouseButtonLeft, Action: tea.MouseActionRelease}
	if got := filterMotion(m, rel); got != rel {
		t.Fatalf("expected release to pass through, got %+v", got)
	}
	m.mouse(rel)
	if m.resizing {
		t.Fatal("resizing stayed active after release")
	}

	// Releasing outside the terminal window and moving the pointer back in sends
	// MouseButtonNone motion; filterMotion must let it clear resizing.
	m.resizing = true
	reenter := tea.MouseMsg{X: 50, Y: 12, Button: tea.MouseButtonNone, Action: tea.MouseActionMotion}
	if got := filterMotion(m, reenter); got != reenter {
		t.Fatalf("expected MouseButtonNone motion during resizing to pass through, got %+v", got)
	}
	m.mouse(reenter)
	if m.resizing {
		t.Fatal("resizing stayed active after MouseButtonNone motion")
	}
}

func TestFramedInputSeparatesEscFromMouseAndPaste(t *testing.T) {
	// Esc followed immediately (within escTimeout) by hover motion, bracketed
	// paste, Kitty Shift+Enter, and a genuine Alt+Up.
	payload := "\x1b\x1b[<35;50;20M" +
		"\x1b\x1b[200~safe paste\x1b[201~" +
		"\x1b[13;2u" +
		"\x1b\x1b[A" +
		"\x11"

	fi := newFramedInput(bytes.NewReader([]byte(payload)), 25*time.Millisecond, nil)
	defer fi.Close()

	spy := runThroughBubbleTea(t, fi)
	if len(spy.mouse) != 1 || spy.mouse[0].Action != tea.MouseActionMotion || spy.mouse[0].X != 49 || spy.mouse[0].Y != 19 {
		t.Fatalf("expected intact mouse hover after Esc, got %+v", spy.mouse)
	}
	if len(spy.keys) != 5 {
		t.Fatalf("expected 5 keys (esc, esc, paste, ctrl+j, alt+up), got %d: %+v", len(spy.keys), spy.keys)
	}
	if spy.keys[0].Type != tea.KeyEsc || spy.keys[0].Alt {
		t.Fatalf("key[0] = %+v, want plain esc", spy.keys[0])
	}
	if spy.keys[1].Type != tea.KeyEsc || spy.keys[1].Alt {
		t.Fatalf("key[1] = %+v, want plain esc", spy.keys[1])
	}
	if !spy.keys[2].Paste || string(spy.keys[2].Runes) != "safe paste" {
		t.Fatalf("key[2] = %+v, want bracketed paste", spy.keys[2])
	}
	if spy.keys[3].Type != tea.KeyCtrlJ {
		t.Fatalf("key[3] = %+v, want ctrl+j from post-paste Shift+Enter", spy.keys[3])
	}
	if spy.keys[4].Type != tea.KeyUp || !spy.keys[4].Alt {
		t.Fatalf("key[4] = %+v, want alt+up", spy.keys[4])
	}
}
