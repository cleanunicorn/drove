package main

import (
	"bytes"
	"fmt"
	"io"
	"os"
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

func TestFramedInputWheelFormatsAndSignedSGR(t *testing.T) {
	// Mix SGR wheel burst, signed SGR coordinates, X10 wheel, URXVT wheel/click/
	// release/motion coalescing, and Esc immediately before URXVT wheel.
	var raw strings.Builder
	// 25 SGR wheel-up events (>300 bytes) must never coalesce or leak keys.
	for range 25 {
		raw.WriteString("\x1b[<64;10;12M")
	}
	// Signed negative SGR wheel and motion coordinates clamp to 1-based (1,1) -> (0,0).
	raw.WriteString("\x1b[<64;-2;10M")
	raw.WriteString("\x1b[<65;5;-4M")
	raw.WriteString("\x1b[<35;-3;-1M")
	// X10 wheel up (0x60 = 64+32) and down (0x61 = 65+32) at (10,10) -> '*' = 42 = 10+32.
	raw.WriteString("\x1b[M\x60**\x1b[M\x61**")
	// URXVT (?1015h) wheel up (96), wheel down (97), left press (32), release (35),
	// and two consecutive no-button motions (67) that coalesce into the latest one.
	raw.WriteString("\x1b[96;15;10M")
	raw.WriteString("\x1b[97;15;10M")
	raw.WriteString("\x1b[32;5;3M")
	raw.WriteString("\x1b[35;5;3M")
	raw.WriteString("\x1b[67;10;5M\x1b[67;11;5M")
	// Esc immediately followed by URXVT wheel must stay separate.
	raw.WriteString("\x1b\x1b[96;12;8M")
	raw.WriteByte(0x11) // Ctrl+Q

	fi := newFramedInput(bytes.NewReader([]byte(raw.String())), 25*time.Millisecond, nil)
	defer fi.Close()

	spy := runThroughBubbleTea(t, fi)
	if len(spy.keys) != 1 || spy.keys[0].Type != tea.KeyEsc || spy.keys[0].Alt {
		t.Fatalf("expected only one plain Esc key, got %+v", spy.keys)
	}
	// Expected mouse events:
	// 25 SGR wheel up + 3 signed SGR + 2 X10 wheel + 4 URXVT (up, down, press, release)
	// + 1 coalesced URXVT motion + 1 post-Esc URXVT wheel up = 36.
	if len(spy.mouse) != 36 {
		t.Fatalf("got %d mouse events, want 36: %+v", len(spy.mouse), spy.mouse)
	}
	for i := range 25 {
		ev := spy.mouse[i]
		if ev.Button != tea.MouseButtonWheelUp || ev.X != 9 || ev.Y != 11 {
			t.Fatalf("sgr wheel[%d] = %+v", i, ev)
		}
	}
	checks := []struct {
		idx    int
		button tea.MouseButton
		action tea.MouseAction
		x, y   int
	}{
		{25, tea.MouseButtonWheelUp, tea.MouseActionPress, 0, 9},
		{26, tea.MouseButtonWheelDown, tea.MouseActionPress, 4, 0},
		{27, tea.MouseButtonNone, tea.MouseActionMotion, 0, 0},
		{28, tea.MouseButtonWheelUp, tea.MouseActionPress, 9, 9},
		{29, tea.MouseButtonWheelDown, tea.MouseActionPress, 9, 9},
		{30, tea.MouseButtonWheelUp, tea.MouseActionPress, 14, 9},
		{31, tea.MouseButtonWheelDown, tea.MouseActionPress, 14, 9},
		{32, tea.MouseButtonLeft, tea.MouseActionPress, 4, 2},
		{33, tea.MouseButtonNone, tea.MouseActionRelease, 4, 2},
		{34, tea.MouseButtonNone, tea.MouseActionMotion, 10, 4},
		{35, tea.MouseButtonWheelUp, tea.MouseActionPress, 11, 7},
	}
	for _, want := range checks {
		got := spy.mouse[want.idx]
		if got.Button != want.button || got.Action != want.action || got.X != want.x || got.Y != want.y {
			t.Fatalf("mouse[%d] = %+v, want button=%v action=%v (%d,%d)", want.idx, got, want.button, want.action, want.x, want.y)
		}
	}
}

func TestFramedInputPasteBoundaries(t *testing.T) {
	for _, tt := range []struct {
		pending string
		limit   int
		n       int
		inPaste bool
	}{
		{"\x1b[201~x", 5, 5, true},
		{"\x1b[201~x", 7, 6, false},
		{"a\x1b[201~", 6, 1, true},
		{"a\x1b[201", 6, 1, true},
		{"a\x1b[2A", 5, 5, true},
		{"界", 2, 2, true},
		{"a界", 2, 1, true},
	} {
		fi := framedInput{pending: []byte(tt.pending), inPaste: true}
		if n, paste := fi.measureChunk(tt.limit); n != tt.n || paste != tt.inPaste {
			t.Errorf("measureChunk(%q, %d) = (%d, %t), want (%d, %t)", tt.pending, tt.limit, n, paste, tt.n, tt.inPaste)
		}
	}
}

func TestFramedInputMouseRewriteBounds(t *testing.T) {
	for in, want := range map[string]string{
		"\x1b[32;0;10000009M": "\x1b[<0;1;10000009M",
		"\x1b[287;1;2M":       "\x1b[<255;1;2M",
		"\x1b[288;1;2M":       "\x1b[288;1;2M",
		"\x1b[32;10000010;1M": "\x1b[32;10000010;1M",
		"\x1b[32;-1;1M":       "\x1b[32;-1;1M",
		"\x1b[<255;-1;0m":     "\x1b[<255;1;1m",
		"\x1b[<256;-1;1M":     "\x1b[<256;-1;1M",
		"\x1b[<0;--1;2M":      "\x1b[<0;--1;2M",
		"\x1b[<0;-;2M":        "\x1b[<0;-;2M",
		"\x1b[<35;1;2M\x1b[67;3;4M\x1b[13;2u\x1b[<35;-5;6M\x1b[<35;7": "\x1b[<35;3;4M\n\x1b[<35;1;6M\x1b[<35;7",
	} {
		fi := framedInput{pending: []byte(in)}
		fi.normalizePending()
		if got := string(fi.pending); got != want {
			t.Errorf("normalizePending(%q) = %q, want %q", in, got, want)
		}
	}
}

func TestFramedInputReassemblesSplitSignedSGRAndURXVT(t *testing.T) {
	seqs := []string{"\x1b[<64;-2;10M", "\x1b[96;15;10M"}
	pr, pw := io.Pipe()
	fi := newFramedInput(pr, 40*time.Millisecond, func() { _ = pr.Close() })
	defer fi.Close()

	go func() {
		defer pw.Close()
		for _, seq := range seqs {
			for split := 1; split < len(seq); split++ {
				_, _ = pw.Write([]byte(seq[:split]))
				time.Sleep(2 * time.Millisecond)
				_, _ = pw.Write([]byte(seq[split:]))
				time.Sleep(2 * time.Millisecond)
			}
		}
		_, _ = pw.Write([]byte{0x11})
	}()

	spy := runThroughBubbleTea(t, fi)
	if len(spy.keys) != 0 {
		t.Fatalf("expected zero leaked keys, got %+v", spy.keys)
	}
	wantCount := (len(seqs[0]) - 1) + (len(seqs[1]) - 1)
	if len(spy.mouse) != wantCount {
		t.Fatalf("got %d wheel events, want %d", len(spy.mouse), wantCount)
	}
	for i, ev := range spy.mouse {
		if ev.Button != tea.MouseButtonWheelUp {
			t.Fatalf("event %d = %+v, want wheel up", i, ev)
		}
	}
}

func TestMouseModeOutputAugmentsMouseTransitions(t *testing.T) {
	r, w, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	out := &mouseModeOutput{file: w}
	var v any = out
	if _, ok := v.(term.File); !ok {
		t.Fatal("mouseModeOutput must implement term.File")
	}
	for _, s := range []string{"\x1b[?1049h", "\x1b[?1003h", "\x1b[?1006h", "frame", "\x1b[?1002l", "\x1b[?1003l", "\x1b[?1006l", "\x1b[?1049l"} {
		n, err := io.WriteString(out, s)
		if err != nil || n != len(s) {
			t.Fatalf("Write(%q) = (%d, %v)", s, n, err)
		}
	}
	_ = w.Close()
	got, err := io.ReadAll(r)
	if err != nil {
		t.Fatal(err)
	}
	want := "\x1b[?1049h" + mouseModeSetup + "\x1b[?1003h\x1b[?1006hframe\x1b[?1002l\x1b[?1000l\x1b[?1003l\x1b[?1006l\x1b[?1049l"
	if string(got) != want {
		t.Fatalf("got %q, want %q", string(got), want)
	}

	// Cell-motion screens (observe/pick) also reset stale formats and clear ?1000l once.
	r2, w2, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	defer r2.Close()
	out2 := &mouseModeOutput{file: w2}
	for _, s := range []string{"\x1b[?1049h", "\x1b[?1002h", "\x1b[?1006h", "frame", "\x1b[?1002l", "\x1b[?1003l", "\x1b[?1006l", "\x1b[?1049l"} {
		n, err := io.WriteString(out2, s)
		if err != nil || n != len(s) {
			t.Fatalf("Write(%q) = (%d, %v)", s, n, err)
		}
	}
	_ = w2.Close()
	got2, err := io.ReadAll(r2)
	if err != nil {
		t.Fatal(err)
	}
	want2 := "\x1b[?1049h" + mouseModeSetup + "\x1b[?1006hframe\x1b[?1000l\x1b[?1002l\x1b[?1003l\x1b[?1006l\x1b[?1049l"
	if string(got2) != want2 {
		t.Fatalf("cell motion got %q, want %q", string(got2), want2)
	}
}
