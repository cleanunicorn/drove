package main

import (
	"strings"
	"testing"
	"time"

	"github.com/charmbracelet/lipgloss"
	"github.com/charmbracelet/x/ansi"
	"github.com/charmbracelet/x/cellbuf"
	"github.com/muesli/termenv"
)

func TestActivitySpinnerWaitingAndStall(t *testing.T) {
	var s activitySpinner
	t0 := time.Unix(1000, 0)
	f := Frame{Busy: true, Phase: "waiting", Activity: "Waiting for the first token…"}

	if cmd := s.observeAt(f, false, t0); cmd == nil {
		t.Fatal("waiting phase did not schedule spinner tick")
	}
	if s.Glyph() != spinnerFrames[0] {
		t.Fatalf("initial glyph %c, want %c", s.Glyph(), spinnerFrames[0])
	}
	// Stale tick IDs must never advance the frame.
	if cmd := s.Tick(spinnerTick{id: s.id - 1, at: t0.Add(spinnerInterval)}, f, false); cmd != nil {
		t.Fatal("stale tick scheduled another tick")
	}
	if s.Glyph() != spinnerFrames[0] {
		t.Fatalf("stale tick moved glyph to %c", s.Glyph())
	}

	// Each 100 ms waiting tick advances strictly by +1 frame.
	for step := 1; step <= 3; step++ {
		if cmd := s.Tick(spinnerTick{id: s.id, at: t0.Add(time.Duration(step) * spinnerInterval)}, f, false); cmd == nil {
			t.Fatalf("step %d stopped waiting spinner", step)
		}
		if s.Glyph() != spinnerFrames[step] {
			t.Fatalf("step %d glyph %c, want %c", step, s.Glyph(), spinnerFrames[step])
		}
	}

	// Waiting after a tool keeps animating while Quiet < 5, then freezes at 5s.
	f.Phase, f.Pulse, f.Quiet = "waiting_after_tool", 12, 2
	if cmd := s.observeAt(f, false, t0.Add(350*time.Millisecond)); cmd != nil {
		t.Fatal("already-running spinner scheduled a duplicate tick")
	}
	if cmd := s.Tick(spinnerTick{id: s.id, at: t0.Add(400 * time.Millisecond)}, f, false); cmd == nil {
		t.Fatal("waiting_after_tool stopped before stall threshold")
	}
	frozen := s.Glyph()
	if frozen != spinnerFrames[4] {
		t.Fatalf("glyph %c, want %c", frozen, spinnerFrames[4])
	}

	f.Quiet = quietAfterSeconds
	if cmd := s.Tick(spinnerTick{id: s.id, at: t0.Add(500 * time.Millisecond)}, f, false); cmd != nil {
		t.Fatal("stalled waiting phase kept ticking")
	}
	if s.running || s.Glyph() != frozen {
		t.Fatalf("stalled waiting phase did not freeze: running=%v glyph=%c want=%c", s.running, s.Glyph(), frozen)
	}
	if cmd := s.observeAt(f, false, t0.Add(600*time.Millisecond)); cmd != nil || s.Glyph() != frozen {
		t.Fatalf("repeated stalled frame moved spinner: cmd=%v glyph=%c", cmd != nil, s.Glyph())
	}
}

func TestActivitySpinnerStreamingThrottlesBurstsAndFreezesOnStall(t *testing.T) {
	var s activitySpinner
	t0 := time.Unix(2000, 0)

	// Start in waiting, advance once, then receive a burst of 25 tokens within 50 ms.
	f := Frame{Busy: true, Phase: "waiting", Activity: "Waiting for the first token…"}
	s.observeAt(f, false, t0)
	s.Tick(spinnerTick{id: s.id, at: t0.Add(100 * time.Millisecond)}, f, false)
	if s.Glyph() != spinnerFrames[1] {
		t.Fatalf("glyph %c, want %c", s.Glyph(), spinnerFrames[1])
	}

	f.Phase, f.Activity = "thinking", "Thinking…"
	for i := 1; i <= 25; i++ {
		f.Pulse = i
		if cmd := s.observeAt(f, false, t0.Add(100*time.Millisecond+time.Duration(i*2)*time.Millisecond)); cmd != nil {
			t.Fatalf("burst token %d started extra tick", i)
		}
	}
	if s.Glyph() != spinnerFrames[1] {
		t.Fatalf("burst jumped glyph early to %c", s.Glyph())
	}

	// Next 100 ms tick consumes the burst and advances by exactly +1 (no skipped frames).
	if cmd := s.Tick(spinnerTick{id: s.id, at: t0.Add(200 * time.Millisecond)}, f, false); cmd == nil {
		t.Fatal("active stream stopped ticking")
	}
	if s.Glyph() != spinnerFrames[2] {
		t.Fatalf("after burst tick glyph %c, want %c", s.Glyph(), spinnerFrames[2])
	}

	// No new events arrive: next tick freezes immediately and stops scheduling ticks.
	if cmd := s.Tick(spinnerTick{id: s.id, at: t0.Add(300 * time.Millisecond)}, f, false); cmd != nil {
		t.Fatal("stalled stream kept ticking")
	}
	if s.running || s.Glyph() != spinnerFrames[2] {
		t.Fatalf("stalled stream did not freeze: running=%v glyph=%c", s.running, s.Glyph())
	}

	// Elapsed-only refresh frames (same Pulse) leave it frozen.
	f.Elapsed = 9
	if cmd := s.observeAt(f, false, t0.Add(900*time.Millisecond)); cmd != nil || s.Glyph() != spinnerFrames[2] {
		t.Fatalf("elapsed refresh moved frozen spinner: cmd=%v glyph=%c", cmd != nil, s.Glyph())
	}

	// New data after >=100 ms advances immediately by +1 and resumes the tick chain.
	f.Phase, f.Activity, f.Pulse = "replying", "Replying…", 26
	if cmd := s.observeAt(f, false, t0.Add(1000*time.Millisecond)); cmd == nil {
		t.Fatal("resumed stream did not restart ticker")
	}
	if s.Glyph() != spinnerFrames[3] {
		t.Fatalf("resumed glyph %c, want %c", s.Glyph(), spinnerFrames[3])
	}

	// Clearing the phase resets back to the first frame and stops ticking.
	f.Phase, f.Activity, f.Pulse = "", "Running bash… 0s", 0
	if cmd := s.observeAt(f, false, t0.Add(1050*time.Millisecond)); cmd != nil {
		t.Fatal("cleared phase scheduled tick")
	}
	if s.running || s.Glyph() != spinnerFrames[0] {
		t.Fatalf("cleared phase did not reset: running=%v glyph=%c", s.running, s.Glyph())
	}
}

func TestActivitySpinnerShortGapResumeDoesNotDoubleStep(t *testing.T) {
	var s activitySpinner
	t0 := time.Unix(3000, 0)
	f := Frame{Busy: true, Phase: "waiting_after_tool", Pulse: 10, Quiet: 0}

	s.observeAt(f, false, t0)
	s.Tick(spinnerTick{id: s.id, at: t0.Add(100 * time.Millisecond)}, f, false)
	// Stall stops the spinner at t0+120 ms (only 20 ms after last step).
	f.Quiet = quietAfterSeconds
	s.observeAt(f, false, t0.Add(120*time.Millisecond))
	if s.running || s.Glyph() != spinnerFrames[1] {
		t.Fatalf("expected freeze on frame 1, got running=%v glyph=%c", s.running, s.Glyph())
	}

	// A token arrives 30 ms later (50 ms after last step): schedule remaining 50 ms without jumping early.
	f.Phase, f.Pulse, f.Quiet = "thinking", 11, 0
	if cmd := s.observeAt(f, false, t0.Add(150*time.Millisecond)); cmd == nil {
		t.Fatal("short-gap resume did not schedule remaining delay")
	}
	if s.Glyph() != spinnerFrames[1] {
		t.Fatalf("short-gap resume jumped early to %c", s.Glyph())
	}
	if cmd := s.Tick(spinnerTick{id: s.id, at: t0.Add(200 * time.Millisecond)}, f, false); cmd == nil {
		t.Fatal("tick after short-gap resume stopped")
	}
	if s.Glyph() != spinnerFrames[2] {
		t.Fatalf("after remaining delay glyph %c, want %c", s.Glyph(), spinnerFrames[2])
	}
}

func TestActivityRowUsesAccentGlyphAndMutedElapsed(t *testing.T) {
	defer lipgloss.SetColorProfile(lipgloss.ColorProfile())
	lipgloss.SetColorProfile(termenv.TrueColor)

	pal := Palette{
		Accent:     "#ff916a",
		Muted:      "#a0abbd",
		Warn:       "#f6cb75",
		Text:       "#e3e7ed",
		Background: "#11141a",
		Surface:    "#181c24",
		Dark:       true,
	}
	sampleFG := func(c lipgloss.Color) any {
		buf := cellbuf.NewBuffer(1, 1)
		cellbuf.SetContent(buf, lipgloss.NewStyle().Foreground(c).Render("x"))
		return buf.Cell(0, 0).Style.Fg
	}
	wantAccent := sampleFG(pal.Accent)
	wantMuted := sampleFG(pal.Muted)

	m := &client{width: 90, height: 24}
	f := chatFrame()
	f.Palettes = map[string]Palette{"drove": pal}
	f.Busy = true
	f.Phase = "thinking"
	f.Activity = "Thinking…"
	f.Elapsed = 12
	f.Quiet = 6
	f.Pulse = 3
	f.Status = "Plan mode (read-only)"

	checkBackground(t, m, f, "⠋ Thinking… 12s · no data 6s · Plan mode (read-only)")

	view := m.View()
	grid := cellbuf.NewBuffer(m.width, m.height)
	cellbuf.SetContent(grid, view)
	var rowY int = -1
	var plainRow string
	for y, line := range strings.Split(ansi.Strip(view), "\n") {
		if strings.Contains(line, "Thinking…") {
			rowY = y
			plainRow = line
			break
		}
	}
	if rowY < 0 {
		t.Fatal("activity row not found")
	}
	fgAt := func(needle string) any {
		idx := strings.Index(plainRow, needle)
		if idx < 0 {
			t.Fatalf("missing %q in %q", needle, plainRow)
		}
		return grid.Cell(ansi.StringWidth(plainRow[:idx]), rowY).Style.Fg
	}
	if got := fgAt("⠋"); got != wantAccent {
		t.Fatalf("spinner glyph fg=%v, want accent %v", got, wantAccent)
	}
	if got := fgAt("Thinking…"); got != wantAccent {
		t.Fatalf("phase label fg=%v, want accent %v", got, wantAccent)
	}
	if got := fgAt("12s"); got != wantMuted {
		t.Fatalf("elapsed fg=%v, want muted %v", got, wantMuted)
	}
	if got := fgAt("no data 6s"); got != wantMuted {
		t.Fatalf("stall note fg=%v, want muted %v", got, wantMuted)
	}
	if got := fgAt("Plan mode"); got != wantMuted {
		t.Fatalf("status fg=%v, want muted %v", got, wantMuted)
	}

	// Waiting phase uses the braille spinner too, not a static circle.
	f.Phase, f.Activity, f.Quiet, f.Pulse = "waiting", "Waiting for the first token…", 0, 0
	m.apply(f)
	if !strings.Contains(ansi.Strip(m.View()), "⠋ Waiting for the first token… 12s") {
		t.Fatalf("waiting phase did not render braille spinner: %s", ansi.Strip(m.View()))
	}
}
