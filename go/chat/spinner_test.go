package main

import (
	"strings"
	"testing"
	"testing/synctest"
	"time"

	"github.com/charmbracelet/lipgloss"
	"github.com/charmbracelet/x/ansi"
	"github.com/charmbracelet/x/cellbuf"
	"github.com/muesli/termenv"
)

func TestActivitySpinnerWaiting(t *testing.T) {
	var s activitySpinner
	f := Frame{Busy: true, Phase: "waiting", Activity: "Waiting for the first token…"}

	if cmd := s.Observe(f, false); cmd == nil {
		t.Fatal("waiting phase did not schedule spinner tick")
	}
	if s.Glyph() != spinnerFrames[0] {
		t.Fatalf("initial glyph %c, want %c", s.Glyph(), spinnerFrames[0])
	}
	// Stale tick IDs must never advance the frame.
	if cmd := s.Tick(s.id-1, f, false); cmd != nil {
		t.Fatal("stale tick scheduled another tick")
	}
	if s.Glyph() != spinnerFrames[0] {
		t.Fatalf("stale tick moved glyph to %c", s.Glyph())
	}

	// Each waiting tick advances by one frame.
	for step := 1; step <= 3; step++ {
		if cmd := s.Tick(s.id, f, false); cmd == nil {
			t.Fatalf("step %d stopped waiting spinner", step)
		}
		if s.Glyph() != spinnerFrames[step] {
			t.Fatalf("step %d glyph %c, want %c", step, s.Glyph(), spinnerFrames[step])
		}
	}
}

func TestActivitySpinnerKeepsTickingAfterTool(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		var s activitySpinner
		f := Frame{Busy: true, Phase: "waiting_after_tool", Pulse: 12, Elapsed: 6}
		start := time.Now()
		next := s.Observe(f, false)

		// Run the actual timer through 58 quiet seconds, including the no-data warning.
		for step := 1; step <= 580; step++ {
			if next == nil {
				t.Fatalf("spinner stopped after %v", time.Since(start))
			}
			tick := next().(spinnerTick)
			elapsed := time.Since(start)
			if want := time.Duration(step) * 100 * time.Millisecond; elapsed != want {
				t.Fatalf("tick %d at %v, want %v", step, elapsed, want)
			}
			if elapsed%time.Second == 0 {
				f.Quiet = int(elapsed / time.Second)
				f.Elapsed = 6 + f.Quiet
				if s.Observe(f, false) != nil {
					t.Fatalf("quiet %ds scheduled a duplicate tick", f.Quiet)
				}
			}
			next = s.Tick(tick, f, false)
			if want := spinnerFrames[step%len(spinnerFrames)]; s.Glyph() != want {
				t.Fatalf("tick %d glyph %c, want %c", step, s.Glyph(), want)
			}
		}
	})
}

func TestActivitySpinnerStreamingThrottlesBurstsAndFreezesOnStall(t *testing.T) {
	var s activitySpinner

	// Start in waiting, advance once, then receive a burst of 25 tokens before the next tick.
	f := Frame{Busy: true, Phase: "waiting", Activity: "Waiting for the first token…"}
	s.Observe(f, false)
	s.Tick(s.id, f, false)
	if s.Glyph() != spinnerFrames[1] {
		t.Fatalf("glyph %c, want %c", s.Glyph(), spinnerFrames[1])
	}

	f.Phase, f.Activity = "thinking", "Thinking…"
	for i := 1; i <= 25; i++ {
		f.Pulse = i
		if cmd := s.Observe(f, false); cmd != nil {
			t.Fatalf("burst token %d started extra tick", i)
		}
	}
	if s.Glyph() != spinnerFrames[1] {
		t.Fatalf("burst jumped glyph early to %c", s.Glyph())
	}

	// Next 100 ms tick consumes the burst and advances by exactly +1 (no skipped frames).
	if cmd := s.Tick(s.id, f, false); cmd == nil {
		t.Fatal("active stream stopped ticking")
	}
	if s.Glyph() != spinnerFrames[2] {
		t.Fatalf("after burst tick glyph %c, want %c", s.Glyph(), spinnerFrames[2])
	}

	// No new events arrive: next tick freezes immediately and stops scheduling ticks.
	if cmd := s.Tick(s.id, f, false); cmd != nil {
		t.Fatal("stalled stream kept ticking")
	}
	if s.running || s.Glyph() != spinnerFrames[2] {
		t.Fatalf("stalled stream did not freeze: running=%v glyph=%c", s.running, s.Glyph())
	}

	// Elapsed-only refresh frames (same Pulse) leave it frozen.
	f.Elapsed = 9
	if cmd := s.Observe(f, false); cmd != nil || s.Glyph() != spinnerFrames[2] {
		t.Fatalf("elapsed refresh moved frozen spinner: cmd=%v glyph=%c", cmd != nil, s.Glyph())
	}

	// New data after >=100 ms advances immediately by +1 and resumes the tick chain.
	f.Phase, f.Activity, f.Pulse = "replying", "Replying…", 26
	if cmd := s.Observe(f, false); cmd == nil {
		t.Fatal("resumed stream did not restart ticker")
	}
	if s.Glyph() != spinnerFrames[3] {
		t.Fatalf("resumed glyph %c, want %c", s.Glyph(), spinnerFrames[3])
	}

	// Clearing the phase resets back to the first frame and stops ticking.
	f.Phase, f.Activity, f.Pulse = "", "Running bash… 0s", 0
	if cmd := s.Observe(f, false); cmd != nil {
		t.Fatal("cleared phase scheduled tick")
	}
	if s.running || s.Glyph() != spinnerFrames[0] {
		t.Fatalf("cleared phase did not reset: running=%v glyph=%c", s.running, s.Glyph())
	}
}

func TestActivitySpinnerFirstTokenAfterLongWaitDoesNotDoubleStep(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		var s activitySpinner
		f := Frame{Busy: true, Phase: "waiting_after_tool", Pulse: 10, Elapsed: 64, Quiet: 58}
		first := s.Observe(f, false)
		if first == nil {
			t.Fatal("long wait did not start the spinner")
		}
		pending := s.Tick(first().(spinnerTick), f, false)
		if pending == nil {
			t.Fatal("long wait stopped the spinner")
		}

		// A token arrives halfway to the next tick. Keep the existing cadence.
		start := time.Now()
		time.Sleep(spinnerInterval / 2)
		f.Phase, f.Pulse, f.Quiet = "thinking", 11, 0
		if s.Observe(f, false) != nil || s.Glyph() != spinnerFrames[1] {
			t.Fatal("first token restarted or advanced the spinner early")
		}
		if s.Tick(pending().(spinnerTick), f, false) == nil {
			t.Fatal("first token stopped the spinner")
		}
		if time.Since(start) != spinnerInterval || s.Glyph() != spinnerFrames[2] {
			t.Fatalf("after first token got %c at %v", s.Glyph(), time.Since(start))
		}
	})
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
