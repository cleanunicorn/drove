package main

import (
	"strings"
	"testing"

	"github.com/charmbracelet/lipgloss"
	"github.com/charmbracelet/x/ansi"
	"github.com/charmbracelet/x/cellbuf"
	"github.com/muesli/termenv"
)

func TestContextMeterScale(t *testing.T) {
	for _, tt := range []struct {
		fraction  float64
		threshold float64
		want      string
		warn      bool
	}{
		{0, .8, "░░░░░░░░┃░", false},
		{.001, .8, "▏░░░░░░░┃░", false},
		{.5, .8, "█████░░░┃░", false},
		{.75, .8, "███████▌┃░", true},
		{.9, .8, "████████┃░", true},
		{.95, .8, "████████┃▌", true},
		{1.1, .8, "████████┃█", true},
		{.8, 0, "████████░░", false},
		{.95, 0, "█████████▌", true},
	} {
		m := contextMeter{fraction: tt.fraction, threshold: tt.threshold}
		if got := ansi.Strip(m.bar(10, Palette{})); got != tt.want || m.warning() != tt.warn {
			t.Errorf("usage %g: %q, warning %v, want %q, %v", tt.fraction, got, m.warning(), tt.want, tt.warn)
		}
	}
}

func TestContextMeterColors(t *testing.T) {
	defer lipgloss.SetColorProfile(lipgloss.ColorProfile())
	p := (&client{}).palette()
	for _, profile := range []termenv.Profile{termenv.TrueColor, termenv.ANSI256, termenv.Ascii} {
		lipgloss.SetColorProfile(profile)
		for _, fraction := range []float64{.5, .82} {
			m := contextMeter{fraction: fraction, threshold: .85}
			for _, w := range []int{0, 1, 2, 26, 30, 64} {
				if got := ansi.StringWidth(m.bar(w, p)); got != w {
					t.Fatalf("%s: expected width %d, got %d", profile.Name(), w, got)
				}
			}
			line := m.bar(30, p)
			if profile == termenv.Ascii {
				if line != ansi.Strip(line) || !strings.Contains(line, "█") || !strings.Contains(line, "┃") {
					t.Fatal(line)
				}
				continue
			}
			grid := cellbuf.NewBuffer(30, 1)
			cellbuf.SetContent(grid, line)
			start, end, tip := p.Primary, p.Good, 14
			if fraction == .82 {
				start, end, tip = p.Warn, p.Bad, 24
			}
			for x, want := range map[int]lipgloss.Color{0: start, tip: end, 26: p.Accent, 29: p.Muted} {
				ref := cellbuf.NewBuffer(1, 1)
				cellbuf.SetContent(ref, tint(want, "x"))
				if got := grid.Cell(x, 0).Style.Fg; got != ref.Cell(0, 0).Style.Fg {
					t.Fatalf("%s: usage %g, column %d: got %v, want %s", profile.Name(), fraction, x, got, want)
				}
			}
		}
	}
	// ANSI themes use solid fills; cells after the threshold marker must keep their colors.
	lipgloss.SetColorProfile(termenv.ANSI)
	ansiPalette := Palette{Primary: "4", Accent: "5", Good: "2", Warn: "3", Bad: "1", Muted: "8"}
	for _, tc := range []struct {
		fraction float64
		after    lipgloss.Color
	}{
		{.5, ansiPalette.Muted},
		{.95, ansiPalette.Warn},
	} {
		m := contextMeter{fraction: tc.fraction, threshold: .8}
		grid := cellbuf.NewBuffer(10, 1)
		cellbuf.SetContent(grid, m.bar(10, ansiPalette))
		ref := cellbuf.NewBuffer(1, 1)
		cellbuf.SetContent(ref, tint(tc.after, "x"))
		if got := grid.Cell(9, 0).Style.Fg; got != ref.Cell(0, 0).Style.Fg {
			t.Fatalf("ANSI usage %g: cell after threshold got %v, want %s", tc.fraction, got, tc.after)
		}
	}
}

func TestContextMeterInDetails(t *testing.T) {
	used, total, row := 50, 100, 1
	f := chatFrame()
	f.Pane = PaneState{ContextUsed: &used, ContextTotal: &total, ContextEstimated: true}
	f.Dialog = &Dialog{
		ID: "stats", Kind: "details", Title: "Session stats", ContextBarRow: &row,
		Body: "This title wraps over a line\n▮▮▮▮▯▯▯▯\n▮▮▮▮▯▯▯▯",
	}
	m := &client{}
	m.apply(f)
	view := ansi.Strip(m.panel.View(19, 16, Palette{}))
	if !strings.Contains(view, "████░░░░") || strings.Count(view, "▮▮▮▮▯▯▯▯") != 1 {
		t.Fatal(view)
	}
	row = 0
	f.Dialog = &Dialog{ID: "context", Kind: "details", Body: "legacy", ContextBarRow: &row, ContextBarPercent: true}
	m.apply(f)
	if view = ansi.Strip(m.panel.View(19, 16, Palette{})); !strings.Contains(view, "█████░░░░░ ~50%") {
		t.Fatal(view)
	}
	f.Pane.ContextUsed = nil
	m.apply(f)
	if view = m.panel.View(19, 16, Palette{}); !strings.Contains(view, "legacy") {
		t.Fatal(view)
	}
}

func TestSidePaneRefreshesMeter(t *testing.T) {
	defer lipgloss.SetColorProfile(lipgloss.ColorProfile())
	lipgloss.SetColorProfile(termenv.TrueColor)
	var pane sidePane
	used, total, threshold := 50, 100, .85
	state := PaneState{ContextUsed: &used, ContextTotal: &total, Threshold: &threshold}
	p := (&client{}).palette()
	check := func(width int) {
		t.Helper()
		view := pane.View(state, width, 25, 0, p)
		meter, _ := state.meter()
		if !strings.Contains(view, meter.bar(width-4, p)) {
			t.Fatal("stale context meter", view)
		}
	}
	check(34)
	p.Primary = "#bb85fa"
	check(34)
	check(46)
	used = 82
	check(46)
	threshold = .92
	check(46)
	state.Threshold = nil
	check(46)
}
