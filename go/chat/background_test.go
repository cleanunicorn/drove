package main

import (
	"image/color"
	"math"
	"strings"
	"testing"

	"github.com/charmbracelet/lipgloss"
	"github.com/charmbracelet/x/ansi"
	"github.com/charmbracelet/x/cellbuf"
	"github.com/muesli/termenv"
)

// Compare the composed view with one independently painted theme cell.
// An inner SGR reset must not leave the rest of the line in terminal colors.
func checkBackground(t *testing.T, m *client, f Frame, marker string) {
	t.Helper()
	m.apply(f)
	view := m.View()
	if !strings.Contains(ansi.Strip(view), marker) {
		t.Fatalf("missing %q", marker)
	}
	sample := cellbuf.NewBuffer(1, 1)
	cellbuf.SetContent(sample, lipgloss.NewStyle().Background(f.Palettes[f.Theme].Background).Render(" "))
	want := sample.Cell(0, 0).Style.Bg
	grid := cellbuf.NewBuffer(m.width, m.height)
	cellbuf.SetContent(grid, view)
	for y := range m.height {
		for x := range m.width {
			c := grid.Cell(x, y)
			if c.Width == 0 { // continuation of a wide glyph
				continue
			}
			if bg := c.Style.Bg; bg != want {
				t.Fatalf("cell (%d,%d) %q background %v, want %v", x, y, c.Rune, bg, want)
			}
		}
	}
}

func TestViewBackground(t *testing.T) {
	defer lipgloss.SetColorProfile(lipgloss.ColorProfile())
	for _, profile := range []termenv.Profile{termenv.TrueColor, termenv.ANSI256, termenv.Ascii} {
		t.Run(profile.Name(), func(t *testing.T) {
			lipgloss.SetColorProfile(profile)
			m := &client{width: 90, height: 28}
			f := chatFrame()
			f.Palettes = map[string]Palette{
				"dark":  {Background: "#002b36", Text: "#e3e7ed"},
				"light": {Background: "#fdf6e3", Text: "#586e75"},
			}
			f.Theme, f.Entries = "dark", nil
			f.Logo = &Logo{Art: []string{"███"}, Color: "#abcdef", Wordmark: []string{"wordmark"}}
			checkBackground(t, m, f, "wordmark")

			f.Logo, f.Entries = nil, chatFrame().Entries
			f.Busy, f.Entries[1].Active = true, true
			checkBackground(t, m, f, "answer")

			m.width, f.ShowPane = 130, true
			f.Entries[1].Body += " continued"
			checkBackground(t, m, f, "continued")

			f.Theme = "light"
			checkBackground(t, m, f, "continued")
		})
	}
}

// Render the same fences across a live theme switch. A highlighter that keeps
// the colors of the first frame will put dark text on a dark background.
func TestCodeColorsFollowTheme(t *testing.T) {
	defer lipgloss.SetColorProfile(lipgloss.ColorProfile())
	for _, profile := range []termenv.Profile{termenv.TrueColor, termenv.ANSI256} {
		t.Run(profile.Name(), func(t *testing.T) {
			lipgloss.SetColorProfile(profile)
			m := &client{width: 90, height: 24}
			f := chatFrame()
			f.Palettes = map[string]Palette{
				"light": {Background: "#e0e0e0", Text: "#1f1f1f", Surface: "#d8d8d8", Accent: "#a86d1c"},
				"dark":  {Dark: true, Background: "#11141a", Text: "#e3e7ed", Surface: "#181c24", Accent: "#ff916a"},
			}
			f.Entries[1].Body = "`pending`\n\n~~~text\nsample output\n~~~\n\n~~~python\ndef total():\n    # count jobs\n    return 42\n~~~"
			f.Entries[1].Active = true
			for i, theme := range []string{"light", "dark", "light"} {
				f.Theme = theme
				if i == 2 {
					f.Entries[1].Active = false
				}
				m.apply(f)
				view := m.View()
				grid := cellbuf.NewBuffer(m.width, m.height)
				cellbuf.SetContent(grid, view)
				lines := strings.Split(ansi.Strip(view), "\n")
				for _, token := range []string{"pending", "sample output", "def", "total", "# count jobs", "return", "42"} {
					found := false
					for y, line := range lines {
						x := strings.Index(line, token)
						if x < 0 {
							continue
						}
						found = true
						s := grid.Cell(ansi.StringWidth(line[:x]), y).Style
						if s.Fg == nil || s.Bg == nil || contrast(s.Fg, s.Bg) < 4.5 {
							t.Fatalf("%s %q has low contrast: fg=%v bg=%v", theme, token, s.Fg, s.Bg)
						}
					}
					if !found {
						t.Fatalf("missing code %q", token)
					}
				}
			}
		})
	}
}

func contrast(a, b color.Color) float64 {
	linear := func(c uint32) float64 {
		v := float64(c) / 65535
		if v <= 0.04045 {
			return v / 12.92
		}
		return math.Pow((v+0.055)/1.055, 2.4)
	}
	luminance := func(c color.Color) float64 {
		r, g, b, _ := c.RGBA()
		return 0.2126*linear(r) + 0.7152*linear(g) + 0.0722*linear(b)
	}
	x, y := luminance(a), luminance(b)
	return (max(x, y) + 0.05) / (min(x, y) + 0.05)
}
