package main

import (
	"strings"
	"time"
	"unicode/utf8"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"
	"github.com/charmbracelet/x/ansi"
)

// The controller supplies the same bison artwork and animation poses as
// the CLI banner. Rendering and the animation clock belong to the terminal.
type Logo struct {
	Art, Wordmark []string
	Block, Pixel  bool
	Color         lipgloss.Color
	Poses         []pose
}
type pose struct {
	MS, X, Y, Tuck, Tilt, Reveal int
	Blink                        bool
	Tint                         lipgloss.Color
	Effects                      []struct {
		X, Y   int
		Glyphs string
	}
}
type nextPose int

func (m *client) advanceLogo(index int) tea.Cmd {
	m.pose = index
	if m.logo == nil || index >= len(m.logo.Poses) || len(m.entries) > 0 {
		return nil
	}
	return tea.Tick(time.Duration(m.logo.Poses[index].MS)*time.Millisecond, func(time.Time) tea.Msg { return nextPose(index + 1) })
}

// Block art uses the top and bottom halves of each cell as separate pixels.
func blockPose(art []string, p pose) []string {
	const glyphs = " ▀▄█"
	grid := [8][18]int{}
	for row, line := range art {
		if p.Blink {
			line = strings.ReplaceAll(line, "▄█▀█", "▄███")
		}
		for x, glyph := range []rune(line) {
			if x >= 3*p.Reveal {
				break
			}
			bits := strings.IndexRune(glyphs, glyph)
			if bits < 0 {
				continue
			}
			bits = utf8.RuneCountInString(glyphs[:bits])
			for half := 0; half < 2; half++ {
				if bits&(1<<half) == 0 {
					continue
				}
				y := 2*row + half
				dy := min(p.Tilt, max(0, (7-x)/2)) - min(p.Tuck, max(0, (y-8)/2))
				py, px := 2+y+p.Y+dy, 1+x+p.X
				if py >= 0 && py < 16 && px >= 0 && px < 18 {
					grid[py/2][px] |= 1 << (py % 2)
				}
			}
		}
	}
	result := make([]string, len(grid))
	for i, line := range grid {
		var b strings.Builder
		for _, v := range line {
			b.WriteRune([]rune(glyphs)[v])
		}
		result[i] = b.String()
	}
	return result
}

func (m *client) logoRows(width int) []string {
	logo := m.logo
	if logo == nil {
		return nil
	}
	p := pose{Reveal: 5}
	if m.pose < len(logo.Poses) {
		p = logo.Poses[m.pose]
	}
	art := logo.Art
	if logo.Block {
		art = blockPose(art, p)
	}
	size := 0
	for _, line := range art {
		size = max(size, ansi.StringWidth(line))
	}
	if size > width {
		return nil
	}
	wordWidth := 0
	for _, line := range logo.Wordmark {
		wordWidth = max(wordWidth, ansi.StringWidth(line))
	}
	if width < size+3+wordWidth {
		wordWidth = 0
	}
	rows := make([]string, len(art))
	for y, line := range art {
		if !logo.Block {
			line = ansi.Truncate(line, size*p.Reveal/5, "")
			if logo.Pixel {
				eye := "▀"
				if p.Blink {
					eye = "█"
				}
				line = strings.ReplaceAll(line, "o", eye)
			} else if p.Blink {
				line = strings.ReplaceAll(line, "o", "-")
			}
		}
		line = tint(logo.Color, fit(line, size))
		for _, effect := range p.Effects {
			if effect.Y == y {
				line = ansi.Cut(line, 0, effect.X) + tint(p.Tint, effect.Glyphs) + ansi.Cut(line, effect.X+ansi.StringWidth(effect.Glyphs), size)
			}
		}
		if wordWidth > 0 {
			j := y - (len(art)-len(logo.Wordmark)+1)/2
			words := ""
			if j >= 0 && j < len(logo.Wordmark) {
				words = logo.Wordmark[j]
			}
			line += "   " + fit(words, wordWidth)
		}
		rows[y] = line
	}
	return rows
}
