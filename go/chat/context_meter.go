package main

import (
	"fmt"
	"math"
	"strings"

	"github.com/charmbracelet/bubbles/progress"
	"github.com/charmbracelet/lipgloss"
)

// Keep the full window as the scale, even when auto-compaction is enabled.
type contextMeter struct {
	fraction  float64
	threshold float64 // zero when auto-compaction is off
	estimated bool
}

func (s PaneState) meter() (contextMeter, bool) {
	if s.ContextUsed == nil || s.ContextTotal == nil || *s.ContextTotal <= 0 {
		return contextMeter{}, false
	}
	m := contextMeter{fraction: float64(*s.ContextUsed) / float64(*s.ContextTotal), estimated: s.ContextEstimated}
	if s.Threshold != nil {
		m.threshold = *s.Threshold
	}
	return m, true
}

func (m contextMeter) warning() bool {
	if m.threshold > 0 {
		return m.fraction+.05 >= m.threshold
	}
	return m.fraction >= .95
}

func (m contextMeter) colors(p Palette) (lipgloss.Color, lipgloss.Color) {
	if m.warning() {
		return p.Bad, p.Warn
	}
	return p.Primary, p.Good
}

func (m contextMeter) percent(p Palette, showEstimate bool) string {
	label := fmt.Sprintf("%.0f%%", m.fraction*100)
	if showEstimate && m.estimated {
		label = "~" + label
	}
	_, color := m.colors(p)
	return lipgloss.NewStyle().Bold(true).Foreground(color).Render(label)
}

func (m contextMeter) bar(width int, p Palette) string {
	if width <= 0 {
		return ""
	}
	start, end := m.colors(p)
	fill := progress.WithSolidFill(string(end))
	// ANSI themes use terminal palette indices. Bubbles gradients require RGB.
	if strings.HasPrefix(string(start), "#") && strings.HasPrefix(string(end), "#") {
		fill = progress.WithScaledGradient(string(start), string(end))
	}
	bar := progress.New(progress.WithWidth(width), progress.WithoutPercentage(),
		progress.WithColorProfile(lipgloss.ColorProfile()), progress.WithFillCharacters('━', '─'), fill)
	bar.EmptyColor = string(p.Muted)
	fraction := max(0, min(1, m.fraction))
	if fraction > 0 {
		fraction = max(fraction, 1/float64(width))
	}
	line := bar.ViewAs(fraction)
	tip := strings.LastIndex(line, "━")
	mark := -1
	if m.threshold > 0 {
		mark = min(width-1, max(0, int(math.RoundToEven(m.threshold*float64(width)))))
	}
	// Bubbles styles each cell separately. Replace only the two known glyphs
	// without copying the gradient's escape sequences into both sides of a cut.
	var out strings.Builder
	out.Grow(len(line))
	cell, last := 0, 0
	for i, r := range line {
		if r != bar.Full && r != bar.Empty {
			continue
		}
		if cell == mark || i == tip {
			out.WriteString(line[last:i])
			switch {
			case cell == mark && i == tip:
				out.WriteString(tint(p.Accent, "◆"))
			case cell == mark:
				out.WriteString(tint(p.Accent, "┃"))
			default:
				out.WriteRune('●')
			}
			last = i + len(string(r))
		}
		cell++
	}
	out.WriteString(line[last:])
	return out.String()
}
