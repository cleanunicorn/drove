package main

import (
	"fmt"
	"math"
	"strings"

	"github.com/charmbracelet/bubbles/progress"
	"github.com/charmbracelet/lipgloss"
)

var contextMeterEighths = [...]rune{' ', '▏', '▎', '▍', '▌', '▋', '▊', '▉'}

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
		return p.Warn, p.Bad
	}
	return p.Primary, p.Good
}

func (m contextMeter) percent(p Palette, showEstimate bool) string {
	label := fmt.Sprintf("%.0f%%", m.fraction*100)
	if showEstimate && m.estimated {
		label = "~" + label
	}
	color := p.Good
	if m.warning() {
		color = p.Warn
	}
	return lipgloss.NewStyle().Bold(true).Foreground(color).Render(label)
}

// Show at least one eighth of a cell for any nonzero progress.
func progressCells(fraction float64, width int) (full, part int) {
	fraction = max(0, min(1, fraction))
	eighths := int(math.Round(fraction * float64(width*8)))
	if fraction > 0 && eighths == 0 {
		eighths = 1
	}
	return eighths / 8, eighths % 8
}

func (m contextMeter) bar(width int, p Palette) string {
	if width <= 0 {
		return ""
	}
	start, end := m.colors(p)
	solid := p.Good
	if m.warning() {
		solid = p.Warn
	}
	fill := progress.WithSolidFill(string(solid))
	// ANSI themes use terminal palette indices. Bubbles gradients require RGB.
	if strings.HasPrefix(string(start), "#") && strings.HasPrefix(string(end), "#") {
		fill = progress.WithScaledGradient(string(start), string(end))
	}
	bar := progress.New(progress.WithWidth(width), progress.WithoutPercentage(),
		progress.WithColorProfile(lipgloss.ColorProfile()), progress.WithFillCharacters('█', '░'), fill)
	bar.EmptyColor = string(p.Muted)
	full, part := progressCells(m.fraction, width)
	filledCells := full
	if part > 0 {
		filledCells++
	}
	line := bar.ViewAs(float64(filledCells) / float64(width))
	mark := -1
	if m.threshold > 0 {
		mark = min(width-1, max(0, int(math.RoundToEven(m.threshold*float64(width)))))
	}
	// Replace only the partial leading block and threshold tick so Bubbles'
	// per-cell gradient escapes remain intact.
	var out strings.Builder
	out.Grow(len(line))
	cell, last := 0, 0
	for i, r := range line {
		if r != bar.Full && r != bar.Empty {
			continue
		}
		switch {
		case cell == mark:
			out.WriteString(line[last:i])
			out.WriteString(tint(p.Accent, "┃"))
			last = i + len(string(r))
		case part > 0 && cell == full:
			out.WriteString(line[last:i])
			out.WriteRune(contextMeterEighths[part])
			last = i + len(string(r))
		}
		cell++
	}
	out.WriteString(line[last:])
	return out.String()
}
