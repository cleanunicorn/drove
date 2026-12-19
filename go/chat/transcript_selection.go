package main

import (
	"strings"
	"time"
	"unicode"
	"unicode/utf8"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"
	"github.com/charmbracelet/x/ansi"
	"github.com/rivo/uniseg"
)

type cell struct{ col, row int }

// TextSelection works in rendered terminal cells. Callers translate mouse
// coordinates into the same space as lines, including any scroll offset.
type TextSelection struct {
	anchor, cursor, lastPosition cell
	dragging                     bool
	lastClick                    time.Time
	clicks                       int
}

func (s *TextSelection) Clear()         { *s = TextSelection{} }
func (s *TextSelection) Dragging() bool { return s.dragging }

func (s *TextSelection) columns(row, width int) (int, int) {
	a, b := s.anchor, s.cursor
	if a.row > b.row || (a.row == b.row && a.col > b.col) {
		a, b = b, a
	}
	if row < a.row || row > b.row {
		return 0, 0
	}
	left, right := 0, width
	if row == a.row {
		left = min(a.col, width)
	}
	if row == b.row {
		right = min(b.col, width)
	}
	return left, right
}

func (s *TextSelection) Highlight(line string, row int) string {
	if s.anchor == s.cursor {
		return line
	}
	width := ansi.StringWidth(line)
	left, right := s.columns(row, width)
	if left >= right {
		return line
	}
	selection := ansi.Strip(ansi.Cut(line, left, right))
	return ansi.Cut(line, 0, left) + lipgloss.NewStyle().Reverse(true).Render(selection) + ansi.Cut(line, right, width)
}

func (s *TextSelection) text(lines []string) string {
	var result []string
	for row := min(s.anchor.row, s.cursor.row); row <= max(s.anchor.row, s.cursor.row) && row < len(lines); row++ {
		line := ansi.Strip(lines[row])
		left, right := s.columns(row, ansi.StringWidth(line))
		result = append(result, strings.TrimRight(ansi.Cut(line, left, right), " "))
	}
	return strings.Join(result, "\n")
}

// Align clicks to grapheme boundaries even for double-width emoji or combining marks.
func selectedWord(line string, col int) (int, int) {
	left, right := 0, 0
	word := false
	g := uniseg.NewGraphemes(ansi.Strip(line))
	for g.Next() {
		r, _ := utf8.DecodeRuneInString(g.Str())
		if unicode.IsSpace(r) {
			if word {
				break
			}
			right += g.Width()
			if right > col {
				return col, col
			}
			left = right
			continue
		}
		right += g.Width()
		word = right > col
	}
	if !word {
		return col, col
	}
	return left, right
}

// Mouse returns a silent copy on release. Plain clicks leave the clipboard alone.
func (s *TextSelection) Mouse(m tea.MouseMsg, lines []string) Action {
	if len(lines) == 0 {
		s.Clear()
		return Action{}
	}
	pos := cell{max(0, m.X), max(0, min(m.Y, len(lines)-1))}
	if m.Y < 0 {
		pos.col = 0
	}
	if m.Y >= len(lines) {
		pos.col = ansi.StringWidth(lines[pos.row])
	}
	switch m.Action {
	case tea.MouseActionPress:
		if m.Button != tea.MouseButtonLeft {
			return Action{}
		}
		if pos != s.lastPosition || time.Since(s.lastClick) > 400*time.Millisecond {
			s.clicks = 0
		}
		s.clicks++
		s.lastClick = time.Now()
		s.lastPosition = pos
		s.anchor, s.cursor = pos, pos
		s.dragging = true
	case tea.MouseActionMotion, tea.MouseActionRelease:
		if !s.dragging {
			return Action{}
		}
		s.cursor = pos
		if pos != s.anchor {
			s.clicks = 0
		}
		if m.Action == tea.MouseActionMotion {
			return Action{}
		}
		s.dragging = false
		switch s.clicks {
		case 2:
			start, end := selectedWord(lines[pos.row], pos.col)
			s.anchor.col, s.cursor.col = start, end
		case 3:
			s.anchor.col, s.cursor.col = 0, ansi.StringWidth(lines[pos.row])
			s.clicks = 0
		}
		if s.anchor != s.cursor {
			if text := s.text(lines); strings.TrimSpace(text) != "" {
				return Action{Kind: "copy", Value: text}
			}
		}
	}
	return Action{}
}
