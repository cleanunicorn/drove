package main

import (
	"fmt"
	"slices"
	"strings"

	"github.com/charmbracelet/bubbles/cursor"
	"github.com/charmbracelet/bubbles/textinput"
	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"
	"github.com/charmbracelet/x/ansi"
	"golang.org/x/text/cases"
)

type transcriptFind struct {
	open, replace bool
	input         textinput.Model
	matches       []transcriptPart
	index         int
}

func (f *transcriptFind) start() {
	if f.input.Prompt == "" && f.input.Placeholder == "" {
		f.input = textinput.New()
		f.input.Prompt = ""
		f.input.Placeholder = "Find in conversation…"
		f.input.Cursor.SetMode(cursor.CursorStatic)
	}
	f.open = true
	f.input.Focus()
	f.input.CursorEnd()
	f.replace = f.input.Value() != ""
}

func (f *transcriptFind) close() {
	f.open = false
	f.matches = nil
}

func (f *transcriptFind) current() transcriptPart {
	if len(f.matches) == 0 {
		return transcriptPart{}
	}
	return f.matches[f.index]
}

func (f *transcriptFind) count() string {
	if strings.TrimSpace(f.input.Value()) == "" {
		return ""
	}
	if len(f.matches) == 0 {
		return "no matches"
	}
	return fmt.Sprintf("%d/%d", f.index+1, len(f.matches))
}

func (f *transcriptFind) view(width int, p Palette) string {
	style := lipgloss.NewStyle().Foreground(p.Accent)
	count := f.count()
	if len(f.matches) == 0 && count != "" {
		count = lipgloss.NewStyle().Foreground(p.Bad).Render(count)
	}
	f.input.Width = max(1, width-8-ansi.StringWidth(count))
	f.input.TextStyle = lipgloss.NewStyle().Reverse(f.replace)
	return ansi.Truncate(style.Render("find ")+f.input.View()+" "+count, width, "")
}

// Each message, thinking section and tool counts once, regardless of how
// often the query occurs within that part. Preserve a surviving match when
// the query changes and when more output arrives below the current result.
func (t *Transcript) search(step int, reveal bool) {
	f := &t.find
	previous := f.current()
	f.matches = nil
	fold := cases.Fold()
	query := fold.String(f.input.Value())
	if strings.TrimSpace(query) == "" {
		return
	}
	for _, e := range t.entries {
		if e.Role == "queue" || e.Role == "summary" || isBatch(e) {
			continue
		}
		source := e.Body
		if isTool(e) {
			source += "\n" + e.SearchText + "\n" + e.Title + "\n" + e.Tail + "\n" + e.ToolHelp + "\n" + e.OutputID
			// Find the displayed labels and unescaped strings even when the
			// call is folded. Keep the original argument text searchable too.
			_, body := splitToolTiming(e.Body)
			if raw, ok := strings.CutPrefix(body, "Arguments: "); ok {
				args, _, _ := parseToolArguments(raw)
				var fields strings.Builder
				for _, arg := range args {
					fields.WriteString("\n" + arg.label() + " " + arg.value)
				}
				source += fields.String()
			}
		}
		if strings.Contains(fold.String(source), query) {
			f.matches = append(f.matches, transcriptPart{e.ID, false})
		}
		if e.Thinking != "" && t.thinking != "hide" && strings.Contains(fold.String(e.Thinking), query) {
			f.matches = append(f.matches, transcriptPart{e.ID, true})
		}
	}
	count := len(f.matches)
	if count == 0 {
		return
	}
	f.index = slices.Index(f.matches, previous)
	if f.index < 0 {
		f.index = count - 1
	} else {
		f.index = (f.index + step + count) % count
	}
	if !reveal {
		return
	}
	current := f.current()
	for _, e := range t.entries {
		if e.ID == current.id && (current.thinking || isTool(e)) {
			t.overrides[e.ID] = true
			t.unfold(e)
			t.dirty = true
			break
		}
	}
	t.reveal(current)
}

func (t *Transcript) findKey(k tea.KeyMsg) Action {
	f := &t.find
	switch k.Type {
	case tea.KeyEsc, tea.KeyTab, tea.KeyShiftTab:
		f.close()
	case tea.KeyEnter, tea.KeyF3, tea.KeyF15, tea.KeyCtrlJ:
		step := -1
		if k.Alt || k.Type == tea.KeyF15 || k.Type == tea.KeyCtrlJ {
			step = 1
		}
		t.search(step, true)
	case tea.KeyPgUp:
		t.scroll(t.top - max(1, t.height-1))
	case tea.KeyPgDown:
		t.scroll(t.top + max(1, t.height-1))
	case tea.KeyCtrlEnd:
		return t.Follow()
	default:
		if f.replace && (k.Type == tea.KeyRunes || k.Type == tea.KeySpace || k.Type == tea.KeyBackspace || k.Type == tea.KeyDelete) {
			f.input.Reset()
		}
		f.replace = false
		f.input, _ = f.input.Update(k)
		t.search(0, true)
	}
	return Action{}
}

func (t *Transcript) pickerKey(k tea.KeyMsg) Action {
	if k.Paste {
		return Action{}
	}
	n := len(t.blocks)
	if k.Type == tea.KeyRight || k.String() == "v" {
		t.expandCode(t.blocks[t.blockIndex])
		return Action{}
	}
	switch k.Type {
	case tea.KeyEsc:
		t.blocks = nil
	case tea.KeyUp:
		t.blockIndex = max(0, t.blockIndex-1)
	case tea.KeyDown:
		t.blockIndex = min(n-1, t.blockIndex+1)
	case tea.KeyHome:
		t.blockIndex = 0
	case tea.KeyEnd:
		t.blockIndex = n - 1
	case tea.KeyEnter:
		block := t.blocks[t.blockIndex]
		t.blocks = nil
		return block.copy()
	}
	return Action{}
}

func (t *Transcript) pickerBounds() (top, count int) {
	count = min(len(t.blocks), max(1, t.height-2))
	return max(0, t.blockIndex-count+1), count
}

const pickerActions = "  Copy  Expand "

func (t *Transcript) pickerActionsVisible() bool { return t.width >= 36 }

func (t *Transcript) pickerMouse(m tea.MouseMsg) Action {
	if tea.MouseEvent(m).IsWheel() {
		switch m.Button {
		case tea.MouseButtonWheelUp:
			return t.pickerKey(tea.KeyMsg{Type: tea.KeyUp})
		case tea.MouseButtonWheelDown:
			return t.pickerKey(tea.KeyMsg{Type: tea.KeyDown})
		}
		return Action{}
	}
	row := m.Y
	if t.height > 1 {
		row--
	}
	if top, count := t.pickerBounds(); m.Button == tea.MouseButtonLeft && m.Action == tea.MouseActionPress && row >= 0 && row < count {
		t.blockIndex = top + row
		if t.pickerActionsVisible() && m.X >= t.width-len(" Expand ") {
			return t.pickerKey(tea.KeyMsg{Type: tea.KeyRight})
		}
		return t.pickerKey(tea.KeyMsg{Type: tea.KeyEnter})
	}
	return Action{}
}

func (t *Transcript) pickerView() string {
	top, count := t.pickerBounds()
	rows := make([]string, t.height)
	if t.height > 1 {
		rows[0] = lipgloss.NewStyle().Foreground(t.palette.Accent).Bold(true).Render("Copy code block")
	}
	for i, block := range t.blocks[top : top+count] {
		lang := block.language
		if lang == "" {
			lang = "plain"
		}
		preview, _, _ := strings.Cut(block.code, "\n")
		if block.code == "" {
			preview = "(empty)"
		}
		row := i
		if t.height > 1 {
			row++
		}
		line := strings.ReplaceAll(clean(fmt.Sprintf(" %d · %s   %s", top+i+1, lang, preview)), "\t", "    ")
		if t.pickerActionsVisible() {
			line = fit(line, t.width-len(pickerActions)) + pickerActions
		}
		rows[row] = lipgloss.NewStyle().Reverse(top+i == t.blockIndex).Render(line)
	}
	if t.height > 2 {
		rows[t.height-1] = "↑/↓ choose · Enter copy · v expand · Esc cancel"
	}
	for i, line := range rows {
		rows[i] = ansi.Truncate(line, t.width, "…")
	}
	return strings.Join(rows, "\n")
}
