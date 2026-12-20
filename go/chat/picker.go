package main

import (
	"strconv"
	"strings"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"
	"github.com/charmbracelet/x/ansi"
)

// pickModel chooses one option. Python builds every label and the
// recommendation; an empty chosen always means cancel, never "all".
type pickModel struct {
	title, guidance string
	options         []PickOption
	pal             Palette
	row, top        int
	width, height   int
	chosen          string
	regions         []region
}

func newPickModel(req ToolRequest) *pickModel {
	m := &pickModel{
		title: req.Title, guidance: req.Guidance, options: req.Options,
		pal: req.Palette.resolved(), width: 80, height: 24,
	}
	if m.title == "" {
		m.title = "drove"
	}
	for i, o := range m.options {
		if o.ID == req.Selected {
			m.row = i
		}
	}
	return m
}

func (m *pickModel) Init() tea.Cmd { return nil }

func (m *pickModel) choose(i int) tea.Cmd {
	if i < 0 || i >= len(m.options) {
		return nil
	}
	m.chosen = m.options[i].ID
	return tea.Quit
}

func (m *pickModel) move(i int) {
	m.row = max(0, min(len(m.options)-1, i))
}

func (m *pickModel) Update(msg tea.Msg) (tea.Model, tea.Cmd) {
	switch v := msg.(type) {
	case tea.WindowSizeMsg:
		m.width, m.height = max(1, v.Width), max(1, v.Height)
	case tea.KeyMsg:
		switch v.String() {
		case "esc", "ctrl+c", "q":
			m.chosen = ""
			return m, tea.Quit
		case "enter":
			return m, m.choose(m.row)
		case "up", "k", "shift+tab":
			m.move(m.row - 1)
		case "down", "j", "tab":
			m.move(m.row + 1)
		case "home", "g":
			m.move(0)
		case "end", "G":
			m.move(len(m.options) - 1)
		case "pgup":
			m.move(m.row - m.listHeight())
		case "pgdown":
			m.move(m.row + m.listHeight())
		}
	case tea.MouseMsg:
		switch v.Button {
		case tea.MouseButtonWheelUp:
			m.move(m.row - 1)
		case tea.MouseButtonWheelDown:
			m.move(m.row + 1)
		case tea.MouseButtonLeft:
			if v.Action != tea.MouseActionPress {
				break
			}
			for _, r := range m.regions {
				if r.contains(v.X, v.Y) {
					i, _ := strconv.Atoi(r.name)
					return m, m.choose(i)
				}
			}
		}
	}
	return m, nil
}

func (m *pickModel) guidanceLines() []string {
	var lines []string
	for _, l := range strings.Split(safeText(m.guidance), "\n") {
		lines = append(lines, strings.Split(ansi.Wrap(l, max(10, m.width-4), " "), "\n")...)
	}
	return lines
}

// Rows available inside the bordered list.
func (m *pickModel) listHeight() int {
	return max(1, m.height-len(m.guidanceLines())-6)
}

func (m *pickModel) View() string {
	p := m.pal
	w := m.width
	m.regions = m.regions[:0]
	rows := []string{lipgloss.NewStyle().Bold(true).Foreground(p.Primary).Background(p.Surface).Render(fit(" "+panelLine(m.title), w)), ""}
	for _, l := range m.guidanceLines() {
		rows = append(rows, "  "+tint(p.Text, l))
	}
	rows = append(rows, "")

	// Lay out options with their separators, then scroll the selected one into view.
	type item struct {
		text  string
		index int
	}
	inner := max(4, w-8)
	var items []item
	at := 0
	for i, o := range m.options {
		if o.Separator && i > 0 {
			items = append(items, item{tint(p.Muted, strings.Repeat("─", inner)), -1})
		}
		if i == m.row {
			at = len(items)
		}
		style := lipgloss.NewStyle().Foreground(p.Text)
		marker := "  "
		if i == m.row {
			style = style.Reverse(true).Bold(true)
			marker = "❯ "
		}
		items = append(items, item{style.Render(fit(marker+panelLine(o.Label), inner)), i})
	}
	height := m.listHeight()
	if at < m.top {
		m.top = at
	} else if at >= m.top+height {
		m.top = at - height + 1
	}
	m.top = max(0, min(m.top, max(0, len(items)-height)))
	border := lipgloss.NewStyle().Foreground(p.Accent)
	rows = append(rows, "  "+border.Render("╭"+strings.Repeat("─", inner+2)+"╮"))
	for i := 0; i < height; i++ {
		text := ""
		if j := m.top + i; j < len(items) {
			text = items[j].text
			if items[j].index >= 0 && len(rows) < m.height-1 {
				m.regions = append(m.regions, region{name: strconv.Itoa(items[j].index), x: 4, y: len(rows), w: inner, h: 1})
			}
		}
		rows = append(rows, "  "+border.Render("│")+" "+fit(text, inner)+" "+border.Render("│"))
	}
	rows = append(rows, "  "+border.Render("╰"+strings.Repeat("─", inner+2)+"╯"))
	for len(rows) < m.height-1 {
		rows = append(rows, "")
	}
	rows = rows[:max(0, m.height-1)]
	rows = append(rows, tint(p.Muted, " ↑↓ move · enter choose · esc cancel"))
	for i := range rows {
		rows[i] = fit(rows[i], w)
	}
	p.paint(rows)
	return strings.Join(rows, "\n")
}
