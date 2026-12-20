package main

import (
	"fmt"
	"strconv"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/charmbracelet/bubbles/textinput"
	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"
	"github.com/charmbracelet/x/ansi"
)

// The launcher never shares an input or a selection with a controller dialog.
// A page owns its query so Esc restores the previous search and position.
type launcher struct {
	pages  []*menuPage
	bounds region
}

type menuPage struct {
	kind, title, empty     string
	directory              string
	input                  textinput.Model
	items                  []menuItem
	custom                 menuItem
	matches                []int
	row, top, size, firstY int
	pasting                bool
	afterPaste             []tea.KeyMsg
}

type menuItem struct {
	label, hint, keywords string
	action                Action
}

func (l *launcher) current() *menuPage {
	if len(l.pages) == 0 {
		return nil
	}
	return l.pages[len(l.pages)-1]
}

func (l *launcher) push(kind, title string, items []menuItem) *menuPage {
	placeholder := "Search…"
	switch kind {
	case "root":
		placeholder = "Search actions, commands and skills…"
	case "files":
		placeholder = "Find a file by name or path…"
	case "timer":
		placeholder = "Enter a duration, e.g. 30s or 1h15m"
	}
	page := &menuPage{kind: kind, title: title, input: panelInput(placeholder, ""), items: items}
	page.input.CharLimit = 256
	page.filter()
	l.pages = append(l.pages, page)
	return page
}

func (l *launcher) back() {
	l.pages = l.pages[:len(l.pages)-1]
	if len(l.pages) == 0 {
		*l = launcher{}
	}
}

// A countdown can finish while the user is about to press Enter. Preserve
// the selected action when removing its neighbouring timer controls.
func (m *client) refreshMenu() {
	if len(m.menu.pages) == 0 {
		return
	}
	root := m.menu.pages[0]
	selected := ""
	if len(root.matches) > 0 {
		selected = root.item(root.row).label
	}
	root.items = m.rootItems()
	root.filter()
	for i := range root.matches {
		if root.item(i).label == selected {
			root.row = i
			break
		}
	}
}

// Keep exact/prefix results first, then substrings, then ordered letters.
// Preserve the original order within a rank (important for messages).
func menuRank(s, q string) int {
	if strings.HasPrefix(s, q) {
		return 0
	}
	if strings.Contains(s, q) {
		return 1
	}
	for _, r := range s {
		first, n := utf8.DecodeRuneInString(q)
		if r == first {
			q = q[n:]
			if q == "" {
				return 2
			}
		}
	}
	return -1
}

func (page *menuPage) filter() {
	page.row, page.top = 0, 0
	page.matches = page.matches[:0]
	q := strings.ToLower(strings.TrimSpace(page.input.Value()))
	if q != "" && (page.kind == "timer" || page.kind == "sampling") {
		// A partial or invalid value must never activate a preset.
		valid := false
		if page.kind == "timer" {
			page.empty = "Use a positive duration such as 30s or 5m"
			d, err := time.ParseDuration(q)
			valid = err == nil && d > 0
			page.custom = option("Start timer for "+q, "", "timer-start", q)
		} else {
			action := page.items[0].action
			n, err := strconv.ParseFloat(q, 64)
			valid = err == nil && !strings.ContainsAny(q, "x_") &&
				(action.ID == "temperature" && n >= 0 && n <= 2 || action.ID == "top_p" && n > 0 && n <= 1)
			action.Value = q
			page.custom = menuItem{label: "Use " + q, action: action}
		}
		if valid {
			page.matches = append(page.matches, -1)
		}
		return
	}
	var ranked [4][]int
	for i, item := range page.items {
		if page.kind == "files" {
			// Browse a single directory by default. Search across its
			// entire subtree when the user types a query.
			if item.action.Kind == "folder" && q != "" ||
				item.action.Kind == "insert" && q == "" && strings.Contains(item.label, "/") {
				continue
			}
		}
		if q == "" {
			page.matches = append(page.matches, i)
			continue
		}
		s := strings.ToLower(item.label)
		rank := menuRank(s, q)
		if rank != 0 && strings.HasPrefix(s, "/"+q) {
			rank = 0
		}
		if rank < 0 && (strings.Contains(strings.ToLower(item.keywords), q) ||
			(page.kind == "root" && strings.Contains(strings.ToLower(item.hint), q))) {
			rank = 3
		}
		if rank >= 0 {
			ranked[rank] = append(ranked[rank], i)
		}
	}
	for _, indices := range ranked {
		page.matches = append(page.matches, indices...)
	}
}

func (page *menuPage) item(row int) menuItem {
	i := page.matches[row]
	if i < 0 {
		return page.custom
	}
	return page.items[i]
}

func (page *menuPage) move(delta int) {
	page.row = max(0, min(page.row+delta, len(page.matches)-1))
}

// Keep clipboard I/O off the update loop. A page is unique to one visit,
// so a late reply cannot reach a reopened menu, draft or approval prompt.
type menuPasted struct {
	page *menuPage
	msg  tea.Msg
}

func (m *client) menuClipboard() tea.Cmd {
	page := m.menu.current()
	page.pasting = true
	return func() tea.Msg { return menuPasted{page, textinput.Paste()} }
}

func (m *client) menuClipboardResult(result menuPasted) tea.Cmd {
	page := m.menu.current()
	if page == nil || page != result.page || !page.pasting || m.quitting {
		return nil
	}
	keys := page.afterPaste
	page.pasting, page.afterPaste = false, nil
	before := strings.TrimSpace(page.input.Value())
	page.input, _ = page.input.Update(result.msg)
	m.lastEdit = time.Now()
	pasted := strings.TrimSpace(page.input.Value()) != before
	var cmds []tea.Cmd
	if pasted {
		page.filter()
	} else {
		cmds = append(cmds, m.toast("Nothing pasted · Check the selection before pressing Enter"))
	}
	for _, k := range keys {
		if m.menu.current() != page {
			break
		}
		if !pasted && k.Type == tea.KeyEnter {
			continue
		}
		cmds = append(cmds, m.dispatch(m.menuKey(k)))
	}
	return tea.Batch(cmds...)
}

func (m *client) menuKey(k tea.KeyMsg) Action {
	page := m.menu.current()
	switch {
	case k.Type == tea.KeyCtrlP || (page.kind == "dashboard" && k.Type == tea.KeyEsc):
		m.menu = launcher{}
	case k.Type == tea.KeyEsc:
		m.menu.back()
	case page.kind == "dashboard":
	case page.pasting:
		page.afterPaste = append(page.afterPaste, k)
	case k.Type == tea.KeyCtrlV && !k.Paste && !k.Alt:
		return Action{Kind: "palette-clipboard"}
	case k.Type == tea.KeyUp || k.Type == tea.KeyShiftTab:
		page.move(-1)
	case k.Type == tea.KeyDown || k.Type == tea.KeyTab:
		page.move(1)
	case k.Type == tea.KeyPgUp:
		page.move(-max(1, page.size))
	case k.Type == tea.KeyPgDown:
		page.move(max(1, page.size))
	case k.Type == tea.KeyEnter && !k.Paste && !k.Alt:
		if len(page.matches) > 0 {
			return m.chooseItem(page.item(page.row).action)
		}
	default:
		before := page.input.Value()
		page.input, _ = page.input.Update(k)
		if page.input.Value() != before {
			m.lastEdit = time.Now()
			page.filter()
		}
	}
	return Action{}
}

func (m *client) menuMouse(mouse tea.MouseMsg) Action {
	page, r := m.menu.current(), m.menu.bounds
	if tea.MouseEvent(mouse).IsWheel() {
		if page.kind == "dashboard" || page.pasting {
			return Action{}
		}
		switch mouse.Button {
		case tea.MouseButtonWheelUp:
			page.move(-1)
		case tea.MouseButtonWheelDown:
			page.move(1)
		}
		return Action{}
	}
	press := mouse.Action == tea.MouseActionPress && mouse.Button == tea.MouseButtonLeft
	if !r.contains(mouse.X, mouse.Y) || page.kind == "dashboard" {
		if press {
			m.menu = launcher{}
		}
		return Action{}
	}
	if page.pasting {
		return Action{}
	}
	y := mouse.Y - r.y - page.firstY
	if press && y >= 0 && y < page.size && page.top+y < len(page.matches) {
		return m.chooseItem(page.item(page.top + y).action)
	}
	return Action{}
}

// Render only the visible page, even for large workspaces.
func (page *menuPage) view(width, height int, p Palette) string {
	border := height >= 6 && width >= 8
	w := width
	if border {
		w -= 4
		height -= 2
	}
	edge := lipgloss.NewStyle().Foreground(p.Accent)
	var lines []string
	if border {
		lines = append(lines, edge.Render("╭"+strings.Repeat("─", width-2)+"╮"))
	}
	add := func(s string) {
		s = fit(s, w)
		if border {
			s = edge.Render("│") + " " + s + " " + edge.Render("│")
		}
		lines = append(lines, s)
	}
	if height >= 3 {
		count := fmt.Sprintf("%d / %d", min(page.row+1, len(page.matches)), len(page.matches))
		if w < 30 {
			count = ""
		}
		add(fit(edge.Bold(true).Render(panelLine(page.title)), w-len(count)) + tint(p.Muted, count))
		height--
	}
	if height >= 2 {
		page.input.Width = max(1, w-3)
		page.input.SetCursor(page.input.Position())
		page.input.PromptStyle = edge
		page.input.PlaceholderStyle = lipgloss.NewStyle().Foreground(p.Muted)
		add(page.input.View())
		height--
	}
	footer := height >= 2
	if footer {
		height--
	}
	page.size = min(height, max(1, len(page.items)))
	if page.kind == "files" {
		page.size = min(page.size, max(1, len(page.matches)))
	}
	page.top = max(0, min(page.top, page.row, len(page.matches)-page.size))
	page.top = max(page.top, page.row-page.size+1)
	page.firstY = len(lines)
	for j := 0; j < page.size; j++ {
		i := page.top + j
		if i >= len(page.matches) {
			line := ""
			if j == 0 {
				line = page.empty
				if line == "" {
					line = "No matches"
				}
			}
			add(tint(p.Muted, line))
			continue
		}
		item := page.item(i)
		hint := panelLine(item.hint)
		if w < 38 {
			hint = ""
		} else {
			hint = ansi.Truncate(hint, w/2, "…")
		}
		room := max(0, w-2-ansi.StringWidth(hint))
		label := panelLine(item.label)
		if page.kind == "files" {
			label = panelTruncate(label, max(1, room-1))
		}
		label = fit(ansi.Truncate(label, max(0, room-1), "…"), room)
		if i == page.row {
			add(edge.Bold(true).Reverse(true).Render("› " + label + hint))
		} else {
			add("  " + label + tint(p.Muted, hint))
		}
	}
	if footer {
		hint := "↑↓ select · Enter choose · Esc back"
		switch page.kind {
		case "root":
			hint = "↑↓ select · Enter choose · Esc close"
		case "files":
			hint = "Enter open folder or insert path · Esc back"
		case "checkpoints":
			hint = "Review changes or prepare /undo · Esc back"
		case "outline":
			hint = "Enter jump · Ctrl+Y copy after jumping · Esc back"
		case "parameters":
			hint = "Enter choose · Effort and thinking settings are saved · Esc back"
		case "sampling":
			hint = "Enter apply for this model until exit · Esc back"
		}
		if page.pasting {
			hint = "Reading clipboard… · Esc back"
		}
		add(tint(p.Muted, hint))
	}
	if border {
		lines = append(lines, edge.Render("╰"+strings.Repeat("─", width-2)+"╯"))
	}
	return strings.Join(lines, "\n")
}
