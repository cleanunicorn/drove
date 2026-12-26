package main

import (
	"fmt"
	"math"
	"strconv"
	"strings"
	"unicode"

	"github.com/charmbracelet/bubbles/cursor"
	"github.com/charmbracelet/bubbles/textinput"
	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"
	"github.com/charmbracelet/x/ansi"
	"github.com/mattn/go-runewidth"
	"github.com/rivo/uniseg"
	"golang.org/x/text/cases"
)

// Panel keeps all transient browsing, confirmation, and editing state in Go.
// Only explicit decisions and session edits go back over the socket.
type Panel struct {
	dialog                        *Dialog
	pane                          PaneState
	visible                       []Choice
	row, offset, page, lastOffset int
	allDirs, renaming, reveal     bool
	pendingDelete, warning        string
	filter, name                  textinput.Model
	grants                        grantEditor
	approval                      approvalCache
	button                        int
	selection                     TextSelection
	lines                         []string
	hits                          []panelHit
}

// Only the current approval is cached. Set clears it when the dialog changes.
type approvalCache struct {
	body    string
	width   int
	palette Palette
	lines   []string
	request int // the line where the command or diff starts
}

type panelHit struct {
	x, y, width int
	kind        string
	index       int
}

func panelInput(placeholder, value string) textinput.Model {
	m := textinput.New()
	m.Cursor.SetMode(cursor.CursorStatic)
	m.Prompt = "❯ "
	m.Placeholder = placeholder
	m.SetValue(clean(value))
	m.Focus()
	return m
}

// Set can run many times while the same dialog is open, e.g. for live info.
func (m *Panel) Set(d *Dialog) {
	if d == nil {
		*m = Panel{}
		return
	}
	// Messages can reuse the storage for a dialog. Keep our own token and
	// kind so a new prompt never inherits a highlighted approval button.
	snapshot := *d
	d = &snapshot
	if m.dialog != nil && m.dialog.ID == d.ID && m.dialog.Kind == d.Kind {
		m.dialog = d
		if d.Kind == "sessions" {
			curr := m.current().ID
			m.refilter(curr)
			if m.current().ID != curr {
				m.pendingDelete = ""
				m.renaming = false
			}
		}
		return
	}
	*m = Panel{dialog: d, button: -1, reveal: true}
	var preferred string
	switch d.Kind {
	case "sessions":
		m.allDirs = d.Value == ""
		m.filter = panelInput("Filter by name, message, model, directory or date…", "")
	case "history":
		m.filter = panelInput("Search sent messages…", "")
	case "model":
		m.filter = panelInput("Filter models…", "")
	case "rename":
		m.startRename(d.Value)
	case "permissions":
		m.grants.init(d)
		return
	}
	if d.Kind == "model" || d.Kind == "theme" {
		for _, c := range d.Rows {
			if c.Selected || c.ID == d.Value {
				preferred = c.ID
				break
			}
		}
	}
	m.refilter(preferred)
}

func (m *Panel) searchable() bool {
	switch m.dialog.Kind {
	case "sessions", "history", "model":
		return true
	}
	return false
}

func (m *Panel) current() Choice {
	if m.row < 0 || m.row >= len(m.visible) {
		return Choice{}
	}
	return m.visible[m.row]
}

func (m *Panel) refilter(preferred string) {
	fold := cases.Fold()
	needle := fold.String(strings.TrimSpace(m.filter.Value()))
	m.visible = nil
	m.row = 0
	for _, c := range m.dialog.Rows {
		match := c.Label
		switch m.dialog.Kind {
		case "sessions":
			if !m.allDirs && !c.Selected {
				continue
			}
			match += "\n" + c.Search + "\n" + c.Group
		case "model":
			match = c.ID
		}
		if needle != "" && !strings.Contains(fold.String(match), needle) {
			continue
		}
		if c.ID == preferred {
			m.row = len(m.visible)
		}
		m.visible = append(m.visible, c)
	}
	m.reveal = true
}

func (m *Panel) startRename(initial string) {
	m.renaming = true
	m.pendingDelete = ""
	m.name = panelInput("Name (empty uses the first message)", initial)
	m.name.CharLimit = 120
}

func (m *Panel) answer(value string, values ...string) Action {
	return Action{Kind: "answer", ID: m.dialog.ID, Value: value, Values: values}
}

func (m *Panel) choose(newChat bool) Action {
	c := m.current()
	if c.ID == "" {
		return Action{}
	}
	if newChat && m.dialog.Kind == "model" && m.dialog.Value != "" {
		return m.answer(c.ID, "new")
	}
	return m.answer(c.ID)
}

func (m *Panel) move(row int) Action {
	row = max(0, min(row, len(m.visible)-1))
	if row != m.row {
		m.pendingDelete = ""
		m.row = row
		m.reveal = true
		m.selection.Clear()
		if m.dialog.Kind == "theme" {
			return Action{Kind: "preview", ID: m.dialog.ID, Value: m.current().ID}
		}
	}
	return Action{}
}

func (m *Panel) deleteSession() Action {
	row := m.current()
	if row.ID == "" {
		return Action{}
	}
	if row.Disabled {
		m.warning = "Cannot delete the currently open conversation."
		return Action{}
	}
	if m.pendingDelete == row.ID {
		m.pendingDelete = ""
		return Action{Kind: "session-delete", ID: m.dialog.ID, Value: row.ID}
	}
	m.pendingDelete = row.ID
	return Action{}
}

func (m *Panel) scroll(delta int) {
	m.selection.Clear()
	offset := max(0, min(m.lastOffset, m.offset+delta))
	if offset != m.offset {
		m.offset, m.reveal = offset, false
	}
}

func (m *Panel) scrollable() bool {
	if m.dialog == nil {
		return false
	}
	return m.lastOffset > 0 || ((m.searchable() || m.dialog.Kind == "theme") && !m.renaming && len(m.visible) > 1)
}

func (m *Panel) Key(key tea.KeyMsg) Action {
	d := m.dialog
	if d == nil {
		return Action{}
	}
	m.warning = ""
	k := key.String()
	// Bracketed paste and batched printable input must never choose a grant,
	// trigger a deletion or impersonate a key name like "enter".
	if key.Paste || key.Type == tea.KeyRunes && len(key.Runes) != 1 {
		k = ""
	}
	if k == "esc" || k == "ctrl+c" {
		switch {
		case m.pendingDelete != "":
			m.pendingDelete = ""
		case m.renaming && d.Kind == "sessions":
			m.renaming = false
		case d.Kind == "permissions" && m.grants.editing:
			m.grants.editing = false
			m.reveal = true
		default:
			return m.answer("")
		}
		return Action{}
	}
	if m.renaming {
		if k == "enter" {
			name := strings.TrimSpace(m.name.Value())
			if d.Kind == "rename" {
				return m.answer("rename", name)
			}
			m.renaming = false
			return Action{Kind: "session-rename", ID: d.ID, Value: m.current().ID, Values: []string{name}}
		}
		m.name, _ = m.name.Update(key)
		return Action{}
	}
	if d.Kind == "permissions" {
		return m.permissionKey(k, key)
	}
	if m.searchable() || d.Kind == "theme" {
		switch k {
		case "down", "tab":
			return m.move(m.row + 1)
		case "up", "shift+tab":
			return m.move(m.row - 1)
		case "pgdown":
			return m.move(m.row + max(1, m.page/2))
		case "pgup":
			return m.move(m.row - max(1, m.page/2))
		case "enter":
			return m.choose(false)
		case "ctrl+n":
			if d.Kind == "model" {
				return m.choose(true)
			}
		case "ctrl+x":
			if d.Kind == "sessions" {
				return m.deleteSession()
			}
		case "ctrl+r":
			if d.Kind == "sessions" && m.current().ID != "" {
				m.startRename(m.current().Key)
			}
		case "ctrl+t":
			if d.Kind == "sessions" && d.Value != "" {
				m.pendingDelete = ""
				m.allDirs = !m.allDirs
				m.refilter(m.current().ID)
			}
		default:
			if m.searchable() {
				prev := m.filter.Value()
				m.filter, _ = m.filter.Update(key)
				if prev != m.filter.Value() {
					m.pendingDelete = ""
					preferred := m.current().ID
					if d.Kind == "history" {
						preferred = ""
					}
					m.refilter(preferred)
				}
			}
		}
		return Action{}
	}
	switch k {
	case "down":
		m.scroll(1)
	case "up":
		m.scroll(-1)
	case "pgdown":
		m.scroll(max(1, m.page-1))
	case "pgup":
		m.scroll(-max(1, m.page-1))
	case "home":
		m.scroll(-m.lastOffset)
	case "end":
		m.scroll(m.lastOffset)
	case "tab", "right", "shift+tab", "left":
		if n := len(d.Rows); n > 0 {
			if k == "tab" || k == "right" {
				m.button = (m.button + 1) % n
			} else {
				m.button = (max(0, m.button) + n - 1) % n
			}
		}
	case "enter":
		if len(d.Rows) == 0 {
			return m.answer("")
		}
		if m.button >= 0 && m.button < len(d.Rows) && !d.Rows[m.button].Disabled {
			return m.answer(d.Rows[m.button].ID)
		}
	case "f2":
		if d.Kind == "details" {
			return m.answer("")
		}
	default:
		if k != "" && key.Type == tea.KeyRunes && !key.Alt {
			for _, row := range d.Rows {
				if k == row.Key && !row.Disabled {
					return m.answer(row.ID)
				}
			}
		}
	}
	return Action{}
}

func (m *Panel) Mouse(mouse tea.MouseMsg) Action {
	if m.dialog == nil {
		return Action{}
	}
	if tea.MouseEvent(mouse).IsWheel() {
		switch mouse.Button {
		case tea.MouseButtonWheelUp, tea.MouseButtonWheelDown:
			delta := 1
			if mouse.Button == tea.MouseButtonWheelUp {
				delta = -1
			}
			if (m.searchable() || m.dialog.Kind == "theme") && !m.renaming {
				return m.move(m.row + delta)
			}
			m.scroll(3 * delta)
		}
		return Action{}
	}
	if mouse.Action == tea.MouseActionPress && mouse.Button == tea.MouseButtonLeft {
		for _, h := range m.hits {
			if h.y != mouse.Y || mouse.X < h.x || mouse.X >= h.x+h.width {
				continue
			}
			switch h.kind {
			case "row":
				m.move(h.index)
				return m.choose(false)
			case "button":
				if h.index >= 0 && h.index < len(m.dialog.Rows) && !m.dialog.Rows[h.index].Disabled {
					return m.answer(m.dialog.Rows[h.index].ID)
				}
			case "close":
				return m.Key(tea.KeyMsg{Type: tea.KeyEscape})
			case "input":
				// Editable fields do not automatically copy on mouse-up.
				m.selection.Clear()
				return Action{}
			case "grant":
				m.grants.selectRule(h.index)
				m.reveal = true
			case "permission", "permission-value":
				m.grants.row = h.index
				if h.kind == "permission" {
					m.grants.activate()
				} else {
					m.grants.cycle(1)
				}
				m.reveal = true
			default:
				return m.permissionKey(h.kind, tea.KeyMsg{})
			}
			return Action{}
		}
	}
	mouse.X -= 2 // Exclude the border and padding from copied text.
	return m.selection.Mouse(mouse, m.lines)
}

type panelContent struct {
	lines      []string
	hits       []panelHit
	start, end int // selected row spans [start,end)
}

func (body *panelContent) row(lines []string, selected bool, kind string, index, width int, p Palette) {
	if selected {
		body.start = len(body.lines)
	}
	for i, line := range lines {
		if line == "" {
			continue
		}
		lead := "  "
		style := lipgloss.NewStyle().Foreground(p.Text)
		if i > 0 {
			style = style.Foreground(p.Muted)
		}
		if selected {
			if i == 0 {
				lead = "› "
			}
			style = lipgloss.NewStyle().Foreground(p.Accent).Reverse(true).Bold(i == 0)
		}
		body.hits = append(body.hits, panelHit{0, len(body.lines), width, kind, index})
		body.lines = append(body.lines, style.Width(width).Render(ansi.Truncate(lead+line, width, "…")))
	}
	if selected {
		body.end = len(body.lines)
	}
}

func (m *Panel) list(w int, p Palette) (panelContent, string) {
	d := m.dialog
	var b panelContent
	hint := "↑/↓ choose · Enter use · Esc cancel"
	switch d.Kind {
	case "theme":
		hint = "↑/↓ preview · Enter apply · Esc cancel"
	case "model":
		if d.Value != "" {
			hint = "Enter switch · Ctrl+N new chat · Esc cancel"
		}
		if len(m.visible) == 0 {
			hint = "No matching models · Esc cancel"
		}
	case "sessions":
		scope := ""
		if d.Value != "" {
			scope = "Ctrl+T all dirs · "
			if m.allDirs {
				scope = "Ctrl+T this dir · "
			}
		}
		hint = scope + "Enter resume · Ctrl+R rename · Ctrl+X delete · Esc cancel"
		if len(m.visible) == 0 {
			hint = scope + "No matching conversations · Esc cancel"
		}
	case "history":
		if len(m.visible) == 0 {
			hint = "No matching messages · Esc cancel"
		}
	}
	for i, c := range m.visible {
		label, detail := panelLine(c.Label), panelLine(c.Detail)
		switch d.Kind {
		case "sessions":
			if m.allDirs {
				detail += " · " + panelLine(c.Group)
			}
		case "history":
			label = panelLine(strings.ReplaceAll(strings.TrimSpace(c.Label), "\n", " ⏎ "))
		case "theme":
			if c.ID == d.Value {
				label += "  (current)"
			}
		}
		b.row([]string{label, detail}, m.row == i, "row", i, w, p)
	}
	return b, hint
}

func (m *Panel) renderPlanBody(w int, p Palette) (panelContent, string) {
	d := m.dialog
	var b panelContent
	if p.Background == "" {
		p.Muted = p.Text
	}
	addWrapped := func(text string, color lipgloss.Color, bold bool) {
		style := lipgloss.NewStyle().Foreground(color).Bold(bold)
		for _, line := range wrapText(text, w) {
			b.lines = append(b.lines, ansi.Truncate(style.Render(line), w, ""))
		}
	}
	modeText := "Plan mode: off  ·  /plan on for read-only planning"
	modeColor := p.Muted
	if d.Value == "on" {
		modeText = "Plan mode: on (read-only)  ·  /plan off to allow edits"
		modeColor = p.Warn
	}
	plan := m.pane.Plan
	if len(plan) == 0 {
		addWrapped("No active plan yet.", p.Text, true)
		addWrapped("The model creates and updates a plan with todo_write during a conversation.", p.Muted, false)
		b.lines = append(b.lines, "")
		addWrapped(modeText, modeColor, false)
		return b, ""
	}
	done, active := 0, 0
	for _, item := range plan {
		switch item.Status {
		case "completed":
			done++
		case "in_progress":
			active++
		}
	}
	total := len(plan)
	pending := total - done - active
	pct := int(math.Round(float64(done) * 100 / float64(total)))
	pctText := lipgloss.NewStyle().Foreground(p.Text).Bold(true).Render(fmt.Sprintf("%d%%", pct))
	if w >= 14 {
		barW := min(24, max(4, w-ansi.StringWidth(pctText)-2))
		b.lines = append(b.lines, ansi.Truncate(planProgressBar(done, total, barW, p)+"  "+pctText, w, ""))
	} else {
		b.lines = append(b.lines, ansi.Truncate(pctText, w, ""))
	}
	parts := []string{fmt.Sprintf("%d/%d completed", done, total)}
	if active > 0 {
		parts = append(parts, fmt.Sprintf("%d in progress", active))
	}
	if pending > 0 {
		parts = append(parts, fmt.Sprintf("%d pending", pending))
	}
	summaryColor, summaryBold := p.Muted, false
	if done == total {
		summaryColor, summaryBold = p.Good, true
	}
	addWrapped(strings.Join(parts, "  ·  "), summaryColor, summaryBold)
	addWrapped(modeText, modeColor, false)
	b.lines = append(b.lines, tint(p.Muted, strings.Repeat("─", w)), "")
	numWidth := len(strconv.Itoa(total))
	for i, item := range plan {
		glyph, glyphColor, textColor, bold := planItemStyle(item.Status, p)
		num := fmt.Sprintf("%*d. ", numWidth, i+1)
		prefixWidth := 2 + len(num)
		text := strings.TrimSpace(item.Content)
		if w >= prefixWidth+4 {
			glyphStyle := lipgloss.NewStyle().Foreground(glyphColor).Bold(bold)
			numStyle := lipgloss.NewStyle().Foreground(p.Muted)
			textStyle := lipgloss.NewStyle().Foreground(textColor).Bold(bold)
			indent := strings.Repeat(" ", prefixWidth)
			for j, line := range wrapText(text, w-prefixWidth) {
				if j == 0 {
					rendered := glyphStyle.Render(glyph+" ") + numStyle.Render(num) + textStyle.Render(line)
					b.lines = append(b.lines, ansi.Truncate(rendered, w, ""))
				} else {
					b.lines = append(b.lines, ansi.Truncate(indent+textStyle.Render(line), w, ""))
				}
			}
		} else {
			addWrapped(glyph+" "+text, textColor, bold)
		}
		if i < total-1 {
			b.lines = append(b.lines, "")
		}
	}
	return b, ""
}

func (m *Panel) renderBody(w int, p Palette) (panelContent, string) {
	d := m.dialog
	var b panelContent
	if m.renaming {
		m.name.Width = max(1, w-3)
		m.name.SetCursor(m.name.Position())
		b.lines = []string{m.name.View()}
		return b, "Enter save · Esc cancel"
	}
	if d.Kind == "permissions" {
		return m.permissionBody(w, p)
	}
	if m.searchable() || d.Kind == "theme" {
		return m.list(w, p)
	}
	if d.Kind == "details" && d.PlanView {
		return m.renderPlanBody(w, p)
	}
	if d.Kind == "approval" {
		c := &m.approval
		if c.width != w || c.palette != p || c.body != d.Body {
			content := strings.ReplaceAll(clean(d.Body), "\t", "    ")
			*c = approvalCache{body: d.Body, width: w, palette: p}
			c.lines, c.request = approvalLines(content, w, p)
		}
		b.lines = c.lines
		// A short terminal cannot show everything. Open where the request starts.
		b.start, b.end = c.request, min(len(c.lines), c.request+3)
		return b, ""
	}
	content := strings.ReplaceAll(clean(d.Body), "\t", "    ")
	if d.Kind == "details" && d.ContextBarRow != nil {
		// The controller marks the original line, before wrapping. Keep its
		// plain text as a fallback if the window size is unavailable.
		lines := strings.Split(content, "\n")
		row := *d.ContextBarRow
		if meter, ok := m.pane.meter(); ok && row >= 0 && row < len(lines) {
			if d.ContextBarPercent {
				percent := meter.percent(p, true)
				width := w - ansi.StringWidth(percent) - 1
				lines[row] = percent
				if width > 0 {
					lines[row] = meter.bar(width, p) + " " + percent
				}
			} else {
				// The stats dialog aligns its values to a fixed column.
				lines[row] = meter.bar(min(w, ansi.StringWidth(lines[row])), p)
			}
			content = strings.Join(lines, "\n")
		}
	}
	for _, line := range strings.Split(ansi.Hardwrap(content, w, true), "\n") {
		if d.Kind == "diff" {
			if color := diffColor(line, "", p); color != "" {
				line = tint(color, line)
			}
		}
		b.lines = append(b.lines, line)
	}
	return b, ""
}

func diffColor(line string, other lipgloss.Color, p Palette) lipgloss.Color {
	switch {
	case strings.HasPrefix(line, "+"):
		return p.Good
	case strings.HasPrefix(line, "-"):
		return p.Bad
	}
	return other
}

// Characters that terminals draw in two columns, although the width table of this
// program says one: Unicode 16 widened most of them, the rest are emoji and numbers.
var wide = &unicode.RangeTable{
	R16: []unicode.Range16{
		{0x261D, 0x261D, 1}, {0x2630, 0x2637, 1}, {0x268A, 0x268F, 1}, {0x26F9, 0x26F9, 1},
		{0x270C, 0x270D, 1}, {0x31E4, 0x31E5, 1}, {0x3248, 0x324F, 1}, {0x4DC0, 0x4DFF, 1},
	},
	R32: []unicode.Range32{{0x18CFF, 0x18CFF, 1}, {0x1D300, 0x1D356, 1}, {0x1D360, 0x1D376, 1}, {0x1F000, 0x3FFFD, 1}},
}

// cells returns the most columns that a terminal may use for s. Some draw an emoji
// with a skin tone or a syllable as one character, others draw each part of it. The
// locale has no say, unlike in ansi.StringWidthWc: it would also widen frames.
func cells(s string) int {
	var table runewidth.Condition
	total := 0
	for s != "" {
		if s[0] < 0x80 && (len(s) == 1 || s[1] < 0x80) {
			total++
			s = s[1:]
			continue
		}
		cluster, rest, width, _ := uniseg.FirstGraphemeClusterInString(s, -1)
		s = rest
		parts := 0
		for _, r := range cluster {
			width := table.RuneWidth(r)
			if unicode.Is(wide, r) {
				width = 2
			} else if unicode.Is(unicode.Mc, r) {
				width = max(width, 1)
			}
			parts += width
		}
		total += max(parts, width)
	}
	return total
}

// narrow cuts s so that no terminal draws it wider than width.
func narrow(s string, width int, tail string) string {
	plain := ansi.Strip(s)
	if cells(plain) <= width && ansi.StringWidth(plain) <= width {
		return s
	}
	room, limit := width-cells(tail), ansi.StringWidth(tail)
	for g := uniseg.NewGraphemes(plain); g.Next(); {
		if room -= cells(g.Str()); room < 0 {
			break
		}
		limit += ansi.StringWidth(g.Str())
	}
	// Characters without a width of their own can make this one too low.
	for limit = min(width, limit+1); limit > 0; limit-- {
		if line := ansi.Truncate(s, limit, tail); cells(ansi.Strip(line)) <= width {
			return line
		}
	}
	return ""
}

type wrappedRow struct {
	text   string
	joined bool // continues a word of the row above
}

// wrapRows breaks a line into rows of at most first and then rest columns, either
// between words or right at the edge. Where it breaks at a blank, it leaves out that
// one, as nobody would see it there. Every other character is kept.
func wrapRows(line string, first, rest int, words bool) []wrappedRow {
	var parts []string
	var widths []int
	for g := uniseg.NewGraphemes(line); g.Next(); {
		if width := cells(g.Str()); width <= min(first, rest) {
			parts, widths = append(parts, g.Str()), append(widths, width)
			continue
		}
		for _, r := range g.Runes() { // Marks stacked on one character can fill rows.
			parts, widths = append(parts, string(r)), append(widths, cells(string(r)))
		}
	}
	var rows []wrappedRow
	joined, limit := false, first
	for start := 0; ; limit = rest {
		end, gap, width := start, -1, 0
		for ; end < len(parts); end++ {
			if parts[end] == " " && end > start && parts[end-1] != " " {
				gap = end
			}
			if width += widths[end]; width > limit && end > start {
				break
			}
		}
		if end == len(parts) {
			return append(rows, wrappedRow{strings.Join(parts[start:], ""), joined})
		}
		next := end
		if gap > 0 && (words || strings.Trim(strings.Join(parts[gap:end], ""), " ") == "") {
			end, next = gap, gap+1
		}
		rows = append(rows, wrappedRow{strings.Join(parts[start:end], ""), joined})
		start, joined = next, next == end
	}
}

// approvalLines dims where and how a call runs, up to the first blank line, so
// that the command or diff below it stands out. Every character stays visible.
// It also returns the row where that request starts.
func approvalLines(content string, w int, p Palette) (lines []string, start int) {
	about, request, found := strings.Cut(content, "\n\n")
	if !found {
		about, request = "", content
	}
	command := strings.HasPrefix(request, "$ ")
	add := func(text string, color func(string) lipgloss.Color, bold bool) {
		for _, line := range strings.Split(text, "\n") {
			style := lipgloss.NewStyle().Foreground(color(line)).Bold(bold)
			mark, rest, words := "", w, true
			if text == request {
				// Break commands and sentences between words. Diffs keep their columns.
				words = command || diffColor(line, "", p) == "" && !strings.HasPrefix(line, " ")
				if command && strings.HasPrefix(line, "$ ") || strings.HasPrefix(line, "┆ ") {
					mark, line, _ = strings.Cut(line, " ")
					mark += " "
				}
			}
			if w > 4 {
				rest = w - 2
			}
			for i, row := range wrapRows(line, w-cells(mark), rest, words) {
				if i > 0 && rest < w {
					// Only a new line starts at the edge, so a value cannot pass for one.
					mark = "  "
					if row.joined {
						mark = "↳ " // Nothing is left out here, not even a blank.
					}
				}
				lines = append(lines, style.Render(mark+row.text))
			}
		}
	}
	if about != "" {
		add(about, func(string) lipgloss.Color { return p.Muted }, false)
		lines = append(lines, "")
	}
	start = len(lines)
	add(request, func(line string) lipgloss.Color { return diffColor(line, p.Text, p) }, command)
	return lines, start
}

func (m *Panel) buttons(w int, p Palette) ([]string, []panelHit) {
	var lines []string
	var hits []panelHit
	line := ""
	for i, c := range m.dialog.Rows {
		label := ansi.Truncate(" "+panelLine(c.Label)+" ", w, "…")
		style := lipgloss.NewStyle().Foreground(p.Accent).Bold(true)
		if i == m.button {
			style = style.Reverse(true)
		}
		if ansi.StringWidth(line+label) > w {
			lines = append(lines, line)
			line = ""
		}
		hits = append(hits, panelHit{ansi.StringWidth(line), len(lines), ansi.StringWidth(label), "button", i})
		line += style.Render(label)
	}
	return append(lines, line), hits
}

// View uses terminal cells throughout, including hit boxes and selection
// offsets. Keep approval choices and deletion warnings outside the scroll area.
func (m *Panel) View(width, maxHeight int, p Palette) string {
	d := m.dialog
	if d == nil || width <= 0 || maxHeight <= 0 {
		return ""
	}
	m.hits = nil
	m.lines = nil
	w := max(1, width-4)
	edge := lipgloss.NewStyle().Foreground(p.Accent)
	title := panelLine(d.Title)
	if m.renaming {
		title = "Rename conversation"
	} else if d.Kind == "sessions" {
		if m.allDirs {
			title += " · all directories"
		} else {
			title += " · this directory"
		}
	}
	header := []string{edge.Bold(true).Render(title)}
	if m.searchable() && !m.renaming {
		m.filter.Width = max(1, w-3)
		m.filter.SetCursor(m.filter.Position())
		header = append(header, m.filter.View())
	}
	body, hint := m.renderBody(w, p)
	if len(body.lines) == 0 {
		body.lines = []string{""}
	}
	var footer []string
	var footerHits []panelHit
	switch {
	case d.Kind == "permissions" || hint != "":
		footer = []string{lipgloss.NewStyle().Foreground(p.Muted).Render(hint)}
	case len(d.Rows) > 0:
		footer, footerHits = m.buttons(w, p)
	default:
		footer = []string{edge.Render("Close · Esc") + "    ↑/↓ PgUp PgDn scroll"}
		footerHits = []panelHit{{0, 0, 11, "close", 0}}
	}
	if m.pendingDelete != "" {
		footer = []string{lipgloss.NewStyle().Foreground(p.Bad).Bold(true).Render("Ctrl+X delete · Esc keep"),
			"Delete “" + panelLine(m.current().Label) + "”?"}
	} else if m.warning != "" || d.Hint != "" {
		msg := m.warning
		if msg == "" {
			msg = panelLine(d.Hint)
		}
		footer = append(footer, lipgloss.NewStyle().Foreground(p.Warn).Render(msg))
	}
	showBorder := maxHeight >= len(header)+len(footer)+3 && width >= 6
	space := maxHeight - len(header) - len(footer)
	if showBorder {
		space -= 2
	}
	m.page = max(1, space)
	m.lastOffset = max(0, len(body.lines)-m.page)
	if m.reveal && body.end > body.start {
		if body.end > m.offset+m.page {
			m.offset = body.end - m.page
		}
		m.offset = min(m.offset, body.start)
		m.reveal = d.Kind == "approval" // until the user scrolls, whatever the size
	}
	if d.Kind == "approval" && m.lastOffset == 0 {
		m.reveal = true
	}
	m.offset = min(m.lastOffset, max(0, m.offset))
	measure := ansi.StringWidth
	cut := ansi.Truncate
	if d.Kind == "approval" {
		// A row that the terminal breaks would push the request out of view.
		measure = func(s string) int { return cells(ansi.Strip(s)) }
		cut = narrow
	}
	if m.lastOffset > 0 {
		// A long title must not push out the only sign that there is more to read.
		mark := fmt.Sprintf("  ↑↓ %d/%d", m.offset+1, m.lastOffset+1)
		header[0] = cut(header[0], max(0, w-ansi.StringWidth(mark)), "…") + mark
	}
	if showBorder {
		m.lines = append(m.lines, "")
	}
	appendLine := func(s string) {
		line := cut(s, w, "…")
		m.lines = append(m.lines, line+strings.Repeat(" ", w-measure(line)))
	}
	for _, s := range header {
		appendLine(s)
	}
	offset := len(m.lines)
	if m.searchable() && !m.renaming {
		m.hits = append(m.hits, panelHit{2, offset - 1, w, "input", 0})
	}
	if m.renaming || (d.Kind == "permissions" && m.grants.editing) {
		m.hits = append(m.hits, panelHit{2, offset + body.start - m.offset, w, "input", 0})
	}
	for _, hit := range body.hits {
		if hit.y >= m.offset && hit.y < m.offset+m.page {
			hit.x += 2
			hit.y += offset - m.offset
			m.hits = append(m.hits, hit)
		}
	}
	for _, s := range body.lines[m.offset:min(len(body.lines), m.offset+m.page)] {
		appendLine(s)
	}
	for _, hit := range footerHits {
		hit.x += 2
		hit.y += len(m.lines)
		m.hits = append(m.hits, hit)
	}
	for _, s := range footer {
		appendLine(s)
	}
	if showBorder {
		m.lines = append(m.lines, "")
	}
	m.lines = m.lines[:min(len(m.lines), maxHeight)]
	out := make([]string, len(m.lines))
	for i, line := range m.lines {
		switch {
		case showBorder && i == 0:
			out[i] = edge.Render("╭" + strings.Repeat("─", width-2) + "╮")
		case showBorder && i == len(m.lines)-1:
			out[i] = edge.Render("╰" + strings.Repeat("─", width-2) + "╯")
		default:
			framed := edge.Render("│") + " " + m.selection.Highlight(line, i) + " " + edge.Render("│")
			out[i] = ansi.Truncate(framed, width, "")
		}
	}
	return strings.Join(out, "\n")
}
