package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"strconv"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/charmbracelet/bubbles/textinput"
	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"
	"github.com/charmbracelet/x/ansi"
)

const (
	observePageSize     = 100
	observeSearchDelay  = 200 * time.Millisecond
	observeHScrollStep  = 4
	maxObserveJSONDepth = 64
)

// Detail sections in display order. Headers and the raw stream start closed.
var observeSections = []struct {
	title string
	open  bool
}{
	{"Request Headers", false},
	{"Request Body", true},
	{"Response Headers", false},
	{"Response", true},
	{"Raw Response", false},
}

type observePage struct {
	gen     int
	offset  int
	query   string
	entries []observeEntry
	total   int
	err     error
}

type observeDebounce int

type observeLine struct {
	text    string
	section int // the section a heading toggles, or -1
}

type observeModel struct {
	dir, model    string
	logging       bool
	pal           Palette
	width, height int

	search  textinput.Model
	focus   string // list, search or detail
	query   string
	entries []observeEntry
	total   int
	offset  int
	gen     int
	loading bool
	cancel  context.CancelFunc

	row, top, hscroll int
	selected          int
	open              [5]bool
	detailTop         int
	detail            []observeLine
	detailKey         string
	message           string
	welcome           bool
	status            string
	regions           []region
}

func newObserveModel(req ToolRequest) *observeModel {
	m := &observeModel{
		dir: req.Dir, model: req.Model, logging: req.LoggingEnabled,
		pal: req.Palette.resolved(), focus: "list", selected: -1, width: 80, height: 24,
	}
	m.search = panelInput("Search anything…  (press / to focus)", "")
	m.search.Prompt = "/ "
	m.search.CharLimit = 512
	m.search.Blur()
	return m
}

func (m *observeModel) Init() tea.Cmd { return m.request(false) }

func (m *observeModel) stop() {
	if m.cancel != nil {
		m.cancel()
		m.cancel = nil
	}
}

// request invalidates whatever is shown or loading and starts a new page.
// Typing debounces; a stale page never replaces a newer one (gen check).
func (m *observeModel) request(debounce bool) tea.Cmd {
	m.gen++
	m.stop()
	m.entries, m.selected, m.row, m.top, m.detail, m.detailKey = nil, -1, 0, 0, nil, ""
	m.loading = true
	text := "Loading requests…"
	if m.query != "" {
		text = "Searching…"
	}
	m.setStatus(text)
	m.message, m.welcome = text, false
	gen := m.gen
	if debounce {
		return tea.Tick(observeSearchDelay, func(time.Time) tea.Msg { return observeDebounce(gen) })
	}
	return m.load(gen)
}

func (m *observeModel) load(gen int) tea.Cmd {
	ctx, cancel := context.WithCancel(context.Background())
	m.cancel = cancel
	dir, model, query, offset := m.dir, m.model, m.query, m.offset
	return func() tea.Msg {
		page := observePage{gen: gen, offset: offset, query: query}
		if query != "" {
			page.entries, page.total, page.err = searchRecordsPage(ctx, dir, query, model, offset, observePageSize)
		} else {
			page.entries, page.total, page.err = listRecordsPage(ctx, dir, model, offset, observePageSize)
		}
		return page
	}
}

func (m *observeModel) setStatus(text string) {
	if m.model != "" {
		text += " (model: " + m.model + ")"
	}
	m.status = text
}

func (m *observeModel) receive(p observePage) tea.Cmd {
	if p.gen != m.gen {
		return nil
	}
	if p.err != nil {
		if errors.Is(p.err, context.Canceled) {
			return nil
		}
		m.loading = false
		m.setStatus("Unable to read requests. Press r to retry.")
		m.message = "Unable to read requests. Press r to retry."
		return nil
	}
	if p.offset > 0 && p.offset >= p.total {
		// The log shrank (retention, deletes) below the current page.
		m.offset = max(0, (p.total-1)/observePageSize*observePageSize)
		return m.request(false)
	}
	m.loading = false
	m.entries, m.total = p.entries, p.total
	if len(m.entries) > 0 {
		end := min(p.offset+observePageSize, p.total)
		noun := "records"
		if p.query != "" {
			noun = "matches"
		}
		m.setStatus(fmt.Sprintf("%d–%d of %d %s (%d readable). ←/→ scroll columns.", p.offset+1, end, p.total, noun, len(m.entries)))
		m.selectRow(0)
		return nil
	}
	var message string
	switch {
	case p.total > 0:
		message = "No readable requests on this page. Try another page or refresh (r)."
	case p.query != "":
		message = "No matches for " + pyQuote(p.query) + ". Clear the search to see all requests."
	case m.logging:
		message = "No requests recorded yet. Make a request, then press r to refresh."
	default:
		message = "No requests recorded yet. Run drove config observe true or set observe = true in your config, then make a request."
	}
	m.setStatus(message)
	m.message, m.welcome = message, p.total == 0 && p.query == ""
	return nil
}

// pyQuote matches Python's repr() for search messages so single-line status
// chrome stays intact and messages read like observe_tui.py.
func pyQuote(s string) string {
	quote := byte('\'')
	if strings.ContainsRune(s, '\'') && !strings.ContainsRune(s, '"') {
		quote = '"'
	}
	var b strings.Builder
	b.WriteByte(quote)
	for _, r := range s {
		switch r {
		case '\\':
			b.WriteString(`\\`)
		case '\n':
			b.WriteString(`\n`)
		case '\r':
			b.WriteString(`\r`)
		case '\t':
			b.WriteString(`\t`)
		default:
			if r == rune(quote) {
				b.WriteByte('\\')
				b.WriteRune(r)
			} else if r < 0x20 || r == 0x7f {
				fmt.Fprintf(&b, `\x%02x`, r)
			} else {
				b.WriteRune(r)
			}
		}
	}
	b.WriteByte(quote)
	return b.String()
}

func (m *observeModel) selectRow(i int) {
	if i < 0 || i >= len(m.entries) {
		return
	}
	if i != m.selected {
		m.detailTop = 0
		for j, s := range observeSections {
			m.open[j] = s.open
		}
	}
	m.row, m.selected = i, i
	m.detail, m.detailKey = nil, ""
	m.scrollList()
}

func (m *observeModel) listRows() int { return max(1, m.bodyHeight()-3) }

func (m *observeModel) scrollList() {
	rows := m.listRows()
	if m.row < m.top {
		m.top = m.row
	} else if m.row >= m.top+rows {
		m.top = m.row - rows + 1
	}
	m.top = max(0, min(m.top, max(0, len(m.entries)-rows)))
}

func (m *observeModel) bodyHeight() int { return max(1, m.height-3) }

func (m *observeModel) split() bool { return m.width >= 90 }

func (m *observeModel) listWidth() int {
	if !m.split() {
		return m.width
	}
	return max(40, min(80, m.width/3))
}

func (m *observeModel) detailWidth() int {
	if !m.split() {
		return m.width
	}
	return m.width - m.listWidth() - 1
}

func (m *observeModel) page(delta int) tea.Cmd {
	if m.loading {
		return nil
	}
	next := m.offset + delta*observePageSize
	if next < 0 || next >= m.total || next == m.offset {
		return nil
	}
	m.offset = next
	return m.request(false)
}

func (m *observeModel) Update(msg tea.Msg) (tea.Model, tea.Cmd) {
	switch v := msg.(type) {
	case tea.WindowSizeMsg:
		m.width, m.height = max(1, v.Width), max(1, v.Height)
		m.detail, m.detailKey = nil, ""
		m.scrollList()
	case observePage:
		return m, m.receive(v)
	case observeDebounce:
		if int(v) == m.gen {
			return m, m.load(int(v))
		}
	case tea.KeyMsg:
		return m, m.key(v)
	case tea.MouseMsg:
		return m, m.mouse(v)
	}
	return m, nil
}

func (m *observeModel) quit() tea.Cmd {
	m.stop()
	return tea.Quit
}

func (m *observeModel) setFocus(focus string) {
	m.focus = focus
	if focus == "search" {
		m.search.Focus()
	} else {
		m.search.Blur()
	}
}

func (m *observeModel) key(k tea.KeyMsg) tea.Cmd {
	if k.Type == tea.KeyCtrlC {
		return m.quit()
	}
	if m.focus == "search" {
		switch k.Type {
		case tea.KeyEsc:
			if m.search.Value() != "" {
				m.search.SetValue("")
				return m.searchChanged()
			}
			m.setFocus("list")
			return nil
		case tea.KeyEnter, tea.KeyDown, tea.KeyTab:
			m.setFocus("list")
			return nil
		}
		var cmd tea.Cmd
		m.search, cmd = m.search.Update(k)
		return tea.Batch(cmd, m.searchChanged())
	}
	switch k.String() {
	case "q":
		return m.quit()
	case "esc":
		if m.focus == "detail" {
			m.setFocus("list")
			return nil
		}
		return m.quit()
	case "/":
		m.setFocus("search")
		return nil
	case "r":
		m.offset = 0
		return m.request(false)
	case "tab", "shift+tab":
		if m.focus == "detail" {
			m.setFocus("list")
		} else if m.selected >= 0 {
			m.setFocus("detail")
		}
		return nil
	case "]", "n":
		return m.page(1)
	case "[", "p":
		return m.page(-1)
	case "1", "2", "3", "4", "5":
		m.toggle(int(k.Runes[0] - '1'))
		return nil
	}
	if m.focus == "detail" {
		return m.detailKeyPress(k)
	}
	switch k.String() {
	case "up", "k":
		m.selectRow(m.row - 1)
	case "down", "j":
		m.selectRow(m.row + 1)
	case "pgup":
		m.selectRow(max(0, m.row-m.listRows()))
	case "pgdown":
		m.selectRow(min(len(m.entries)-1, m.row+m.listRows()))
	case "home", "g":
		m.selectRow(0)
	case "end", "G":
		m.selectRow(len(m.entries) - 1)
	case "left", "h":
		m.hscroll = max(0, m.hscroll-observeHScrollStep)
	case "right", "l":
		m.hscroll += observeHScrollStep
	case "enter":
		if m.selected >= 0 {
			m.setFocus("detail")
		}
	}
	return nil
}

func (m *observeModel) detailKeyPress(k tea.KeyMsg) tea.Cmd {
	page := max(1, m.bodyHeight()-1)
	switch k.String() {
	case "up", "k":
		m.detailTop--
		m.clampDetailTop()
	case "down", "j":
		m.detailTop++
		m.clampDetailTop()
	case "pgup":
		m.detailTop -= page
		m.clampDetailTop()
	case "pgdown", " ":
		m.detailTop += page
		m.clampDetailTop()
	case "home", "g":
		m.detailTop = 0
	case "end", "G":
		m.ensureDetail()
		m.detailTop = max(0, len(m.detail)-m.bodyHeight())
	}
	return nil
}

func (m *observeModel) toggle(section int) {
	if section < 0 || section >= len(m.open) {
		return
	}
	m.open[section] = !m.open[section]
	m.detail, m.detailKey = nil, ""
}

func (m *observeModel) searchChanged() tea.Cmd {
	if q := m.search.Value(); q != m.query {
		m.query, m.offset = q, 0
		return m.request(true)
	}
	return nil
}

func (m *observeModel) mouse(ev tea.MouseMsg) tea.Cmd {
	var hit *region
	for i := range m.regions {
		if m.regions[i].contains(ev.X, ev.Y) {
			hit = &m.regions[i]
		}
	}
	if tea.MouseEvent(ev).IsWheel() {
		if ev.Button != tea.MouseButtonWheelUp && ev.Button != tea.MouseButtonWheelDown {
			return nil
		}
		step := 3
		if ev.Button == tea.MouseButtonWheelUp {
			step = -3
		}
		switch {
		case hit != nil && (hit.name == "detail" || strings.HasPrefix(hit.name, "section")):
			m.detailTop += step
			m.clampDetailTop()
		case hit != nil && (hit.name == "list" || strings.HasPrefix(hit.name, "row") || hit.name == "search" || hit.name == "prev" || hit.name == "next"):
			m.selectRow(max(0, min(len(m.entries)-1, m.row+step)))
		case m.focus == "detail":
			m.detailTop += step
			m.clampDetailTop()
		default:
			m.selectRow(max(0, min(len(m.entries)-1, m.row+step)))
		}
		return nil
	}
	if hit == nil || ev.Button != tea.MouseButtonLeft || ev.Action != tea.MouseActionPress {
		return nil
	}
	switch {
	case hit.name == "search":
		m.setFocus("search")
	case strings.HasPrefix(hit.name, "row"):
		i, _ := strconv.Atoi(strings.TrimPrefix(hit.name, "row"))
		m.setFocus("list")
		m.selectRow(i)
	case strings.HasPrefix(hit.name, "section"):
		i, _ := strconv.Atoi(strings.TrimPrefix(hit.name, "section"))
		m.setFocus("detail")
		m.toggle(i)
	case hit.name == "detail":
		if m.selected >= 0 {
			m.setFocus("detail")
		}
	case hit.name == "prev":
		return m.page(-1)
	case hit.name == "next":
		return m.page(1)
	}
	return nil
}

// ── Rendering ────────────────────────────────────────────────────────────────

func safeText(s string) string {
	return strings.ReplaceAll(clean(s), "\t", "    ")
}

func (m *observeModel) View() string {
	p := m.pal
	m.regions = m.regions[:0]
	w, h := m.width, m.height
	rows := make([]string, 0, h)

	title := " drove observe"
	if m.model != "" {
		title += " · model: " + panelLine(m.model)
	}
	rows = append(rows, lipgloss.NewStyle().Bold(true).Foreground(p.Primary).Background(p.Surface).Render(fit(title, w)))

	body := m.bodyHeight()
	var left, right []string
	if m.split() || m.focus != "detail" {
		left = m.listView(body)
	}
	if m.split() || m.focus == "detail" {
		x := 0
		if m.split() {
			x = m.listWidth() + 1
		}
		right = m.detailView(x, body)
	}
	sep := tint(p.Muted, "│")
	for i := 0; i < body; i++ {
		switch {
		case left != nil && right != nil:
			rows = append(rows, fit(left[i], m.listWidth())+sep+fit(right[i], m.detailWidth()))
		case left != nil:
			rows = append(rows, fit(left[i], w))
		default:
			rows = append(rows, fit(right[i], w))
		}
	}
	rows = append(rows, lipgloss.NewStyle().Foreground(p.Text).Background(p.Surface).Render(fit(" "+panelLine(m.status), w)))
	rows = append(rows, tint(p.Muted, fit(" "+m.keyHelp(), w)))
	p.paint(rows)
	return strings.Join(rows, "\n")
}

func (m *observeModel) keyHelp() string {
	switch m.focus {
	case "search":
		return "type to filter · enter done · esc clear/back · ctrl+c quit"
	case "detail":
		return "↑↓ scroll · 1–5 toggle sections · tab list · / search · q quit"
	}
	return "↑↓ select · tab details · 1–5 sections · / search · [ ] page · ←→ columns · r refresh · q quit"
}

func (m *observeModel) listView(height int) []string {
	p := m.pal
	w := m.listWidth()
	out := make([]string, 0, height)
	m.regions = append(m.regions, region{name: "list", x: 0, y: 1, w: w, h: height})

	m.search.Width = max(1, w-len(m.search.Prompt)-2)
	out = append(out, fit(" "+m.search.View(), w))
	m.regions = append(m.regions, region{name: "search", x: 0, y: 1, w: w, h: 1})

	cols := m.columns()
	header := m.row2line([]string{"Time", "Model", "Endpoint", "Status", "Tokens", "Speed"}, cols)
	out = append(out, lipgloss.NewStyle().Bold(true).Foreground(p.Accent).Render(m.hcut(header, w)))

	rows := m.listRows()
	for i := m.top; i < m.top+rows; i++ {
		if i >= len(m.entries) {
			out = append(out, "")
			continue
		}
		line := m.hcut(m.row2line(m.cells(m.entries[i].Record), cols), w)
		style := lipgloss.NewStyle().Foreground(p.Text)
		if i == m.selected {
			if m.focus == "list" {
				style = style.Reverse(true).Bold(true)
			} else {
				style = style.Foreground(p.Primary).Bold(true)
			}
		}
		out = append(out, style.Render(fit(line, w)))
		if len(out) <= height {
			m.regions = append(m.regions, region{name: "row" + strconv.Itoa(i), x: 0, y: 1 + len(out) - 1, w: w, h: 1})
		}
	}

	y := 1 + len(out)
	prev, next := "‹ Previous", "Next ›"
	style := func(enabled bool) lipgloss.Style {
		if enabled {
			return lipgloss.NewStyle().Foreground(p.Accent).Bold(true)
		}
		return lipgloss.NewStyle().Foreground(p.Muted)
	}
	canPrev := !m.loading && m.offset > 0
	canNext := !m.loading && m.offset+observePageSize < m.total
	controls := " " + style(canPrev).Render(prev) + "   " + style(canNext).Render(next)
	if len(out) < height {
		m.regions = append(m.regions,
			region{name: "prev", x: 1, y: y, w: ansi.StringWidth(prev), h: 1},
			region{name: "next", x: 1 + ansi.StringWidth(prev) + 3, y: y, w: ansi.StringWidth(next), h: 1})
	}
	out = append(out, controls)
	for len(out) < height {
		out = append(out, "")
	}
	return out[:height]
}

// Column widths fit the widest value on this page; ←/→ reveal the rest.
func (m *observeModel) columns() []int {
	widths := []int{8, 5, 8, 6, 6, 5}
	for _, e := range m.entries {
		for i, c := range m.cells(e.Record) {
			widths[i] = max(widths[i], ansi.StringWidth(c))
		}
	}
	return widths
}

func (m *observeModel) cells(r ObserveRecord) []string {
	timePart := ""
	if runes := []rune(r.Timestamp); len(runes) > 11 {
		timePart = string(runes[11:min(19, len(runes))])
	}
	model := "?"
	if r.HasModel {
		model = r.Model
	}
	tokens := "-"
	if r.TokensPrompt != 0 || r.TokensCompletion != 0 {
		tokens = fmt.Sprintf("%d+%d", r.TokensPrompt, r.TokensCompletion)
	}
	speed := "-"
	if r.TokensPerSecond != nil && *r.TokensPerSecond != 0 {
		speed = strconv.FormatFloat(*r.TokensPerSecond, 'f', 1, 64)
	}
	return []string{
		panelLine(timePart), panelLine(model), panelLine(r.Endpoint),
		strconv.FormatInt(r.ResponseStatus, 10), tokens, speed,
	}
}

func (m *observeModel) row2line(cells []string, widths []int) string {
	parts := make([]string, len(cells))
	for i, c := range cells {
		parts[i] = fit(c, widths[i])
	}
	return " " + strings.Join(parts, "  ")
}

func (m *observeModel) hcut(line string, w int) string {
	limit := max(0, ansi.StringWidth(line)-w)
	m.hscroll = min(m.hscroll, limit)
	return ansi.Cut(line, m.hscroll, m.hscroll+w)
}

func (m *observeModel) detailView(x, height int) []string {
	p := m.pal
	w := m.detailWidth()
	m.regions = append(m.regions, region{name: "detail", x: x, y: 1, w: w, h: height})
	out := make([]string, height)
	if m.selected < 0 || m.selected >= len(m.entries) {
		msg := safeText(m.message)
		lines := strings.Split(ansi.Wrap(msg, max(10, w-8), " "), "\n")
		if m.welcome {
			start := max(0, (height-len(lines)-2)/2)
			if start < height {
				out[start] = center(lipgloss.NewStyle().Bold(true).Foreground(p.Primary).Render("drove observe"), w)
			}
			for i, l := range lines {
				if start+2+i < height {
					out[start+2+i] = center(tint(p.Text, l), w)
				}
			}
			return out
		}
		for i, l := range lines {
			if 1+i < height {
				out[1+i] = "    " + lipgloss.NewStyle().Italic(true).Foreground(p.Muted).Render(l)
			}
		}
		return out
	}
	m.clampDetailTop()
	for i := 0; i < height; i++ {
		j := m.detailTop + i
		if j >= len(m.detail) {
			break
		}
		line := m.detail[j]
		out[i] = "  " + line.text
		if line.section >= 0 {
			m.regions = append(m.regions, region{name: "section" + strconv.Itoa(line.section), x: x, y: 1 + i, w: w, h: 1})
		}
	}
	return out
}

func (m *observeModel) ensureDetail() {
	if m.selected < 0 || m.selected >= len(m.entries) {
		m.detail, m.detailKey = nil, ""
		return
	}
	w := m.detailWidth()
	key := fmt.Sprintf("%d:%d:%d:%v", m.gen, m.selected, w, m.open)
	if m.detailKey != key {
		m.detail = m.buildDetail(m.entries[m.selected].Record, max(10, w-4))
		m.detailKey = key
	}
}

func (m *observeModel) clampDetailTop() {
	m.ensureDetail()
	m.detailTop = max(0, min(m.detailTop, len(m.detail)-m.bodyHeight()))
}

func center(s string, w int) string {
	pad := max(0, (w-ansi.StringWidth(s))/2)
	return strings.Repeat(" ", pad) + s
}

func (m *observeModel) buildDetail(r ObserveRecord, w int) []observeLine {
	p := m.pal
	var lines []observeLine
	model := "unknown"
	if r.HasModel {
		model = r.Model
	}
	head := fmt.Sprintf("%s /%s  (%s)  %s", r.Method, r.Endpoint, model, r.Timestamp)
	for _, l := range wrapLinesWith(lipgloss.NewStyle().Bold(true).Foreground(p.Text).Render(safeText(head)), w, " /") {
		lines = append(lines, observeLine{l, -1})
	}

	metrics := []string{
		"Status: " + strconv.FormatInt(r.ResponseStatus, 10),
		"Duration: " + strconv.FormatFloat(r.DurationSeconds, 'f', 3, 64) + "s",
	}
	if r.TTFTSeconds != nil {
		metrics = append(metrics, "TTFT: "+strconv.FormatFloat(*r.TTFTSeconds, 'f', 3, 64)+"s")
	}
	if r.TokensPrompt != 0 || r.TokensCompletion != 0 {
		metrics = append(metrics, fmt.Sprintf("Tokens: %d prompt + %d completion", r.TokensPrompt, r.TokensCompletion))
	}
	if r.TokensPerSecond != nil {
		metrics = append(metrics, "Speed: "+strconv.FormatFloat(*r.TokensPerSecond, 'f', 1, 64)+" tok/s")
	}
	for _, l := range wrapLinesWith(tint(p.Muted, strings.Join(metrics, "  ")), w, " ") {
		lines = append(lines, observeLine{l, -1})
	}
	lines = append(lines, observeLine{"", -1})

	section := func(i int, title string, body func() []string) {
		marker := "▸"
		if m.open[i] {
			marker = "▾"
		}
		heading := lipgloss.NewStyle().Bold(true).Foreground(p.Accent).Render(fmt.Sprintf("%s %s", marker, title)) +
			tint(p.Muted, fmt.Sprintf("  [%d]", i+1))
		lines = append(lines, observeLine{heading, i})
		if m.open[i] {
			for _, l := range body() {
				lines = append(lines, observeLine{"  " + l, -1})
			}
		}
		lines = append(lines, observeLine{"", -1})
	}
	inner := max(10, w-2)
	section(0, "Request Headers", func() []string { return m.headerLines(r.RequestHeaders, inner) })
	reqBody, hasReq := r.RequestBody, r.HasRequestBody
	section(1, fmt.Sprintf("Request Body (%d chars)", utf8.RuneCountInString(reqBody)), func() []string {
		if !hasReq {
			return []string{tint(p.Muted, "(empty)")}
		}
		return m.jsonLines(reqBody, inner)
	})
	section(2, "Response Headers", func() []string { return m.headerLines(r.ResponseHeaders, inner) })
	section(3, fmt.Sprintf("Response (%d chars)", utf8.RuneCountInString(r.ResponseBody)), func() []string {
		return m.jsonLines(r.ResponseBody, inner)
	})
	if r.ResponseBodyRaw != "" && r.ResponseBodyRaw != r.ResponseBody {
		section(4, fmt.Sprintf("Raw Response (%d chars)", utf8.RuneCountInString(r.ResponseBodyRaw)), func() []string {
			return wrapLines(tint(p.Text, safeText(r.ResponseBodyRaw)), inner)
		})
	}
	return lines
}

func wrapLines(s string, w int) []string {
	return wrapLinesWith(s, w, " ,")
}

// wrapLinesWith wraps s to width w while carrying active SGR sequences across
// line breaks so Palette.paint preserves each row's foreground and bold style.
func wrapLinesWith(s string, w int, breakpoints string) []string {
	var out []string
	var active []string
	for _, raw := range strings.Split(s, "\n") {
		for _, part := range strings.Split(ansi.Wrap(raw, w, breakpoints), "\n") {
			prefix := strings.Join(active, "")
			active = updateSGR(active, part)
			line := prefix + part
			if len(active) > 0 {
				line += "\x1b[0m"
			}
			out = append(out, line)
		}
	}
	return out
}

func updateSGR(active []string, s string) []string {
	for i := 0; i < len(s); i++ {
		if s[i] != '\x1b' || i+1 >= len(s) || s[i+1] != '[' {
			continue
		}
		j := i + 2
		for j < len(s) && ((s[j] >= '0' && s[j] <= '9') || s[j] == ';') {
			j++
		}
		if j < len(s) && s[j] == 'm' {
			params := s[i+2 : j]
			switch {
			case params == "" || params == "0":
				active = active[:0]
			case strings.HasPrefix(params, "0;"):
				active = append(active[:0], s[i:j+1])
			default:
				active = append(active, s[i:j+1])
			}
			i = j
		}
	}
	return active
}

func (m *observeModel) headerLines(headers []Header, w int) []string {
	p := m.pal
	if len(headers) == 0 {
		return []string{lipgloss.NewStyle().Italic(true).Foreground(p.Muted).Render("(none)")}
	}
	var out []string
	for _, h := range headers {
		line := lipgloss.NewStyle().Bold(true).Foreground(p.Accent).Render(safeText(h.Name)) + ": " + tint(p.Good, safeText(h.Value))
		out = append(out, wrapLines(line, w)...)
	}
	return out
}

// jsonLines shows a JSON body as an expanded tree (keys in file order, as
// the Python browser did); anything else is shown as literal text.
func (m *observeModel) jsonLines(raw string, w int) []string {
	dec := json.NewDecoder(strings.NewReader(raw))
	dec.UseNumber()
	out, err := m.jsonValue(dec, "", 0, w)
	if err == nil {
		if _, extra := dec.Token(); extra != io.EOF {
			err = errors.New("trailing data")
		}
	}
	if err != nil {
		return wrapLines(tint(m.pal.Text, safeText(raw)), w)
	}
	return out
}

func (m *observeModel) jsonKey(key string) string {
	return lipgloss.NewStyle().Bold(true).Foreground(m.pal.Accent).Render(pyJSONString(clean(key))) + ": "
}

func (m *observeModel) jsonValue(dec *json.Decoder, prefix string, depth, w int) ([]string, error) {
	if depth > maxObserveJSONDepth {
		return nil, errors.New("json nesting too deep")
	}
	indent := strings.Repeat("  ", depth)
	line := func(s string) []string { return wrapLines(indent+prefix+s, w) }
	literal := lipgloss.NewStyle().Bold(true).Foreground(m.pal.Primary)
	tok, err := dec.Token()
	if err != nil {
		return nil, err
	}
	switch t := tok.(type) {
	case string:
		return line(tint(m.pal.Good, pyJSONString(clean(t)))), nil
	case json.Number:
		return line(tint(m.pal.Warn, t.String())), nil
	case bool:
		return line(literal.Render(strconv.FormatBool(t))), nil
	case nil:
		return line(literal.Render("null")), nil
	}
	object := tok == json.Delim('{')
	var children []string
	n := 0
	for dec.More() {
		key := strconv.Itoa(n)
		if object {
			k, err := dec.Token()
			if err != nil {
				return nil, err
			}
			key, _ = k.(string)
		}
		child, err := m.jsonValue(dec, m.jsonKey(key), depth+1, w)
		if err != nil {
			return nil, err
		}
		children = append(children, child...)
		n++
	}
	if _, err := dec.Token(); err != nil {
		return nil, err
	}
	label := "[]"
	switch {
	case object && n == 0:
		label = "{}"
	case object:
		label = tint(m.pal.Text, "{...}")
	case n > 0:
		label = tint(m.pal.Text, fmt.Sprintf("[%d items]", n))
	}
	return append(line(label), children...), nil
}
