package main

import (
	"cmp"
	"fmt"
	"slices"
	"strings"
	"unicode/utf8"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"
	"github.com/charmbracelet/x/ansi"
)

// Targets retain their identity when queued prompts disappear, a streamed
// paragraph is reformatted, or a preceding tool expands.
type transcriptPart struct {
	id       string
	thinking bool
}

type transcriptTarget struct {
	transcriptPart
	index, row int
}

type renderedEntry struct {
	entry    Entry
	expanded bool
	lines    []string
	headers  []codeHeader
	toggle   int // thinking, tool or cancel-queued control, -1 if absent
	column   int // width of the run time column, 0 without one
}

type Transcript struct {
	entries          []Entry
	thinking         string
	toolsExpanded    bool
	batchesCollapsed bool
	overrides        map[string]bool

	width, height, top int
	back, unseen       bool
	palette            Palette
	markdown           markdownView
	cache              map[string]renderedEntry
	dirty              bool
	lines              []string
	targets            []transcriptTarget
	focus              transcriptPart
	find               transcriptFind
	blocks             []codeBlock
	blockIndex         int
	viewer             *codeViewer
	selection          TextSelection
}

func (t *Transcript) ViewingCode() bool { return t.viewer != nil }
func (t *Transcript) Capturing() bool   { return t.find.open || len(t.blocks) != 0 || t.ViewingCode() }
func (t *Transcript) Focused() bool     { return t.focus.id != "" }
func (t *Transcript) Selecting() bool {
	if t.ViewingCode() {
		return t.viewer.selection.Dragging()
	}
	return t.selection.Dragging()
}
func (t *Transcript) NewBelow() bool     { return t.unseen }
func (t *Transcript) ScrolledBack() bool { return t.back }

func (t *Transcript) Blur() {
	t.focus = transcriptPart{}
	t.blocks = nil
	t.viewer = nil
	t.find.close()
	t.selection.Clear()
}

func isTool(e Entry) bool { return e.Role == "tool" || e.Role == "shell" }

// A batch row heads the tool calls that ran at the same time. They follow it
// and name it in Group.
func isBatch(e Entry) bool { return e.Role == "batch" }

func (t *Transcript) Set(entries []Entry, thinkingDisplay string, toolsExpanded bool) {
	if t.thinking == thinkingDisplay && t.toolsExpanded == toolsExpanded && slices.Equal(t.entries, entries) {
		return
	}
	if len(entries) == 0 {
		t.Blur()
		t.Follow()
	}
	overrides := make(map[string]bool)
	for i, e := range entries {
		// Hidden and folded reasoning both have expanded=false, but only
		// folded reasoning renders a row that can be opened.
		if e.Thinking != "" && thinkingDisplay != t.thinking {
			delete(t.cache, e.ID)
		}
		if value, ok := t.overrides[e.ID]; ok {
			if isBatch(e) || (isTool(e) && toolsExpanded == t.toolsExpanded) || (!isTool(e) && thinkingDisplay == t.thinking) {
				overrides[e.ID] = value
			}
		}
		if t.back && !t.unseen {
			// A timer tick, resize or unfold alone is not new output.
			if i >= len(t.entries) {
				t.unseen = true
				continue
			}
			prev := t.entries[i]
			// A running tool's expanded body contains its ticking duration.
			// Compare the raw output, which omits these timing labels.
			contentChanged := e.Body != prev.Body
			if isTool(e) {
				contentChanged = e.Tail != prev.Tail || e.SearchText != prev.SearchText
			}
			if e.ID == prev.ID && (contentChanged || e.Thinking != prev.Thinking || e.State != prev.State || e.Stopped != prev.Stopped) {
				t.unseen = true
			}
		}
	}
	t.entries = slices.Clone(entries)
	t.thinking, t.toolsExpanded, t.overrides = thinkingDisplay, toolsExpanded, overrides
	t.dirty = true
	if t.find.open {
		t.search(0, false)
	}
}

// SetBlocks expands or collapses every existing and future collapsible block
// (tools, shells, parallel batches and thinking), clearing manual overrides.
func (t *Transcript) SetBlocks(expanded bool) {
	t.toolsExpanded = expanded
	t.batchesCollapsed = !expanded
	clear(t.overrides)
	t.cache = nil
	t.dirty = true
	if t.find.open {
		t.search(0, false)
	}
}

func (t *Transcript) expanded(e Entry) bool {
	if flag, ok := t.overrides[e.ID]; ok {
		return flag
	}
	if isTool(e) {
		return t.toolsExpanded || e.Expanded
	}
	if isBatch(e) {
		return !t.batchesCollapsed
	}
	return t.thinking == "show"
}

// unfold opens the batch that hides e, if any.
func (t *Transcript) unfold(e Entry) {
	if e.Group == "" {
		return
	}
	open, ok := t.overrides[e.Group]
	if (ok && !open) || (!ok && t.batchesCollapsed) {
		if t.overrides == nil {
			t.overrides = make(map[string]bool)
		}
		t.overrides[e.Group] = true
		t.dirty = true
	}
}

// Batches quicker than this keep their run times at the end of each row.
const batchColumnMillis = 1000

func (t *Transcript) Follow() Action {
	back := t.back
	t.top = t.end()
	t.back, t.unseen = false, false
	if back {
		return Action{tip: "follow"}
	}
	return Action{}
}
func (t *Transcript) end() int { return max(0, len(t.lines)-t.height) }
func (t *Transcript) scroll(top int) {
	t.top = max(0, min(top, t.end()))
	t.back = t.top < t.end()
	if !t.back {
		t.unseen = false
	}
}

func transcriptTitle(e Entry, p Palette) (string, lipgloss.Color) {
	var heading string
	color := p.Muted
	switch e.Role {
	case "user":
		heading, color = "› You", p.Accent
	case "assistant":
		label := cmp.Or(e.Model, "Assistant")
		if e.Stopped {
			label = "Stopped · " + label
		}
		heading, color = "● "+label, p.Good
	case "error":
		heading, color = "! Error", p.Bad
	case "system-note":
		heading = "─ Note"
	case "queue":
		heading, color = "› You · queued", p.Warn
	case "tool", "shell", "batch":
		heading = e.Title
		switch e.State {
		case "done":
			color = p.Good
		case "failed":
			color = p.Bad
		case "denied", "stopped", "interrupted":
			color = p.Warn
		case "running", "pending", "preparing":
			color = p.Accent
		}
	default:
		heading = e.Title
	}
	if e.Timestamp != "" {
		heading += "  " + e.Timestamp
	}
	return panelLine(heading), color
}

// Keep the outcome, elapsed time or preparing character count readable when
// a long tool target would otherwise push the status off the right edge.
func toolTitle(label string, width int) string {
	if width < 10 || ansi.StringWidth(label) <= width {
		return label
	}
	tail := width / 2
	if split := max(strings.LastIndex(label, " · "), strings.LastIndex(label, " → ")); split > 0 {
		tail = min(width-6, ansi.StringWidth(label[split:]))
	}
	end := ansi.TruncateLeft(label, ansi.StringWidth(label)-tail, "")
	return ansi.Truncate(label, width-ansi.StringWidth(end), "…") + end
}

func (t *Transcript) render(e Entry, expanded bool, column int) renderedEntry {
	p := t.palette
	width := max(1, t.width-2)
	r := renderedEntry{entry: e, expanded: expanded, toggle: -1, column: column}
	indent := ""
	if e.Group != "" && width > 10 {
		indent = "  "
		width -= len(indent)
	}
	title := func(label string, color lipgloss.Color) {
		style := lipgloss.NewStyle().Bold(true).Foreground(color)
		r.lines = append(r.lines, style.Render(ansi.Truncate(label, width, "…")))
	}
	body := func(value string) {
		if value == "" {
			return
		}
		r.lines = append(r.lines, transcriptLines(clean(value), width)...)
	}
	heading, color := transcriptTitle(e, p)
	sign := "+ "
	if expanded {
		sign = "− "
	}
	if isBatch(e) {
		r.toggle = 0
		title(toolTitle(sign+heading, width), color)
		return r
	}
	if isTool(e) {
		r.toggle = 0
		fit := toolTitle
		// Narrow terminals need the room for the call itself.
		if column > 0 && width >= 48 {
			sign += fmt.Sprintf("%*s  ", column, e.Duration)
			if e.Duration != "" {
				heading = strings.TrimSuffix(heading, " · "+e.Duration)
				// The time no longer needs saving at the end of the row.
				fit = func(label string, width int) string { return ansi.Truncate(label, width, "…") }
			}
		}
		help := panelLine(e.ToolHelp)
		if !expanded && help != "" && width >= 36 {
			// The whole row, including the hint, opens the details.
			title(fit(sign+heading, width-4), color)
			r.lines[0] += tint(p.Accent, " [?]")
		} else {
			title(fit(sign+heading, width), color)
		}
		if expanded {
			if help != "" {
				r.lines = append(r.lines, transcriptLines(tint(p.Accent, "? ")+help, width)...)
			}
			if e.OutputID != "" {
				note := "Output ID " + panelLine(e.OutputID) + " · model can request excerpts"
				r.lines = append(r.lines, transcriptLines(tint(p.Muted, note), width)...)
			}
			if e.Body != "" {
				r.lines = append(r.lines, transcriptLines(styleToolBody(e.Body, e.ToolName, p), width)...)
			}
		}
		if !expanded || !strings.Contains(e.Body, e.Tail) {
			body(e.Tail)
		}
		for i := range r.lines {
			r.lines[i] = indent + r.lines[i]
		}
		return r
	}
	if heading != "" && (!e.Continuation || e.Stopped) {
		title(heading, color)
	}
	if e.Thinking != "" && t.thinking != "hide" {
		r.toggle = len(r.lines)
		label := fmt.Sprintf("◌ thought (%d chars)", utf8.RuneCountInString(e.Thinking))
		if e.Active && e.Body == "" {
			label = "◌ thinking…"
		}
		title(sign+label, p.Muted)
		if expanded {
			body(e.Thinking)
		}
	}
	if e.Role == "assistant" && e.Body != "" {
		t.markdown.render(&r, width, p)
	} else {
		body(e.Body)
	}
	if e.Role == "queue" {
		r.toggle = len(r.lines)
		title("× cancel queued", p.Warn)
	}
	return r
}

func (t *Transcript) layout() {
	if !t.dirty || t.width <= 0 {
		return
	}
	t.dirty = false
	t.lines = nil
	t.targets = nil
	cache := make(map[string]renderedEntry, len(t.entries))
	type batchLayout struct {
		column                int
		slow, running, folded bool
	}
	batches := make(map[string]batchLayout)
	for _, e := range t.entries {
		if isBatch(e) {
			batch := batches[e.ID]
			batch.folded, batch.running = !t.expanded(e), e.Active
			batches[e.ID] = batch
		} else if e.Group != "" {
			batch := batches[e.Group]
			batch.slow = batch.slow || e.Millis >= batchColumnMillis
			batch.column = max(5, batch.column, len(e.Duration))
			batches[e.Group] = batch
		}
	}
	for i, e := range t.entries {
		batch := batches[e.Group]
		if e.Group != "" && batch.folded {
			continue
		}
		expanded, column := t.expanded(e), 0
		// Wait for the whole batch, so finished rows move at most once.
		if batch.slow && !batch.running {
			column = batch.column
		}
		r, ok := t.cache[e.ID]
		if !ok || r.entry != e || r.expanded != expanded || r.column != column {
			r = t.render(e, expanded, column)
		}
		cache[e.ID] = r
		if len(t.lines) > 0 && !e.Continuation && !isTool(e) && !isBatch(e) && e.Role != "summary" {
			t.lines = append(t.lines, "")
		}
		row := len(t.lines)
		if e.Role != "summary" {
			t.targets = append(t.targets, transcriptTarget{transcriptPart{e.ID, false}, i, row})
			if e.Thinking != "" && r.toggle >= 0 && !isTool(e) {
				t.targets = append(t.targets, transcriptTarget{transcriptPart{e.ID, true}, i, row + r.toggle})
			}
		}
		t.lines = append(t.lines, r.lines...)
	}
	t.cache = cache
	if t.Focused() && t.target(t.focus) == nil {
		t.focus = transcriptPart{}
	}
	// Hiding a tip can expose the last line without the reader scrolling.
	// Keep their position until they scroll or it no longer fits.
	if !t.back || t.top > t.end() {
		t.Follow()
	}
}

func (t *Transcript) target(part transcriptPart) *transcriptTarget {
	if part.id == "" {
		return nil
	}
	for i := range t.targets {
		if t.targets[i].transcriptPart == part {
			return &t.targets[i]
		}
	}
	return nil
}

func (t *Transcript) reveal(part transcriptPart) {
	t.layout()
	if item := t.target(part); item != nil {
		t.scroll(item.row)
	}
}

func (t *Transcript) toggle(i int) Action {
	e := t.entries[i]
	if e.Role == "queue" {
		return Action{Kind: "cancel-queue", ID: e.ID}
	}
	if t.overrides == nil {
		t.overrides = make(map[string]bool)
	}
	t.overrides[e.ID] = !t.expanded(e)
	t.dirty = true
	t.reveal(transcriptPart{e.ID, !isTool(e) && !isBatch(e)})
	if isTool(e) {
		return Action{tip: "tool-detail"}
	}
	return Action{}
}

// Tab returns to the composer at the end of the focus chain. Alt+Left/Right
// visit only failed commands, wrapping at both ends.
func (t *Transcript) move(direction int, failures bool) Action {
	targets := t.targets
	if failures {
		// Include failures inside folded batches, which have no row yet.
		targets = nil
		for i, e := range t.entries {
			if isTool(e) && e.State == "failed" {
				targets = append(targets, transcriptTarget{transcriptPart{e.ID, false}, i, 0})
			}
		}
		if len(targets) == 0 {
			return Action{Kind: "toast", Value: "No failed commands in this transcript."}
		}
	}
	index := slices.IndexFunc(targets, func(item transcriptTarget) bool { return item.transcriptPart == t.focus })
	if index < 0 && direction < 0 {
		index = len(targets)
	}
	index += direction
	if failures {
		index = (index + len(targets)) % len(targets)
	}
	if index < 0 || index >= len(targets) {
		t.focus = transcriptPart{}
		return Action{}
	}
	item := targets[index]
	previous, top := t.focus, t.top
	t.focus = item.transcriptPart
	if failures {
		t.unfold(t.entries[item.index])
		t.layout()
		item = *t.target(t.focus)
	}
	if item.row < t.top || item.row >= t.top+t.height {
		t.scroll(item.row)
	}
	if failures && (t.focus != previous || t.top != top) {
		return Action{tip: "failure"}
	}
	return Action{}
}

func (t *Transcript) jump(older bool) Action {
	prev := -1
	for _, item := range t.targets {
		if t.entries[item.index].Role != "user" {
			continue
		}
		if item.row < t.top {
			prev = item.row
		}
		if !older && item.row > t.top {
			if t.top == t.end() {
				break
			}
			t.scroll(item.row)
			return Action{tip: "jump"}
		}
	}
	if !older {
		t.Follow()
	} else if prev >= 0 {
		t.scroll(prev)
		return Action{tip: "jump"}
	}
	return Action{}
}

func (t *Transcript) Key(k tea.KeyMsg) (bool, Action) {
	if t.ViewingCode() {
		return true, t.viewerKey(k)
	}
	t.layout()
	if len(t.blocks) > 0 {
		return true, t.pickerKey(k)
	}
	if k.Type == tea.KeyCtrlF {
		open := t.find.open
		t.focus = transcriptPart{}
		t.find.start()
		t.search(0, true)
		if !open {
			return true, Action{tip: "find"}
		}
		return true, Action{}
	}
	switch {
	case k.Type == tea.KeyCtrlEnd:
		return true, t.Follow()
	case k.Type == tea.KeyPgUp:
		t.scroll(t.top - max(1, t.height-1))
	case k.Type == tea.KeyPgDown:
		t.scroll(t.top + max(1, t.height-1))
	case t.find.open:
		return true, t.findKey(k)
	case k.Type == tea.KeyCtrlHome:
		t.scroll(0)
	case k.Alt && (k.Type == tea.KeyUp || k.Type == tea.KeyDown):
		return true, t.jump(k.Type == tea.KeyUp)
	case k.Alt && (k.Type == tea.KeyLeft || k.Type == tea.KeyRight):
		if k.Type == tea.KeyLeft {
			return true, t.move(-1, true)
		}
		return true, t.move(1, true)
	case k.Type == tea.KeyTab:
		return true, t.move(1, false)
	case k.Type == tea.KeyShiftTab:
		return true, t.move(-1, false)
	default:
		item := t.target(t.focus)
		if item == nil {
			return false, Action{}
		}
		e := t.entries[item.index]
		switch k.Type {
		case tea.KeyUp:
			t.scroll(t.top - 1)
		case tea.KeyDown:
			t.scroll(t.top + 1)
		case tea.KeyHome:
			t.scroll(0)
		case tea.KeyEnd:
			return true, t.Follow()
		case tea.KeyEnter, tea.KeySpace:
			if item.thinking || isTool(e) || isBatch(e) || e.Role == "queue" {
				return true, t.toggle(item.index)
			}
		case tea.KeyCtrlY:
			if isBatch(e) {
				return true, Action{Kind: "copy", Value: e.Title, ID: "message"}
			}
			return true, Action{Kind: "copy", Value: e.Body, ID: "message"}
		case tea.KeyCtrlB:
			t.blocks = codeBlocks(e.Body)
			t.blockIndex = 0
			if len(t.blocks) == 0 {
				return true, Action{Kind: "toast", Value: "This message has no code blocks."}
			}
			return true, Action{tip: "code"}
		default:
			return false, Action{}
		}
	}
	return true, Action{}
}

func (t *Transcript) Mouse(m tea.MouseMsg) Action {
	if t.ViewingCode() {
		return t.viewerMouse(m)
	}
	t.layout()
	if len(t.blocks) > 0 {
		return t.pickerMouse(m)
	}
	if tea.MouseEvent(m).IsWheel() {
		switch m.Button {
		case tea.MouseButtonWheelUp:
			t.scroll(t.top - 3)
		case tea.MouseButtonWheelDown:
			t.scroll(t.top + 3)
		}
		return Action{}
	}
	if m.Y >= t.height && !t.Selecting() {
		return Action{}
	}
	press := m.Action == tea.MouseActionPress && m.Button == tea.MouseButtonLeft
	if press {
		t.focus = transcriptPart{}
	}
	// A drag may end on the composer or status row. Never copy text that
	// lies outside the visible transcript in either direction.
	outside := m.Y < 0 || m.Y >= t.height
	if m.Y < 0 {
		m.X, m.Y = 0, 0
	} else if m.Y >= t.height {
		m.X, m.Y = t.width, max(0, t.height-1)
	}
	m.X -= 2 // left margin and focus indicator
	m.Y += t.top
	click := t.Selecting() && m.Action == tea.MouseActionRelease && t.selection.anchor == (cell{m.X, m.Y})
	action := t.selection.Mouse(m, t.lines)
	if action.Kind != "" || outside || (!click && !press) {
		return action
	}
	for _, item := range t.targets {
		if item.thinking || item.row > m.Y {
			continue
		}
		r := t.cache[item.id]
		if click && r.toggle >= 0 && item.row+r.toggle == m.Y {
			return t.toggle(item.index)
		}
		// Code buttons act on press. Auto-follow can move the header
		// between press and release even when the pointer stays still.
		for i, header := range r.headers {
			if press && item.row+header.row == m.Y {
				return t.headerClick(r, i, m.X)
			}
		}
	}
	return Action{}
}

func (t *Transcript) View(width, height int, p Palette) string {
	return t.view(width, height, p, false)
}

// ViewPreview renders the cached transcript clipped or padded to width without
// invalidating the Markdown cache. Used while dragging the side-pane divider so
// large conversations track the pointer smoothly and reflow once on release.
func (t *Transcript) ViewPreview(width, height int, p Palette) string {
	return t.view(width, height, p, true)
}

func (t *Transcript) view(width, height int, p Palette, deferReflow bool) string {
	if width < 1 || height < 1 {
		return ""
	}
	if t.ViewingCode() {
		return t.viewer.view(width, height, p)
	}
	if t.palette != p || t.width <= 0 || (!deferReflow && t.width != width) {
		t.width, t.palette = width, p
		t.cache = nil
		t.markdown.reset(max(1, width-2), p)
		t.dirty = true
		t.selection.Clear()
	} else if deferReflow && t.width != width {
		t.selection.Clear()
	}
	h := height
	if t.find.open {
		h--
	}
	if t.height != h {
		t.height = h
		t.dirty = true
	}
	t.layout()
	if len(t.blocks) > 0 {
		return t.pickerView()
	}
	current := t.focus
	if t.find.open {
		current = t.find.current()
	}
	focus := t.target(current)
	focusEnd := -1
	if focus != nil {
		focusEnd = focus.row + 1
		if t.find.open {
			base := t.target(transcriptPart{focus.id, false})
			focusEnd = base.row + len(t.cache[focus.id].lines)
		}
	}
	rows := make([]string, 0, height)
	for y := t.top; y < t.top+h; y++ {
		if y >= len(t.lines) {
			rows = append(rows, "")
			continue
		}
		line := t.selection.Highlight(t.lines[y], y)
		prefix := "  "
		if focus != nil && y >= focus.row && y < focusEnd {
			prefix = lipgloss.NewStyle().Foreground(p.Accent).Bold(true).Render("▌ ")
			line = lipgloss.NewStyle().Background(p.Surface).Foreground(p.Text).Render(ansi.Strip(line))
		}
		rows = append(rows, ansi.Truncate(prefix+line, width, ""))
	}
	if t.find.open {
		rows = append(rows, t.find.view(width, p))
	}
	return strings.Join(rows, "\n")
}
