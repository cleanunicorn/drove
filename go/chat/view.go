package main

import (
	"fmt"
	"strings"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"
	"github.com/charmbracelet/x/ansi"
)

const (
	paneWidth         = 34
	quietAfterSeconds = 5
)

type region struct {
	name       string
	x, y, w, h int
	action     Action
}

func (r region) contains(x, y int) bool {
	return x >= r.x && x < r.x+r.w && y >= r.y && y < r.y+r.h
}

// Keep the selected row visible, moving the viewport only as far as needed.
func scrollTop(top, row, count, height int) int {
	return max(0, min(top, row, count-height), row-height+1)
}

func (m *client) resizePaneCols(x int) int {
	return max(30, min(m.width-x, m.width/2))
}

func (m *client) currentPaneCols() int {
	if m.paneCols > 0 {
		return min(m.width/2, m.paneCols)
	}
	return paneWidth
}

// Drop ordinary pointer motion and no-op resize drags before they can trigger
// a full transcript redraw. Other button-down drags still reach selection and
// composer handlers.
func filterMotion(model tea.Model, msg tea.Msg) tea.Msg {
	mouse, ok := msg.(tea.MouseMsg)
	if !ok || mouse.Action != tea.MouseActionMotion {
		return msg
	}
	m := model.(*client)
	if m.resizing {
		if mouse.Button == tea.MouseButtonLeft && m.resizePaneCols(mouse.X) == m.currentPaneCols() {
			return nil
		}
		return msg
	}
	if mouse.Button != tea.MouseButtonNone {
		return msg
	}
	var target hover
	if m.frame.Dialog == nil && m.menu.current() == nil && !m.resizing {
		for _, r := range m.regions {
			if r.contains(mouse.X, mouse.Y) && m.tooltip(r.name) != "" {
				target = hover(r.name)
				break
			}
		}
	}
	if target == m.hovered {
		return nil
	}
	return target
}

func (m *client) tooltip(name string) string {
	switch name {
	case "meter":
		s := m.frame.Pane
		if s.ContextUsed == nil {
			return ""
		}
		text := panelCount(*s.ContextUsed) + " tokens in context · context size unknown"
		if s.ContextTotal != nil && *s.ContextTotal > 0 {
			text = panelCount(*s.ContextUsed) + " / " + panelCount(*s.ContextTotal) + " tokens"
		}
		if s.ContextEstimated {
			if s.Resumed {
				return "~" + text + " · estimated on resume"
			}
			return "~" + text + " · estimated after compaction"
		}
		return text
	case "brand":
		text := "Active model: " + panelLine(m.frame.Model)
		if m.frame.Reasoning != "" {
			text += " (" + panelLine(m.frame.Reasoning) + ")"
		}
		return text
	case "unsafe":
		return "No tool asks for approval. Restart without --dangerously-skip-permissions to be asked again."
	case "model":
		return "Switch model · /model"
	case "sessions":
		return "All conversations · /sessions"
	case "new":
		return "New conversation · /new"
	case "info":
		return "Connection and reply details · /info"
	case "pane":
		return "Side pane · F2"
	case "palette":
		return "Command palette · Ctrl+P"
	case "bottom":
		return "Jump to the newest output and follow it · Ctrl+End"
	case "send":
		return "Send message · Enter"
	case "stop":
		return "Stop reply · Esc"
	case "dismiss":
		return "Skip this tip · /tips off hides all tips"
	case "diff":
		return "Review changes in the workspace"
	case "plan":
		return "View the full plan · /plan"
	case "context":
		return "Inspect context and compaction"
	}
	if strings.HasPrefix(name, "image") {
		for _, image := range m.frame.Images {
			if name == "image"+image.ID {
				return "Remove " + panelLine(image.Label) + " · Delete"
			}
		}
	}
	return ""
}

func (m *client) cycle(key tea.KeyMsg) Action {
	forward := key.Type == tea.KeyTab
	if m.transcript.Focused() || (forward && m.focus == "") {
		_, a := m.transcript.Key(key)
		if m.transcript.Focused() || !forward {
			return a
		}
	}
	var buttons []string
	for _, r := range m.regions {
		if r.action.Kind != "" {
			buttons = append(buttons, r.name)
		}
	}
	next := 0
	if !forward {
		next = len(buttons) - 1
	}
	for i, s := range buttons {
		if s == m.focus {
			next = i - 1
			if forward {
				next = i + 1
			}
			break
		}
	}
	m.focus = ""
	if next >= 0 && next < len(buttons) {
		m.focus = buttons[next]
	} else if !forward {
		_, a := m.transcript.Key(key)
		return a
	}
	return Action{}
}

func (m *client) mouseWheel(mouse tea.MouseMsg) Action {
	m.resizing = false
	if m.frame.Dialog != nil {
		if !m.frame.Dialog.Inline {
			return m.panel.Mouse(mouse)
		}
		if m.panel.scrollable() {
			for i := len(m.regions) - 1; i >= 0; i-- {
				r := m.regions[i]
				if r.name == "panel" && r.contains(mouse.X, mouse.Y) {
					local := mouse
					local.X -= r.x
					local.Y -= r.y
					return m.panel.Mouse(local)
				}
			}
		}
		if len(m.entries) > 0 || m.transcript.Capturing() {
			m.selection.Clear()
			return m.transcript.Mouse(mouse)
		}
		return Action{}
	}
	if m.transcript.ViewingCode() {
		m.selection.Clear()
		return m.transcript.Mouse(mouse)
	}
	if mouse.Button != tea.MouseButtonWheelUp && mouse.Button != tea.MouseButtonWheelDown {
		return Action{}
	}
	if !m.transcript.Selecting() {
		for i := len(m.regions) - 1; i >= 0; i-- {
			r := m.regions[i]
			if r.name != "pane-body" || !r.contains(mouse.X, mouse.Y) {
				continue
			}
			limit := m.sidebar.MaxOffset(m.frame.Pane, r.w, r.h, m.palette())
			if limit == 0 {
				break
			}
			step := 3
			if mouse.Button == tea.MouseButtonWheelUp {
				step = -step
			}
			m.selection.Clear()
			m.paneOffset = max(0, min(m.paneOffset+step, limit))
			m.sidebar.offset = m.paneOffset
			return Action{}
		}
	}
	if len(m.entries) > 0 || m.transcript.Capturing() {
		m.selection.Clear()
		return m.transcript.Mouse(mouse)
	}
	return Action{}
}

func (m *client) mouse(mouse tea.MouseMsg) Action {
	if m.menu.current() != nil {
		return m.menuMouse(mouse)
	}
	if tea.MouseEvent(mouse).IsWheel() {
		return m.mouseWheel(mouse)
	}
	if m.resizing {
		m.resizing = mouse.Action == tea.MouseActionMotion && mouse.Button == tea.MouseButtonLeft
		if m.resizing {
			m.paneCols = m.resizePaneCols(mouse.X)
		}
		return Action{}
	}
	if m.dragging && mouse.Action == tea.MouseActionRelease {
		m.dragging = false
		return Action{}
	}
	if m.selection.Dragging() {
		return m.selection.Mouse(mouse, m.lines)
	}
	for i := len(m.regions) - 1; i >= 0; i-- {
		r := m.regions[i]
		if m.frame.Dialog != nil && !m.frame.Dialog.Inline && r.name != "panel" {
			continue
		}
		if m.frame.Dialog != nil && r.name != "panel" && r.name != "transcript" {
			continue
		}
		if m.transcript.Selecting() && r.name != "transcript" {
			continue
		}
		if !r.contains(mouse.X, mouse.Y) && !m.transcript.Selecting() {
			continue
		}
		if m.frame.Dialog != nil && r.name == "transcript" {
			return Action{}
		}
		local := mouse
		local.X -= r.x
		local.Y -= r.y
		press := mouse.Action == tea.MouseActionPress && mouse.Button == tea.MouseButtonLeft
		switch r.name {
		case "panel":
			return m.panel.Mouse(local)
		case "transcript":
			// A code viewer would consume the editor's buffered keys when
			// the clipboard read or image check returns; wheel events are
			// handled above in mouseWheel.
			if m.paste.active() && press {
				return Action{}
			}
			return m.transcript.Mouse(local)
		case "pane-body":
			if press && local.X == 0 && m.frame.Dialog == nil {
				m.resizing = true
				return Action{}
			}
			if press && m.frame.Dialog == nil {
				if handled, action := m.sidebar.Click(local.Y); handled {
					m.focus = ""
					m.selection.Clear()
					limit := m.sidebar.MaxOffset(m.frame.Pane, r.w, r.h, m.palette())
					m.paneOffset = max(0, min(m.paneOffset, limit))
					m.sidebar.offset = m.paneOffset
					return action
				}
			}
		case "composer":
			if m.paste.active() {
				return Action{}
			}
			if press {
				m.transcript.Blur()
				m.focus = ""
				m.dragging = true
				return m.composer.Click(local.X, local.Y)
			}
			if m.dragging {
				m.composer.Drag(local.X, local.Y)
			}
			return Action{}
		default:
			if press {
				m.focus = ""
				return r.action
			}
		}
	}
	if m.frame.Dialog == nil {
		return m.selection.Mouse(mouse, m.lines)
	}
	return Action{}
}

func (m *client) palette() Palette {
	name := m.frame.Theme
	if m.preview != "" {
		name = m.preview
	}
	return m.palettes[name].resolved()
}

// resolved substitutes terminal defaults for omitted or theme-relative colors.
func (p Palette) resolved() Palette {
	if p.Background == "ansi_default" {
		// ANSI themes inherit the user's terminal colors. The other fields
		// are palette indices and should not be replaced with RGB defaults.
		p.Text, p.Background, p.Surface = "", "", ""
		return p
	}
	// Some Textual palettes use theme-relative CSS colors. Supply terminal
	// defaults for omitted or non-RGB fields.
	fallback := func(color *lipgloss.Color, alt lipgloss.Color) {
		if !strings.HasPrefix(string(*color), "#") {
			*color = alt
		}
	}
	fallback(&p.Primary, "#8dc6ff")
	fallback(&p.Accent, "#ff916a")
	fallback(&p.Good, "#73dbb2")
	fallback(&p.Warn, "#f6cb75")
	fallback(&p.Bad, "#ff9090")
	fallback(&p.Text, "#e3e7ed")
	fallback(&p.Muted, "#a0abbd")
	fallback(&p.Surface, "#181c24")
	fallback(&p.Background, "#11141a")
	return p
}

func tint(color lipgloss.Color, s string) string {
	return lipgloss.NewStyle().Foreground(color).Render(s)
}

// Each widget ends its style with a reset to terminal defaults. Restore the
// theme at those boundaries, including before spaces added to fill the row.
// End each row independently because Bubble Tea skips unchanged rows.
func (p Palette) paint(rows []string) {
	profile := lipgloss.ColorProfile()
	fg, bg := profile.Color(string(p.Text)), profile.Color(string(p.Background))
	if fg == nil || bg == nil {
		return
	}
	fore, back := fg.Sequence(false), bg.Sequence(true)
	if fore == "" || back == "" {
		return
	}
	base := "\x1b[0;" + fore + ";" + back + "m"
	restore := strings.NewReplacer(
		"\x1b[0m", base, "\x1b[m", base,
		"\x1b[39m", "\x1b["+fore+"m", "\x1b[49m", "\x1b["+back+"m",
	)
	for i, row := range rows {
		rows[i] = base + restore.Replace(strings.TrimSuffix(row, "\x1b[0m")) + "\x1b[0m"
	}
}

func fit(s string, w int) string {
	if w <= 0 {
		return ""
	}
	s = ansi.Truncate(s, w, "")
	return s + strings.Repeat(" ", max(0, w-ansi.StringWidth(s)))
}

func (m *client) button(name, label string, x, y int, a Action, p Palette) string {
	w := ansi.StringWidth(label)
	if x < 0 || x+w > m.width {
		return ""
	}
	m.regions = append(m.regions, region{name, x, y, w, 1, a})
	return lipgloss.NewStyle().Foreground(p.Accent).Bold(true).Reverse(m.focus == name).Render(label)
}
func (m *client) header(p Palette) string {
	f := m.frame
	controls := ""
	if m.width >= 26 {
		labels := []struct{ name, label, cmd string }{
			{"model", "model", "/model"}, {"sessions", "sessions", "/sessions"}, {"new", "+new", "/new"},
			{"info", "info", "/info"}, {"pane", "F2 pane", ""},
		}
		if m.width < 60 || (f.Pane.Unsafe && m.width < 69) {
			labels = labels[2:4]
		} else if m.width < 120 {
			labels = labels[:4]
		}
		for _, l := range labels {
			a := Action{Kind: "command", Value: l.cmd}
			if l.name == "pane" {
				a = Action{Kind: "pane"}
			}
			controls += "  " + m.button(l.name, l.label, ansi.StringWidth(controls)+2, 0, a, p)
		}
		if m.width >= 90 {
			controls += "  " + m.button("palette", "Ctrl+P menu", ansi.StringWidth(controls)+2, 0, Action{Kind: "palette"}, p)
		}
	}
	if f.Pane.ContextUsed != nil && m.width > 75 && !(f.ShowPane && m.width >= 120) {
		used := *f.Pane.ContextUsed
		approx := ""
		if f.Pane.ContextEstimated {
			approx = "~"
		}
		num := fmt.Sprint(used)
		color := p.Muted
		if total := f.Pane.ContextTotal; total != nil && *total > 0 {
			percent := float64(used) * 100 / float64(*total)
			threshold, limit := 100.0, "off"
			if f.Pane.Threshold != nil {
				threshold = *f.Pane.Threshold * 100
				limit = fmt.Sprintf("%g%%", threshold)
			}
			if percent+5 >= threshold {
				color = p.Warn
			}
			num = fmt.Sprintf("%.0f%% / %s", percent, limit)
		}
		meter := "ctx " + approx + num
		m.regions = append(m.regions, region{"meter", ansi.StringWidth(controls) + 2, 0, ansi.StringWidth(meter), 1, Action{}})
		controls += tint(color, "  "+meter)
	}
	room := max(1, m.width-ansi.StringWidth(controls)-1)
	for i := range m.regions {
		m.regions[i].x += room
	}
	model := panelLine(f.Model)
	if f.Reasoning != "" {
		model += " · " + panelLine(f.Reasoning)
	}
	badge := ""
	if f.Pane.Unsafe {
		badge = tint(p.Bad, " ⚠ permissions off ")
		if m.width < 80 || room < 30 {
			badge = tint(p.Bad, " UNSAFE ")
		}
	}
	if ansi.StringWidth(model)+9+ansi.StringWidth(badge) <= room {
		model = "drove · " + model
	} else if parts := strings.Split(model, "/"); len(parts) > 1 {
		model = parts[len(parts)-1]
	}
	text := badge + lipgloss.NewStyle().Bold(true).Foreground(p.Text).Render(" "+model)
	badgeWidth := min(room, ansi.StringWidth(badge))
	if badgeWidth > 0 {
		m.regions = append(m.regions, region{"unsafe", 0, 0, badgeWidth, 1, Action{}})
	}
	m.regions = append(m.regions, region{"brand", badgeWidth, 0, min(room-badgeWidth, ansi.StringWidth(model)+1), 1, Action{}})
	return fit(ansi.Truncate(text, room, "…"), room) + controls
}

func (m *client) activity(y int, p Palette) string {
	f := m.frame
	var parts []string
	if m.quitting {
		parts = append(parts, tint(p.Accent, "Stopping…"))
	} else {
		activity := panelLine(f.Activity)
		if f.Phase != "" {
			head := string(m.spinner.Glyph())
			if activity != "" {
				head += " " + activity
			}
			elapsed := fmt.Sprintf("%ds", f.Elapsed)
			if f.Quiet >= quietAfterSeconds {
				elapsed += fmt.Sprintf(" · no data %ds", f.Quiet)
			}
			parts = append(parts, tint(p.Accent, head)+" "+tint(p.Muted, elapsed))
		} else if activity != "" {
			parts = append(parts, tint(p.Accent, activity))
		}
		if note := panelLine(f.Status); note != "" {
			sep := ""
			if len(parts) > 0 {
				sep = " · "
			}
			parts = append(parts, tint(p.Muted, sep+note))
		}
	}
	status := " " + strings.Join(parts, "")
	if m.transcript.ScrolledBack() {
		label := "↓ Bottom"
		if m.transcript.NewBelow() {
			label = "↓ new output"
		}
		x := max(0, m.width-ansi.StringWidth(label)-1)
		status = fit(status, x) + m.button("bottom", label, x, y, Action{Kind: "follow"}, p)
	}
	return status
}

func (m *client) tipVisible() bool {
	return m.frame.Hint != "" && m.width >= 20 && m.height >= 8 && !m.compact &&
		m.notice == "" && !m.composer.Completing() && !m.transcript.Capturing() &&
		m.menu.current() == nil && m.frame.Dialog == nil && m.terminalID == "" && !m.quitting
}

func (m *client) tip(x, y, width int, p Palette) string {
	label := tint(p.Accent, "Tip  ") + tint(p.Muted, m.frame.Hint)
	room := max(0, width-2)
	return fit(ansi.Truncate(label, room, "…"), room+1) +
		m.button("dismiss", "×", x+room+1, y, Action{Kind: "dismiss", ID: m.frame.TipID}, p)
}

func (m *client) guidance(y int, p Palette) string {
	if m.notice != "" {
		return tint(p.Warn, " "+m.notice)
	}
	if hint := m.composer.Hint(); hint != "" {
		return tint(p.Muted, " "+hint)
	}
	if m.compact {
		return ""
	}
	row := ""
	if m.frame.ShowPane && m.width >= 120 && m.height >= 24 && !m.frame.Busy && m.frame.Pane.Messages > 0 {
		row = " "
		for _, b := range []struct {
			name, label string
			a           Action
		}{
			{"output", "Ctrl+O  Output", Action{Kind: "tools"}},
			{"plan", "/plan", Action{Kind: "command", Value: "/plan"}},
			{"diff", "/diff", Action{Kind: "command", Value: "/diff"}},
			{"context", "/context", Action{Kind: "command", Value: "/context"}},
			{"failure", "Alt+←  Previous failure", Action{Kind: "failure"}},
		} {
			if b.name == "plan" && len(m.frame.Pane.Plan) == 0 ||
				b.name == "diff" && !m.frame.Pane.Snapshots ||
				b.name == "failure" && m.frame.Pane.ToolStats.Failed == 0 {
				continue
			}
			spacing := "    "
			if m.frame.Hint != "" {
				// Keep room for the tip even when every shortcut is available.
				b.label, _, _ = strings.Cut(b.label, "  ")
				spacing = "  "
			}
			row += m.button(b.name, b.label, ansi.StringWidth(row), y, b.a, p) + spacing
		}
	}
	if m.tipVisible() {
		x := max(1, ansi.StringWidth(row))
		// The last column is outside Send and Stop if a second click
		// arrives after skipping the final tip removes this row.
		return fit(row, x) + m.tip(x, y, m.width-x, p)
	}
	return row
}

func (m *client) welcome(width, height, y int, p Palette, showTip bool) string {
	lines := make([]string, height)
	info := []string{tint(p.Accent, "drove chat"), panelLine(m.frame.Model + "  ·  " + m.frame.Cwd),
		tint(p.Muted, "Ask a question, edit files, or run commands."), "", ""}
	if height >= 17 && m.logo != nil {
		info = append(append(m.logoRows(width), ""), info...)
	}
	// Keep the artwork and buttons still when a dialog hides the tip.
	start := max(0, (height-len(info)-2)/2)
	for i, s := range info {
		if start+i >= height {
			break
		}
		if i == len(info)-1 && width > 30 {
			s = strings.Repeat(" ", (width-27)/2)
			for _, cmd := range []string{"/model", "/sessions", "/help"} {
				s += m.button("welcome"+cmd, cmd, ansi.StringWidth(s), y+start+i, Action{Kind: "command", Value: cmd}, p) + "   "
			}
		} else {
			s = strings.Repeat(" ", max(0, (width-ansi.StringWidth(s))/2)) + s
		}
		lines[start+i] = fit(s, width)
	}
	if i := start + len(info) + 1; showTip && i < height {
		w := min(width, ansi.StringWidth(m.frame.Hint)+7)
		x := (width - w) / 2
		lines[i] = strings.Repeat(" ", x) + m.tip(x, y+i, w, p)
	}
	return strings.Join(lines, "\n")
}

func overlay(rows []string, w, width int, body string) region {
	block := strings.Split(body, "\n")
	x, y := (w-width)/2, max(0, (len(rows)-len(block))/2)
	for i, s := range block {
		if i+y >= len(rows) {
			break
		}
		line := fit(rows[i+y], w)
		// Leave a clear cell on either side of the border. Pad the left
		// cut in case it crossed a double-width glyph.
		left := fit(ansi.Cut(line, 0, max(0, x-1)), x)
		right := ""
		if x+width < w {
			right = " " + ansi.Cut(line, x+width+1, w)
		}
		rows[i+y] = left + fit(s, width) + right
	}
	return region{"panel", x, y, width, len(block), Action{}}
}

func (m *client) View() string {
	w, h, f := m.width, m.height, m.frame
	if w <= 0 || h <= 0 || f.Version == 0 {
		return ""
	}
	m.regions = nil
	p := m.palette()
	rows := make([]string, h)
	approval := f.Dialog != nil && f.Dialog.Kind == "approval"
	// share fits the left part of a row. While a prompt is open, it counts emoji at their
	// widest. A terminal that draws one narrower then moves the right part of that row.
	share := func(s string, width int) string {
		if approval {
			s = narrow(s, width, "")
			return s + strings.Repeat(" ", max(0, width-cells(ansi.Strip(s))))
		}
		return fit(s, width)
	}
	page := m.menu.current()
	if m.transcript.ViewingCode() && f.Dialog == nil && page == nil {
		copy(rows, strings.Split(m.transcript.View(w, h, p), "\n"))
		m.regions = append(m.regions, region{"transcript", 0, 0, w, h, Action{}})
		if m.notice != "" && h > 2 {
			rows[h-1] = tint(p.Warn, " "+m.notice)
		}
		for i := range rows {
			rows[i] = fit(rows[i], w)
		}
		p.paint(rows)
		return strings.Join(rows, "\n")
	}
	pane := w >= 120 && f.ShowPane
	cols := m.currentPaneCols()
	top, bottom := 0, h
	if h >= 4 {
		rows[0] = m.header(p)
		top++
		if !pane && !m.compact && f.Pane.Title != "" && h >= 24 {
			right := tint(p.Good, panelLine(f.Pane.Generated+"  "+f.Pane.Speed))
			if f.Pane.CostUSD != "" {
				right = tint(p.Accent, f.Pane.CostUSD+"  ") + right
			}
			if w < 60 {
				right = ""
			} else if w < 120 {
				right += tint(p.Muted, "  F2")
			}
			room := max(1, w-ansi.StringWidth(right)-1)
			rows[top] = fit(ansi.Truncate(" "+panelLine(f.Pane.Title), room, "…"), room) + right
			top++
		}
	}
	// Give the tip its own place on the welcome screen. Once a conversation
	// starts, keep it under the composer, outside the scrolling transcript.
	welcomeTip := len(m.entries) == 0 && h >= 24 && m.tipVisible()
	if !welcomeTip && h >= 8 && (m.notice != "" || f.Dialog == nil || !f.Dialog.Inline) {
		if line := m.guidance(bottom-1, p); line != "" {
			bottom--
			rows[bottom] = line
		}
	}
	m.composer.Blurred = page != nil || (f.Dialog != nil && !m.reviewRequired) || m.transcript.Focused() || m.transcript.Capturing() || m.focus != ""
	sendWidth := 0
	if w >= 32 {
		sendWidth = 9
		if f.Busy {
			sendWidth += 7
		}
	}
	input := strings.Split(m.composer.View(w-sendWidth, max(1, (bottom-top)/2), f.Busy, p), "\n")
	bottom -= len(input)
	copy(rows[bottom:], input)
	m.regions = append(m.regions, region{"composer", 0, bottom, w - sendWidth, len(input), Action{}})
	if sendWidth > 0 {
		y, x := bottom+len(input)-1, w-sendWidth
		rows[y] = share(rows[y], x) + m.button("send", " Send ↵ ", x, y, Action{Kind: "send"}, p)
		if f.Busy {
			rows[y] += m.button("stop", " Stop ", x+8, y, Action{Kind: "stop"}, p)
		}
	}
	if len(f.Images) > 0 && bottom-top > 1 {
		bottom--
		row := " "
		for _, image := range f.Images {
			label := ansi.Truncate(panelLine(image.Label), max(1, w-ansi.StringWidth(row)-4), "…") + " ×"
			row += m.button("image"+image.ID, label, ansi.StringWidth(row), bottom, Action{Kind: "remove-image", ID: image.ID}, p) + "  "
		}
		rows[bottom] = row
	}
	if f.Pane.Queued > 0 && !f.Busy && bottom-top > 1 {
		bottom--
		rows[bottom] = m.button("resume", " ▸ Resume queued ", 0, bottom, Action{Kind: "resume"}, p)
	}
	if bottom-top > 3 && !m.compact {
		bottom--
		rows[bottom] = tint(p.Muted, strings.Repeat("─", w))
	}
	if f.Dialog != nil && f.Dialog.Inline {
		if m.reviewRequired && bottom-top > 1 {
			bottom--
			hint := " Typing draft · Tab to review tool request · Esc to deny"
			if f.Dialog.Kind == "project" {
				hint = " Tab to review project instructions · Esc to skip · Type to edit draft"
			}
			rows[bottom] = tint(p.Warn, hint)
		}
		block := strings.Split(m.panel.View(w, max(1, min(bottom-top-1, h/2)), p), "\n")
		bottom = max(0, bottom-len(block))
		copy(rows[bottom:], block)
		m.regions = append(m.regions, region{"panel", 0, bottom, w, len(block), Action{}})
	}
	if (f.Busy || f.Status != "" || f.Activity != "" || m.transcript.ScrolledBack() || m.quitting) && bottom-top > 1 {
		bottom--
		rows[bottom] = m.activity(bottom, p)
	}
	if bottom-top > 1 && (m.clocks.TimerActive() || m.clocks.StopwatchActive()) {
		bottom--
		rows[bottom] = " " + m.clocks.View(w-1, p)
	}
	if bottom > top {
		width, height := w, bottom-top
		if pane {
			width -= cols
		}
		var body string
		if pane && m.resizing {
			body = m.transcript.ViewPreview(width, height, p)
		} else {
			body = m.transcript.View(width, height, p)
		}
		if len(m.entries) == 0 && !m.transcript.Capturing() {
			body = m.welcome(width, height, top, p, welcomeTip)
		} else {
			m.regions = append(m.regions, region{"transcript", 0, top, width, height, Action{}})
		}
		copy(rows[top:bottom], strings.Split(body, "\n"))
		if pane {
			m.sidebar.resizing = m.resizing
			m.regions = append(m.regions, region{"pane-body", width, top, cols, height, Action{}})
			for i, line := range strings.Split(m.sidebar.View(f.Pane, cols, height, m.paneOffset, p), "\n") {
				rows[top+i] = share(rows[top+i], width) + line
			}
			m.paneOffset = m.sidebar.offset
		}
	}
	if d := f.Dialog; d != nil && !d.Inline {
		if d.Kind == "model" && f.Model == "" {
			clear(rows)
			m.regions = nil
		}
		width := min(140, w)
		if w > 40 {
			width = min(width, w-6)
		}
		if d.Kind == "theme" {
			width = min(width, 58)
		}
		m.regions = append(m.regions, overlay(rows, w, width, m.panel.View(width, max(1, h-2), p)))
	} else if page != nil {
		width, height := min(w, 78), min(max(1, h-2), 18)
		if p.Background == "" {
			// ANSI bright black can be indistinguishable from the
			// terminal background. Keep menu hints in the default ink.
			p.Muted = p.Text
		}
		var body string
		if page.kind == "dashboard" {
			width = min(w, 68)
			body = m.dashboard.View(width, height, p)
		} else {
			body = page.view(width, height, p)
		}
		m.menu.bounds = overlay(rows, w, width, body)
	}
	m.lines = rows
	shown := make([]string, h)
	for i, row := range rows {
		shown[i] = fit(m.selection.Highlight(row, i), w)
		if approval {
			// Text around the prompt must not break into more rows and move it either.
			shown[i] = narrow(shown[i], w, "")
		}
	}
	p.paint(shown)
	if m.hovered != "" && h >= 4 && f.Dialog == nil && page == nil {
		for _, r := range m.regions {
			if r.name == string(m.hovered) {
				shown[1] = lipgloss.NewStyle().Foreground(p.Accent).Background(p.Surface).Render(fit(" "+m.tooltip(r.name), w))
				break
			}
		}
	}
	return strings.Join(shown, "\n")
}
