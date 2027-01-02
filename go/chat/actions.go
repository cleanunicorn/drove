package main

import (
	"fmt"
	"strings"
	"time"

	tea "github.com/charmbracelet/bubbletea"
)

func option(label, hint, kind, value string) menuItem {
	return menuItem{label: label, hint: hint, action: Action{Kind: kind, Value: value}}
}

func (m *client) openMenu() bool {
	if m.frame.Dialog != nil || m.paste.active() || m.transcript.Capturing() {
		return false
	}
	m.hovered, m.focus = "", ""
	m.dragging, m.resizing = false, false
	m.selection.Clear()
	m.transcript.selection.Clear()
	m.menu = launcher{}
	m.menu.push("root", "Command palette", m.rootItems())
	return true
}

func (m *client) rootItems() []menuItem {
	parameters := option("Model parameters", "Effort and thinking", "page", "parameters")
	if m.frame.Sampling != nil {
		parameters.hint = "Sampling, effort and thinking"
		parameters.keywords = "temperature top p top_p"
	}
	items := []menuItem{
		option("Conversation outline", "Jump to a message", "page", "outline"),
		option("Code blocks", "View or copy", "blocks", ""),
		option("Message actions", "Edit, copy or bookmark", "page", "messages"),
		option("Workspace explorer", "Browse files", "page", "files"),
		option("Checkpoints", "Review or rewind", "page", "checkpoints"),
		option("Live inference dashboard", "Stream and usage", "page", "dashboard"),
		parameters,
	}
	if m.clocks.TimerActive() {
		toggle := "Resume timer"
		if m.clocks.TimerRunning() {
			toggle = "Pause timer"
		}
		items = append(items, option(toggle, "", "timer-toggle", ""), option("Clear timer", "", "timer-clear", ""))
	} else {
		items = append(items, option("Start countdown timer", "Custom duration", "page", "timer"))
	}
	if m.clocks.StopwatchActive() {
		toggle := "Resume stopwatch"
		if m.clocks.StopwatchRunning() {
			toggle = "Pause stopwatch"
		}
		items = append(items, option(toggle, "", "stopwatch-toggle", ""), option("Clear stopwatch", "", "stopwatch-clear", ""))
	} else {
		items = append(items, option("Start stopwatch", "Elapsed time", "stopwatch-start", ""))
	}
	layout := "Use compact layout"
	if m.compact {
		layout = "Use standard layout"
	}
	items = append(items,
		option(layout, "", "layout", ""),
		option("Search conversation", "Ctrl+F", "find", ""),
		option("Toggle tool output", "Ctrl+O", "tools", ""),
		option("Switch to Bash", "Ctrl+]", "command", "/shell"),
		option("Toggle side pane", "F2", "pane", ""),
		option("Side pane sections", "Collapse or expand", "page", "pane-sections"),
		option("Jump to latest output", "Ctrl+End", "follow", ""),
		option("Search sent messages", "Ctrl+R", "history", ""),
	)
	for _, c := range m.composer.commands {
		// Only built-in navigation can bypass composition. Custom commands,
		// actions with side effects and commands with arguments need review.
		kind, value := "prepare", c.Name
		switch c.Name {
		case "/help", "/model", "/sessions", "/permissions", "/context", "/info", "/theme", "/skills", "/diff", "/plan", "/blocks":
			if !c.Confirm && !c.NeedsArg {
				kind = "command"
			}
		}
		if c.NeedsArg {
			value += " "
		}
		hint := c.Description
		if kind == "prepare" {
			hint = "Edit · " + hint
		}
		item := option(c.Name, hint, kind, value)
		item.keywords = strings.Join(c.Aliases, " ") + " " + c.Description
		items = append(items, item)
	}
	return items
}

func (m *client) outline(messages bool) {
	var items []menuItem
	for _, e := range m.entries {
		if e.Role == "summary" || isBatch(e) || e.ID == "" || (messages && e.Body == "") {
			continue
		}
		kind := "jump"
		if messages {
			kind = "message"
		}
		role := e.Role
		if role == "system-note" {
			role = "note"
		}
		text := e.Body
		if isTool(e) {
			text = e.Title
			role += " " + e.State
		}
		if e.Stopped {
			role += " stopped"
		}
		if m.bookmarks[e.ID] {
			role = "★ " + role
		}
		// Never scan megabytes of output to prepare a one-line caption.
		label := role + "  " + panelLine(text[:min(len(text), 512)])
		item := option(label, e.Timestamp, kind, e.ID)
		if m.bookmarks[e.ID] {
			item.keywords = "bookmark"
		}
		items = append(items, item)
	}
	title, kind := "Conversation outline", "outline"
	if messages {
		title, kind = "Message actions · choose a message", "messages"
	}
	page := m.menu.push(kind, title, items)
	page.empty = "No matching messages"
	page.row = max(0, len(items)-1)
	for i, item := range items {
		if item.action.Value == m.transcript.focus.id {
			page.row = i
			break
		}
	}
}

func (m *client) menuFiles(files []string) {
	page := m.menu.current()
	if page == nil || page.kind != "files" {
		return
	}
	page.items = nil
	var paths []menuItem
	lastDir := ""
	// The controller sends a sorted, bounded list of relative paths.
	for _, path := range files {
		name, ok := strings.CutPrefix(path, page.directory)
		if !ok {
			continue
		}
		if dir, _, nested := strings.Cut(name, "/"); nested && dir != lastDir {
			lastDir = dir
			page.items = append(page.items, option(dir+"/", "Open folder", "folder", page.directory+dir+"/"))
		}
		paths = append(paths, option(name, "", "insert", path))
	}
	page.items = append(page.items, paths...)
	page.empty = "No matching files"
	page.filter()
}

func (m *client) menuCheckpoints(list Action) {
	page := m.menu.current()
	if page == nil || page.kind != "checkpoints" {
		return
	}
	items := []menuItem{
		option("Review last turn", "/diff", "command", "/diff"),
		option("Review all changes", "/diff all", "command", "/diff all"),
	}
	if m.frame.Busy || m.frame.Pane.Queued > 0 || m.submitting != "" {
		items = append(items, option("Wait for pending turns before rewinding", "", "", ""))
	} else if list.ID != "" {
		for i, caption := range list.Values {
			cmd := fmt.Sprintf("/undo %d", i+1)
			item := option(caption, "Prepare "+cmd, "prepare", cmd)
			item.action.ID = list.ID
			items = append(items, item)
		}
	} else if len(list.Values) > 0 {
		items = append(items, option("Update the controller to prepare a rewind", "", "", ""))
	}
	page.items = items
	page.filter()
}

func (m *client) subMenu(kind string) Action {
	switch kind {
	case "outline", "messages":
		m.outline(kind == "messages")
		return Action{tip: kind}
	case "files":
		m.menu.push(kind, "Workspace explorer", nil).empty = "Loading workspace…"
		return Action{Kind: "files", tip: kind}
	case "checkpoints":
		m.menu.push(kind, "Checkpoints", nil)
		m.menuCheckpoints(Action{})
		if !m.frame.Busy && m.frame.Pane.Queued == 0 && m.submitting == "" {
			return Action{Kind: "checkpoints", Value: "bound", tip: kind}
		}
		return Action{tip: kind}
	case "dashboard":
		m.menu.push(kind, "Live inference", nil)
		return Action{tip: kind}
	case "pane-sections":
		var items []menuItem
		for _, section := range paneSections {
			state := "Expanded"
			if m.sidebar.IsCollapsed(section.id) {
				state = "Collapsed"
			}
			items = append(items, option(section.label, state, "toggle-section", section.id))
		}
		items = append(items,
			option("Expand all sections", "", "pane-sections-all", "expand"),
			option("Collapse all sections", "", "pane-sections-all", "collapse"),
		)
		m.menu.push(kind, "Side pane sections", items)
	case "timer":
		var items []menuItem
		for _, d := range []string{"1m", "5m", "15m", "25m"} {
			items = append(items, option("Start timer for "+d, "", "timer-start", d))
		}
		m.menu.push(kind, "Countdown timer", items)
	case "parameters":
		var items []menuItem
		if m.frame.Sampling != nil {
			for _, name := range []string{"temperature", "top_p"} {
				current := "Model default"
				if value, ok := m.frame.Sampling[name]; ok {
					current = fmt.Sprint(value)
				}
				label := "Temperature"
				if name == "top_p" {
					label = "Top P"
				}
				items = append(items, option(label, current, "page", name))
			}
		}
		for _, group := range []struct {
			label, command string
			values         []string
		}{
			{"Reasoning effort", "/effort", []string{"low", "medium", "high", "off"}},
			{"Thinking", "/thinking", []string{"on", "off"}},
			{"Thinking display", "/thinking", []string{"show", "fold", "hide"}},
		} {
			for _, value := range group.values {
				cmd := group.command + " " + value
				items = append(items, option(group.label+" · "+value, cmd, "command", cmd))
			}
		}
		current := m.frame.Reasoning
		if current == "" {
			current = "model defaults"
		}
		if m.frame.Thinking != "" {
			current += " · display " + m.frame.Thinking
		}
		m.menu.push(kind, "Model parameters · "+current, items)
		return Action{tip: kind}
	case "temperature", "top_p":
		title, prompt := "Temperature", "Enter a number from 0 to 2"
		values := []string{"0", "0.2", "0.5", "0.7", "1", "1.5"}
		if kind == "top_p" {
			title, prompt = "Top P", "Enter a number greater than 0 and up to 1"
			values = []string{"0.1", "0.5", "0.9", "0.95", "1"}
		}
		items := []menuItem{option("Use model default", "", "sampling", "")}
		for _, value := range values {
			items = append(items, option(value, "", "sampling", value))
		}
		for i := range items {
			items[i].action.ID = kind
			items[i].action.Values = []string{m.frame.Model}
		}
		page := m.menu.push("sampling", title+" · "+m.frame.Model, items)
		page.input.Placeholder, page.empty = prompt, prompt
	}
	return Action{}
}

// Leading command and shell markers in quoted text must stay literal when
// the user presses Enter, including when a message already begins with //.
func literalDraft(text string) string {
	text = strings.TrimSpace(editText(text))
	if strings.HasPrefix(text, "/") {
		return "/" + text
	}
	if strings.HasPrefix(text, "!") {
		return "\\" + text
	}
	return text
}

func (m *client) prepareDraft(value string) Action {
	if m.composer.Text() != "" || m.composer.HasImages || m.submitting != "" {
		return Action{Kind: "toast", Value: "Finish your current draft before preparing another one"}
	}
	m.transcript.Blur()
	m.composer.SetText(value)
	m.lastEdit = time.Now()
	return Action{}
}

func (m *client) messageAction(a Action) Action {
	for _, e := range m.entries {
		if e.ID != a.Value {
			continue
		}
		switch a.Kind {
		case "message":
			label := "Bookmark message"
			if m.bookmarks[e.ID] {
				label = "Remove bookmark"
			}
			m.menu.push("message", "Message actions · "+e.Role, []menuItem{
				option("Jump to message", "", "jump", e.ID),
				option("Copy message", "Source text", "copy-message", e.ID),
				option("Edit as new message", "Review before sending", "edit-message", e.ID),
				option(label, "This conversation", "bookmark", e.ID),
			})
		case "jump":
			m.transcript.unfold(e)
			m.transcript.focus = transcriptPart{id: e.ID}
			m.transcript.reveal(m.transcript.focus)
		case "copy-message":
			return Action{Kind: "copy", ID: "message", Value: e.Body}
		case "edit-message":
			return m.prepareDraft(literalDraft(e.Body))
		case "bookmark":
			if m.bookmarks == nil {
				m.bookmarks = map[string]bool{}
			}
			if m.bookmarks[e.ID] {
				delete(m.bookmarks, e.ID)
				return Action{Kind: "toast", Value: "Bookmark removed"}
			}
			m.bookmarks[e.ID] = true
			return Action{Kind: "toast", Value: "Bookmarked in the conversation outline"}
		}
		return Action{}
	}
	return Action{Kind: "toast", Value: "That message is no longer available"}
}

func (m *client) chooseItem(a Action) Action {
	if a.Kind == "page" {
		return m.subMenu(a.Value)
	}
	if a.Kind == "message" {
		return m.messageAction(a)
	}
	if a.Kind == "folder" {
		m.menu.push("files", "Workspace · "+a.Value, nil).directory = a.Value
		m.menuFiles(m.composer.files)
		return Action{}
	}
	m.menu = launcher{}
	switch a.Kind {
	case "jump", "copy-message", "edit-message", "bookmark":
		return m.messageAction(a)
	case "blocks":
		return m.transcript.OpenCode()
	case "find":
		_, result := m.transcript.Key(tea.KeyMsg{Type: tea.KeyCtrlF})
		return result
	case "insert":
		m.transcript.Blur()
		m.lastEdit = time.Now()
		return m.composer.insertPath(a.Value)
	case "prepare":
		result := m.prepareDraft(a.Value)
		if result.Kind == "" {
			m.composer.checkpoint = a.ID
		}
		return result
	case "layout":
		m.compact = !m.compact
		return Action{tip: "layout"}
	case "toggle-section":
		m.sidebar.Toggle(a.Value)
		return Action{tip: "sections"}
	case "pane-sections-all":
		if m.sidebar.SetAllCollapsed(a.Value == "collapse") {
			return Action{tip: "sections"}
		}
	default:
		return a
	}
	return Action{}
}
