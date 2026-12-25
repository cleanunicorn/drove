package main

import (
	"encoding/json"
	"strings"

	"github.com/charmbracelet/bubbles/textinput"
	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"
	"github.com/charmbracelet/x/ansi"
)

// Policy validation and canonicalization belong to drove.permissions.make_rule.
// This editor owns only a conversation-local draft. Existing, unchanged grants
// travel back by ID so unusual path and command spelling survives intact.
type pendingGrant struct {
	Tool     string `json:"tool"`
	Scope    string `json:"scope"`
	Internal bool   `json:"internal"`
}

type grantEditor struct {
	rules                       []Choice
	allowAll, editing, internal bool
	index, tool                 int
	scope                       textinput.Model
}

var permissionTools = []struct{ id, label string }{
	{"read_file", "Read file"}, {"list_files", "List files"}, {"search_files", "Search files"},
	{"explore_codebase", "Explore codebase"}, {"write_file", "Write file"}, {"edit_file", "Edit file"},
	{"shell_execute", "Shell command"}, {"fetch_url", "Fetch URL"},
}

func (g *grantEditor) init(d *Dialog) {
	g.rules = append([]Choice(nil), d.Rows...)
	g.allowAll = d.Value == "all"
}

func (g *grantEditor) selectRule(index int) {
	if g.editing || index < 0 || index > len(g.rules) {
		return
	}
	g.editing = true
	g.index = index
	g.tool = 0
	var c Choice
	if index < len(g.rules) {
		c = g.rules[index]
		for i, tool := range permissionTools {
			if c.Key == tool.id {
				g.tool = i
				break
			}
		}
	}
	g.internal = c.Selected
	g.scope = panelInput("Directory, exact command or URL origin", c.Group)
}

func (g *grantEditor) save() string {
	scope := strings.TrimSpace(g.scope.Value())
	if scope == "" {
		return "Enter a scope first."
	}
	tool := permissionTools[g.tool]
	internal := tool.id == "fetch_url" && g.internal
	label := tool.label + " | " + scope + " | this conversation"
	if internal {
		label += " (including private addresses)"
	}
	updated := Choice{Key: tool.id, Group: scope, Selected: internal, Label: label}
	if g.index < len(g.rules) {
		old := g.rules[g.index]
		if old.Key != updated.Key || old.Group != updated.Group || old.Selected != internal {
			g.rules[g.index] = updated
		}
	} else {
		g.rules = append(g.rules, updated)
	}
	g.editing = false
	return ""
}

func (g *grantEditor) values() []string {
	mode := "rules"
	if g.allowAll {
		mode = "all"
	}
	values := []string{mode}
	for _, c := range g.rules {
		var item any = pendingGrant{Tool: c.Key, Scope: c.Group, Internal: c.Selected}
		if c.ID != "" {
			item = map[string]string{"id": c.ID}
		}
		data, _ := json.Marshal(item)
		values = append(values, string(data))
	}
	return values
}

func (m *Panel) permissionKey(k string, key tea.KeyMsg) Action {
	g := &m.grants
	if g.editing {
		switch k {
		case "tab", "down":
			g.tool = (g.tool + 1) % len(permissionTools)
		case "shift+tab", "up":
			g.tool = (g.tool + len(permissionTools) - 1) % len(permissionTools)
		case "ctrl+t":
			if permissionTools[g.tool].id == "fetch_url" {
				g.internal = !g.internal
			}
		case "enter":
			m.warning = g.save()
		case "ctrl+s":
			m.warning = "Save the rule or cancel the edit before applying."
		default:
			g.scope, _ = g.scope.Update(key)
		}
		m.reveal = true
		return Action{}
	}
	switch k {
	case "n":
		g.selectRule(len(g.rules))
	case "e", "enter":
		if len(g.rules) > 0 {
			g.selectRule(g.index)
		}
	case "up":
		g.index = max(0, g.index-1)
	case "down":
		g.index = max(0, min(len(g.rules)-1, g.index+1))
	case "pgup":
		m.scroll(-m.page)
		return Action{}
	case "pgdown":
		m.scroll(m.page)
		return Action{}
	case "x", "delete":
		if g.index >= 0 && g.index < len(g.rules) {
			g.rules = append(g.rules[:g.index], g.rules[g.index+1:]...)
			g.index = max(0, min(g.index, len(g.rules)-1))
		}
	case "a":
		g.allowAll = !g.allowAll
	case "ctrl+s":
		return m.answer("apply", g.values()...)
	}
	m.reveal = true
	return Action{}
}

func (m *Panel) permissionBody(w int, p Palette) (panelContent, string) {
	var b panelContent
	g := &m.grants
	button := func(k, label string) {
		b.hits = append(b.hits, panelHit{0, len(b.lines), w, k, 0})
		b.lines = append(b.lines, lipgloss.NewStyle().Foreground(p.Accent).Render(label))
	}
	toggle := func(enabled bool) string {
		if enabled {
			return "[x]"
		}
		return "[ ]"
	}
	if g.editing {
		tool := permissionTools[g.tool]
		button("tab", "Tool   "+tool.label+"   Tab / Shift+Tab")
		hint := "Directory relative to the working directory or absolute path"
		switch tool.id {
		case "fetch_url":
			hint = "HTTP(S) origin with optional port"
			button("ctrl+t", toggle(g.internal)+" Include private addresses · Ctrl+T")
		case "shell_execute":
			hint = "Exact command in the working directory"
		}
		b.lines = append(b.lines, hint)
		g.scope.Width = max(1, w-3)
		g.scope.SetCursor(g.scope.Position())
		b.start = len(b.lines)
		b.lines = append(b.lines, g.scope.View())
		b.end = len(b.lines)
		button("enter", "Save rule · Enter")
		return b, "Tab tool · Enter save rule · Esc cancel edit"
	}
	b.lines = strings.Split(ansi.Wrap(clean(m.dialog.Body), w, ""), "\n")
	button("a", toggle(g.allowAll)+" Allow all · a")
	b.lines = append(b.lines, strings.Split(ansi.Wrap("Skips prompts even for private fetches. Interactive shell requests still require approval.", w, ""), "\n")...)
	for i, c := range g.rules {
		b.row(strings.Split(ansi.Hardwrap(panelLine(c.Label), max(1, w-2), true), "\n"), i == g.index, "grant", i, w, p)
	}
	if len(g.rules) == 0 {
		b.lines = append(b.lines, "No scoped rules")
	}
	button("n", "New rule · n")
	if len(g.rules) > 0 {
		button("x", "Remove selected rule · x")
	}
	button("ctrl+s", "Apply to this conversation · Ctrl+S")
	return b, "↑/↓ choose · Enter edit · n new · x remove · Ctrl+S apply · Esc discard"
}
