package main

import (
	"encoding/json"
	"slices"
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
	settings                    []Setting
	open                        map[string]bool // categories that show their tools
	allowAll, editing, internal bool
	row, index, tool            int // selected row, edited rule and its tool
	scope                       textinput.Model
}

// A grantRow is one line to choose: Allow all, a setting, a rule or a new rule.
type grantRow struct {
	kind  string
	index int
}

var permissionTools = []struct{ id, label string }{
	{"read_file", "Read file"}, {"list_files", "List files"}, {"search_files", "Search files"},
	{"explore_codebase", "Explore codebase"}, {"write_file", "Write file"}, {"edit_file", "Edit file"},
	{"shell_execute", "Shell command"}, {"fetch_url", "Fetch URL"},
}

func (g *grantEditor) init(d *Dialog) {
	g.rules = append([]Choice(nil), d.Rows...)
	g.settings = append([]Setting(nil), d.Settings...)
	g.allowAll = d.Value == "all"
	g.open = map[string]bool{}
	for _, s := range g.settings {
		if s.Parent != "" && s.Value != "default" {
			g.open[s.Parent] = true
		}
	}
}

func (g *grantEditor) rows() []grantRow {
	rows := []grantRow{{"all", 0}}
	for i, s := range g.settings {
		if s.Parent == "" || g.open[s.Parent] {
			rows = append(rows, grantRow{"setting", i})
		}
	}
	for i := range g.rules {
		rows = append(rows, grantRow{"rule", i})
	}
	return append(rows, grantRow{"new", len(g.rules)})
}

func (g *grantEditor) current() grantRow {
	rows := g.rows()
	return rows[max(0, min(g.row, len(rows)-1))]
}

func (g *grantEditor) move(delta int) {
	g.row = max(0, min(g.row+delta, len(g.rows())-1))
}

func (g *grantEditor) highlight(kind string, index int) {
	for i, row := range g.rows() {
		if row == (grantRow{kind, index}) {
			g.row = i
		}
	}
}

// tools counts a category's tools and those with their own choice.
func (g *grantEditor) tools(category string) (all, chosen int) {
	for _, s := range g.settings {
		if s.Parent == category && category != "" {
			all++
			if s.Value != "default" {
				chosen++
			}
		}
	}
	return
}

// cycle picks the next or previous choice for the selected row.
func (g *grantEditor) cycle(delta int) {
	row := g.current()
	if row.kind == "all" {
		g.allowAll = !g.allowAll
	}
	if row.kind != "setting" {
		return
	}
	s := &g.settings[row.index]
	for i, c := range s.Choices {
		if c.ID == s.Value {
			s.Value = s.Choices[(i+delta+len(s.Choices))%len(s.Choices)].ID
			return
		}
	}
}

// activate opens what the selected row holds, or changes it if there is nothing inside.
func (g *grantEditor) activate() {
	row := g.current()
	if row.kind == "rule" || row.kind == "new" {
		g.selectRule(row.index)
		return
	}
	if row.kind == "setting" {
		s := g.settings[row.index]
		if tools, _ := g.tools(s.ID); tools > 0 {
			g.open[s.ID] = !g.open[s.ID]
			return
		}
	}
	g.cycle(1)
}

func (g *grantEditor) remove() {
	switch row := g.current(); row.kind {
	case "setting":
		g.settings[row.index].Value = "default"
	case "rule":
		g.rules = append(g.rules[:row.index], g.rules[row.index+1:]...)
		if row.index == len(g.rules) && row.index > 0 {
			g.row--
		}
	}
}

// effect says what a setting does right now, like tool_access in tool_policy.py.
// Its own choice wins, then an Ask it shares, its category's and Allow all.
func (g *grantEditor) effect(s Setting) (text string, allowed bool) {
	value := s.Value
	for _, other := range g.settings {
		if value == "default" && other.Value == "ask" && slices.Contains(s.AsksWith, other.ID) {
			if s.ID == "terminal" {
				return "always asks, like " + panelLine(other.Label), false
			}
			return "asks like " + panelLine(other.Label), false
		}
	}
	for _, parent := range g.settings {
		if value == "default" && s.Parent == parent.ID && s.Parent != "" {
			value = parent.Value
		}
	}
	switch value {
	case "allow":
		return "never asks", true
	case "once":
		if s.Approved {
			return s.Standard, false
		}
		return "asks once, until that shell closes", false
	case "ask":
		if s.ID == "terminal" {
			return "always asks", false
		}
		return "always asks, except for your rules", false
	}
	if g.allowAll {
		return "never asks", true
	}
	return s.Standard, false
}

func (g *grantEditor) selectRule(index int) {
	if g.editing || index < 0 || index > len(g.rules) {
		return
	}
	g.highlight("rule", index)
	if index == len(g.rules) {
		g.highlight("new", index)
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
	label := tool.label + " · " + scope
	if internal {
		label += " (including private addresses)"
	}
	label += " · this conversation"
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
	g.highlight("rule", g.index)
	return ""
}

func (g *grantEditor) values() []string {
	mode := "rules"
	if g.allowAll {
		mode = "all"
	}
	values := []string{mode}
	if len(g.settings) > 0 {
		access := map[string]string{}
		for _, s := range g.settings {
			access[s.ID] = s.Value
		}
		data, _ := json.Marshal(map[string]any{"access": access})
		values = append(values, string(data))
	}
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
	case "e":
		if row := g.current(); row.kind == "rule" {
			g.selectRule(row.index)
		}
	case "enter", " ":
		g.activate()
	case "up", "shift+tab":
		g.move(-1)
	case "down", "tab":
		g.move(1)
	case "left":
		g.cycle(-1)
	case "right":
		g.cycle(1)
	case "home":
		g.move(-len(g.rows()))
	case "end":
		g.move(len(g.rows()))
	case "pgup":
		m.scroll(-m.page)
		return Action{}
	case "pgdown":
		m.scroll(m.page)
		return Action{}
	case "x", "delete":
		g.remove()
	case "a":
		g.allowAll = !g.allowAll
	case "ctrl+s":
		return m.answer("apply", g.values()...)
	case "ctrl+d":
		return m.answer("save", g.values()...)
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
	muted := lipgloss.NewStyle().Foreground(p.Muted)
	for _, line := range wrapText(clean(m.dialog.Body), w) {
		b.lines = append(b.lines, muted.Render(line))
	}
	b.lines = append(b.lines, "")
	// Label and choice share a line. What it does goes beside them, or below if narrow.
	const labels = 23
	choices := 0
	for _, s := range g.settings {
		for _, c := range s.Choices {
			choices = max(choices, ansi.StringWidth(c.Label)+4)
		}
	}
	setting := func(i int, label, choice, effect string, chosen, allowed bool) {
		label = ansi.Truncate(label, labels-1, "…")
		label += strings.Repeat(" ", labels-ansi.StringWidth(label))
		choice = "‹ " + choice + " ›"
		choice += strings.Repeat(" ", max(0, choices-ansi.StringWidth(choice)))
		lead, selected := "  ", i == g.row
		text, value, note := lipgloss.NewStyle().Foreground(p.Text), muted, muted
		if chosen {
			value = lipgloss.NewStyle().Foreground(p.Accent).Bold(true)
		}
		if allowed {
			note = lipgloss.NewStyle().Foreground(p.Warn)
		}
		if selected {
			lead = "› "
			text = lipgloss.NewStyle().Foreground(p.Accent).Reverse(true).Bold(true)
			value, b.start = text, len(b.lines)
		}
		y := len(b.lines)
		b.hits = append(b.hits, panelHit{2 + labels, y, ansi.StringWidth(choice), "permission-value", i})
		b.hits = append(b.hits, panelHit{0, y, w, "permission", i})
		line := text.Render(lead+label) + value.Render(choice)
		if ansi.StringWidth(line)+2+ansi.StringWidth(effect) <= w {
			b.lines = append(b.lines, line+"  "+note.Render(effect))
		} else {
			b.lines = append(b.lines, line)
			for _, part := range wrapText(effect, max(1, w-6)) {
				b.hits = append(b.hits, panelHit{0, len(b.lines), w, "permission", i})
				b.lines = append(b.lines, "      "+note.Render(part))
			}
		}
		if selected {
			b.end = len(b.lines)
		}
	}
	hint := "Enter change"
	for i, row := range g.rows() {
		selected := i == g.row
		switch row.kind {
		case "all":
			choice, effect := "Off", "each setting below decides"
			if g.allowAll {
				choice, effect = "On", "nothing asks, except where you choose Ask"
			}
			setting(i, "Allow all", choice, effect, g.allowAll, g.allowAll)
			if len(g.settings) > 0 {
				b.lines = append(b.lines, "")
			}
		case "setting":
			s := g.settings[row.index]
			choice := s.Value
			for _, c := range s.Choices {
				if c.ID == s.Value {
					choice = c.Label
				}
			}
			label := "    " + panelLine(s.Label)
			effect, allowed := g.effect(s)
			if s.Parent == "" {
				label = "  " + panelLine(s.Label)
				if tools, chosen := g.tools(s.ID); tools > 0 {
					mark := "▸ "
					if g.open[s.ID] {
						mark = "▾ "
					}
					label = mark + panelLine(s.Label)
					if chosen > 0 {
						effect += " · " + panelPlural(chosen, "tool") + " set separately"
					}
					if selected {
						hint = "←/→ change · Enter tools"
					}
				}
			}
			setting(i, label, choice, effect, s.Value != "default", allowed)
		case "rule", "new":
			if row.index == 0 {
				b.lines = append(b.lines, "", muted.Render("Rules allow one directory, exact command or site"))
			}
			if row.kind == "new" {
				b.row([]string{"+ New rule · n"}, selected, "grant", row.index, w, p)
				if selected {
					hint = "Enter new rule"
				}
				continue
			}
			rule := panelLine(g.rules[row.index].Label)
			b.row(strings.Split(ansi.Hardwrap(rule, max(1, w-2), true), "\n"), selected, "grant", row.index, w, p)
			if selected {
				hint = "Enter edit · x remove"
			}
		}
	}
	b.lines = append(b.lines, "")
	button("ctrl+s", "Apply to this conversation · Ctrl+S")
	button("ctrl+d", "Apply and save as default · Ctrl+D (not rules)")
	return b, "↑/↓ choose · " + hint + " · Ctrl+S apply · Esc discard"
}
