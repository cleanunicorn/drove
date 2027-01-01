package main

import (
	"reflect"
	"strings"
	"testing"

	tea "github.com/charmbracelet/bubbletea"
)

func pickKeys(m *pickModel, keys ...string) {
	for _, k := range keys {
		msg := tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune(k)}
		switch k {
		case "enter":
			msg = tea.KeyMsg{Type: tea.KeyEnter}
		case "esc":
			msg = tea.KeyMsg{Type: tea.KeyEsc}
		case "down":
			msg = tea.KeyMsg{Type: tea.KeyDown}
		case "ctrl+c":
			msg = tea.KeyMsg{Type: tea.KeyCtrlC}
		case "space":
			msg = tea.KeyMsg{Type: tea.KeySpace, Runes: []rune(" ")}
		}
		m.Update(msg)
	}
}

func TestPickReplies(t *testing.T) {
	options := []PickOption{{ID: "a", Label: "A"}, {ID: "b", Label: "B"}, {ID: "c", Label: "C"}}
	for _, tc := range []struct {
		name, kind string
		back       bool
		checked    []string
		keys       []string
		want       ToolReply
	}{
		{"pick", "pick", false, nil, []string{"down", "enter"}, ToolReply{Kind: "chosen", Value: "b"}},
		{"pick ignores checklist keys", "pick", false, nil, []string{"a", "space", "enter"}, ToolReply{Kind: "chosen", Value: "a"}},
		{"esc cancels", "pick", false, nil, []string{"esc"}, ToolReply{Kind: "cancelled"}},
		{"esc goes back", "pick", true, nil, []string{"esc"}, ToolReply{Kind: "back"}},
		{"ctrl+c cancels", "pick", true, nil, []string{"ctrl+c"}, ToolReply{Kind: "cancelled"}},
		{"q cancels", "checklist", true, []string{"a"}, []string{"q"}, ToolReply{Kind: "cancelled"}},
		{"keeps checked in list order", "checklist", true, []string{"c", "a", "gone"}, []string{"enter"}, ToolReply{Kind: "chosen", Values: []string{"a", "c"}}},
		{"toggle", "checklist", true, []string{"a"}, []string{"space", "down", "space", "enter"}, ToolReply{Kind: "chosen", Values: []string{"b"}}},
		{"all", "checklist", true, []string{"a"}, []string{"a", "enter"}, ToolReply{Kind: "chosen", Values: []string{"a", "b", "c"}}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			m := newPickModel(ToolRequest{Kind: tc.kind, Options: options, Back: tc.back, Checked: tc.checked})
			pickKeys(m, tc.keys...)
			if got := m.reply(); !reflect.DeepEqual(got, tc.want) {
				t.Fatalf("got %#v, want %#v", got, tc.want)
			}
		})
	}
}

func TestChecklistNeedsOneAndClicksToggle(t *testing.T) {
	m := newPickModel(ToolRequest{Kind: "checklist", Options: []PickOption{{ID: "a", Label: "A"}, {ID: "b", Label: "B"}}})
	pickKeys(m, "enter")
	if m.confirmed || !strings.Contains(m.View(), "Check at least one") {
		t.Fatal("an empty checklist must not be accepted")
	}
	r := m.regions[1]
	m.Update(tea.MouseMsg{X: r.x, Y: r.y, Button: tea.MouseButtonLeft, Action: tea.MouseActionPress})
	if view := m.View(); m.row != 1 || !strings.Contains(view, "[x] B") || strings.Contains(view, "at least one") {
		t.Fatal("a click must check its row and clear the notice")
	}
}

func TestChecklistEnterPicksTheHighlightedRow(t *testing.T) {
	for _, tc := range []struct {
		keys []string
		want []string
	}{
		{[]string{"enter"}, []string{"b"}},
		{[]string{"down", "enter"}, []string{"c"}},
		{[]string{"space", "down", "space", "enter"}, []string{"b", "c"}},
		{[]string{"space", "down", "enter"}, []string{"b"}},
	} {
		m := newPickModel(ToolRequest{
			Kind: "checklist", Selected: "b", EnterPicks: true,
			Options: []PickOption{{ID: "a", Label: "A"}, {ID: "b", Label: "B"}, {ID: "c", Label: "C"}},
		})
		pickKeys(m, tc.keys...)
		if got := m.reply(); got.Kind != "chosen" || !reflect.DeepEqual(got.Values, tc.want) {
			t.Fatalf("%v: got %#v, want %v", tc.keys, got, tc.want)
		}
	}
}

func TestPickLongGuidanceKeepsOptionsVisible(t *testing.T) {
	m := newPickModel(ToolRequest{
		Guidance: strings.Repeat("line\n", 20) + "end",
		Options:  []PickOption{{ID: "a", Label: "Apply"}, {ID: "b", Label: "Preview"}},
	})
	m.Update(tea.WindowSizeMsg{Width: 50, Height: 12})
	view := m.View()
	if !strings.Contains(view, "Apply") || !strings.Contains(view, "Preview") || len(m.regions) != 2 {
		t.Fatalf("options hidden:\n%s", view)
	}
	if n := len(strings.Split(view, "\n")); n != 12 {
		t.Fatalf("height %d", n)
	}
}

func TestPickPageKeysRespectWrappedGuidance(t *testing.T) {
	m := newPickModel(ToolRequest{Selected: "none", Options: make([]PickOption, 12), Guidance: strings.Repeat("x", 50)})
	m.Update(tea.WindowSizeMsg{Width: 40, Height: 12})
	_ = m.View()
	m.Update(tea.KeyMsg{Type: tea.KeyPgDown})
	if m.row != len(m.regions) || m.row != 4 {
		t.Fatalf("page down selected %d after %d visible rows", m.row, len(m.regions))
	}
	m.Update(tea.KeyMsg{Type: tea.KeyPgUp})
	if m.row != 0 {
		t.Fatalf("page up selected %d", m.row)
	}
}
