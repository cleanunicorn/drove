package main

import (
	"encoding/json"
	"strings"
	"testing"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/x/ansi"
)

func panelKey(m *Panel, k tea.KeyType) Action { return m.Key(tea.KeyMsg{Type: k}) }
func panelType(m *Panel, v string) Action {
	return m.Key(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune(v)})
}

func TestSessionPicker(t *testing.T) {
	var m Panel
	d := Dialog{ID: "first", Kind: "sessions", Value: "/project", Rows: []Choice{
		{ID: "1", Label: "Another", Detail: "cold", Search: "A unique sentence", Group: "~", Key: "Existing", Selected: true},
		{ID: "2", Label: "Active", Detail: "warm", Selected: true, Disabled: true},
		{ID: "3", Label: "Other dir", Group: "/work"},
	}}
	m.Set(&d)
	if len(m.visible) != 2 {
		t.Fatal(m.visible)
	}
	panelKey(&m, tea.KeyCtrlX)
	if !strings.Contains(m.View(76, 15, Palette{}), "Another") {
		t.Fatal("armed deletion missing name")
	}
	if a := panelKey(&m, tea.KeyEsc); a.Kind != "" || m.pendingDelete != "" {
		t.Fatal("first Esc should cancel deletion")
	}
	panelKey(&m, tea.KeyCtrlX)
	panelKey(&m, tea.KeyDown)
	if a := panelKey(&m, tea.KeyCtrlX); a.Kind != "" || !strings.Contains(m.warning, "currently open") {
		t.Fatal(a, m.warning)
	}
	panelKey(&m, tea.KeyUp)
	panelKey(&m, tea.KeyCtrlX)
	panelKey(&m, tea.KeyCtrlT)
	if m.pendingDelete != "" || len(m.visible) != 3 {
		t.Fatal(m.pendingDelete, m.visible)
	}
	panelType(&m, "uNIquE")
	if m.current().ID != "1" || len(m.visible) != 1 {
		t.Fatal(m.visible)
	}
	panelKey(&m, tea.KeyCtrlR)
	panelKey(&m, tea.KeyCtrlU)
	panelType(&m, "New name")
	a := panelKey(&m, tea.KeyEnter)
	if a.Kind != "session-rename" || a.Value != "1" || len(a.Values) != 1 || a.Values[0] != "New name" {
		t.Fatal(a)
	}
	panelKey(&m, tea.KeyCtrlX)
	panelType(&m, " ")
	if a = panelKey(&m, tea.KeyCtrlX); a.Kind != "" {
		t.Fatal("filter change must disarm delete", a)
	}
	a = panelKey(&m, tea.KeyCtrlX)
	if a.ID != "first" || a.Kind != "session-delete" || a.Value != "1" {
		t.Fatal(a)
	}
	d.Rows = d.Rows[1:]
	m.Set(&d)
	if a = panelKey(&m, tea.KeyEnter); a.Kind != "" {
		t.Fatal("stale filtered selection", a)
	}
}

func TestModelHistoryAndTheme(t *testing.T) {
	var m Panel
	d := Dialog{ID: "models", Kind: "model", Value: "current", Rows: []Choice{
		{ID: "other", Label: "other"}, {ID: "current", Label: "current", Selected: true},
	}}
	m.Set(&d)
	if m.current().ID != "current" {
		t.Fatal(m.current())
	}
	panelType(&m, "ot")
	if a := panelKey(&m, tea.KeyCtrlN); a.Value != "other" || len(a.Values) != 1 || a.Values[0] != "new" {
		t.Fatal(a)
	}
	d.ID, d.Kind = "theme", "theme"
	m.Set(&d)
	if a := panelKey(&m, tea.KeyUp); a.Kind != "preview" || a.Value != "other" {
		t.Fatal(a)
	}
	if a := panelKey(&m, tea.KeyEsc); a.Kind != "answer" || a.Value != "" {
		t.Fatal(a)
	}
	m.Set(&Dialog{ID: "history", Kind: "history", Rows: []Choice{{ID: "0", Label: "one"}, {ID: "1", Label: "two\nmore"}}})
	panelType(&m, "MORE")
	if !strings.Contains(ansi.Strip(m.View(60, 12, Palette{})), "two ⏎ more") {
		t.Fatal(m.visible)
	}
	if a := panelKey(&m, tea.KeyEnter); a.Value != "1" {
		t.Fatal(a)
	}
}

func TestPanelApprovalsDoNotInterpretPastesAsDecisions(t *testing.T) {
	var m Panel
	d := Dialog{ID: "prompt", Kind: "approval", Inline: true, Title: "Approve", Rows: []Choice{
		{Key: "y", ID: "once", Label: "y·allow"}, {Key: "n", ID: "deny", Label: "n·deny"},
	}, Body: "[red]literal\x1b]52;exit\x07\n" + strings.Repeat("x\n", 23) + "last"}
	m.Set(&d)
	if a := panelKey(&m, tea.KeyEnter); a.Kind != "" {
		t.Fatal("unexpected default", a)
	}
	for _, k := range []tea.KeyMsg{
		{Type: tea.KeyRunes, Runes: []rune("y"), Paste: true},
		{Type: tea.KeyRunes, Runes: []rune("y"), Alt: true},
		{Type: tea.KeyRunes, Runes: []rune("always")},
		{Type: tea.KeyRunes, Runes: []rune("a")},
	} {
		if a := m.Key(k); a.Kind != "" {
			t.Fatal("unexpected grant", a)
		}
	}
	v := m.View(60, 9, Palette{})
	if !strings.Contains(v, "[red]literal") || strings.Contains(v, "\x1b]") || strings.Contains(v, "last") {
		t.Fatal(v)
	}
	panelKey(&m, tea.KeyEnd)
	v = m.View(60, 9, Palette{})
	if !strings.Contains(v, "last") || !strings.Contains(v, "y·allow") {
		t.Fatal(v)
	}
	if a := panelType(&m, "y"); a.Value != "once" || a.ID != "prompt" {
		t.Fatal(a)
	}
	row := strings.Split(ansi.Strip(v), "\n")[7]
	x := ansi.StringWidth(strings.Split(row, "n·deny")[0])
	if a := m.Mouse(tea.MouseMsg{Button: tea.MouseButtonLeft, X: x, Y: 7}); a.Value != "deny" {
		t.Fatal(a, row)
	}
}

func TestPermissionsStageUntilApply(t *testing.T) {
	var m Panel
	d := Dialog{ID: "grants", Kind: "permissions", Rows: []Choice{
		{ID: "0", Key: "read_file", Group: "/tmp", Label: "Read files"},
	}}
	m.Set(&d)
	panelType(&m, "a")
	panelType(&m, "n")
	panelKey(&m, tea.KeyShiftTab)
	panelKey(&m, tea.KeyCtrlT)
	panelType(&m, "https://example.com")
	if a := panelKey(&m, tea.KeyCtrlS); a.Kind != "" || m.warning == "" {
		t.Fatal("unsaved scope applied", a)
	}
	panelKey(&m, tea.KeyEnter)
	a := panelKey(&m, tea.KeyCtrlS)
	if a.Value != "apply" || len(a.Values) != 3 || a.Values[0] != "all" || a.Values[1] != `{"id":"0"}` {
		t.Fatal(a)
	}
	var rule pendingGrant
	if err := json.Unmarshal([]byte(a.Values[2]), &rule); err != nil || rule.Scope != "https://example.com" || rule.Tool != "fetch_url" || !rule.Internal {
		t.Fatal(err, rule)
	}
	d.Hint = "invalid origin"
	m.Set(&d)
	if !strings.Contains(m.View(80, 24, Palette{}), "invalid origin") || len(m.grants.rules) != 2 {
		t.Fatal("failed apply discarded editor")
	}
	panelType(&m, "x")
	if a = panelKey(&m, tea.KeyEsc); a.Kind != "answer" || a.Value != "" {
		t.Fatal(a)
	}
	if len(d.Rows) != 1 || d.Rows[0].Key != "read_file" || d.Value != "" {
		t.Fatal("dialog mutated", d)
	}
}

func TestPanelsStayWithinTerminalBounds(t *testing.T) {
	for _, kind := range []string{"history", "permissions", "project", "sessions", "model", "rename", "details", "theme", "diff", "legacy"} {
		var m Panel
		m.Set(&Dialog{ID: "a", Kind: kind, Title: "界長い", Body: "界長い", Rows: []Choice{{Key: "y", Label: "界長い", ID: "ok", Selected: true}}})
		for _, width := range []int{1, 2, 4, 5, 8, 35, 100} {
			for _, height := range []int{1, 4, 12} {
				v := m.View(width, height, Palette{})
				lines := strings.Split(v, "\n")
				if len(lines) > height {
					t.Fatalf("%s width %d height %d overflow %q", kind, width, height, v)
				}
				for _, line := range lines {
					if got := ansi.StringWidth(line); got > width {
						t.Fatalf("%s width %d got %d: %q", kind, width, got, line)
					}
				}
			}
		}
	}
}

func TestPaneLiveSession(t *testing.T) {
	var s PaneState
	if err := json.Unmarshal([]byte(`{"context_used":890,"context_total":1000,"threshold":0.85,
	"generated":"12,533 tok","speed":"46.2 tok/s","plan":[{"content":"Review changes","status":"in_progress"}],
	"tool_stats":{"calls":1,"timed":1,"total_ms":200,"last_ms":200},
	"prompt_tokens":0,"completion_tokens":12,"last_reply_at":"12:34:56","outcome":"Stopped",
	"messages":2,"warnings":1,"unsafe":true,"title":"My conversation","cost_usd":"$0.30"}`), &s); err != nil {
		t.Fatal(err)
	}
	var pane sidePane
	view := ansi.Strip(pane.View(s, 34, 40, 0, Palette{}))
	for _, want := range []string{"890 / 1,000", "89%", "Threshold reached", "12,533 tok", "46.2 tok/s", "Review changes", "1 call", "200ms", "0 / 12 tok", "Stopped", "UNSAFE", "1 warning", "2 messages", "$0.30"} {
		if !strings.Contains(view, want) {
			t.Fatalf("missing %q:\n%s", want, view)
		}
	}
	for _, row := range strings.Split(view, "\n") {
		if ansi.StringWidth(row) != 34 {
			t.Fatalf("bad width: %q", row)
		}
	}
	if !strings.Contains(view, strings.Repeat("━", 26)+"◆───") {
		t.Fatalf("missing shared usage and threshold marker: %s", view)
	}
	if pane.MaxOffset(s, 34, 8, Palette{}) <= 0 || !strings.Contains(pane.View(s, 34, 8, 999, Palette{}), "1 warning") {
		t.Fatal("cannot reach last part of pane")
	}
	unknown := PaneState{ContextTotal: s.ContextTotal}
	if v := pane.View(unknown, 34, 25, 0, Palette{}); !strings.Contains(v, "Window 1,000") || strings.ContainsAny(v, "━●┃◆") {
		t.Fatal(v)
	}
}

func TestDialogCaseFoldAndSelection(t *testing.T) {
	var m Panel
	m.Set(&Dialog{ID: "history", Kind: "history", Rows: []Choice{{ID: "0", Label: "Straße"}}})
	panelType(&m, "STRASSE")
	if m.current().ID != "0" {
		t.Fatal("Unicode case folding failed")
	}
	m.Set(&Dialog{ID: "diff", Kind: "diff", Title: "Changes", Body: "-old\n+new"})
	m.View(40, 12, Palette{})
	m.Mouse(tea.MouseMsg{Button: tea.MouseButtonLeft, X: 2, Y: 2})
	a := m.Mouse(tea.MouseMsg{Button: tea.MouseButtonLeft, Action: tea.MouseActionRelease, X: 6, Y: 3})
	if a.Kind != "copy" || a.Value != "-old\n+new" {
		t.Fatalf("got %+v", a)
	}
}
