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
	if !strings.Contains(view, strings.Repeat("█", 26)+"┃░░░") {
		t.Fatalf("missing usage and threshold marker: %s", view)
	}
	if pane.MaxOffset(s, 34, 8, Palette{}) <= 0 || !strings.Contains(pane.View(s, 34, 8, 999, Palette{}), "1 warning") {
		t.Fatal("cannot reach last part of pane")
	}
	unknown := PaneState{ContextTotal: s.ContextTotal}
	if v := pane.View(unknown, 34, 25, 0, Palette{}); !strings.Contains(v, "Window 1,000") || strings.ContainsAny(v, "█░┃") {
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

func TestPaneCollapsibleSectionsAndWrappedPlan(t *testing.T) {
	var s PaneState
	if err := json.Unmarshal([]byte(`{"context_used":890,"context_total":1000,"threshold":0.85,
	"generated":"12,533 tok","speed":"46.2 tok/s",
	"plan":[
		{"content":"Inspect the existing side pane and dialog rendering pipeline","status":"completed"},
		{"content":"Implement collapsible sections and full plan dialog cleanly","status":"in_progress"}
	],
	"tool_stats":{"calls":2,"timed":2,"total_ms":400,"last_ms":150},
	"prompt_tokens":100,"completion_tokens":25,"last_reply_at":"12:34:56","outcome":"Ended",
	"turns":3,"messages":6,"warnings":1,"unsafe":true,"title":"Plan check"}`), &s); err != nil {
		t.Fatal(err)
	}
	var pane sidePane
	view := ansi.Strip(pane.View(s, 34, 50, 0, Palette{}))
	// Long plan items wrap across lines instead of being cut off with an ellipsis.
	collapsedSpaces := strings.Join(strings.Fields(strings.ReplaceAll(view, "│", " ")), " ")
	for _, want := range []string{
		"Inspect the existing side pane and dialog rendering pipeline",
		"Implement collapsible sections and full plan dialog cleanly",
		"Full plan · /plan",
	} {
		if !strings.Contains(collapsedSpaces, want) {
			t.Fatalf("missing wrapped plan text %q:\n%s", want, view)
		}
	}
	if !strings.Contains(view, "  pane and dialog rendering") {
		t.Fatalf("expected hanging indent on wrapped plan continuation:\n%s", view)
	}
	if strings.Contains(view, "Inspect the existing…") {
		t.Fatalf("plan item should wrap instead of truncating:\n%s", view)
	}

	rowOf := func(text, needle string) int {
		for i, line := range strings.Split(text, "\n") {
			if strings.Contains(line, needle) {
				return i
			}
		}
		return -1
	}

	// Clicking the Full plan link emits /plan.
	linkRow := rowOf(view, "Full plan · /plan")
	if linkRow < 0 {
		t.Fatalf("missing /plan link:\n%s", view)
	}
	if handled, act := pane.Click(linkRow); !handled || act.Kind != "command" || act.Value != "/plan" {
		t.Fatalf("expected /plan command, got handled=%v act=%+v", handled, act)
	}

	// Collapsing each section hides its body, flips ▾ to ▸, and keeps compact summary info.
	for _, tc := range []struct {
		heading, hidden, summary string
	}{
		{"CONTEXT", "Auto-compact", "89%"},
		{"LAST REQUEST", "In / out", "12:34:56"},
		{"PLAN", "dialog rendering", "1/2"},
		{"TOOLS", "Total time", "2 calls"},
		{"SESSION", "In context", "3 turns"},
		{"WORKSPACE", "Snapshots", "UNSAFE"},
	} {
		view = ansi.Strip(pane.View(s, 34, 50, 0, Palette{}))
		row := rowOf(view, "▾ "+tc.heading)
		if row < 0 {
			t.Fatalf("missing expanded heading %s:\n%s", tc.heading, view)
		}
		if handled, act := pane.Click(row); !handled || act.Kind != "" {
			t.Fatalf("toggle %s failed: handled=%v act=%+v", tc.heading, handled, act)
		}
		view = ansi.Strip(pane.View(s, 34, 50, 0, Palette{}))
		if !strings.Contains(view, "▸ "+tc.heading) || strings.Contains(view, tc.hidden) {
			t.Fatalf("section %s did not collapse:\n%s", tc.heading, view)
		}
		headerLine := strings.Split(view, "\n")[rowOf(view, "▸ "+tc.heading)]
		if !strings.Contains(headerLine, tc.summary) {
			t.Fatalf("collapsed %s missing summary %q: %q", tc.heading, tc.summary, headerLine)
		}
	}
	// Warnings remain visible even when Workspace is collapsed.
	if !strings.Contains(view, "1 warning") {
		t.Fatalf("warnings should stay visible when workspace collapses:\n%s", view)
	}

	// Expanding Context back preserves collapsed state across context meter updates.
	ctxRow := rowOf(view, "▸ CONTEXT")
	pane.Click(ctxRow)
	used := 500
	s.ContextUsed = &used
	view = ansi.Strip(pane.View(s, 34, 50, 0, Palette{}))
	if !strings.Contains(view, "▾ CONTEXT") || !strings.Contains(view, "500 / 1,000") || !strings.Contains(view, "▸ PLAN") {
		t.Fatalf("meter refresh lost collapsed state:\n%s", view)
	}

	// Click mapping respects vertical scroll offset.
	pane.SetAllCollapsed(false)
	scrolled := ansi.Strip(pane.View(s, 34, 12, 100, Palette{}))
	wsRow := rowOf(scrolled, "▾ WORKSPACE")
	if wsRow < 0 {
		t.Fatalf("expected WORKSPACE in scrolled pane:\n%s", scrolled)
	}
	if handled, _ := pane.Click(wsRow); !handled || !pane.IsCollapsed("workspace") {
		t.Fatalf("scrolled click did not toggle workspace: handled=%v", handled)
	}
}

func TestPlanDialogRenderingAndBounds(t *testing.T) {
	var m Panel
	d := Dialog{ID: "plan", Kind: "details", Title: "Plan", PlanView: true, Value: "off"}
	m.Set(&d)
	emptyView := ansi.Strip(m.View(64, 14, Palette{}))
	if !strings.Contains(emptyView, "No active plan yet.") || !strings.Contains(emptyView, "Plan mode: off") {
		t.Fatalf("unexpected empty plan view:\n%s", emptyView)
	}

	m.pane = PaneState{
		Plan: []struct{ Content, Status string }{
			{Content: "Audit every call site for /plan across Go, Textual and ACP harnesses", Status: "completed"},
			{Content: "Render the complete plan in a wide modal dialog without truncating\nKeep multiline notes indented cleanly", Status: "in_progress"},
			{Content: "Verify collapsible side panel sections with unit and PTY tests", Status: "pending"},
		},
	}
	d.Value = "on"
	m.Set(&d)
	fullView := ansi.Strip(m.View(70, 24, Palette{}))
	normalized := strings.Join(strings.Fields(strings.ReplaceAll(fullView, "│", " ")), " ")
	for _, want := range []string{
		"33%", "1/3 completed", "1 in progress", "1 pending",
		"Plan mode: on (read-only)",
		"✓ 1. Audit every call site for /plan across Go, Textual and ACP harnesses",
		"▸ 2. Render the complete plan in a wide modal dialog without truncating",
		"Keep multiline notes indented cleanly",
		"○ 3. Verify collapsible side panel sections with unit and PTY tests",
	} {
		if !strings.Contains(normalized, want) {
			t.Fatalf("missing %q in plan dialog:\n%s", want, fullView)
		}
	}
	if !strings.Contains(fullView, "     harnesses") || !strings.Contains(fullView, "     Keep multiline notes indented cleanly") {
		t.Fatalf("expected hanging indent in plan dialog:\n%s", fullView)
	}

	// Bounds check across narrow terminals and double-width CJK characters.
	m.pane.Plan = append(m.pane.Plan, struct{ Content, Status string }{Content: "界長い日本語プランの項目テスト", Status: "pending"})
	for _, width := range []int{1, 2, 4, 5, 8, 20, 35, 100} {
		for _, height := range []int{1, 4, 12} {
			v := m.View(width, height, Palette{})
			lines := strings.Split(v, "\n")
			if len(lines) > height {
				t.Fatalf("plan dialog width %d height %d overflow %q", width, height, v)
			}
			for _, line := range lines {
				if got := ansi.StringWidth(line); got > width {
					t.Fatalf("plan dialog width %d got %d: %q", width, got, line)
				}
			}
		}
	}
}

func TestPaneRowsOpenTheirViews(t *testing.T) {
	var s PaneState
	if err := json.Unmarshal([]byte(`{"context_used":500,"context_total":1000,"threshold":0.85,
	"generated":"12 tok","speed":"4 tok/s","tool_stats":{"calls":2,"failed":1,"timed":1},
	"last_reply_at":"12:34:56","outcome":"Ended","turns":1,"messages":2,"warnings":1,
	"files":3,"snapshots":true,"allow_all":true,"title":"Click check"}`), &s); err != nil {
		t.Fatal(err)
	}
	var pane sidePane
	view := ansi.Strip(pane.View(s, 34, 60, 0, Palette{}))
	rowOf := func(needle string) int {
		for i, line := range strings.Split(view, "\n") {
			if strings.Contains(line, needle) {
				return i
			}
		}
		t.Fatalf("missing %q:\n%s", needle, view)
		return -1
	}
	for _, tc := range []struct {
		needle, kind, value string
	}{
		{"Click check", "prepare", "/rename "},
		{"Total time", "tools", "expand"},
		{"500 / 1,000", "command", "/context"},
		{"Auto-compact", "command", "/context"},
		{"12:34:56", "command", "/info"},
		{"Failed", "failure", ""},
		{"In context", "open-page", "outline"},
		{"Last turn files", "command", "/diff"},
		{"Snapshots", "open-page", "checkpoints"},
		{"Permissions", "command", "/permissions"},
		{"1 warning", "command", "/info"},
	} {
		handled, act := pane.Click(rowOf(tc.needle))
		if !handled || act.Kind != tc.kind || act.Value != tc.value {
			t.Fatalf("%s: handled=%v act=%+v", tc.needle, handled, act)
		}
	}

	// Snapshots that are off have nothing to browse.
	s.Snapshots = false
	view = ansi.Strip(pane.View(s, 34, 60, 0, Palette{}))
	if handled, _ := pane.Click(rowOf("Snapshots")); handled {
		t.Fatal("disabled snapshots should not be clickable")
	}
}
