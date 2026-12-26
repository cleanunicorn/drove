package main

import (
	"encoding/json"
	"fmt"
	"math/rand/v2"
	"reflect"
	"strings"
	"testing"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/x/ansi"
	"github.com/mattn/go-runewidth"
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

func permissionDialog() *Dialog {
	choices := []Choice{{ID: "default", Label: "Follow Allow all"}, {ID: "allow", Label: "Allow"}, {ID: "ask", Label: "Ask every time"}}
	return &Dialog{ID: "grants", Kind: "permissions", Title: "Permissions", Value: "rules",
		Settings: []Setting{
			{ID: "edit_files", Label: "Edit files", Value: "default", Standard: "asks for changes", Choices: choices},
			{ID: "write_file", Label: "Write file", Parent: "edit_files", Value: "default", Standard: "asks for changes", Choices: choices},
			{ID: "edit_file", Label: "Edit file", Parent: "edit_files", Value: "default", Standard: "asks for changes", Choices: choices},
			{ID: "terminal", Label: "Interactive shell", Value: "default", Standard: "asks each time", NoRules: true,
				Choices: append(choices, Choice{ID: "once", Label: "Ask once per shell"})},
		},
		Rows: []Choice{{ID: "0", Key: "read_file", Group: "/tmp", Label: "Read file · /tmp"}},
	}
}

func appliedAccess(t *testing.T, a Action) map[string]string {
	t.Helper()
	var sent struct{ Access map[string]string }
	if len(a.Values) < 2 || json.Unmarshal([]byte(a.Values[1]), &sent) != nil {
		t.Fatal(a)
	}
	return sent.Access
}

func TestPermissionSettings(t *testing.T) {
	var m Panel
	d := permissionDialog()
	m.Set(d)
	view := func() string { return ansi.Strip(m.View(100, 40, Palette{})) }
	if v := view(); strings.Contains(v, "Write file") || !strings.Contains(v, "asks for changes") {
		t.Fatal("tools should start folded", v)
	}
	panelKey(&m, tea.KeyRight) // Allow all
	if v := view(); strings.Count(v, "never asks") != 2 {
		t.Fatal(v)
	}
	panelKey(&m, tea.KeyDown)
	panelKey(&m, tea.KeyEnter) // open Edit files
	panelKey(&m, tea.KeyLeft)  // the last choice: ask
	if v := view(); !strings.Contains(v, "Write file") || strings.Count(v, "always asks, except for your rules") != 3 {
		t.Fatal(v)
	}
	panelKey(&m, tea.KeyDown)
	panelKey(&m, tea.KeyRight) // Write file: allow
	panelKey(&m, tea.KeyUp)
	panelKey(&m, tea.KeyEnter) // fold again
	if v := view(); strings.Contains(v, "Write file") || !strings.Contains(v, "1 tool set separately") {
		t.Fatal(v)
	}
	panelKey(&m, tea.KeyDown)
	panelKey(&m, tea.KeyLeft) // Interactive shell: once
	if v := view(); !strings.Contains(v, "asks once, until that shell closes") {
		t.Fatal(v)
	}
	a := panelKey(&m, tea.KeyCtrlS)
	want := map[string]string{"edit_files": "ask", "write_file": "allow", "edit_file": "default", "terminal": "once"}
	if got := appliedAccess(t, a); a.Value != "apply" || a.Values[0] != "all" || !reflect.DeepEqual(got, want) || a.Values[2] != `{"id":"0"}` {
		t.Fatal(a)
	}
	if d.Settings[0].Value != "default" {
		t.Fatal("the draft changed the dialog")
	}
	panelType(&m, "x") // back to the default
	if a = panelKey(&m, tea.KeyCtrlD); a.Value != "save" || appliedAccess(t, a)["terminal"] != "default" {
		t.Fatal(a)
	}

	// An override that is folded away would be easy to miss.
	d.Settings[1].Value = "ask"
	m.Set(nil)
	m.Set(d)
	if v := view(); !strings.Contains(v, "Write file") {
		t.Fatal(v)
	}
}

func TestPermissionSettingsByMouse(t *testing.T) {
	for _, width := range []int{100, 50} {
		var m Panel
		m.Set(permissionDialog())
		click := func(label, part string) {
			t.Helper()
			for y, line := range strings.Split(ansi.Strip(m.View(width, 60, Palette{})), "\n") {
				if at := strings.Index(line, part); at >= 0 && strings.Contains(line, label) {
					m.Mouse(tea.MouseMsg{Button: tea.MouseButtonLeft, X: ansi.StringWidth(line[:at]), Y: y})
					return
				}
			}
			t.Fatalf("no %q in %q", part, label)
		}
		click("Allow all", "Off")
		click("Edit files", "Edit files")
		click("Write file", "Follow Allow all")
		click("Interactive shell", "Follow Allow all")
		click("Interactive shell", "Allow")
		got := appliedAccess(t, panelKey(&m, tea.KeyCtrlS))
		if !m.grants.allowAll || !m.grants.open["edit_files"] || got["write_file"] != "allow" || got["terminal"] != "ask" || got["edit_files"] != "default" {
			t.Fatal(width, got)
		}
		click("New rule", "New rule")
		if !m.grants.editing {
			t.Fatal("new rule did not open")
		}
	}
}

func TestApprovalScrollReusesLinesUntilContentOrLayoutChanges(t *testing.T) {
	var m Panel
	d := Dialog{ID: "a", Kind: "approval", Inline: true, Body: "first\n" + strings.Repeat("-abc\n", 1000)}
	m.Set(&d)
	first := m.View(95, 18, Palette{})
	lines := m.approval.lines
	m.scroll(1)
	m.Set(&d) // The controller can resend the same approval on a status update.
	next := m.View(95, 18, Palette{})
	if next == first || &lines[0] != &m.approval.lines[0] {
		t.Fatal("scroll should change the viewport and reuse the formatted diff")
	}
	for _, change := range []struct {
		width int
		p     Palette
		body  string
	}{
		{40, Palette{}, d.Body},
		{40, Palette{Bad: "1"}, d.Body},
		{40, Palette{Bad: "1"}, "updated"},
	} {
		d.Body = change.body
		m.Set(&d)
		m.View(change.width, 18, change.p)
		if &lines[0] == &m.approval.lines[0] {
			t.Fatal("stale approval after width, palette or body changed")
		}
		lines = m.approval.lines
	}
	m.Set(nil)
	if m.approval.lines != nil || m.approval.body != "" {
		t.Fatal("dismissed approval retained")
	}
}

func TestApprovalKeepsEveryCharacterOfTheCommand(t *testing.T) {
	command := "$ sudo update-symlinks --verbose 2>&1 || ls /usr/lib/a-very-long-path/that/has/to/break"
	body := "In ~/project · timeout 30s\n\n" + command + "\n    indented"
	for _, width := range []int{12, 40, 100} {
		var m Panel
		m.Set(&Dialog{ID: "a", Kind: "approval", Inline: true, Title: "Run this command?", Body: body})
		m.View(width, 60, Palette{})
		seen := strings.ReplaceAll(strings.Join(strings.Fields(ansi.Strip(strings.Join(m.lines, ""))), ""), "↳", "")
		for _, text := range []string{command, "indented"} {
			if want := strings.Join(strings.Fields(text), ""); !strings.Contains(seen, want) {
				t.Fatalf("width %d lost part of %q:\n%s", width, text, seen)
			}
		}
	}
}

func TestApprovalKeepsTheCommandTogether(t *testing.T) {
	for _, command := range []string{
		// An accented character in the last column used to add a blank row per byte.
		"$ ls " + strings.Repeat("a", 73) + "é" + strings.Repeat("b", 300) + ";rm -rf ~/x",
		// Flags must not lose their hyphen to another row.
		"$ cd /srv/customer-uploads/archive/2026 && sudo rm -rf --one-file-system ./tmp",
	} {
		for width := 60; width <= 90; width++ {
			lines, start := approvalLines("In ~/project\n\n"+command, width, Palette{})
			for _, line := range lines[start:] {
				if row := strings.TrimSpace(ansi.Strip(line)); row == "" || row == "-" {
					t.Fatalf("width %d: row %q in the command:\n%s", width, row, strings.Join(lines, "\n"))
				}
			}
		}
	}
}

func TestWrappedRowsGiveBackTheLine(t *testing.T) {
	random := rand.New(rand.NewPCG(1, 2))
	parts := []string{" ", " ", "  ", "a", "bc", "-", "/usr/lib", "漢", "é", "e\u0301", "👍🏽", "\U0001F3FD\U0001F3FD", "ｶﾞ", "கா", "🇩🇪", "⚠\ufe0f", "🫩"}
	for range 5000 {
		var line strings.Builder
		for range random.IntN(30) {
			line.WriteString(parts[random.IntN(len(parts))])
		}
		first, rest := 4+random.IntN(12), 4+random.IntN(12)
		for _, words := range []bool{true, false} {
			seen := ""
			for i, row := range wrapRows(line.String(), first, rest, words) {
				if width := cells(row.text); width > max(first, rest) || i > 0 && width > rest {
					t.Fatalf("%q at %d, %d: row %q takes up to %d columns", line.String(), first, rest, row.text, width)
				}
				if i > 0 && !row.joined {
					seen += " "
				}
				seen += row.text
			}
			if seen != line.String() {
				t.Fatalf("%q at %d, %d became %q", line.String(), first, rest, seen)
			}
		}
	}
}

func TestApprovalShowsWhetherAWordContinues(t *testing.T) {
	for width := 12; width <= 120; width += 9 {
		path := strings.Repeat("c", 3*width)
		seen := map[string]bool{}
		for _, body := range []string{"$ rm -rf %s /home/me", "$ rm -rf %s/home/me", "Path: %s /home/me", "Path: %s/home/me"} {
			for cut := range width {
				lines, _ := approvalLines(fmt.Sprintf(body, path[cut:]), width, Palette{})
				view := ansi.Strip(strings.Join(lines, "\n"))
				if seen[view] {
					t.Fatalf("width %d: another request looks the same:\n%s", width, view)
				}
				seen[view] = true
			}
		}
	}
}

func TestApprovalMarksEveryRowThatContinues(t *testing.T) {
	fill := strings.Repeat("z", 28)
	for body, want := range map[string]string{
		// A value cannot start a row like the arguments and diff lines after it.
		"Question: Where?\n  " + fill + "Path: ./src\nPath: /etc": "Question: Where?\n  " + fill + "\n↳ Path: ./src\nPath: /etc",
		"--- a/x\n+++ b/x\n+" + fill + "z+rm -rf x":               "--- a/x\n+++ b/x\n+" + fill + "z\n↳ +rm -rf x",
		"In /home/" + fill + "\n\n$ make":                         "In\n  /home/" + fill[:22] + "\n↳ " + fill[22:] + "\n\n$ make",
	} {
		lines, _ := approvalLines(body, 30, Palette{})
		if got := ansi.Strip(strings.Join(lines, "\n")); got != want {
			t.Fatalf("%s\n\nwant:\n%s", got, want)
		}
	}
}

func TestApprovalMarksBlanksInDiffsAndValues(t *testing.T) {
	colors := Palette{Good: "#00ff00", Bad: "#ff0000", Accent: "#0000ff", Text: "#ffffff"}
	for _, pair := range [][2]string{
		{"+rm -rf /srv/www/old /home", "+rm -rf /srv/www/old/home"},
		{"+rm -rf ./out 📁", "+rm -rf ./out📁"},
		{"+cat 漢字漢字漢字漢 漢", "+cat 漢字漢字漢字漢漢"},
		{"-a    b", "-a   b"},
		{"Question: old and new", "Question: old\n┆ and new"},
	} {
		for width := 9; width <= 60; width++ {
			var views [2]string
			for i, body := range pair {
				lines, _ := approvalLines("In ~/x\n\n"+body, width, colors)
				views[i] = ansi.Strip(strings.Join(lines, "\n"))
			}
			if views[0] == views[1] {
				t.Fatalf("width %d: %q and %q look the same:\n%s", width, pair[0], pair[1], views[0])
			}
		}
	}
	lines, _ := approvalLines("In ~/x\n\n+rm -rf /srv/www/old /home", 21, colors)
	if got := ansi.Strip(strings.Join(lines[2:], "\n")); got != "+rm -rf /srv/www/old\n  /home" {
		t.Fatal(got)
	}
}

func TestNarrowKeepsAsMuchAsFits(t *testing.T) {
	random := rand.New(rand.NewPCG(3, 4))
	parts := []string{"a", " ", "漢", "👍🏽", "🏽", "ｶﾞ", "ﾞ", "கா", "น้ำ", "☰", "\x1b[31m", "\x1b[m", "👨‍👩‍👧"}
	for range 3000 {
		s := ""
		for range random.IntN(20) {
			s += parts[random.IntN(len(parts))]
		}
		width := random.IntN(24)
		for _, tail := range []string{"", "…"} {
			want := ""
			for limit := width; limit > 0; limit-- {
				if line := ansi.Truncate(s, limit, tail); cells(ansi.Strip(line)) <= width {
					want = line
					break
				}
			}
			if got := narrow(s, width, tail); ansi.Strip(got) != ansi.Strip(want) {
				t.Fatalf("%q at %d with %q: %q, want %q", s, width, tail, got, want)
			}
		}
	}
}

func TestApprovalKeepsThePaneBesideAWideReply(t *testing.T) {
	m := &client{width: 160, height: 28}
	pane := PaneState{Title: "Conversation", Generated: "12,345 tokens", Speed: "99.9 tok/s"}
	reply := strings.Repeat("น้ำทำให้คำสั่งนี้ทำงาน ", 40) + strings.Repeat("👍🏽", 60)
	m.apply(Frame{Version: protocolVersion, Model: "m", ShowPane: true, Pane: pane, Entries: []Entry{{ID: "1", Role: "assistant", Body: reply, State: "done"}}, Dialog: &Dialog{ID: "d", Kind: "approval", Inline: true, Title: "Run?", Body: "In x\n\n$ make"}})
	view := ansi.Strip(m.View())
	for i, row := range strings.Split(view, "\n") {
		if whole := ansi.Strip(m.lines[i]); strings.TrimRight(row, " ") != strings.TrimRight(whole, " ") || cells(row) > 160 {
			t.Fatalf("row %d is %q instead of %q", i, row, whole)
		}
	}
	if !strings.Contains(view, "12,345 tokens") || !strings.Contains(view, "👍🏽") {
		t.Fatal(view)
	}
}

func TestApprovalFrameIgnoresTheLocale(t *testing.T) {
	saved := runewidth.DefaultCondition.EastAsianWidth
	defer func() { runewidth.DefaultCondition.EastAsianWidth = saved }()
	var views []string
	for _, wide := range []bool{false, true} { // true for a Japanese, Chinese or Korean one
		runewidth.DefaultCondition.EastAsianWidth = wide
		m := &client{width: 60, height: 18}
		m.apply(Frame{Version: protocolVersion, Model: "m", Dialog: &Dialog{ID: "d", Kind: "approval", Inline: true, Title: "Run “this”…?", Body: "In ~/x · local\n\n$ make test"}})
		views = append(views, m.View())
	}
	if views[0] != views[1] || !strings.Contains(views[0], "╭"+strings.Repeat("─", 58)+"╮") {
		t.Fatalf("%s\n%s", ansi.Strip(views[0]), ansi.Strip(views[1]))
	}
}

func TestStackedEmojiCannotPushTheCommandAway(t *testing.T) {
	for _, filler := range []string{strings.Repeat("☰", 700), strings.Repeat("☝", 700), strings.Repeat("䷀", 700), strings.Repeat("𝌆", 700), "a" + strings.Repeat("\U0001F3FD", 1000), strings.Repeat("👍🏽", 400), "ｶ" + strings.Repeat("\uff9e", 1900), strings.Repeat("கா", 900), strings.Repeat("🫩", 400)} {
		var m Panel
		m.Set(&Dialog{ID: "a", Kind: "approval", Inline: true, Title: "Run " + filler + "?", Body: "In ~/project\n\n$ rm -rf ~/x; : " + filler + "\n┆ make test"})
		lines := strings.Split(ansi.Strip(m.View(80, 16, Palette{})), "\n")
		if view := strings.Join(lines, "\n"); len(lines) != 16 || !strings.Contains(view, "rm -rf ~/x") || !strings.Contains(view, "↑↓ ") {
			t.Fatalf("the command is not in view:\n%s", view)
		}
		for _, line := range lines {
			// Another terminal may give each character its own columns, or fewer.
			if cells(line) > 80 || ansi.StringWidth(line) > 80 || ansi.StringWidthWc(line) > 80 {
				t.Fatalf("a row can be wider than the terminal: %q", line)
			}
			if wide := strings.Count(line, "☰") + strings.Count(line, "☝") + strings.Count(line, "䷀") + strings.Count(line, "𝌆"); wide > 37 {
				t.Fatalf("a row holds %d characters of two columns: %q", wide, line)
			}
		}
	}
}

func TestTextAboveAnApprovalCannotMoveIt(t *testing.T) {
	m := &client{width: 80, height: 24}
	reply := strings.Repeat("👍🏽", 60) + " done"
	m.apply(Frame{Version: protocolVersion, Model: "m", Entries: []Entry{{ID: "1", Role: "assistant", Body: reply, State: "done"}}})
	if view := m.View(); !strings.Contains(view, strings.Repeat("👍🏽", 38)) {
		t.Fatalf("a reply is cut without a prompt:\n%s", view)
	}
	m.apply(Frame{Version: protocolVersion, Model: "m", Entries: m.frame.Entries, Dialog: &Dialog{ID: "d", Kind: "approval", Inline: true, Title: "Run?", Body: "In x\n\n$ make " + strings.Repeat("👍🏽", 60)}})
	view := ansi.Strip(m.View())
	for _, line := range strings.Split(view, "\n") {
		if cells(line) > 80 {
			t.Fatalf("a row can be wider than the terminal: %q", line)
		}
	}
	if !strings.Contains(view, "$ make") || !strings.Contains(view, "👍🏽") {
		t.Fatal(view)
	}
}

func TestApprovalOpensAtTheRequest(t *testing.T) {
	where := "In ~/Development/github.com/someone/project/packages/server · output to remote model"
	facts := where + "\nSession and always cover this exact command in ~/Development/github.com/someone/project/packages/server."
	rows := []Choice{{ID: "y", Key: "y", Label: "y·allow"}, {ID: "n", Key: "n", Label: "n·deny"}, {ID: "s", Key: "s", Label: "s·session"}, {ID: "a", Key: "a", Label: "a·always"}, {ID: "g", Key: "g", Label: "g·all"}}
	for _, size := range [][2]int{{80, 8}, {80, 7}, {60, 9}, {60, 7}, {50, 8}, {120, 6}} {
		var m Panel
		m.Set(&Dialog{ID: "a", Kind: "approval", Inline: true, Title: "Run this command?", Body: facts + "\n\n$ rm -rf build", Rows: rows})
		view := func(width int) string { return ansi.Strip(m.View(width, size[1], Palette{})) }
		if v := view(size[0]); !strings.Contains(v, "rm -rf build") {
			t.Fatalf("%v hides the command:\n%s", size, v)
		}
		if v := view(size[0] - 10); !strings.Contains(v, "rm -rf build") {
			t.Fatalf("%v hides the command after a resize:\n%s", size, v)
		}
		view(size[0])
		panelKey(&m, tea.KeyHome)
		for range 2 { // The facts stay in view once the user has scrolled to them.
			if v := view(size[0]); !strings.Contains(v, "│ In") {
				t.Fatalf("%v hides the directory:\n%s", size, v)
			}
		}
	}
	// With enough room nothing scrolls, so a key there does not count as scrolling away.
	for _, keys := range [][]tea.KeyType{nil, {tea.KeyDown}, {tea.KeyHome}, {tea.KeyEnd, tea.KeyPgUp}} {
		var m Panel
		m.Set(&Dialog{ID: "a", Kind: "approval", Inline: true, Body: facts + "\n\n$ rm -rf build", Rows: rows})
		view := func(height int) string { return ansi.Strip(m.View(80, height, Palette{})) }
		if v := view(20); !strings.Contains(v, "In ~/") || !strings.Contains(v, "rm -rf") {
			t.Fatal(v)
		}
		for _, key := range keys {
			panelKey(&m, key)
		}
		if v := view(8); !strings.Contains(v, "rm -rf build") {
			t.Fatalf("%v hides the command:\n%s", keys, v)
		}
		panelKey(&m, tea.KeyHome)
		view(20)
		if v := view(8); !strings.Contains(v, "rm -rf build") {
			t.Fatalf("a larger window should bring the command back:\n%s", v)
		}
	}
}

func TestLongTitleKeepsTheScrollMark(t *testing.T) {
	var m Panel
	title := "⚡ Write src/some/deep/package/that/is/long/previews.py (+60 new)?"
	m.Set(&Dialog{ID: "a", Kind: "approval", Inline: true, Title: title, Body: strings.Repeat("+line\n", 60)})
	for width := 20; width <= 100; width++ {
		view := ansi.Strip(m.View(width, 12, Palette{}))
		if !strings.Contains(view, "↑↓ 1/") || !strings.Contains(view, "⚡ W") {
			t.Fatalf("width %d does not say that more follows:\n%s", width, view)
		}
		for _, line := range strings.Split(view, "\n") {
			if ansi.StringWidth(line) > width {
				t.Fatalf("width %d: %q", width, line)
			}
		}
	}
}

func TestApprovalMarksEachLineOfACommand(t *testing.T) {
	const long = "$ echo Compare the build output with the previous release and then run it"
	for _, width := range []int{10, 12} { // A command can also contain the mark itself.
		one, _ := approvalLines("$ echo a ┆ ls", width-4, Palette{})
		two, _ := approvalLines("$ echo a\n┆ ls", width-4, Palette{})
		if ansi.Strip(strings.Join(one, "\n")) == ansi.Strip(strings.Join(two, "\n")) {
			t.Fatalf("width %d: %q", width, one)
		}
	}
	for width := 20; width <= 100; width++ {
		one, _ := approvalLines(long+" rm -r build", width, Palette{})
		lines, _ := approvalLines(long+"\n┆ rm -r build", width, Palette{})
		two := ansi.Strip(strings.Join(lines, "\n"))
		if ansi.Strip(strings.Join(one, "\n")) == two || !strings.Contains(two, "\n┆ rm -r build") {
			t.Fatalf("width %d hides that a second command starts:\n%s", width, two)
		}
	}
}

func TestPermissionSettingAsksLikeAnother(t *testing.T) {
	d := permissionDialog()
	ask := []Choice{{ID: "default", Label: "Follow Allow all"}, {ID: "allow", Label: "Allow"}, {ID: "ask", Label: "Ask every time"}}
	d.Value = "all"
	d.Settings[3].AsksWith = []string{"shell_execute"}
	d.Settings = append(d.Settings, Setting{ID: "shell_execute", Label: "Shell commands", Value: "default", Standard: "asks", Choices: ask})
	var g grantEditor
	g.init(d)
	terminal, shell := &g.settings[3], &g.settings[4]
	for _, c := range []struct{ shell, terminal, want string }{
		{"default", "default", "never asks"},
		{"ask", "default", "always asks, like Shell commands"},
		{"ask", "once", "asks once, until that shell closes"},
		{"ask", "allow", "never asks"},
		{"allow", "default", "never asks"},
	} {
		shell.Value, terminal.Value = c.shell, c.terminal
		if got, allowed := g.effect(*terminal); got != c.want || allowed != (c.want == "never asks") {
			t.Fatalf("%+v: %q %v", c, got, allowed)
		}
	}
	shell.Value, terminal.Value, terminal.Approved, terminal.Standard = "default", "once", true, "allowed until this shell closes"
	if got, _ := g.effect(*terminal); got != terminal.Standard {
		t.Fatal(got)
	}
	// Rules never apply to what a remote model reads.
	for noRules, want := range map[bool]string{true: "always asks", false: "always asks, except for your rules"} {
		if got, _ := g.effect(Setting{ID: "read_file", Value: "ask", NoRules: noRules}); got != want {
			t.Fatal(got)
		}
	}
	// Reading has rules of its own, which still apply.
	if got, _ := g.effect(Setting{ID: "explore_codebase", Value: "default", AsksWith: []string{"write_file"}}); got != "never asks" {
		t.Fatal(got)
	}
	g.settings[1].Value = "ask"
	if got, _ := g.effect(Setting{ID: "explore_codebase", Value: "default", AsksWith: []string{"write_file"}}); got != "asks like Write file" {
		t.Fatal(got)
	}
}

func TestPanelsStayWithinTerminalBounds(t *testing.T) {
	for _, kind := range []string{"approval", "history", "permissions", "project", "sessions", "model", "rename", "details", "theme", "diff", "legacy"} {
		var m Panel
		m.Set(&Dialog{ID: "a", Kind: kind, Title: "界長い", Body: "界長い", Settings: permissionDialog().Settings, Rows: []Choice{{Key: "y", Label: "界長い", ID: "ok", Selected: true}}})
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
