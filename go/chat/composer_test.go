package main

import (
	"slices"
	"strings"
	"testing"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/x/ansi"
)

var testCommands = []Command{
	{Name: "/help", Description: "Show commands", Aliases: []string{"/h"}},
	{Name: "/sessions", Description: "Choose chat", Aliases: []string{"/resume", "/history"}},
	{Name: "/clear", Aliases: []string{"/reset"}, Confirm: true},
	{Name: "/rename", Description: "/rename NAME — Name this conversation", Aliases: []string{"/name"}, NeedsArg: true},
	{Name: "/model", Aliases: []string{"/m"}},
	{Name: "/mod", Description: "command: Apply [x]"},
	{Name: "/review", NeedsArg: true},
}

func typeDraft(c *Composer, value string) Action {
	_, a := c.Key(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune(value)}, false)
	return a
}

func composerKey(c *Composer, k tea.KeyType) Action {
	_, a := c.Key(tea.KeyMsg{Type: k}, false)
	return a
}

func TestComposerCommands(t *testing.T) {
	for _, test := range []struct {
		in               string
		key              tea.KeyType
		draft, submitted string
	}{
		{"/he", tea.KeyEnter, "", "/help"},
		{"/cl", tea.KeyEnter, "/clear", ""},
		{"/resu", tea.KeyTab, "/sessions", ""},
		{"/RENAME", tea.KeyEnter, "", "/RENAME"},
		{"/reset", tea.KeyEnter, "", "/reset"},
		{"/ren", tea.KeyEnter, "/rename ", ""},
		{"/rev", tea.KeyEnter, "/review ", ""},
		{"/mod", tea.KeyEnter, "", "/mod"},
		{"/rename Name", tea.KeyEnter, "", "/rename Name"},
		{"//clear", tea.KeyEnter, "", "//clear"},
		{"\\!command", tea.KeyEnter, "", "\\!command"},
		{"!!cmd", tea.KeyEnter, "", "!!cmd"},
	} {
		var c Composer
		c.Configure(testCommands, nil)
		typeDraft(&c, test.in)
		a := composerKey(&c, test.key)
		if a.Value != test.submitted || c.Text() != test.draft || c.Completing() || (a.Kind == "submit") != (test.submitted != "") {
			t.Errorf("%s: draft %q, action %+v", test.in, c.Text(), a)
		}
	}
}

func TestComposerCommandMenu(t *testing.T) {
	var c Composer
	cmds := append(slices.Clone(testCommands), Command{Name: "/resume"})
	c.Configure(cmds, nil)
	typeDraft(&c, "/re")
	var labels []string
	for _, item := range c.items {
		labels = append(labels, item.Name)
	}
	if !slices.Equal(labels, []string{"/rename", "/review", "/resume", "/clear"}) {
		t.Fatal(labels)
	}
	composerKey(&c, tea.KeyDown)
	c.Configure(cmds, nil) // receiving unmodified state shouldn't reset the highlighted option
	if c.highlight != 1 {
		t.Fatal(c.highlight)
	}
	v := ansi.Strip(c.View(70, 7, false, Palette{}))
	if !strings.Contains(v, "/reset ·") || !strings.Contains(v, "/rename NAME") || !strings.Contains(c.Hint(), "Tab") {
		t.Fatal(v)
	}
	c.Click(1, 3)
	if c.Text() != "/clear" || c.Completing() {
		t.Fatal(c.Text())
	}
	if a := composerKey(&c, tea.KeyEnter); a.Value != "/clear" {
		t.Fatal(a)
	}
	c.SetText("/rename")
	if c.Completing() {
		t.Fatal("restoring a rejected submission reopened the menu")
	}
}

func TestComposerMention(t *testing.T) {
	var c Composer
	c.SetText("explain  please")
	c.View(60, 7, false, Palette{})
	c.Click(10, 0)
	if a := typeDraft(&c, "@"); a.Kind != "files" {
		t.Fatal(a)
	}
	c.SetFiles([]string{"README.md", "docs/cli.md", "src/drove/tui/app.py", "tests/test_tui.py", "a[b].py"})
	if a := typeDraft(&c, "tui"); a.Kind != "" || len(c.items) != 2 || c.items[0].Name != "tests/test_tui.py" {
		t.Fatal(c.items, a)
	}
	composerKey(&c, tea.KeyDown)
	if a := composerKey(&c, tea.KeyEnter); a.Kind != "" || c.Text() != "explain src/drove/tui/app.py  please" {
		t.Fatal(a, c.Text())
	}
	c.SetText("")
	if a := typeDraft(&c, "mail@example"); a.Kind != "" || c.Completing() {
		t.Fatal(a)
	}
	typeDraft(&c, " @a[b")
	if !strings.Contains(ansi.Strip(c.View(60, 7, false, Palette{})), "a[b].py") {
		t.Fatal(c.items)
	}
	composerKey(&c, tea.KeyEsc)
	c.SetFiles([]string{"a[b].py"})
	if c.Completing() {
		t.Fatal("late listing reopened menu after Escape")
	}
	if a := composerKey(&c, tea.KeyEnter); a.Value != "mail@example @a[b" {
		t.Fatal(a)
	}
}

func TestShellPathCompletionAfterQuotedArguments(t *testing.T) {
	var c Composer
	c.SetFiles([]string{"first's $file", "second path"})
	typeDraft(&c, "!diff @first")
	composerKey(&c, tea.KeyTab)
	typeDraft(&c, "@second")
	composerKey(&c, tea.KeyEnter)
	if got, want := c.Text(), `!diff 'first'\''s $file' 'second path' `; got != want {
		t.Fatalf("got %q, want %q", got, want)
	}
	for _, prefix := range []string{`!cat "a b" `, `!!cat a\ b `, `!cat '\' `, `!cat a\\ `} {
		c.SetText(prefix)
		if a := c.insertPath("next file"); a.Kind != "" || c.Text() != prefix+"'next file' " {
			t.Errorf("could not insert after %q: %v", prefix, a)
		}
	}
}

func TestShellPathCompletionGuards(t *testing.T) {
	for _, prefix := range []string{`!cat "open `, `!!cat 'open `, `!cat trailing\`, `!cat \"'open `, "!cat `echo ", `!cat $(echo `, `!cat <<END`, "!echo # '\ncat '"} {
		var c Composer
		c.SetText(prefix)
		if a := c.insertPath("file name"); a.Kind != "toast" || c.Text() != prefix {
			t.Errorf("inserted into unsafe shell context %q: %v", prefix, a)
		}
	}
}

func TestComposerRecall(t *testing.T) {
	var c Composer
	c.Configure(nil, []string{"old", "one\ntwo\nthree"})
	c.SetText("saved\ndraft")
	for _, step := range []struct {
		key    tea.KeyType
		text   string
		cursor int
	}{
		{tea.KeyUp, "saved\ndraft", 5},
		{tea.KeyUp, "one\ntwo\nthree", 3},
		{tea.KeyUp, "old", 3},
		{tea.KeyDown, "one\ntwo\nthree", 13},
		{tea.KeyDown, "saved\ndraft", 11},
	} {
		composerKey(&c, step.key)
		if c.Text() != step.text || c.cursor != step.cursor {
			t.Fatalf("got %q at %d, want %q at %d", c.Text(), c.cursor, step.text, step.cursor)
		}
	}
	c.SetText("")
	if _, a := c.Key(tea.KeyMsg{Type: tea.KeyUp}, true); a.Kind != "takeback" {
		t.Fatal(a)
	}
	composerKey(&c, tea.KeyUp)
	composerKey(&c, tea.KeyUp)
	typeDraft(&c, "!")
	composerKey(&c, tea.KeyUp)
	for range 3 {
		composerKey(&c, tea.KeyDown)
	}
	if c.Text() != "old!" {
		t.Fatal(c.Text())
	}
	c.SetText("123456789")
	c.View(7, 3, false, Palette{})
	composerKey(&c, tea.KeyUp)
	if c.Text() != "123456789" || c.cursor != 5 {
		t.Fatal("Up didn't move within a soft-wrapped draft", c.cursor)
	}
	if a := composerKey(&c, tea.KeyCtrlR); a.Kind != "history" {
		t.Fatal(a)
	}
}

func TestComposerEditing(t *testing.T) {
	var c Composer
	typeDraft(&c, "e\u0301👩‍💻")
	composerKey(&c, tea.KeyBackspace)
	if c.Text() != "e\u0301" {
		t.Fatal(c.Text())
	}
	composerKey(&c, tea.KeyShiftLeft)
	if a := composerKey(&c, tea.KeyCtrlX); a.Value != "e\u0301" || c.Text() != "" {
		t.Fatal(a, c.Text())
	}
	composerKey(&c, tea.KeyCtrlZ)
	if c.Text() != "e\u0301" {
		t.Fatal("undo")
	}
	composerKey(&c, tea.KeyCtrlY)
	if c.Text() != "" {
		t.Fatal("redo")
	}
	c.Insert("go")
	for _, key := range []tea.KeyMsg{{Type: tea.KeyCtrlJ}, {Type: tea.KeyEnter, Alt: true}, {Type: tea.KeyRunes, Runes: []rune{'\n'}}} {
		if _, a := c.Key(key, false); a.Kind != "newline" {
			t.Fatal(a)
		}
	}
	if c.Text() != "go\n\n\n" {
		t.Fatal(c.Text())
	}
	c.SetText("")
	if a := composerKey(&c, tea.KeyEnter); a.Kind != "" {
		t.Fatal(a)
	}
	c.HasImages = true
	if a := composerKey(&c, tea.KeyEnter); a.Kind != "submit" {
		t.Fatal(a)
	}
}

func TestComposerPaste(t *testing.T) {
	var c Composer
	drop := "'one two.jpg' 'three.GIF' "
	if _, a := c.Key(tea.KeyMsg{Type: tea.KeyRunes, Paste: true, Runes: []rune(drop)}, false); a.Kind != "paste" || a.Value != drop || c.Text() != "" {
		t.Fatal(a)
	}
	// Pasting either ordinary text or an escape sequence must never execute a shortcut.
	value := "!hello\r\nworld\x1b[2J"
	if _, a := c.Key(tea.KeyMsg{Type: tea.KeyRunes, Paste: true, Runes: []rune(value)}, false); a.Kind != "" || c.Text() != "!hello\nworld[2J" {
		t.Fatal(a, c.Text())
	}
}

func TestComposerLayout(t *testing.T) {
	var c Composer
	c.Configure(testCommands, nil)
	for _, text := range []string{"", "/re", "界界\t🫶🏽\n" + strings.Repeat("long", 200)} {
		c.SetText("")
		typeDraft(&c, text)
		for _, w := range []int{1, 2, 4, 10, 30, 80, 240} {
			for h := 1; h <= 8; h++ {
				v := c.View(w, h, true, Palette{})
				lines := strings.Split(v, "\n")
				if len(lines) > h {
					t.Fatalf("%dx%d: %q", w, h, v)
				}
				for _, line := range lines {
					if ansi.StringWidth(line) > w {
						t.Fatalf("%dx%d: %q", w, h, line)
					}
				}
			}
		}
	}
	c.SetText("")
	for _, key := range []tea.KeyMsg{{Type: tea.KeyEsc}, {Type: tea.KeyTab}, {Type: tea.KeyLeft, Alt: true}, {Type: tea.KeyCtrlF}, {Type: tea.KeyCtrlQ}, {Type: tea.KeyF1}, {Type: tea.KeyCtrlEnd}} {
		if handled, _ := c.Key(key, false); handled {
			t.Fatal(key)
		}
	}
}

func TestComposerSelectionAndWords(t *testing.T) {
	var c Composer
	c.SetText("first\nsecond third")
	composerKey(&c, tea.KeyCtrlLeft)
	composerKey(&c, tea.KeyCtrlU)
	if c.Text() != "first\nthird" {
		t.Fatal(c.Text())
	}
	composerKey(&c, tea.KeyCtrlShiftRight)
	c.Insert("again")
	composerKey(&c, tea.KeyShiftHome)
	if a := composerKey(&c, tea.KeyCtrlX); a.Value != "again" {
		t.Fatal(a)
	}
	composerKey(&c, tea.KeyUp)
	composerKey(&c, tea.KeyEnd)
	composerKey(&c, tea.KeyCtrlK)
	if c.Text() != "first" {
		t.Fatal(c.Text())
	}
	c.View(20, 4, false, Palette{})
	c.Click(3, 0)
	c.Drag(6, 0)
	c.Insert("a")
	if c.Text() != "fat" {
		t.Fatal(c.Text())
	}
	composerKey(&c, tea.KeyHome)
	composerKey(&c, tea.KeyShiftRight)
	composerKey(&c, tea.KeyDelete)
	if c.Text() != "at" {
		t.Fatal(c.Text())
	}
	composerKey(&c, tea.KeyCtrlE)
	composerKey(&c, tea.KeyCtrlW)
	if c.Text() != "" {
		t.Fatal(c.Text())
	}
}
