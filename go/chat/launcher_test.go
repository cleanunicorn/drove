package main

import (
	"strings"
	"testing"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/x/ansi"
)

func launch(m *client, query string) {
	m.Update(tea.KeyMsg{Type: tea.KeyCtrlP})
	choose(m, query)
}

func choose(m *client, query string) {
	if query != "" {
		m.Update(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune(query)})
	}
	m.Update(tea.KeyMsg{Type: tea.KeyEnter})
}

func TestPaletteFramesAndCommands(t *testing.T) {
	m, out := editorClient()
	f := chatFrame()
	f.Commands = []Command{{Name: "/theme"}, {Name: "/sessions", Aliases: []string{"/resume"}}, {Name: "/clear", Confirm: true}, {Name: "/custom", NeedsArg: true}}
	m.apply(f)
	m.composer.SetText("follow up")
	m.Update(tea.KeyMsg{Type: tea.KeyCtrlP})
	m.Update(pasteText("othr"))
	m.apply(chatFrame()) // Stream frames don't repeat Commands.
	m.Update(tea.KeyMsg{Type: tea.KeyCtrlU})
	choose(m, "/resume")
	if a := readAction(t, out, "command"); a.Value != "/sessions" || m.composer.Text() != "follow up" {
		t.Fatal(a, m.composer.Text())
	}
	launch(m, "/clear")
	if m.composer.Text() != "follow up" || out.Len() != 0 {
		t.Fatal("command displaced draft")
	}
	m.composer.SetText("")
	launch(m, "/clear")
	if m.composer.Text() != "/clear" || out.Len() != 0 {
		t.Fatal("executed a confirmed command")
	}
	m.composer.SetText("")
	launch(m, "/custom")
	if m.composer.Text() != "/custom " || out.Len() != 0 {
		t.Fatal("custom command bypassed composition")
	}
}

func TestPaletteApprovalPreemptsMenu(t *testing.T) {
	m, out := editorClient()
	m.Update(tea.KeyMsg{Type: tea.KeyCtrlP})
	m.Update(pasteText("settin"))
	f := chatFrame()
	f.Dialog = &Dialog{Kind: "approval", ID: "request", Title: "Review", Inline: true, Rows: []Choice{{ID: "all", Key: "g", Label: "Allow all"}}}
	m.apply(f)
	m.Update(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune("g")})
	if !m.reviewRequired || m.menu.current() != nil || out.Len() != 0 || m.composer.Text() != "g" {
		t.Fatal("palette input reached the grant")
	}
	m.Update(clockNotice("Timer finished"))
	if view := ansi.Strip(m.View()); !strings.Contains(view, "Timer finished") || !strings.Contains(view, "Tab to review") {
		t.Fatal(view)
	}
	m.Update(tea.KeyMsg{Type: tea.KeyEsc})
	if a := readAction(t, out, "answer"); a.Value != "" {
		t.Fatal(a)
	}
}

func TestOutlineAndMessageActions(t *testing.T) {
	m, out := editorClient()
	f := chatFrame()
	f.Entries[0].Body = "/new"
	f.Entries = append(f.Entries, Entry{ID: "c", Role: "tool", State: "failed", Title: "Test build"}, Entry{ID: "d", Role: "assistant", Body: strings.Repeat("long\n", 45)})
	m.apply(f)
	m.View()
	launch(m, "outln")
	choose(m, "failed")
	if m.transcript.focus.id != "c" || !strings.Contains(ansi.Strip(m.View()), "Test build") {
		t.Fatal(m.transcript.focus)
	}
	launch(m, "message actions")
	choose(m, "/new")
	choose(m, "bookmark")
	launch(m, "outline")
	choose(m, "bookmark")
	if m.transcript.focus.id != "a" {
		t.Fatal("lost bookmark")
	}
	launch(m, "message actions")
	choose(m, "/new")
	choose(m, "edit")
	if m.composer.Text() != "//new" || out.Len() != 0 {
		t.Fatal("unsafe message edit", m.composer.Text(), out)
	}
	if literalDraft(" \t!demo ") != "\\!demo" {
		t.Fatal("shell prefix was not escaped")
	}
	launch(m, "outline")
	f.Events = []Action{{Kind: "reset"}}
	m.apply(f)
	if m.menu.current() != nil || len(m.bookmarks) != 0 {
		t.Fatal("state persisted across reset")
	}
}

func TestPaletteFilesAndCheckpoints(t *testing.T) {
	m, out := editorClient()
	m.composer.SetText("review @pa")
	launch(m, "workspace")
	readAction(t, out, "files")
	m.Update(pasteText("p/go"))
	f := chatFrame()
	f.Events = []Action{{Kind: "files", Values: []string{"doc.md", "app/go.go"}}}
	m.apply(f)
	choose(m, "")
	if m.composer.Text() != "review app/go.go " {
		t.Fatal(m.composer.Text())
	}
	m.composer.SetText("")
	launch(m, "checkpoints")
	readAction(t, out, "checkpoints")
	f.Events = []Action{{Kind: "checkpoints", Values: []string{"Chat only · latest", "Files + chat · previous"}}}
	m.apply(f)
	choose(m, "previous")
	if m.composer.Text() != "/undo 2" || out.Len() != 0 {
		t.Fatal("rewind should need explicit submission")
	}
	m.composer.SetText("")
	launch(m, "checkpoints")
	readAction(t, out, "checkpoints")
	m.apply(f)
	f.Busy = true
	m.apply(f)
	if m.menu.current() != nil {
		t.Fatal("stale relative rewind targets")
	}
	f.Pane.Queued = 1
	m.apply(f)
	launch(m, "checkpoints")
	m.apply(f)
	if strings.Contains(ansi.Strip(m.View()), "previous") || out.Len() != 0 {
		t.Fatal("offered a queued rewind")
	}
}

func TestLiteralWorkspaceNames(t *testing.T) {
	for _, draft := range []string{"", " ", " \n"} {
		var c Composer
		c.SetText(draft)
		c.insertPath("!pwd")
		if sent := composerKey(&c, tea.KeyEnter); sent.Value != "./!pwd" {
			t.Fatal(sent)
		}
		c.SetFiles([]string{"!pwd"})
		c.SetText(draft)
		typeDraft(&c, "@")
		composerKey(&c, tea.KeyTab)
		if sent := composerKey(&c, tea.KeyEnter); sent.Value != "./!pwd" {
			t.Fatal(sent)
		}
	}
	var c Composer
	c.SetText("!cat ")
	c.insertPath("two words; $var")
	if c.Text() != "!cat 'two words; $var' " {
		t.Fatal(c.Text())
	}
}

func TestPaletteClocksAndDashboard(t *testing.T) {
	m, out := editorClient()
	launch(m, "timer")
	choose(m, "0s")
	if m.clocks.TimerActive() || m.menu.current() == nil {
		t.Fatal("invalid duration started a timer")
	}
	m.Update(tea.KeyMsg{Type: tea.KeyCtrlU})
	choose(m, "2m30s")
	launch(m, "stopwatch")
	launch(m, "pause timer")
	if !m.clocks.TimerActive() || m.clocks.TimerRunning() || !m.clocks.StopwatchRunning() {
		t.Fatal("bad clock state")
	}
	launch(m, "dashboard")
	if view := ansi.Strip(m.View()); !strings.Contains(view, "Live inference") || !strings.Contains(view, "paused") {
		t.Fatal(view)
	}
	m.Update(tea.KeyMsg{Type: tea.KeyEsc})
	if out.Len() != 0 || m.menu.current() != nil {
		t.Fatal("Esc stopped generation")
	}
}

func TestLauncherClickResizeAndBounds(t *testing.T) {
	m, out := editorClient()
	f := chatFrame()
	f.ShowPane = true
	m.width, m.height = 140, 40
	m.apply(f)
	m.View()
	m.Update(tea.MouseMsg{Button: tea.MouseButtonLeft, X: m.width - paneWidth, Y: 4})
	m.Update(tea.MouseMsg{Button: tea.MouseButtonLeft, X: 97, Y: 4, Action: tea.MouseActionMotion})
	m.Update(tea.MouseMsg{Button: tea.MouseButtonLeft, X: 97, Y: 4, Action: tea.MouseActionRelease})
	if m.paneCols != 43 || m.resizing {
		t.Fatal("pane did not resize")
	}
	m.Update(tea.KeyMsg{Type: tea.KeyCtrlP})
	m.View()
	r := m.menu.bounds
	m.Update(tea.MouseMsg{Button: tea.MouseButtonLeft, X: r.x + 6, Y: r.y + m.menu.current().firstY})
	if m.menu.current().kind != "outline" {
		t.Fatal("wrong mouse action")
	}
	m.Update(tea.KeyMsg{Type: tea.KeyEsc})
	m.Update(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune("界")})
	for _, size := range [][2]int{{1, 1}, {5, 4}, {8, 6}, {14, 8}, {48, 24}, {120, 30}} {
		m.width, m.height = size[0], size[1]
		rows := strings.Split(m.View(), "\n")
		if len(rows) != m.height {
			t.Fatalf("height %v", size)
		}
		for _, row := range rows {
			if ansi.StringWidth(row) != m.width {
				t.Fatalf("width %v %q", size, row)
			}
		}
	}
	m.Update(tea.MouseMsg{Button: tea.MouseButtonLeft, X: 0, Y: 0})
	if out.Len() != 0 || m.menu.current() != nil {
		t.Fatal("click leaked through menu")
	}
}

func TestWorkspaceBrowseAndBack(t *testing.T) {
	m, out := editorClient()
	launch(m, "files")
	readAction(t, out, "files")
	f := chatFrame()
	f.Events = []Action{{Kind: "files", Values: []string{"docs/cli.md", "docs/help.md", "src/app.go"}}}
	m.apply(f)
	if list := ansi.Strip(m.View()); !strings.Contains(list, "docs/") || strings.Contains(list, "cli.md") {
		t.Fatal(list)
	}
	choose(m, "")
	if list := ansi.Strip(m.View()); !strings.Contains(list, "cli.md") || strings.Contains(list, "app.go") {
		t.Fatal(list)
	}
	m.Update(tea.KeyMsg{Type: tea.KeyEsc})
	m.Update(tea.KeyMsg{Type: tea.KeyDown})
	choose(m, "")
	choose(m, "")
	if m.composer.Text() != "src/app.go " || out.Len() > 0 {
		t.Fatal(m.composer.Text(), out)
	}
}

func TestParameterAndLayoutActions(t *testing.T) {
	m, out := editorClient()
	m.composer.SetText("draft")
	launch(m, "parameters")
	choose(m, "high")
	if a := readAction(t, out, "command"); a.Value != "/effort high" {
		t.Fatal(a)
	}
	launch(m, "parameters")
	choose(m, "fold")
	if a := readAction(t, out, "command"); a.Value != "/thinking fold" {
		t.Fatal(a)
	}
	launch(m, "compact layout")
	if !m.compact || m.composer.Text() != "draft" || out.Len() > 0 {
		t.Fatal("layout change interfered with the draft")
	}
}

func TestSamplingInput(t *testing.T) {
	m, out := editorClient()
	f := chatFrame()
	f.Sampling = map[string]float64{}
	m.apply(f)
	for _, tc := range []struct{ name, key, bad, good string }{
		{"temperature", "temperature", "3", "0.35"},
		{"top p", "top_p", "0", "0.95"},
	} {
		launch(m, "parameters")
		choose(m, tc.name)
		choose(m, tc.bad)
		if out.Len() != 0 || m.menu.current() == nil {
			t.Fatal("out of range value sent")
		}
		m.Update(tea.KeyMsg{Type: tea.KeyCtrlU})
		choose(m, tc.good)
		if a := readAction(t, out, "sampling"); a.Value != tc.good || a.ID != tc.key || len(a.Values) != 1 || a.Values[0] != f.Model {
			t.Fatal(a)
		}
		launch(m, "parameters")
		choose(m, tc.name)
		choose(m, "")
		if a := readAction(t, out, "sampling"); a.Value != "" || a.ID != tc.key {
			t.Fatal("default should remove the override", a)
		}
	}
}

func TestTimerNoticePreservesPaletteSelection(t *testing.T) {
	m, out := editorClient()
	m.clocks.Action("timer-start", "5s")
	m.Update(tea.KeyMsg{Type: tea.KeyCtrlP})
	root := m.menu.current()
	for i := range root.matches {
		if root.item(i).action.Kind == "stopwatch-start" {
			root.row = i
			break
		}
	}
	m.Update(m.clocks.finishTimer()())
	choose(m, "")
	if !m.clocks.StopwatchActive() || out.Len() > 0 {
		t.Fatal("timer expiration changed the next action")
	}
}
