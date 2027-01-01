package main

import (
	"fmt"
	"strings"
	"testing"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/x/ansi"
)

func transcriptFixture(n int) []Entry {
	var entries []Entry
	for i := range n {
		entries = append(entries, Entry{ID: fmt.Sprint("u", i), Role: "user", Body: fmt.Sprint("question ", i)},
			Entry{ID: fmt.Sprint("a", i), Role: "assistant", Body: fmt.Sprint("answer ", i)})
	}
	return entries
}

func transcriptKey(t *testing.T, tr *Transcript, key tea.KeyType) Action {
	t.Helper()
	handled, action := tr.Key(tea.KeyMsg{Type: key})
	if !handled {
		t.Fatalf("unhandled key %s", key)
	}
	return action
}

func TestTranscriptMarkdownStreamingAndLiteralText(t *testing.T) {
	var tr Transcript
	literal := "# hello **there** [bold]x[/bold] a[i]"
	entries := []Entry{
		{ID: "u", Role: "user", Body: literal, Timestamp: "11:07:08"},
		{ID: "a", Role: "assistant", Model: "demo", Thinking: "a[i] [/x]", Active: true},
		{ID: "e", Role: "error", Body: literal},
	}
	for _, chunk := range []string{"# Heading\n\n- first\n- second\n\n" + "`", "``python\na[i] = '", "[red]literal[/red]'  \n```\n", "\n**done**\n"} {
		entries[1].Body += chunk
		tr.Set(entries, "show", false)
		tr.View(80, 40, Palette{})
	}
	before := ansi.Strip(tr.View(80, 40, Palette{}))
	for _, expected := range []string{"11:07:08", "● demo", "Heading", "first", "second", "[red]literal[/red]", "a[i] [/x]", "done"} {
		if !strings.Contains(before, expected) {
			t.Fatalf("missing %q in %q", expected, before)
		}
	}
	if strings.Count(before, literal) != 2 || strings.Contains(before, "```") || strings.Contains(before, "**done**") {
		t.Fatal(before)
	}
	entries[1].Active = false
	var replay Transcript
	replay.Set(entries, "show", false)
	if after := ansi.Strip(replay.View(80, 40, Palette{})); before != after {
		t.Fatalf("replayed markdown differs: %q, %q", before, after)
	}
	entries[1].Stopped = true
	tr.Set(entries, "hide", false)
	if view := tr.View(80, 40, Palette{}); strings.Contains(view, "a[i] [/x]") || !strings.Contains(view, "Stopped") {
		t.Fatal(view)
	}
}

func TestTranscriptChangesThinkingVisibilityOnCachedReplies(t *testing.T) {
	var tr Transcript
	entries := []Entry{{ID: "a", Role: "assistant", Thinking: "detail", Body: "answer"}}
	for _, mode := range []string{"fold", "hide", "fold"} {
		tr.Set(entries, mode, false)
		view := ansi.Strip(tr.View(80, 10, Palette{}))
		if strings.Contains(view, "thought") != (mode == "fold") || strings.Contains(view, "detail") {
			t.Fatalf("unexpected %s rendering: %q", mode, view)
		}
	}
}

func TestTranscriptLateLinkDefinitionsAndTables(t *testing.T) {
	var tr Transcript
	reply := Entry{ID: "a", Role: "assistant", Active: true, Body: "[docs][site]\n\n| key | value |\n|---|---|\n| foo | bar |\n"}
	tr.Set([]Entry{reply}, "", false)
	tr.View(80, 30, Palette{})
	reply.Body += "\n[site]: https://example.com\n"
	tr.Set([]Entry{reply}, "", false)
	result := ansi.Strip(tr.View(80, 30, Palette{}))
	if !strings.Contains(result, "https://example.com") || !strings.Contains(result, "bar") {
		t.Fatal(result)
	}
}

func TestTranscriptControlSequencesAndNarrowTerminals(t *testing.T) {
	var tr Transcript
	payload := "A\x1b]52;c;payload\a\t你好 \u009b31mxx \n\n <tag>hello</tag>\n\n&#x1b;]52;c;hidden&#7;"
	tr.Set([]Entry{{ID: "u", Role: "user", Body: payload}, {ID: "a", Role: "assistant", Body: payload}, {ID: "t", Role: "tool", Title: payload, Body: payload}}, "", true)
	for _, width := range []int{100, 29, 12, 4, 1} {
		view := tr.View(width, 60, Palette{})
		if strings.Contains(view, "\x1b]") || strings.ContainsAny(view, "\a\u009b") {
			t.Fatalf("control in %q", view)
		}
		if width == 100 && strings.Count(ansi.Strip(view), "<tag>hello</tag>") < 3 {
			t.Fatal(view)
		}
		lines := strings.Split(view, "\n")
		if len(lines) != 60 {
			t.Fatalf("height %d", len(lines))
		}
		for _, line := range lines {
			if ansi.StringWidth(line) > width {
				t.Fatalf("%q exceeds %d", line, width)
			}
		}
	}
}

func TestTranscriptCodeSource(t *testing.T) {
	tests := []struct{ source, expected string }{
		{"```python\na[i] = 1  \npartial", "a[i] = 1  \npartial"},
		{"    indented()  \n    next()\n", "indented()  \nnext()\n"},
		{"- item\n\n  ```text\n  nested [bold]  \n  ```\n", "nested [bold]  \n"},
		{"````text\n```\ninside\n```\n````\n", "```\ninside\n```\n"},
	}
	for _, tt := range tests {
		b := codeBlocks(tt.source)
		if len(b) != 1 || b[0].code != tt.expected {
			t.Errorf("%q => %#v, want %q", tt.source, b, tt.expected)
		}
	}
}

func TestTranscriptCopyScopeAndPicker(t *testing.T) {
	var tr Transcript
	source := "# Hi\n\n```python\nfirst()\n```\n\n~~~text\n  [red]second[/red]  \n\n~~~\n"
	tr.Set([]Entry{{ID: "a", Role: "assistant", Body: source}}, "", false)
	tr.View(80, 20, Palette{})
	if ok, _ := tr.Key(tea.KeyMsg{Type: tea.KeyCtrlY}); ok {
		t.Fatal("intercepted editor key")
	}
	transcriptKey(t, &tr, tea.KeyTab)
	if action := transcriptKey(t, &tr, tea.KeyCtrlY); action.Kind != "copy" || action.Value != source {
		t.Fatal(action)
	}
	transcriptKey(t, &tr, tea.KeyCtrlB)
	if !tr.Capturing() || !strings.Contains(tr.View(80, 20, Palette{}), "Copy code block") {
		t.Fatal("picker missing")
	}
	transcriptKey(t, &tr, tea.KeyDown)
	if action := transcriptKey(t, &tr, tea.KeyEnter); action.Kind != "copy" || action.Value != "  [red]second[/red]  \n\n" {
		t.Fatal(action)
	}
	if tr.Capturing() || !tr.Focused() {
		t.Fatal("focus lost")
	}
	transcriptKey(t, &tr, tea.KeyCtrlB)
	if a := transcriptKey(t, &tr, tea.KeyEsc); a.Kind != "" {
		t.Fatal(a)
	}
	transcriptKey(t, &tr, tea.KeyTab)
	if tr.Focused() {
		t.Fatal("tab should leave transcript")
	}
}

func TestTranscriptScrollFollowResizeAndOutput(t *testing.T) {
	var tr Transcript
	entries := transcriptFixture(30)
	tr.Set(entries, "fold", false)
	if !strings.Contains(tr.View(80, 10, Palette{}), "answer 29") {
		t.Fatal("not at bottom")
	}
	tr.Mouse(tea.MouseMsg{Button: tea.MouseButtonWheelUp})
	top := tr.top
	if !tr.ScrolledBack() || tr.NewBelow() {
		t.Fatal("wheel did not release anchor")
	}
	tr.View(60, 12, Palette{})
	if tr.NewBelow() {
		t.Fatal("resize counted as output")
	}
	entries[59].Body += "\nmore words"
	tr.Set(entries, "fold", false)
	tr.View(60, 12, Palette{})
	if !tr.NewBelow() || top != tr.top {
		t.Fatal("new output dragged scrollback")
	}
	transcriptKey(t, &tr, tea.KeyCtrlEnd)
	if tr.NewBelow() || tr.ScrolledBack() {
		t.Fatal("follow failed")
	}
	tr.Key(tea.KeyMsg{Type: tea.KeyUp, Alt: true})
	if !strings.HasPrefix(tr.View(60, 10, Palette{}), "  › You") {
		t.Fatal("prompt jump failed")
	}
	for range 3 {
		tr.Key(tea.KeyMsg{Type: tea.KeyDown, Alt: true})
	}
	if tr.ScrolledBack() {
		t.Fatal("last prompt did not resume follow")
	}
	transcriptKey(t, &tr, tea.KeyPgUp)
	tr.View(60, 200, Palette{})
	if tr.ScrolledBack() {
		t.Fatal("resize did not resume follow")
	}
}

func TestTranscriptToolsAndCancelQueue(t *testing.T) {
	var tr Transcript
	entries := []Entry{
		{ID: "job", Role: "tool", Title: "Run cmd", Body: strings.Repeat("literal [red]\n", 200), Tail: "live tail", State: "running"},
		{ID: "bad", Role: "shell", Title: "failed", Body: "error **body**", State: "failed"},
		{ID: "q", Role: "queue", Body: "queued message"},
	}
	tr.Set(entries, "", false)
	closed := tr.View(60, 20, Palette{})
	if strings.Contains(closed, "error **body**") || !strings.Contains(closed, "live tail") {
		t.Fatal(closed)
	}
	tr.Key(tea.KeyMsg{Type: tea.KeyLeft, Alt: true})
	transcriptKey(t, &tr, tea.KeyEnter)
	if got := tr.View(60, 20, Palette{}); !strings.Contains(got, "error **body**") || strings.Contains(got, "literal [red]") {
		t.Fatal(got)
	}
	transcriptKey(t, &tr, tea.KeyEnter)
	tr.Set(entries, "", true)
	tr.View(60, 20, Palette{})
	if tr.ScrolledBack() || len(tr.lines) < 200 {
		t.Fatal("global expand failed")
	}
	transcriptKey(t, &tr, tea.KeyCtrlHome)
	tr.Set(entries, "", false)
	tr.View(60, 4, Palette{})
	if tr.top != 0 || tr.NewBelow() {
		t.Fatal("fold affected position")
	}
	transcriptKey(t, &tr, tea.KeyTab)
	if action := transcriptKey(t, &tr, tea.KeyEnter); action.Kind != "cancel-queue" || action.ID != "q" {
		t.Fatal(action)
	}
}

func TestTranscriptFindPartsNavigationReopen(t *testing.T) {
	var tr Transcript
	tr.Set([]Entry{
		{ID: "u", Role: "user", Body: "straße STRASSE"},
		{ID: "a", Role: "assistant", Thinking: "Straße", Body: "ok"},
		{ID: "t", Role: "tool", Title: "dir", Body: "STRASSE", SearchText: "strasse"},
		{ID: "n", Role: "system-note", Body: "Strasse"},
	}, "fold", false)
	tr.View(50, 5, Palette{})
	transcriptKey(t, &tr, tea.KeyCtrlF)
	tr.Key(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune("strasse")})
	if !strings.Contains(tr.View(50, 5, Palette{}), "4/4") {
		t.Fatal(tr.find.count())
	}
	transcriptKey(t, &tr, tea.KeyEnter)
	if !tr.overrides["t"] || tr.find.count() != "3/4" {
		t.Fatal(tr.find.count())
	}
	transcriptKey(t, &tr, tea.KeyF3)
	if !tr.overrides["a"] || !tr.find.current().thinking || tr.find.count() != "2/4" {
		t.Fatal(tr.find.count())
	}
	transcriptKey(t, &tr, tea.KeyF15)
	transcriptKey(t, &tr, tea.KeyCtrlJ)
	transcriptKey(t, &tr, tea.KeyCtrlJ)
	if tr.find.count() != "1/4" {
		t.Fatal(tr.find.count())
	}
	transcriptKey(t, &tr, tea.KeyEsc)
	if tr.Capturing() || !tr.overrides["a"] {
		t.Fatal("find did not release focus or folded match")
	}
	transcriptKey(t, &tr, tea.KeyCtrlF)
	tr.Key(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune("other")})
	if tr.find.input.Value() != "other" || tr.find.count() != "no matches" {
		t.Fatal(tr.find.input.Value(), tr.find.count())
	}
}

func TestTranscriptPagingDuringFind(t *testing.T) {
	var tr Transcript
	tr.Set(transcriptFixture(20), "fold", false)
	tr.View(60, 10, Palette{})
	transcriptKey(t, &tr, tea.KeyCtrlF)
	tr.View(60, 10, Palette{})
	bottom := tr.top
	transcriptKey(t, &tr, tea.KeyPgUp)
	if tr.top != bottom-8 {
		t.Fatal("page up should account for the find bar")
	}
	transcriptKey(t, &tr, tea.KeyPgDown)
	if tr.top != bottom {
		t.Fatal("page down did not return to the bottom")
	}
	transcriptKey(t, &tr, tea.KeyPgUp)
	if a := transcriptKey(t, &tr, tea.KeyCtrlEnd); a.tip != "follow" || tr.top != bottom || !tr.find.open {
		t.Fatal("follow should keep the find bar open")
	}
}

func TestTextSelectionSilentCopy(t *testing.T) {
	var s TextSelection
	lines := []string{"\x1b[34mfirst 你好 world\x1b[0m", "line two"}
	click := func(x, y int, action tea.MouseAction) Action {
		return s.Mouse(tea.MouseMsg{Button: tea.MouseButtonLeft, X: x, Y: y, Action: action}, lines)
	}
	for _, expected := range []string{"", "你好", "first 你好 world"} {
		click(8, 0, tea.MouseActionPress)
		a := click(8, 0, tea.MouseActionRelease)
		if a.Value != expected || a.ID != "" {
			t.Fatalf("want %q got %v", expected, a)
		}
	}
	click(0, 0, tea.MouseActionPress)
	if !s.Dragging() {
		t.Fatal("not dragging")
	}
	click(4, 1, tea.MouseActionMotion)
	if a := click(4, 1, tea.MouseActionRelease); a.Value != "first 你好 world\nline" {
		t.Fatalf("got %q", a.Value)
	}
}

func TestTranscriptDragStopsAtViewportBoundary(t *testing.T) {
	var tr Transcript
	tr.Set(transcriptFixture(10), "fold", false)
	tr.View(60, 5, Palette{})
	transcriptKey(t, &tr, tea.KeyCtrlHome)
	tr.Mouse(tea.MouseMsg{Button: tea.MouseButtonLeft, X: 2, Y: 1})
	a := tr.Mouse(tea.MouseMsg{Action: tea.MouseActionRelease, X: 4, Y: 10})
	if !strings.HasPrefix(a.Value, "question 0") || !strings.HasSuffix(a.Value, "answer 0") || strings.Contains(a.Value, "question 1") {
		t.Fatalf("copied off-screen text: %q", a.Value)
	}
}

func TestTranscriptToolTimeAndOutcomeRemainVisible(t *testing.T) {
	var tr Transcript
	entries := append(transcriptFixture(2), Entry{ID: "last", Role: "tool", Title: "Run " + strings.Repeat("x", 100) + " · running 2s", State: "running", Body: "2s"})
	tr.Set(entries, "fold", false)
	if s := tr.View(28, 4, Palette{}); !strings.Contains(s, "running 2s") {
		t.Fatal(s)
	}
	transcriptKey(t, &tr, tea.KeyCtrlHome)
	entries[len(entries)-1].Body = "3s"
	tr.Set(entries, "fold", false)
	if tr.NewBelow() {
		t.Fatal("timer tick counted as output")
	}
	entries[len(entries)-1].Tail = "now working"
	tr.Set(entries, "fold", false)
	if !tr.NewBelow() {
		t.Fatal("missed live output")
	}
}

func TestTranscriptViewPreviewPreservesCacheAndReflowsOnRelease(t *testing.T) {
	m := &client{width: 140, height: 30}
	f := chatFrame()
	f.ShowPane = true
	longLine := "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau upsilon"
	f.Entries = []Entry{
		{ID: "u1", Role: "user", Body: "explain"},
		{ID: "a1", Role: "assistant", Model: "bench", Body: longLine},
	}
	m.apply(f)
	m.View()

	initialWidth := m.transcript.width
	if initialWidth != 140-paneWidth {
		t.Fatalf("initial transcript width = %d, want %d", initialWidth, 140-paneWidth)
	}
	cachedLines := m.transcript.cache["a1"].lines

	// Grab the side-pane divider and drag 26 columns left.
	m.Update(tea.MouseMsg{Button: tea.MouseButtonLeft, X: initialWidth, Y: 5, Action: tea.MouseActionPress})
	if !m.resizing {
		t.Fatal("expected resizing to start on border press")
	}
	for x := initialWidth - 1; x >= initialWidth-26; x-- {
		m.Update(tea.MouseMsg{Button: tea.MouseButtonLeft, X: x, Y: 5, Action: tea.MouseActionMotion})
		view := m.View()
		rows := strings.Split(view, "\n")
		if len(rows) != m.height {
			t.Fatalf("drag x=%d height = %d, want %d", x, len(rows), m.height)
		}
		for _, row := range rows {
			if w := ansi.StringWidth(row); w > m.width {
				t.Fatalf("drag x=%d row overflow %d > %d", x, w, m.width)
			}
		}
		// Cache and layout width stay untouched during live drag.
		if m.transcript.width != initialWidth {
			t.Fatalf("drag x=%d reflowed transcript width to %d", x, m.transcript.width)
		}
		if len(m.transcript.cache["a1"].lines) != len(cachedLines) {
			t.Fatalf("drag x=%d invalidated cached lines", x)
		}
	}

	// Streaming updates still apply during drag without reflowing earlier entries.
	f.Entries = append(f.Entries, Entry{ID: "a2", Role: "assistant", Model: "bench", Body: "live token", Active: true})
	m.apply(f)
	if !strings.Contains(ansi.Strip(m.View()), "live token") {
		t.Fatal("live update missing during drag preview")
	}
	if m.transcript.width != initialWidth {
		t.Fatalf("live update during drag reflowed width to %d", m.transcript.width)
	}

	// Releasing finishes the drag and reflows once to the final width.
	finalX := initialWidth - 26
	m.Update(tea.MouseMsg{Button: tea.MouseButtonLeft, X: finalX, Y: 5, Action: tea.MouseActionRelease})
	if m.resizing {
		t.Fatal("resizing did not clear on release")
	}
	released := ansi.Strip(m.View())
	if m.transcript.width != finalX {
		t.Fatalf("released transcript width = %d, want %d", m.transcript.width, finalX)
	}
	if !strings.Contains(released, "upsilon") {
		t.Fatalf("expected wrapped tail after release reflow:\n%s", released)
	}

	// Window resize or hiding the pane cancels an in-progress drag.
	m.Update(tea.MouseMsg{Button: tea.MouseButtonLeft, X: finalX, Y: 5, Action: tea.MouseActionPress})
	if !m.resizing {
		t.Fatal("expected resizing to restart")
	}
	m.Update(tea.WindowSizeMsg{Width: 130, Height: 30})
	if m.resizing {
		t.Fatal("WindowSizeMsg did not cancel resizing")
	}
	m.View()
	m.Update(tea.MouseMsg{Button: tea.MouseButtonLeft, X: m.width - m.currentPaneCols(), Y: 5, Action: tea.MouseActionPress})
	if !m.resizing {
		t.Fatal("expected resizing before hiding pane")
	}
	f.ShowPane = false
	m.apply(f)
	if m.resizing {
		t.Fatal("hiding pane did not cancel resizing")
	}
}

func BenchmarkTranscriptGrowingReply(b *testing.B) {
	block := "Example uses **one** change.\n\n```python\ndef increment(value):\n    return value + 1\n```\n\n"
	entries := transcriptFixture(30)
	entries[len(entries)-1].Active = true
	var tr Transcript
	for i := range b.N {
		entries[len(entries)-1].Body = strings.Repeat(block, 36) + fmt.Sprint(i)
		tr.Set(entries, "fold", false)
		tr.View(100, 30, Palette{})
	}
}
