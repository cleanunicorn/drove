package main

import (
	"strings"
	"testing"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"
	"github.com/charmbracelet/x/ansi"
	"github.com/muesli/termenv"
)

func codeClick(t *testing.T, m *client, label, button string) Action {
	t.Helper()
	view := ansi.Strip(m.View())
	for y, line := range strings.Split(view, "\n") {
		if x := strings.Index(line, button); x >= 0 && strings.Contains(line, label) {
			msg := tea.MouseMsg{Button: tea.MouseButtonLeft, X: ansi.StringWidth(line[:x]), Y: y}
			press := m.mouse(msg)
			msg.Action = tea.MouseActionRelease
			release := m.mouse(msg)
			if press.Kind != "" {
				return press
			}
			return release
		}
	}
	t.Fatalf("no %s control for %s in %q", button, label, view)
	return Action{}
}

func TestTranscriptCodeControlsDuringStream(t *testing.T) {
	m := &client{width: 133, height: 35}
	f := chatFrame()
	f.ShowPane = true
	f.Entries[1].Active = true
	f.Entries[1].Body = "- item\n\n  ~~~go\n  first()\n  ~~~\n\n> ~~~sh\n> second\n> ~~~\n\n~~~日本語\r\n\tthird  \r\n"
	m.apply(f)
	if a := codeClick(t, m, "go", "Copy"); a.Kind != "copy" || a.ID != "code" || a.Value != "first()\n" {
		t.Fatalf("nested list clipboard %#v", a)
	}
	if a := codeClick(t, m, "sh", "Copy"); a.Value != "second\n" {
		t.Fatalf("nested quote clipboard %#v", a)
	}
	const want = "\tthird  \r\npartial"
	f.Entries[1].Body += "partial"
	m.apply(f)
	if a := codeClick(t, m, "日本語", "Copy"); a.Value != want {
		t.Fatalf("unclosed clipboard %#v", a)
	}
	codeClick(t, m, "日本語", "Expand")
	if !m.transcript.ViewingCode() || !m.transcript.Capturing() {
		t.Fatal("viewer did not open")
	}
	if view := ansi.Strip(m.View()); !strings.HasPrefix(view, "日本語") || strings.Contains(view, "Trial") {
		t.Fatalf("viewer should fill the screen: %q", view)
	}
	f.Entries[1].Body += " done\n~~~\n"
	m.apply(f)
	if a := codeClick(t, m, "日本語", "Copy"); a.Value != want {
		t.Fatalf("stream modified the snapshot: %#v", a)
	}
	codeClick(t, m, "日本語", "Back")
	if m.transcript.Capturing() || !strings.Contains(ansi.Strip(m.View()), "partial done") {
		t.Fatal("stream did not continue under the code viewer")
	}
}

func TestTranscriptOpenCodeScopeAndPicker(t *testing.T) {
	var tr Transcript
	items := transcriptFixture(3)
	tr.Set(items, "", false)
	if a := tr.OpenCode(); a.Kind != "toast" || tr.Capturing() {
		t.Fatalf("empty code menu %#v", a)
	}
	items[0].Body = "    earlier\n"
	items[3].Body = "~~~go\none\n~~~\n\n~~~js\ntwo\n~~~"
	tr.Set(items, "", false)
	tr.View(60, 25, Palette{})
	transcriptKey(t, &tr, tea.KeyTab)
	tr.OpenCode()
	if a := transcriptKey(t, &tr, tea.KeyCtrlY); a.Value != "earlier\n" {
		t.Fatalf("ignored focused message: %#v", a)
	}
	transcriptKey(t, &tr, tea.KeyEsc)
	transcriptKey(t, &tr, tea.KeyTab)
	if a := transcriptKey(t, &tr, tea.KeyCtrlB); a.Kind != "toast" {
		t.Fatal("Ctrl+B should remain local to the focused message")
	}
	tr.OpenCode()
	if !strings.Contains(tr.View(60, 25, Palette{}), "v expand") {
		t.Fatal("missing picker hint")
	}
	transcriptKey(t, &tr, tea.KeyDown)
	tr.Key(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune("v")})
	if !tr.ViewingCode() || !strings.Contains(tr.View(60, 25, Palette{}), "two") {
		t.Fatal("picker did not expand the selected block")
	}
	if _, a := tr.Key(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune("c"), Paste: true}); a.Kind != "" {
		t.Fatal("paste triggered copy")
	}
	transcriptKey(t, &tr, tea.KeyEsc)
	if tr.ViewingCode() || !tr.Capturing() || transcriptKey(t, &tr, tea.KeyEnter).Value != "two\n" {
		t.Fatal("Esc should return to the same picker row")
	}
}

func TestTranscriptCodeSearchAndPointer(t *testing.T) {
	m := &client{width: 75, height: 24}
	f := chatFrame()
	f.Entries[1].Body = "~~~go\none\n~~~\n\n~~~js\ntwo\n~~~"
	m.apply(f)
	m.View()
	m.transcript.OpenCode()
	codeClick(t, m, "js", "Expand")
	if !m.transcript.ViewingCode() || !strings.Contains(m.View(), "two") {
		t.Fatal("picker mouse action expanded the wrong block")
	}
	codeClick(t, m, "js", "Back")
	if a := codeClick(t, m, "go", "Copy"); a.Value != "one\n" {
		t.Fatalf("picker copy %#v", a)
	}
	m.key(tea.KeyMsg{Type: tea.KeyCtrlF})
	m.key(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune("two")})
	codeClick(t, m, "js", "Expand")
	m.key(tea.KeyMsg{Type: tea.KeyEsc})
	if !m.transcript.find.open || m.transcript.find.count() != "1/1" {
		t.Fatal("the viewer lost the underlying search")
	}
}

func TestTranscriptCodeViewport(t *testing.T) {
	var tr Transcript
	const code = "abcdefghijklmnopqrstuvwxyz\nsecond\nthird\nfourth\nfifth\nsixth\nseventh\neighth\n"
	tr.Set([]Entry{{ID: "a", Role: "assistant", Body: "~~~\n" + code + "~~~"}}, "", false)
	tr.OpenCode()
	view := func() string { return ansi.Strip(tr.View(20, 6, Palette{})) }
	key := func(letter string) Action {
		_, a := tr.Key(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune(letter)})
		return a
	}
	if !strings.Contains(view(), "1  abc") || strings.Contains(view(), "uvwxyz") {
		t.Fatal(view())
	}
	transcriptKey(t, &tr, tea.KeyRight)
	if !strings.Contains(view(), "1  efg") {
		t.Fatal("pan should preserve line numbers", view())
	}
	key("w")
	if !strings.Contains(view(), "uvwxyz") || !strings.Contains(view(), "2  second") {
		t.Fatal("wrapped rows changed numbering", view())
	}
	key("n")
	if strings.Contains(view(), "2  second") {
		t.Fatal("line numbers still visible", view())
	}
	transcriptKey(t, &tr, tea.KeyPgDown)
	if strings.Contains(view(), "abc") {
		t.Fatal("page down did not scroll", view())
	}
	transcriptKey(t, &tr, tea.KeyHome)
	tr.Mouse(tea.MouseMsg{Button: tea.MouseButtonWheelDown})
	if strings.Contains(view(), "abc") {
		t.Fatal("mouse wheel did not scroll", view())
	}
	transcriptKey(t, &tr, tea.KeyEnd)
	if !strings.Contains(view(), "eighth") || key("c").Value != code {
		t.Fatal("end or source copy failed", view())
	}
	tr.Mouse(tea.MouseMsg{Button: tea.MouseButtonLeft, X: 0, Y: 1})
	if a := tr.Mouse(tea.MouseMsg{Action: tea.MouseActionRelease, X: 3, Y: 1}); a.Value != "fif" || a.ID != "" {
		t.Fatalf("selection included controls or gutter: %#v", a)
	}
	tr.Blur()
	if tr.Capturing() || tr.ViewingCode() {
		t.Fatal("blur kept viewer open")
	}
}

func TestTranscriptCodeThemeAndBounds(t *testing.T) {
	defer lipgloss.SetColorProfile(lipgloss.ColorProfile())
	for _, profile := range []termenv.Profile{termenv.TrueColor, termenv.ANSI256, termenv.Ascii} {
		lipgloss.SetColorProfile(profile)
		var tr Transcript
		tr.Set([]Entry{{ID: "a", Role: "assistant", Body: "~~~python\ndef total():\n\t# count jobs\n\treturn 42\n~~~"}}, "", false)
		tr.OpenCode()
		var previous string
		for _, p := range []Palette{{Background: "#11141a", Text: "#e3e7ed", Dark: true}, {Background: "#e0e0e0", Text: "#1f1f1f"}} {
			rows := strings.Split(tr.View(60, 8, p), "\n")
			if len(rows) != 8 || !strings.Contains(ansi.Strip(rows[3]), "return 42") || strings.TrimSpace(ansi.Strip(rows[4])) != "" {
				t.Fatalf("extra numbered row or wrong line count: %q", rows)
			}
			if previous != "" && profile != termenv.Ascii && previous == rows[1] {
				t.Error("theme switch did not recolor the viewer")
			}
			previous = rows[1]
		}
		tr.Blur()
		tr.Set([]Entry{{ID: "b", Role: "assistant", Body: "~~~名\n\x1b]52;c;NO\a\t你好 \u009b\n\n~~~"}}, "", false)
		tr.OpenCode()
		for _, size := range [][2]int{{60, 8}, {14, 5}, {4, 3}, {2, 2}, {1, 1}} {
			width, height := size[0], size[1]
			result := tr.View(width, height, Palette{})
			if strings.ContainsAny(result, "\x00\a\u009b") || strings.Contains(result, "\x1b]") {
				t.Fatalf("viewer emitted a control: %q", result)
			}
			rows := strings.Split(result, "\n")
			if len(rows) != height {
				t.Fatalf("expected %d rows: %q", height, result)
			}
			for _, row := range rows {
				if ansi.StringWidth(row) > width {
					t.Fatalf("width %d overflow: %q", width, row)
				}
			}
		}
	}
}
