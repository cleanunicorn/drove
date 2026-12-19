package main

import (
	"bytes"
	"encoding/json"
	"testing"

	tea "github.com/charmbracelet/bubbletea"
)

// Drive the editor through Update and observe the actual wire actions.
func editorClient() (*client, *bytes.Buffer) {
	var out bytes.Buffer
	m := &client{width: 90, height: 25, writer: json.NewEncoder(&out)}
	m.apply(chatFrame())
	return m, &out
}

func readAction(t *testing.T, out *bytes.Buffer, kind string) Action {
	t.Helper()
	var a Action
	line, err := out.ReadBytes('\n')
	if err != nil || json.Unmarshal(line, &a) != nil || a.Kind != kind {
		t.Fatalf("want %s, got %q", kind, line)
	}
	return a
}

func pasteText(value string) tea.KeyMsg {
	return tea.KeyMsg{Type: tea.KeyRunes, Paste: true, Runes: []rune(value)}
}

func TestPasteKeepsSelectionAndInputOrder(t *testing.T) {
	m, out := editorClient()
	m.composer.SetText("review x!")
	m.Update(tea.KeyMsg{Type: tea.KeyLeft})
	m.Update(tea.KeyMsg{Type: tea.KeyShiftLeft})
	m.Update(pasteText("missing.png"))
	check := readAction(t, out, "paste")
	m.Update(tea.KeyMsg{Type: tea.KeyRight})
	m.Update(pasteText("other.jpg"))
	m.Update(tea.KeyMsg{Type: tea.KeyEnter})
	m.Update(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune("next")})
	if out.Len() != 0 {
		t.Fatalf("actions overtook the first check: %s", out)
	}
	f := chatFrame()
	f.Events = []Action{{Kind: "paste-result", ID: check.ID, Value: check.Value}}
	m.apply(f)
	second := readAction(t, out, "paste")
	m.apply(f) // An obsolete response cannot resolve the next paste.
	if out.Len() != 0 || !m.paste.active() {
		t.Fatal("late result released the next paste")
	}
	f.Events = []Action{{Kind: "paste-result", ID: second.ID, Value: second.Value}}
	m.apply(f)
	if sent := readAction(t, out, "submit"); sent.Value != "review missing.png!other.jpg" {
		t.Fatal(sent)
	}
	if m.composer.Text() != "next" || out.Len() != 0 {
		t.Fatalf("wrong next draft %q or extra action %s", m.composer.Text(), out)
	}
}

func TestClipboardAndSendButtonWaitForPaste(t *testing.T) {
	m, out := editorClient()
	m.composer.SetText("!echo ")
	m.Update(tea.KeyMsg{Type: tea.KeyCtrlV})
	m.dispatch(Action{Kind: "send"})
	m.Update(pasted("missing.png"))
	check := readAction(t, out, "paste")
	if out.Len() != 0 {
		t.Fatal("sent partial command")
	}
	f := chatFrame()
	f.Events = []Action{{Kind: "paste-result", ID: check.ID, Value: check.Value}}
	m.apply(f)
	if a := readAction(t, out, "submit"); a.Value != "!echo missing.png" {
		t.Fatal(a)
	}
}

func TestRestoredCommandCannotConsumeBufferedEnter(t *testing.T) {
	m, out := editorClient()
	m.composer.SetText("!")
	m.Update(tea.KeyMsg{Type: tea.KeyEnter})
	submit := readAction(t, out, "submit")
	m.Update(pasteText("printf hello.png"))
	check := readAction(t, out, "paste")
	m.Update(tea.KeyMsg{Type: tea.KeyEnter})
	f := chatFrame()
	f.Events = []Action{
		{Kind: "draft", Value: submit.Value},
		{Kind: "submitted", ID: submit.ID},
		{Kind: "paste-result", ID: check.ID, Value: check.Value},
	}
	m.apply(f)
	if out.Len() != 0 || m.composer.Text() != "!\nprintf hello.png" {
		t.Fatalf("draft %q, action %s", m.composer.Text(), out)
	}
}

func TestInterruptedPasteCannotSubmitOrGrant(t *testing.T) {
	for _, reason := range []string{"stop", "rejection", "approval"} {
		t.Run(reason, func(t *testing.T) {
			m, out := editorClient()
			m.composer.SetText("inspect ")
			m.Update(pasteText("photo.png"))
			check := readAction(t, out, "paste")
			m.Update(tea.KeyMsg{Type: tea.KeyEnter})
			m.Update(tea.KeyMsg{Type: tea.KeyTab})
			m.Update(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune("g")})
			f := chatFrame()
			f.Events = []Action{{Kind: "paste-result", ID: check.ID}}
			switch reason {
			case "stop":
				m.Update(tea.KeyMsg{Type: tea.KeyEsc})
				readAction(t, out, "stop")
			case "rejection":
				f.Events[0].Kind = "paste-rejected"
			case "approval":
				f.Dialog = approvalDialog()
			}
			m.apply(f)
			if m.composer.Text() != "inspect g" || out.Len() != 0 {
				t.Fatalf("draft %q, action %s", m.composer.Text(), out)
			}
		})
	}
}

func approvalDialog() *Dialog {
	return &Dialog{Kind: "approval", ID: "request", Inline: true,
		Rows: []Choice{{Key: "g", ID: "allow-all", Label: "g·all"}}}
}

func TestRestoredDraftRequiresReview(t *testing.T) {
	for _, timing := range []string{"same frame", "later frame", "explicitly focused"} {
		t.Run(timing, func(t *testing.T) {
			m, out := editorClient()
			m.composer.SetText("follow up")
			m.Update(tea.KeyMsg{Type: tea.KeyEnter})
			submit := readAction(t, out, "submit")
			f := chatFrame()
			f.Dialog = approvalDialog()
			if timing != "same frame" {
				m.apply(f)
				if !m.reviewRequired {
					t.Fatal("grant keys enabled during unresolved submit")
				}
				if timing == "explicitly focused" {
					m.Update(tea.KeyMsg{Type: tea.KeyTab})
				}
			}
			f.Events = []Action{{Kind: "draft", Value: submit.Value}, {Kind: "submitted", ID: submit.ID}}
			m.apply(f)
			m.Update(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune("g")})
			if out.Len() != 0 || m.composer.Text() != "follow upg" {
				t.Fatalf("draft %q, action %s", m.composer.Text(), out)
			}
			m.Update(tea.KeyMsg{Type: tea.KeyTab})
			m.Update(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune("g")})
			if a := readAction(t, out, "answer"); a.Value != "allow-all" {
				t.Fatal(a)
			}
		})
	}
}
