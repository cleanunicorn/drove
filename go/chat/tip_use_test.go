package main

import (
	"bytes"
	"encoding/json"
	"io"
	"strings"
	"testing"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/x/ansi"
)

func TestTipShownOnlyOnceWhenVisible(t *testing.T) {
	m, out := editorClient()
	f := chatFrame()
	f.TipID, f.Hint = "one", "Press Enter to send."
	// Local feature tracking can be off while controller tips still rotate.
	key := func(k tea.KeyType) { m.Update(tea.KeyMsg{Type: k}) }
	hidden := func() {
		t.Helper()
		if strings.Contains(ansi.Strip(m.View()), f.Hint) || out.Len() != 0 {
			t.Fatalf("tip displayed or acknowledged while hidden: %s", out)
		}
	}
	shown := func() {
		t.Helper()
		if a := readAction(t, out, "tip-shown"); a.Value != f.TipID {
			t.Fatalf("wrong tip: %+v", a)
		}
		if !strings.Contains(ansi.Strip(m.View()), f.Hint) || out.Len() != 0 {
			t.Fatalf("expected a visible tip and no duplicate acknowledgments: %s", out)
		}
	}

	key(tea.KeyCtrlP)
	m.Update(f)
	hidden()
	key(tea.KeyEsc)
	shown()
	m.Update(f)
	key(tea.KeyCtrlP)
	key(tea.KeyEsc)
	launch(m, "compact layout")
	f.TipID = "two"
	m.Update(f)
	hidden()
	launch(m, "standard layout")
	shown()

	key(tea.KeyCtrlF)
	f.TipID = "three"
	m.Update(f)
	hidden()
	key(tea.KeyEsc)
	shown()

	m.composer.Configure([]Command{{Name: "/help"}}, nil)
	m.Update(pasteText("/"))
	f.TipID = "four"
	m.Update(f)
	hidden()
	key(tea.KeyEsc)
	shown()

	f.TipID, f.Entries = "five", []Entry{}
	f.Events = []Action{{Kind: "toast", Value: "Copied"}}
	m.Update(f)
	hidden()
	m.Update(dismissToast(m.toastID))
	shown()
}

func TestTipShownWaitsForTerminalSize(t *testing.T) {
	m, out := editorClient()
	m.width, m.height = 0, 0
	f := chatFrame()
	f.TipID, f.Hint = "a", "Press Enter to send."
	m.Update(f)
	for _, s := range []tea.WindowSizeMsg{{Width: 90, Height: 6}, {Width: 5, Height: 24}, {Width: 90, Height: 24}} {
		m.Update(s)
		readAction(t, out, "resize")
	}
	if a := readAction(t, out, "tip-shown"); a.Value != f.TipID || out.Len() != 0 {
		t.Fatalf("wrong tip or extra events: %+v %s", a, out)
	}
}

func TestTipShownWriteErrorQuits(t *testing.T) {
	r, w := io.Pipe()
	r.Close()
	defer w.Close()
	m := &client{width: 80, height: 24, writer: json.NewEncoder(w)}
	_, cmd := m.Update(Frame{Version: protocolVersion, TipID: "one", Hint: "Hello"})
	if m.err != io.ErrClosedPipe || cmd == nil {
		t.Fatalf("expected closed pipe error and quit command, got %v", m.err)
	}
	if _, ok := cmd().(tea.QuitMsg); !ok {
		t.Fatal("did not quit after failed acknowledgment")
	}
}

func TestHidingTipDoesNotResumeFollow(t *testing.T) {
	for _, mode := range []string{"palette", "dialog", "code picker", "last tip"} {
		t.Run(mode, func(t *testing.T) {
			m, out := editorClient()
			f := chatFrame()
			f.Status, f.Hint = "Streaming", "Press Enter to send."
			f.Entries = transcriptFixture(10)
			f.Entries[0].Body = "~~~go\nanswer()\n~~~"
			m.Update(f)
			m.View()
			if mode == "code picker" {
				m.Update(tea.KeyMsg{Type: tea.KeyTab})
			}
			top := m.transcript.end() - 1
			m.transcript.scroll(top)
			switch mode {
			case "palette":
				m.Update(tea.KeyMsg{Type: tea.KeyCtrlP})
			case "code picker":
				m.Update(tea.KeyMsg{Type: tea.KeyCtrlB})
			case "dialog":
				hidden := f
				hidden.Hint, hidden.Dialog = "", &Dialog{ID: "help", Kind: "help"}
				m.Update(hidden)
			case "last tip":
				m.Update(codeButton(t, m, "Tip  ", "×"))
				readAction(t, out, "dismiss")
				f.Hint = ""
				m.Update(f)
			}
			if strings.Contains(ansi.Strip(m.View()), "Tip  ") || !m.transcript.ScrolledBack() || m.transcript.top != top {
				t.Fatal("expected a hidden tip with scroll position preserved")
			}
			if mode == "palette" || mode == "code picker" {
				m.Update(tea.KeyMsg{Type: tea.KeyEsc})
			}
			f.Entries[len(f.Entries)-1].Body += "\nmore output"
			f.TrackTips = true
			m.Update(f)
			m.View()
			if !m.transcript.NewBelow() || m.transcript.top != top {
				t.Fatal("new output dragged scrollback")
			}
			if mode == "last tip" {
				m.Update(tea.MouseMsg{Button: tea.MouseButtonWheelDown})
			} else {
				m.Update(tea.KeyMsg{Type: tea.KeyCtrlEnd})
				expectTip(t, out, "follow")
			}
			f.Entries[len(f.Entries)-1].Body += "\nlatest output"
			m.Update(f)
			m.View()
			if m.transcript.ScrolledBack() || m.transcript.NewBelow() || m.transcript.top != m.transcript.end() || out.Len() != 0 {
				t.Fatal("returning to the bottom did not restore normal following")
			}
		})
	}
}

func TestDoubleClickLastTipDoesNotSendOrStop(t *testing.T) {
	for _, busy := range []bool{false, true} {
		m, out := editorClient()
		f := chatFrame()
		f.Busy, f.Hint = busy, "Press Enter to send."
		m.Update(f)
		m.composer.SetText("unsent draft")
		click := codeButton(t, m, "Tip  ", "×")
		for range 2 {
			click.Action = tea.MouseActionPress
			m.Update(click)
			click.Action = tea.MouseActionRelease
			m.Update(click)
			f.Hint = ""
			m.Update(f)
			m.View()
		}
		readAction(t, out, "dismiss")
		if out.Len() != 0 || m.composer.Text() != "unsent draft" {
			t.Fatalf("second click acted on the composer: %s", out)
		}
	}
}

func expectTip(t *testing.T, out *bytes.Buffer, name string) {
	t.Helper()
	if a := readAction(t, out, "tip-use"); a.Value != name || a.ID != "" || len(a.Values) != 0 {
		t.Fatalf("want only tip %q, got %+v", name, a)
	}
}

func TestLocalTipUsage(t *testing.T) {
	m, out := editorClient()
	f := chatFrame()
	f.TrackTips = true
	f.History = []string{"private draft"}
	f.Entries[1].Body = strings.Repeat("padding\n", 30) + "\n~~~go\nanswer()\n~~~"
	m.apply(f)
	m.View()
	key := func(k tea.KeyType) { m.Update(tea.KeyMsg{Type: k}) }
	key(tea.KeyUp)
	expectTip(t, out, "recall")
	key(tea.KeyUp)   // end of history
	key(tea.KeyDown) // restore unsent draft
	m.Update(pasteText("@"))
	readAction(t, out, "files")
	m.composer.SetFiles([]string{"private.txt"})
	key(tea.KeyTab)
	expectTip(t, out, "mention")
	key(tea.KeyCtrlF)
	expectTip(t, out, "find")
	key(tea.KeyCtrlF) // already searching
	key(tea.KeyEsc)
	key(tea.KeyPgUp)
	key(tea.KeyCtrlEnd)
	expectTip(t, out, "follow")
	key(tea.KeyCtrlEnd) // already following
	key(tea.KeyPgUp)
	m.Update(codeButton(t, m, "↓", "Bottom"))
	expectTip(t, out, "follow")
	if m.transcript.ScrolledBack() {
		t.Fatal("Bottom did not restore following")
	}
	if a := codeClick(t, m, "go", "Copy"); a.Kind != "copy" || a.tip != "code" {
		t.Fatalf("direct copy: %+v", a)
	}
	m.Update(codeButton(t, m, "go", "Expand"))
	expectTip(t, out, "code")
	if a := codeClick(t, m, "go", "Copy"); a.Kind != "copy" || a.tip != "" {
		t.Fatalf("copy inside viewer: %+v", a)
	}
	key(tea.KeyEsc)
	f.TrackTips = false
	m.apply(f)
	key(tea.KeyCtrlP)
	if out.Len() != 0 {
		t.Fatalf("extra usage events: %s", out)
	}
}

func TestTranscriptTipUsage(t *testing.T) {
	m, out := editorClient()
	f := chatFrame()
	f.TrackTips = true
	f.Hint, f.Status = "A tip", "Streaming"
	f.Entries = transcriptFixture(15)
	m.apply(f)
	m.View()
	alt := func(k tea.KeyType) { m.Update(tea.KeyMsg{Type: k, Alt: true}) }
	alt(tea.KeyDown) // at the bottom
	m.transcript.scroll(m.transcript.end() - 1)
	f.Hint = ""
	m.Update(f)
	m.View()
	alt(tea.KeyDown) // bottom already visible after the tip disappeared
	alt(tea.KeyLeft) // no failures
	if out.Len() != 0 {
		t.Fatalf("counted unsuccessful navigation: %s", out)
	}
	alt(tea.KeyUp)
	expectTip(t, out, "jump")
	alt(tea.KeyDown)
	expectTip(t, out, "jump")
	f.Entries = []Entry{{ID: "bad", Role: "tool", Title: "Build failed", State: "failed", Body: "details"}}
	m.apply(f)
	m.View()
	alt(tea.KeyRight)
	expectTip(t, out, "failure")
	alt(tea.KeyLeft) // already focused on the only failure
	m.Update(tea.KeyMsg{Type: tea.KeyEnter})
	expectTip(t, out, "tool-detail")
	click := codeButton(t, m, "Build", "failed")
	m.Update(click)
	click.Action = tea.MouseActionRelease
	m.Update(click)
	expectTip(t, out, "tool-detail")
	if m.transcript.expanded(f.Entries[0]) || out.Len() != 0 {
		t.Fatalf("expected one open and one close, extra events: %s", out)
	}
}

func TestOnlySuccessfulMentionCompletionCounts(t *testing.T) {
	m, out := editorClient()
	m.frame.TrackTips = true
	launch(m, "workspace")
	expectTip(t, out, "palette")
	expectTip(t, out, "files")
	readAction(t, out, "files")
	m.menuFiles([]string{"example.txt"})
	choose(m, "")
	if m.composer.Text() != "example.txt " || out.Len() != 0 {
		t.Fatalf("workspace selection counted as @ completion: %s", out)
	}
	m.composer.SetText(`!cat "open `)
	m.Update(pasteText("@"))
	readAction(t, out, "files")
	m.composer.SetFiles([]string{"example.txt"})
	m.Update(tea.KeyMsg{Type: tea.KeyTab})
	if m.notice == "" || out.Len() != 0 {
		t.Fatalf("rejected shell completion counted as a mention: %s", out)
	}
}

func TestPaletteTipUsage(t *testing.T) {
	for _, tc := range []struct{ query, choice, tip string }{
		{"layout", "", "layout"},
		{"timer", "5m", "timer"},
		{"stopwatch", "", "stopwatch"},
		{"dashboard", "", "dashboard"},
		{"outline", "", "outline"},
		{"message actions", "", "messages"},
		{"workspace", "", "files"},
		{"parameters", "", "parameters"},
		{"side pane sections", "collapse all", "sections"},
		{"checkpoints", "", "checkpoints"},
		{"timer", "0s", ""},
		{"code blocks", "", ""},                  // no code to open
		{"side pane sections", "expand all", ""}, // already expanded
	} {
		t.Run(tc.query+tc.choice, func(t *testing.T) {
			m, out := editorClient()
			m.frame.TrackTips = true
			launch(m, tc.query)
			expectTip(t, out, "palette")
			if tc.choice != "" {
				choose(m, tc.choice)
			}
			if tc.tip != "" {
				expectTip(t, out, tc.tip)
			}
			if tc.tip == "files" || tc.tip == "checkpoints" {
				readAction(t, out, tc.tip)
			}
			if out.Len() != 0 {
				t.Fatalf("unexpected actions: %s", out)
			}
		})
	}
}
