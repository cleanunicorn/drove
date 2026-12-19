package main

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/x/ansi"
)

func TestHistoryAndScroll(t *testing.T) {
	m := &chat{messages: []message{
		{"user", "Oldest"},
		{"assistant", "**Bold phrase**\n\n```python\nprint(42)\n```"},
		{"user", "What next?"},
		{"assistant", "Newest"},
	}}
	m.Init()
	m.Update(tea.WindowSizeMsg{Width: 80, Height: 10})
	plain := ansi.Strip(m.history)
	if !strings.Contains(plain, "print(42)") || !strings.Contains(plain, "Bold phrase") ||
		strings.Contains(plain, "```") || strings.Contains(plain, "**") {
		t.Fatalf("Expected rendered Markdown and code: %q", plain)
	}
	if !strings.Contains(m.View(), "Newest") || strings.Contains(m.View(), "Oldest") {
		t.Fatal("expected to see the end of the transcript initially")
	}
	m.Update(tea.MouseMsg{Button: tea.MouseButtonWheelUp, Action: tea.MouseActionPress})
	if m.view.AtBottom() {
		t.Fatal("wheel did not scroll")
	}
	m.Update(tea.KeyMsg{Type: tea.KeyCtrlHome})
	if !strings.Contains(m.View(), "Oldest") {
		t.Fatal("Ctrl+Home did not reach first message")
	}
	m.Update(tea.KeyMsg{Type: tea.KeyCtrlEnd})
	m.Update(tea.WindowSizeMsg{Width: 65, Height: 12})
	if !strings.Contains(m.View(), "Newest") || strings.Count(m.View(), "\n") != 11 {
		t.Fatal("resize lost the last message or changed the number of rows")
	}
}

func TestPromptAndStreaming(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			Messages []message
			Model    string
			Stream   bool
		}
		if r.Method != "POST" || r.URL.Path != "/v1/chat/completions" ||
			json.NewDecoder(r.Body).Decode(&req) != nil || req.Model != "bench" || !req.Stream ||
			len(req.Messages) != 1 || req.Messages[0] != (message{"user", "Hello 世界"}) {
			t.Error("unexpected request")
		}
		fmt.Fprintln(w, `data: {"choices":[{"delta":{"content":"**First"}}]}`)
		fmt.Fprintln(w, `data: {"choices":[{"delta":{"content":" last**"}}]}`)
		fmt.Fprintln(w, "data: [DONE]")
	}))
	defer server.Close()
	m := &chat{ctx: t.Context(), endpoint: server.URL}
	m.Init()
	m.Update(tea.WindowSizeMsg{Width: 80, Height: 15})
	m.Update(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune("Hello 世界")})
	_, cmd := m.Update(tea.KeyMsg{Type: tea.KeyEnter})
	m.Update(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune("Draft")})
	if !strings.Contains(m.View(), "Draft") || !strings.Contains(m.View(), "Replying") {
		t.Fatal("typing while streaming did not update the composer")
	}
	for cmd != nil && m.events != nil {
		_, cmd = m.Update(cmd())
	}
	if m.err != nil || len(m.messages) != 2 || m.messages[1].Content != "**First last**" ||
		!strings.Contains(ansi.Strip(m.View()), "First last") || !strings.Contains(m.View(), "Ready") {
		t.Fatalf("missing final reply: %v, %q", m.err, m.View())
	}
}

func TestReceiveDrainsPendingChunks(t *testing.T) {
	events := make(chan delta, 3)
	events <- delta{text: "one"}
	events <- delta{text: "two"}
	events <- delta{done: true}
	got := receive(events, time.Time{})()
	if got != (delta{text: "onetwo", done: true}) {
		t.Fatalf("unexpected frame: %v", got)
	}
}

func TestRejectRemoteEndpoint(t *testing.T) {
	if run("https://example.com", "") == nil {
		t.Fatal("remote benchmark endpoint accepted")
	}
}
