package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"strings"
	"testing"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/x/ansi"
)

func runeKey(s string) tea.KeyMsg { return tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune(s)} }

// drain runs a command chain synchronously, skipping timers, like the program loop would.
func drain(m tea.Model, cmd tea.Cmd) {
	for cmd != nil {
		msg := cmd()
		if batch, ok := msg.(tea.BatchMsg); ok {
			for _, c := range batch {
				drain(m, c)
			}
			return
		}
		if msg == nil {
			return
		}
		_, cmd = m.Update(msg)
	}
}

func newTestObserve(t *testing.T, dir string) *observeModel {
	t.Helper()
	m := newObserveModel(ToolRequest{Dir: dir, LoggingEnabled: true})
	m.Update(tea.WindowSizeMsg{Width: 140, Height: 40})
	drain(m, m.Init())
	return m
}

func screen(m tea.Model) string { return ansi.Strip(m.View()) }

func TestObserveShowsRecordsAndFirstDetail(t *testing.T) {
	dir := t.TempDir()
	writeRecord(t, dir, "org/model", "20260101-000001-a", map[string]any{
		"response_body": `{"choices":[{"text":"hi"}],"ok":true}`, "tokens_prompt": 3, "tokens_completion": 4,
	})
	m := newTestObserve(t, dir)
	out := screen(m)
	for _, want := range []string{"org/model", "1–1 of 1 records (1 readable)", "POST /v1/chat/completions", `"choices": [1 items]`, `"text": "hi"`, `"ok": true`, "Tokens: 3 prompt + 4 completion"} {
		if !strings.Contains(out, want) {
			t.Fatalf("missing %q in\n%s", want, out)
		}
	}
	if strings.Contains(out, "Request Headers\n  (none)") {
		t.Fatal("headers should start collapsed")
	}
}

func TestObserveEmptyStatesMatchPython(t *testing.T) {
	m := newTestObserve(t, t.TempDir()+"/missing")
	if !strings.Contains(m.status, "No requests recorded yet. Make a request") || !m.welcome {
		t.Fatalf("status %q welcome=%v", m.status, m.welcome)
	}
	m = newObserveModel(ToolRequest{Dir: t.TempDir(), Model: "x"})
	drain(m, m.Init())
	if !strings.Contains(m.status, "Run drove config observe true") || !strings.HasSuffix(m.status, "(model: x)") {
		t.Fatalf("status %q", m.status)
	}
}

func TestEscapeInSearchNeverQuits(t *testing.T) {
	dir := t.TempDir()
	writeRecord(t, dir, "m", "20260101-000001-a", nil)
	m := newTestObserve(t, dir)
	m.Update(runeKey("/"))
	if m.focus != "search" {
		t.Fatalf("focus %s", m.focus)
	}
	_, cmd := m.Update(runeKey("q"))
	if m.search.Value() != "q" {
		t.Fatalf("q should type in search, got %q", m.search.Value())
	}
	// Debounced: the page is invalidated now and loads after the timer.
	if !m.loading || m.query != "q" || cmd == nil {
		t.Fatalf("loading=%v query=%q", m.loading, m.query)
	}
	m.Update(m.load(m.gen)())
	if !strings.Contains(m.status, "No matches for 'q'") {
		t.Fatalf("status %q", m.status)
	}
	_, cmd = m.Update(tea.KeyMsg{Type: tea.KeyEsc})
	if m.search.Value() != "" || m.focus != "search" {
		t.Fatal("first esc clears the search")
	}
	drain(m, m.load(m.gen))
	_, cmd = m.Update(tea.KeyMsg{Type: tea.KeyEsc})
	if m.focus != "list" || cmd != nil {
		t.Fatal("second esc returns to the list without quitting")
	}
	_, cmd = m.Update(tea.KeyMsg{Type: tea.KeyEsc})
	if cmd == nil || fmt.Sprintf("%T", cmd()) != "tea.QuitMsg" {
		t.Fatal("esc in the list quits")
	}
}

func TestStalePageNeverReplacesNewerOne(t *testing.T) {
	dir := t.TempDir()
	writeRecord(t, dir, "m", "20260101-000001-a", map[string]any{"response_body": "alpha"})
	writeRecord(t, dir, "m", "20260101-000002-b", map[string]any{"response_body": "beta"})
	m := newTestObserve(t, dir)
	stale := m.load(m.gen)
	m.query = "alpha"
	m.request(false)
	fresh := m.load(m.gen)
	m.Update(fresh())
	m.Update(stale())
	if m.total != 1 || m.entries[0].Record.ID != "20260101-000001-a" {
		t.Fatalf("total=%d", m.total)
	}
}

func TestPagingAndShrinkingLog(t *testing.T) {
	dir := t.TempDir()
	for i := 0; i < observePageSize+5; i++ {
		writeRecord(t, dir, "m", fmt.Sprintf("20260101-%06d-x", i), nil)
	}
	m := newTestObserve(t, dir)
	drain(m, m.key(runeKey("]")))
	if m.offset != observePageSize || len(m.entries) != 5 || !strings.Contains(m.status, "101–105 of 105") {
		t.Fatalf("offset=%d entries=%d status=%q", m.offset, len(m.entries), m.status)
	}
	if cmd := m.key(runeKey("]")); cmd != nil {
		t.Fatal("no page after the last")
	}
	// The log shrank below this page: go back to the last page that exists.
	m.Update(observePage{gen: m.gen, offset: m.offset, total: 50})
	drain(m, m.load(m.gen))
	if m.offset != 0 {
		t.Fatalf("offset=%d", m.offset)
	}
}

func TestDetailSectionsToggleAndRenderLiterally(t *testing.T) {
	dir := t.TempDir()
	writeRecord(t, dir, "org/[bold]literal", "20260101-000001-a", map[string]any{
		"model":             "org/[bold]literal",
		"response_body":     "invalid [bold] json \x1b[31m red",
		"response_body_raw": "data: [literal]",
		"response_headers":  map[string]any{"x-literal": "literal [value]"},
	})
	m := newTestObserve(t, dir)
	m.Update(tea.KeyMsg{Type: tea.KeyTab})
	m.Update(runeKey("3"))
	m.Update(runeKey("5"))
	raw := m.View()
	if strings.Contains(raw, "\x1b[31m red") {
		t.Fatal("record data must not carry terminal escapes")
	}
	out := ansi.Strip(raw)
	for _, want := range []string{"org/[bold]literal", "invalid [bold] json [31m red", "x-literal: literal [value]", "data: [literal]", "▾ Response Headers", "▾ Raw Response"} {
		if !strings.Contains(out, want) {
			t.Fatalf("missing %q in\n%s", want, out)
		}
	}
	m.Update(runeKey("3"))
	if strings.Contains(screen(m), "x-literal") {
		t.Fatal("section 3 should close again")
	}
}

func TestNarrowListScrollsColumnsSideways(t *testing.T) {
	dir := t.TempDir()
	long := "org/" + strings.Repeat("long-name-", 8)
	writeRecord(t, dir, long+":Q0", "20260101-000001-a", nil)
	writeRecord(t, dir, long+":Q1", "20260101-000002-b", nil)
	m := newObserveModel(ToolRequest{Dir: dir})
	m.Update(tea.WindowSizeMsg{Width: 80, Height: 30})
	drain(m, m.Init())
	if strings.Contains(screen(m), ":Q1") {
		t.Fatal("a narrow list starts at the left")
	}
	for i := 0; i < 12; i++ {
		m.Update(tea.KeyMsg{Type: tea.KeyRight})
	}
	out := screen(m)
	if !strings.Contains(out, ":Q1") || !strings.Contains(out, ":Q0") {
		t.Fatalf("scrolled list should show suffixes:\n%s", out)
	}
}

func TestQAndCtrlCQuit(t *testing.T) {
	m := newTestObserve(t, t.TempDir())
	for _, k := range []tea.KeyMsg{runeKey("q"), {Type: tea.KeyCtrlC}} {
		if _, cmd := m.Update(k); cmd == nil || fmt.Sprintf("%T", cmd()) != "tea.QuitMsg" {
			t.Fatalf("%v should quit", k)
		}
	}
}

func TestPickerStartsOnRecommendationAndCancelIsNeverAll(t *testing.T) {
	req := ToolRequest{Title: "drove download", Guidance: "Choose a quantization", Selected: "Q4_K_M", Options: []PickOption{
		{ID: "Q2_K", Label: "Q2_K · 1 GB"}, {ID: "Q4_K_M", Label: "Q4_K_M · 2 GB"}, {ID: "__all_variants__", Label: "Download every variant", Separator: true},
	}}
	m := newPickModel(req)
	m.Update(tea.WindowSizeMsg{Width: 80, Height: 20})
	if out := screen(m); !strings.Contains(out, "❯ Q4_K_M · 2 GB") || !strings.Contains(out, "───") {
		t.Fatalf("view:\n%s", out)
	}
	m.Update(tea.KeyMsg{Type: tea.KeyDown})
	m.Update(tea.KeyMsg{Type: tea.KeyEnter})
	if m.chosen != "__all_variants__" {
		t.Fatalf("chosen %q", m.chosen)
	}
	m = newPickModel(req)
	m.Update(tea.KeyMsg{Type: tea.KeyEsc})
	if m.chosen != "" {
		t.Fatal("esc must cancel")
	}
}

func TestToolRequestValidation(t *testing.T) {
	for _, tc := range []struct{ body, kind string }{
		{`{"Version":2,"Kind":"observe","Dir":"/x"}`, "observe"},
		{`{"Version":1,"Kind":"pick","Dir":"/x"}`, "observe"},
		{`{"Version":1,"Kind":"observe","Dir":"relative"}`, "observe"},
		{`{"Version":1,"Kind":"pick"}`, "pick"},
		{`not json`, "pick"},
	} {
		if _, err := readToolRequest(strings.NewReader(tc.body), tc.kind); err == nil {
			t.Errorf("accepted %s", tc.body)
		}
	}
	if _, err := readToolRequest(strings.NewReader(`{"Version":1,"Kind":"observe","Dir":"/x"}`), "observe"); err != nil {
		t.Fatal(err)
	}
}

func TestObservePageCommandOutput(t *testing.T) {
	dir := t.TempDir()
	writeRecord(t, dir, "m", "20260101-000001-a", map[string]any{"request_headers": json.RawMessage(`{"b":"1","a":"2"}`)})
	var out bytes.Buffer
	in := strings.NewReader(fmt.Sprintf(`{"Version":1,"Dir":%q,"Limit":10}`, dir))
	if code := observePageCommand(in, &out); code != 0 {
		t.Fatalf("exit %d", code)
	}
	var page struct {
		Total   int
		Records []struct {
			Record map[string]any
		}
	}
	if err := json.Unmarshal(out.Bytes(), &page); err != nil || page.Total != 1 {
		t.Fatalf("%s %v", out.String(), err)
	}
	if got := fmt.Sprint(page.Records[0].Record["request_headers"]); got != "[[b 1] [a 2]]" {
		t.Fatalf("headers %s", got)
	}
}
