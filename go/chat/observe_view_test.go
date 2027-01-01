package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"
	"github.com/charmbracelet/x/ansi"
	"github.com/muesli/termenv"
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

func TestDetailTracksSelectionResizeAndReload(t *testing.T) {
	dir := t.TempDir()
	writeRecord(t, dir, "m", "a", map[string]any{"response_body": "older reply"})
	writeRecord(t, dir, "m", "b", map[string]any{"response_body": strings.Repeat("x", 70)})
	m := newTestObserve(t, dir)
	if !strings.Contains(screen(m), strings.Repeat("x", 70)) {
		t.Fatal("first reply missing")
	}
	m.Update(tea.WindowSizeMsg{Width: 90, Height: 40})
	if view := screen(m); !strings.Contains(view, "xxxx") || strings.Contains(view, strings.Repeat("x", 70)) {
		t.Fatal("reply did not reflow")
	}
	m.Update(runeKey("4"))
	m.Update(runeKey("j"))
	if !strings.Contains(screen(m), "older reply") {
		t.Fatal("a new selection should reopen the response")
	}
	m.Update(runeKey("k"))
	_ = m.View()
	writeRecord(t, dir, "m", "b", map[string]any{"response_body": "changed reply"})
	drain(m, m.key(runeKey("r")))
	if !strings.Contains(screen(m), "changed reply") {
		t.Fatal("reload reused old detail")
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

func TestJsonLinesKeepsTrailingNonJSONText(t *testing.T) {
	m := newObserveModel(ToolRequest{Dir: t.TempDir()})
	for _, raw := range []string{
		`{"a": 1} ERROR: connection reset`,
		`true story`,
		`null pointer exception`,
		`123abc`,
	} {
		got := ansi.Strip(strings.Join(m.jsonLines(raw, 80), "\n"))
		if got != raw {
			t.Errorf("jsonLines(%q) = %q, want literal %q", raw, got, raw)
		}
	}
	// Valid JSON with trailing whitespace still renders as a tree.
	tree := ansi.Strip(strings.Join(m.jsonLines("{\"a\": 1}  \n", 80), "\n"))
	if !strings.Contains(tree, "{...}") || !strings.Contains(tree, `"a": 1`) {
		t.Fatalf("valid JSON did not render as tree: %q", tree)
	}
}

func TestWrappedDetailPreservesStylingAfterPaint(t *testing.T) {
	prev := lipgloss.ColorProfile()
	lipgloss.SetColorProfile(termenv.TrueColor)
	t.Cleanup(func() { lipgloss.SetColorProfile(prev) })

	m := newObserveModel(ToolRequest{Dir: t.TempDir()})
	m.pal = Palette{}.resolved()
	goodSeq := "\x1b[" + termenv.TrueColor.Color(string(m.pal.Good)).Sequence(false) + "m"

	longJSON := `{"content": "hello world this is a fairly long string that wraps across multiple lines"}`
	lines := m.jsonLines(longJSON, 30)
	if len(lines) < 3 {
		t.Fatalf("expected wrapped lines, got %d: %q", len(lines), lines)
	}
	painted := append([]string(nil), lines...)
	m.pal.paint(painted)
	for i := 1; i < len(painted); i++ {
		if !strings.Contains(painted[i], goodSeq) {
			t.Fatalf("wrapped line %d lost Good foreground %q: %q", i, goodSeq, painted[i])
		}
	}
}

func TestFallbackWheelAndUnclampedDetailScroll(t *testing.T) {
	dir := t.TempDir()
	longBody := `{"lines": [` + strings.Repeat(`"item",`, 40) + `"last"]}`
	for i := 0; i < 6; i++ {
		writeRecord(t, dir, "m", fmt.Sprintf("20260101-00000%d-a", i), map[string]any{"response_body": longBody})
	}
	m := newTestObserve(t, dir)
	_ = m.View()

	// Fallback (0, 0) wheel event scrolls the focused list pane.
	m.Update(tea.MouseMsg{X: 0, Y: 0, Button: tea.MouseButtonWheelDown})
	if m.row != 3 {
		t.Fatalf("fallback wheel in list: row=%d, want 3", m.row)
	}
	// Horizontal wheel does nothing.
	m.Update(tea.MouseMsg{X: 0, Y: 0, Button: tea.MouseButtonWheelRight})
	if m.row != 3 {
		t.Fatalf("horizontal wheel moved row to %d", m.row)
	}

	// Switch to detail: fallback (0, 0) wheel scrolls detail; G then k steps up immediately.
	m.Update(tea.KeyMsg{Type: tea.KeyTab})
	m.Update(tea.MouseMsg{X: 0, Y: 0, Button: tea.MouseButtonWheelDown})
	if m.detailTop != 3 {
		t.Fatalf("fallback wheel in detail: detailTop=%d, want 3", m.detailTop)
	}
	m.Update(runeKey("G"))
	bottom := m.detailTop
	if bottom <= 3 {
		t.Fatalf("expected scrollable detail, bottom=%d", bottom)
	}
	m.Update(runeKey("k"))
	if m.detailTop != bottom-1 {
		t.Fatalf("G then k without render: detailTop=%d, want %d", m.detailTop, bottom-1)
	}
}

func TestChromeNewlinesPyQuoteTinyRegionsAndDeepJSON(t *testing.T) {
	if got := pyQuote(`a\b'c`); got != `"a\\b'c"` {
		t.Fatalf("pyQuote backslash+apostrophe = %s", got)
	}
	if got := pyQuote("line1\nline2"); got != `'line1\nline2'` {
		t.Fatalf("pyQuote newline = %s", got)
	}

	dir := t.TempDir()
	for i := 0; i < 3; i++ {
		writeRecord(t, dir, "m", fmt.Sprintf("20260101-00000%d-a", i), nil)
	}
	m := newObserveModel(ToolRequest{Dir: dir, Model: "org/m\ninjected"})
	m.Update(tea.WindowSizeMsg{Width: 100, Height: 10})
	view := m.View()
	if n := len(strings.Split(view, "\n")); n != 10 {
		t.Fatalf("newline in model changed view height to %d (want 10)", n)
	}

	// Tiny terminal must not register clipped controls overlapping status bar.
	mTiny := newObserveModel(ToolRequest{Dir: dir})
	mTiny.Update(tea.WindowSizeMsg{Width: 100, Height: 6})
	drain(mTiny, mTiny.Init())
	_ = mTiny.View()
	for _, r := range mTiny.regions {
		if r.name == "prev" || r.name == "next" {
			t.Fatalf("clipped control %s registered at y=%d on height=%d", r.name, r.y, mTiny.height)
		}
	}

	pm := newPickModel(ToolRequest{
		Title:    "drove\ndownload",
		Guidance: "Line 1\nLine 2\nLine 3",
		Options:  []PickOption{{ID: "a", Label: "A"}, {ID: "b", Label: "B"}},
	})
	pm.Update(tea.WindowSizeMsg{Width: 40, Height: 7})
	pview := pm.View()
	if n := len(strings.Split(pview, "\n")); n != 7 {
		t.Fatalf("newline in picker title changed height to %d (want 7)", n)
	}
	for _, r := range pm.regions {
		if r.y >= pm.height-1 {
			t.Fatalf("clipped picker region %d at y=%d overlaps footer on height=%d", r.index, r.y, pm.height)
		}
	}

	// Deeply nested JSON falls back to raw literal text rather than expanding quadratically.
	deep := strings.Repeat("[", 200) + strings.Repeat("]", 200)
	lines := m.jsonLines(deep, 60)
	if len(lines) > 20 {
		t.Fatalf("deep JSON expanded to %d lines, expected compact fallback", len(lines))
	}
	if got := ansi.Strip(strings.Join(lines, "")); got != deep {
		t.Fatalf("deep JSON fallback lost content")
	}
}

func TestObservePageSkipsNonFiniteFloatRecord(t *testing.T) {
	dir := t.TempDir()
	writeRecord(t, dir, "m", "20260101-000001-good", nil)
	if err := os.WriteFile(
		filepath.Join(dir, "m", "20260101-000002-nan.json"),
		[]byte(`{"id":"2","timestamp":"2026-01-01T00:00:00","endpoint":"e","method":"GET","duration_seconds":"NaN"}`),
		0o600,
	); err != nil {
		t.Fatal(err)
	}
	var out bytes.Buffer
	in := strings.NewReader(fmt.Sprintf(`{"Version":1,"Dir":%q,"Limit":10}`, dir))
	if code := observePageCommand(in, &out); code != 0 {
		t.Fatalf("exit %d, want 0", code)
	}
	var page struct {
		Total   int
		Records []map[string]any
	}
	if err := json.Unmarshal(out.Bytes(), &page); err != nil || page.Total != 2 || len(page.Records) != 1 {
		t.Fatalf("page=%+v err=%v", page, err)
	}
}
