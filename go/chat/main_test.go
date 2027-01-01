package main

import (
	"bytes"
	"encoding/json"
	"strings"
	"testing"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/x/ansi"
)

func chatFrame() Frame {
	return Frame{Version: protocolVersion, Model: "bench", Theme: "drove", Cwd: "~/demo",
		Pane:    PaneState{Title: "Trial", Generated: "20 tok", Speed: "10 tok/s"},
		Entries: []Entry{{ID: "a", Role: "user", Body: "question"}, {ID: "b", Role: "assistant", Body: "**answer**"}},
	}
}

func TestTerminalHandoff(t *testing.T) {
	var in, out bytes.Buffer
	m := &client{reader: json.NewDecoder(&in), writer: json.NewEncoder(&out)}
	m.composer.SetText("draft")
	m.submitting = "sent"
	m.paste = pendingPaste{reading: true}
	start := chatFrame()
	start.Events = []Action{{Kind: "terminal-start", ID: "first"}}
	_, cmd := m.Update(start)
	if _, ok := cmd().(tea.QuitMsg); !ok || m.terminalID != "first" || out.Len() != 0 {
		t.Fatal("terminal must be released before acknowledging the handoff")
	}
	m.Update(tea.KeyMsg{Type: tea.KeyEnter})
	m.Update(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune("x")})
	if m.paste.active() || m.composer.Text() != "draft" || out.Len() != 0 {
		t.Fatal("an input event crossed the handoff")
	}
	for _, f := range []Frame{
		{Version: protocolVersion, Events: []Action{{Kind: "terminal-end", ID: "stale"}}},
		{Version: protocolVersion, Start: 1, Entries: []Entry{{ID: "b", Body: "updated"}},
			Events: []Action{{Kind: "submitted", ID: "sent"}}},
		{Version: protocolVersion, Start: 2, Events: []Action{{Kind: "terminal-end", ID: "first"}, {Kind: "terminal-start", ID: "second"}}},
		{Version: protocolVersion, Events: []Action{{Kind: "terminal-end", ID: "second"}}},
		{Version: protocolVersion, Model: "next"},
	} {
		if err := json.NewEncoder(&in).Encode(f); err != nil {
			t.Fatal(err)
		}
	}
	if err := m.handoff(); err != nil {
		t.Fatal(err)
	}
	actions := json.NewDecoder(&out)
	for _, id := range []string{"first", "second"} {
		var ready Action
		if err := actions.Decode(&ready); err != nil || ready.Kind != "terminal-ready" || ready.ID != id {
			t.Fatalf("wrong acknowledgment: %+v, %v", ready, err)
		}
	}
	if m.quitting || m.terminalID != "" || m.submitting != "" || m.entries[1].Body != "updated" || m.composer.Text() != "draft" {
		t.Fatal("client state lost during handoff")
	}
	if f, ok := m.Init()().(Frame); !ok || f.Model != "next" {
		t.Fatal("did not resume at the next frame")
	}
	m.Update(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune("y")})
	if m.composer.Text() != "drafty" {
		t.Fatal("editor did not resume")
	}
}

func TestTerminalHandoffShutdown(t *testing.T) {
	for _, tt := range []struct {
		name  string
		frame *Frame
	}{
		{"bye", &Frame{Version: protocolVersion, Bye: true}},
		{"disconnect", nil},
		{"invalid", &Frame{Version: protocolVersion, Start: 1}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			var in, out bytes.Buffer
			m := &client{reader: json.NewDecoder(&in), writer: json.NewEncoder(&out), terminalID: "paused"}
			if tt.frame != nil {
				if err := json.NewEncoder(&in).Encode(tt.frame); err != nil {
					t.Fatal(err)
				}
			}
			err := m.handoff()
			bye := tt.frame != nil && tt.frame.Bye
			if (err == nil) != bye || m.quitting != bye || m.resume != nil {
				t.Fatalf("unexpected shutdown: quit=%t, err=%v", m.quitting, err)
			}
		})
	}
}

func TestFramePatchesAndFocus(t *testing.T) {
	m := &client{width: 90, height: 25}
	m.apply(chatFrame())
	m.View()
	m.focus = "info"
	m.apply(Frame{Version: protocolVersion, Start: 1, Entries: []Entry{{ID: "b", Role: "assistant", Body: "streaming"}}})
	if len(m.entries) != 2 || m.entries[1].Body != "streaming" || m.focus != "info" {
		t.Fatal("lost patch or focused control")
	}
	m.apply(Frame{Version: protocolVersion, Start: 1, Entries: []Entry{}})
	if len(m.entries) != 1 {
		t.Fatal("failed to remove tail")
	}
	m.key(tea.KeyMsg{Type: tea.KeyCtrlF})
	m.apply(Frame{Version: protocolVersion, Events: []Action{{Kind: "focus"}}})
	if !m.transcript.Capturing() {
		t.Fatal("a completed turn closed find")
	}
	m.apply(Frame{Version: protocolVersion, Start: 3, Entries: []Entry{}})
	if m.err == nil {
		t.Fatal("out of order patch accepted")
	}
}

func TestLayoutBoundsAndPasteSafety(t *testing.T) {
	m := &client{}
	f := chatFrame()
	f.Phase = "thinking"
	f.Busy = true
	f.ShowPane = true
	f.Images = []Choice{{ID: "10", Label: "📷 illustration.png"}}
	f.Pane.Unsafe = true
	f.Status = "status"
	f.Pane.Queued = 1
	f.Model = "long/名\x1b]52;c;NO\x07" + strings.Repeat("x", 130)
	m.composer.SetText("🙂\nx\nhello")
	for _, d := range []*Dialog{nil, {Kind: "details", Title: "Test", Body: "Body"}, {Kind: "approval", Inline: true, Title: "Approve?", Rows: []Choice{{Key: "y", ID: "yes", Label: "yes"}}}} {
		f.Dialog = d
		m.apply(f)
		for _, size := range [][2]int{{1, 1}, {4, 3}, {6, 5}, {22, 11}, {48, 20}, {80, 24}, {120, 30}, {160, 44}} {
			m.width, m.height = size[0], size[1]
			body := m.View()
			if strings.Contains(body, "\x1b]52;") || strings.Contains(body, "\x07") {
				t.Fatal("untrusted terminal control")
			}
			rows := strings.Split(body, "\n")
			if len(rows) != m.height {
				t.Fatalf("height for %v is %d", size, len(rows))
			}
			for _, row := range rows {
				if n := ansi.StringWidth(row); n > m.width {
					t.Fatalf("width for %v is %d: %q", size, n, row)
				}
			}
		}
	}
	if a := m.key(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune("y"), Paste: true}); a.Kind != "" {
		t.Fatal("paste approved")
	}
}

func TestToolbarClicksAndKeyboard(t *testing.T) {
	m := &client{width: 130, height: 35}
	f := chatFrame()
	f.Images = []Choice{{Label: "notes.png", ID: "7"}}
	m.apply(f)
	m.View()
	for _, name := range []string{"model", "sessions", "new", "info", "pane", "image7", "send"} {
		var found bool
		for _, r := range m.regions {
			if r.name != name {
				continue
			}
			found = true
			action := m.mouse(tea.MouseMsg{X: r.x, Y: r.y, Button: tea.MouseButtonLeft, Action: tea.MouseActionPress})
			if action.Kind != r.action.Kind || action.Value != r.action.Value {
				t.Fatalf("%s click %v", name, action)
			}
		}
		if !found {
			t.Fatalf("missing %s", name)
		}
	}
	m.focus = "image7"
	if a := m.key(tea.KeyMsg{Type: tea.KeyDelete}); a.ID != "7" || a.Kind != "remove-image" {
		t.Fatal(a)
	}
	if a := m.key(tea.KeyMsg{Type: tea.KeyF2}); a.Kind != "pane" {
		t.Fatal(a)
	}
	if a := m.key(tea.KeyMsg{Type: tea.KeyCtrlCloseBracket}); a.Kind != "command" || a.Value != "/shell" {
		t.Fatalf("Ctrl+] = %+v", a)
	}
	m.frame.Dialog = &Dialog{Kind: "approval", Inline: true}
	if a := m.key(tea.KeyMsg{Type: tea.KeyCtrlCloseBracket}); a.Kind != "toast" {
		t.Fatalf("Ctrl+] with a prompt open = %+v", a)
	}
	m.frame.Dialog = nil
	if a := m.key(tea.KeyMsg{Type: tea.KeyCtrlO}); a.Kind != "tools" {
		t.Fatal(a)
	}
}

func TestHeaderHover(t *testing.T) {
	m := &client{width: 100, height: 24}
	f := chatFrame()
	used, total := 12345, 65432
	f.Pane.ContextUsed, f.Pane.ContextTotal = &used, &total
	f.Pane.ContextEstimated, f.Pane.Resumed = true, true
	m.apply(f)
	view := ansi.Strip(m.View())
	x := strings.Index(view, "ctx ")
	move := tea.MouseMsg{X: x, Y: 0, Action: tea.MouseActionMotion}
	if x < 0 || filterMotion(m, move) != hover("meter") {
		t.Fatal("no hover target on the context meter")
	}
	m.Update(filterMotion(m, move))
	if !strings.Contains(ansi.Strip(m.View()), "~12,345 / 65,432 tokens · estimated on resume") {
		t.Fatal("missing exact context counts")
	}
	if filterMotion(m, move) != nil {
		t.Fatal("redundant redraw")
	}
	move.Y++
	m.Update(filterMotion(m, move))
	if ansi.Strip(m.View()) != view {
		t.Fatal("hover changed layout or did not clear")
	}
	move.Button = tea.MouseButtonLeft
	if filterMotion(m, move) != move {
		t.Fatal("filtered a drag")
	}
	f.Dialog = &Dialog{ID: "approve", Kind: "approval", Inline: true}
	m.apply(f)
	move.Y, move.Button = 0, tea.MouseButtonNone
	if filterMotion(m, move) != nil {
		t.Fatal("tooltip can obscure a prompt")
	}
}

func TestHistoryAndSlowDraft(t *testing.T) {
	var out bytes.Buffer
	m := &client{writer: json.NewEncoder(&out), width: 80, height: 25}
	m.apply(chatFrame())
	m.composer.SetText("replaced")
	m.apply(Frame{Version: protocolVersion, Events: []Action{{Kind: "history", Value: "old"}}})
	if m.composer.Text() != "old" {
		t.Fatal(m.composer.Text())
	}
	m.dispatch(m.key(tea.KeyMsg{Type: tea.KeyEnter}))
	if !strings.Contains(out.String(), `"Value":"old"`) {
		t.Fatal(out.String())
	}
	m.composer.SetText("next")
	m.apply(Frame{Version: protocolVersion, Events: []Action{{Kind: "draft", Value: "rejected"}}})
	if m.composer.Text() != "rejected\nnext" {
		t.Fatal(m.composer.Text())
	}
}

func TestLogoAndStartupPicker(t *testing.T) {
	m := &client{width: 100, height: 32}
	f := Frame{Version: protocolVersion, Logo: &Logo{Art: []string{"███"}, Wordmark: []string{"wordmark"}, Block: true, Poses: []pose{{Reveal: 5, MS: 20}}}}
	m.apply(f)
	if !strings.Contains(ansi.Strip(m.View()), "wordmark") {
		t.Fatal("logo missing")
	}
	m.advanceLogo(1)
	if !strings.Contains(ansi.Strip(m.View()), "███") {
		t.Fatal("resting pose missing")
	}
	f.Dialog = &Dialog{Kind: "model", ID: "start", Title: "Choose model"}
	m.apply(f)
	if strings.Contains(ansi.Strip(m.View()), "Message…") {
		t.Fatal("composer visible during initial model choice")
	}
}

func TestApprovalDoesNotInterceptDraft(t *testing.T) {
	m := &client{width: 90, height: 25}
	m.apply(chatFrame())
	m.composer.SetText("try a")
	f := chatFrame()
	f.Dialog = &Dialog{Kind: "approval", ID: "request-1", Inline: true, Rows: []Choice{{ID: "allow-all", Key: "g", Label: "g·all"}, {ID: "allow-once", Key: "y", Label: "y·allow"}}}
	m.apply(f)
	if !strings.Contains(ansi.Strip(m.View()), "Tab to review") {
		t.Fatal("missing focus prompt")
	}
	for _, r := range "gain" {
		if a := m.key(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune{r}}); a.Kind != "" {
			t.Fatal(a)
		}
	}
	if m.composer.Text() != "try again" {
		t.Fatal(m.composer.Text())
	}
	m.key(tea.KeyMsg{Type: tea.KeyTab})
	m.apply(f)
	if a := m.key(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune{'y'}}); a.ID != "request-1" || a.Value != "allow-once" {
		t.Fatal(a)
	}
	f.Dialog = &Dialog{Kind: "approval", ID: "request-2", Inline: true}
	m.apply(f)
	if !m.reviewRequired {
		t.Fatal("review leaked to later approval")
	}
	if a := m.key(tea.KeyMsg{Type: tea.KeyEsc}); a.ID != "request-2" || a.Kind != "answer" || a.Value != "" {
		t.Fatal(a)
	}
}

func projectFrame() Frame {
	f := chatFrame()
	f.Entries = []Entry{}
	f.Dialog = &Dialog{Kind: "project", ID: "project-1", Inline: true, Title: "Load project instructions?", Rows: []Choice{
		{Key: "y", ID: "load-once", Label: "y·load"}, {Key: "n", ID: "skip-once", Label: "n·skip"},
		{Key: "a", ID: "load-always", Label: "a·always here"}, {Key: "x", ID: "skip-always", Label: "x·never here"},
	}}
	return f
}

func TestProjectPromptDoesNotInterceptDraft(t *testing.T) {
	m, out := editorClient()
	m.composer.SetText("ple")
	f := projectFrame()
	m.apply(f)
	if view := ansi.Strip(m.View()); !strings.Contains(view, "Tab to review project instructions") || !strings.Contains(view, "Esc to skip") {
		t.Fatal(view)
	}
	m.Update(runeKey("a"))
	m.Update(pasteText("se "))
	for _, r := range "explain why" {
		m.Update(runeKey(string(r)))
	}
	m.Update(tea.KeyMsg{Type: tea.KeyEnter})
	if out.Len() != 0 || m.composer.Text() != "please explain why" {
		t.Fatalf("draft %q, action %s", m.composer.Text(), out)
	}
	m.Update(tea.KeyMsg{Type: tea.KeyTab})
	m.apply(f) // A status update must preserve deliberate focus.
	m.Update(runeKey("a"))
	if a := readAction(t, out, "answer"); a.ID != f.Dialog.ID || a.Value != "load-always" {
		t.Fatal(a)
	}
}

func TestProjectPromptRequiresReview(t *testing.T) {
	for _, timing := range []string{"recent edit", "pending submit", "after submit", "pending paste", "restored draft", "palette shortcut"} {
		t.Run(timing, func(t *testing.T) {
			m, out := editorClient()
			f := projectFrame()
			want := "xa"
			switch timing {
			case "recent edit":
				m.Update(runeKey("z"))
				m.Update(tea.KeyMsg{Type: tea.KeyBackspace})
			case "pending submit", "after submit":
				m.Update(runeKey("/new"))
				m.Update(tea.KeyMsg{Type: tea.KeyEnter})
				submit := readAction(t, out, "submit")
				if timing == "after submit" {
					m.apply(Frame{Version: protocolVersion, Events: []Action{{Kind: "submitted", ID: submit.ID}}})
					f.Events = []Action{{Kind: "reset"}}
				}
			case "pending paste":
				m.Update(tea.KeyMsg{Type: tea.KeyCtrlV})
				m.Update(tea.KeyMsg{Type: tea.KeyTab})
				want = "exa"
			case "restored draft":
				m.apply(f)
				f.Events = []Action{{Kind: "draft", Value: "e"}}
				want = "exa"
			case "palette shortcut":
				m.apply(f)
				m.Update(tea.KeyMsg{Type: tea.KeyCtrlP})
			}
			m.apply(f)
			m.Update(runeKey("x"))
			if timing == "pending paste" {
				m.Update(pasted("e"))
			}
			m.Update(runeKey("a"))
			if out.Len() != 0 || m.composer.Text() != want {
				t.Fatalf("draft %q, action %s", m.composer.Text(), out)
			}
			m.Update(tea.KeyMsg{Type: tea.KeyEsc})
			if a := readAction(t, out, "answer"); a.ID != f.Dialog.ID || a.Value != "" {
				t.Fatal(a)
			}
		})
	}
}

func TestProjectPromptExplicitChoices(t *testing.T) {
	f := projectFrame()
	for _, row := range f.Dialog.Rows {
		m, out := editorClient()
		m.apply(f)
		m.Update(runeKey(row.Key))
		if out.Len() != 0 || m.composer.Text() != row.Key {
			t.Fatalf("startup key %q, draft %q, action %s", row.Key, m.composer.Text(), out)
		}
		m.Update(tea.KeyMsg{Type: tea.KeyTab})
		m.Update(runeKey(row.Key))
		if a := readAction(t, out, "answer"); a.ID != f.Dialog.ID || a.Value != row.ID {
			t.Fatal(row, a)
		}
	}
	m, out := editorClient()
	m.composer.SetText("draft")
	m.apply(f)
	for y, line := range strings.Split(ansi.Strip(m.View()), "\n") {
		if before, _, ok := strings.Cut(line, "y·load"); ok {
			m.Update(tea.MouseMsg{X: ansi.StringWidth(before), Y: y, Button: tea.MouseButtonLeft, Action: tea.MouseActionPress})
			break
		}
	}
	if a := readAction(t, out, "answer"); a.Value != "load-once" || m.composer.Text() != "draft" {
		t.Fatal(a, m.composer.Text())
	}
}

func TestNarrowAndShortScreen(t *testing.T) {
	m := &client{width: 48, height: 20}
	f := chatFrame()
	f.Pane.Unsafe = true
	m.apply(f)
	view := ansi.Strip(m.View())
	if !strings.Contains(view, "UNSAFE") || !strings.Contains(view, "+new") || !strings.Contains(view, "info") || strings.Contains(view, "sessions") || strings.Contains(view, "Trial") {
		t.Fatal(view)
	}
}

func TestSidePaneClicksAndPlanActionInClient(t *testing.T) {
	m := &client{width: 140, height: 36}
	f := chatFrame()
	f.ShowPane = true
	f.Pane.Messages = 2
	f.Pane.Plan = []struct{ Content, Status string }{
		{Content: "First step with enough detail to wrap in the narrow side pane", Status: "completed"},
		{Content: "Second step currently active", Status: "in_progress"},
	}
	m.apply(f)
	view := ansi.Strip(m.View())

	// Guidance bar exposes /plan button when a plan exists.
	var planBtn region
	for _, r := range m.regions {
		if r.name == "plan" {
			planBtn = r
			break
		}
	}
	if planBtn.name != "plan" {
		t.Fatalf("missing /plan button in guidance bar:\n%s", view)
	}
	if a := m.mouse(tea.MouseMsg{X: planBtn.x, Y: planBtn.y, Button: tea.MouseButtonLeft, Action: tea.MouseActionPress}); a.Kind != "command" || a.Value != "/plan" {
		t.Fatalf("guidance /plan click: %+v", a)
	}

	// Clicking the side pane's Full plan link opens /plan.
	var paneRegion region
	for _, r := range m.regions {
		if r.name == "pane-body" {
			paneRegion = r
			break
		}
	}
	findRow := func(text, needle string) int {
		for y, line := range strings.Split(text, "\n") {
			if strings.Contains(line, needle) {
				return y
			}
		}
		return -1
	}
	linkY := findRow(view, "Full plan · /plan")
	if linkY < 0 {
		t.Fatalf("missing Full plan link:\n%s", view)
	}
	if a := m.mouse(tea.MouseMsg{X: paneRegion.x + 2, Y: linkY, Button: tea.MouseButtonLeft, Action: tea.MouseActionPress}); a.Kind != "command" || a.Value != "/plan" {
		t.Fatalf("pane /plan link click: %+v", a)
	}

	// Clicking the PLAN heading collapses the section; clicking again expands it.
	planY := findRow(view, "▾ PLAN")
	if planY < 0 {
		t.Fatalf("missing PLAN heading:\n%s", view)
	}
	m.mouse(tea.MouseMsg{X: paneRegion.x + 3, Y: planY, Button: tea.MouseButtonLeft, Action: tea.MouseActionPress})
	collapsedView := ansi.Strip(m.View())
	if !strings.Contains(collapsedView, "▸ PLAN") || strings.Contains(collapsedView, "Second step currently active") {
		t.Fatalf("PLAN section did not collapse:\n%s", collapsedView)
	}
	m.mouse(tea.MouseMsg{X: paneRegion.x + 3, Y: planY, Button: tea.MouseButtonLeft, Action: tea.MouseActionPress})
	expandedView := ansi.Strip(m.View())
	if !strings.Contains(expandedView, "▾ PLAN") || !strings.Contains(expandedView, "Second step currently active") {
		t.Fatalf("PLAN section did not expand:\n%s", expandedView)
	}

	// Wheel-scrolling and clicking without an intermediate View keeps sidebar offset in sync.
	m.height = 18
	m.View()
	for _, r := range m.regions {
		if r.name == "pane-body" {
			paneRegion = r
			break
		}
	}
	m.mouse(tea.MouseMsg{X: paneRegion.x + 3, Y: paneRegion.y + 1, Button: tea.MouseButtonWheelDown})
	if m.sidebar.offset != 3 {
		t.Fatalf("expected a three-row scroll, got sidebar offset %d", m.sidebar.offset)
	}
	// Click the PLAN heading at its newly scrolled position before calling View().
	var planHitRow int
	for _, h := range m.sidebar.hits {
		if h.kind == "section" && h.target == "plan" {
			planHitRow = h.row
			break
		}
	}
	scrolledPlanY := paneRegion.y + planHitRow - 3
	m.mouse(tea.MouseMsg{X: paneRegion.x + 3, Y: scrolledPlanY, Button: tea.MouseButtonLeft, Action: tea.MouseActionPress})
	if !m.sidebar.IsCollapsed("plan") {
		t.Fatalf("expected click immediately after wheel scroll to collapse plan")
	}
}

func TestMouseWheelScrollsTranscriptAcrossRegionsAndOverlays(t *testing.T) {
	m := &client{width: 140, height: 24}
	f := Frame{
		Version:  protocolVersion,
		Model:    "bench",
		ShowPane: true,
		Entries:  transcriptFixture(30),
		Follow:   true,
		Pane: PaneState{
			Title:    "Short pane",
			Messages: 30,
		},
	}
	m.apply(f)
	m.View()

	findRegion := func(name string) region {
		for _, r := range m.regions {
			if r.name == name {
				return r
			}
		}
		t.Fatalf("missing region %q", name)
		return region{}
	}

	composer := findRegion("composer")
	paneRegion := findRegion("pane-body")
	if limit := m.sidebar.MaxOffset(m.frame.Pane, paneRegion.w, paneRegion.h, m.palette()); limit != 0 {
		t.Fatalf("expected non-scrollable side pane for fallback check, limit=%d", limit)
	}

	// Wheel up over composer, header/fallback (0,0), out-of-bounds/pixel-like
	// coordinates, and non-scrollable side pane all scroll the transcript.
	points := [][2]int{
		{composer.x + 2, composer.y},
		{0, 0},
		{450, 380},
		{paneRegion.x + 2, paneRegion.y + 1},
	}
	prevTop := m.transcript.top
	for _, pt := range points {
		m.mouse(tea.MouseMsg{X: pt[0], Y: pt[1], Button: tea.MouseButtonWheelUp})
		if m.transcript.top >= prevTop {
			t.Fatalf("wheel up at %v did not scroll transcript (top %d -> %d)", pt, prevTop, m.transcript.top)
		}
		prevTop = m.transcript.top
	}

	// Wheel down over composer scrolls back down.
	m.mouse(tea.MouseMsg{X: composer.x + 2, Y: composer.y, Button: tea.MouseButtonWheelDown})
	if m.transcript.top <= prevTop {
		t.Fatalf("wheel down over composer did not scroll down (top %d -> %d)", prevTop, m.transcript.top)
	}

	// Stuck outer selection drag (e.g. left-press on header without release)
	// must not swallow wheel scrolling.
	m.mouse(tea.MouseMsg{X: 1, Y: 0, Button: tea.MouseButtonLeft, Action: tea.MouseActionPress})
	if !m.selection.Dragging() {
		// Trigger selection on a row outside buttons if brand wasn't selected.
		m.selection.Mouse(tea.MouseMsg{X: 1, Y: 0, Button: tea.MouseButtonLeft, Action: tea.MouseActionPress}, m.lines)
	}
	if !m.selection.Dragging() {
		t.Fatal("expected outer selection dragging to be active")
	}
	beforeStuck := m.transcript.top
	m.resizing = true
	m.mouse(tea.MouseMsg{X: 0, Y: 0, Button: tea.MouseButtonWheelUp})
	if m.transcript.top >= beforeStuck || m.selection.Dragging() || m.resizing {
		t.Fatalf("stuck selection/resizing blocked wheel scroll: top %d -> %d, dragging=%v resizing=%v",
			beforeStuck, m.transcript.top, m.selection.Dragging(), m.resizing)
	}

	// Scrollable side pane: vertical wheel scrolls sidebar (not transcript),
	// while horizontal wheel over sidebar must not scroll sidebar down.
	f.Pane.Plan = []struct{ Content, Status string }{
		{Content: "Step 1 with enough text to wrap inside the side pane", Status: "completed"},
		{Content: "Step 2 with enough text to wrap inside the side pane", Status: "in_progress"},
		{Content: "Step 3 with enough text to wrap inside the side pane", Status: "pending"},
		{Content: "Step 4 with enough text to wrap inside the side pane", Status: "pending"},
		{Content: "Step 5 with enough text to wrap inside the side pane", Status: "pending"},
		{Content: "Step 6 with enough text to wrap inside the side pane", Status: "pending"},
		{Content: "Step 7 with enough text to wrap inside the side pane", Status: "pending"},
	}
	f.Entries = nil
	f.Follow = false
	m.height = 18
	m.apply(f)
	m.View()
	paneRegion = findRegion("pane-body")
	trTop := m.transcript.top
	m.mouse(tea.MouseMsg{X: paneRegion.x + 2, Y: paneRegion.y + 1, Button: tea.MouseButtonWheelLeft})
	m.mouse(tea.MouseMsg{X: paneRegion.x + 2, Y: paneRegion.y + 1, Button: tea.MouseButtonWheelRight})
	if m.sidebar.offset != 0 || m.transcript.top != trTop {
		t.Fatalf("horizontal wheel moved sidebar (%d) or transcript (%d -> %d)", m.sidebar.offset, trTop, m.transcript.top)
	}
	m.mouse(tea.MouseMsg{X: paneRegion.x + 2, Y: paneRegion.y + 1, Button: tea.MouseButtonWheelDown})
	if m.sidebar.offset != 3 || m.transcript.top != trTop {
		t.Fatalf("vertical wheel over scrollable sidebar: offset=%d transcript %d->%d", m.sidebar.offset, trTop, m.transcript.top)
	}

	// Inline dialog: wheel over panel scrolls panel; wheel over composer scrolls transcript.
	m.height = 24
	f.Dialog = &Dialog{
		ID:     "inline",
		Kind:   "approval",
		Title:  "Approve tool",
		Inline: true,
		Body:   strings.Repeat("detail line\n", 20),
	}
	m.apply(f)
	m.View()
	panelRegion := findRegion("panel")
	composer = findRegion("composer")
	trTop = m.transcript.top
	m.mouse(tea.MouseMsg{X: panelRegion.x + 2, Y: panelRegion.y + 1, Button: tea.MouseButtonWheelDown})
	if m.panel.offset == 0 || m.transcript.top != trTop {
		t.Fatalf("wheel over inline panel: panel.offset=%d transcript %d->%d", m.panel.offset, trTop, m.transcript.top)
	}
	panelOffset := m.panel.offset
	m.mouse(tea.MouseMsg{X: composer.x + 2, Y: composer.y, Button: tea.MouseButtonWheelUp})
	if m.transcript.top >= trTop || m.panel.offset != panelOffset {
		t.Fatalf("wheel over composer during inline dialog: transcript %d->%d panel.offset %d->%d", trTop, m.transcript.top, panelOffset, m.panel.offset)
	}

	// Compact non-scrollable inline dialog: wheel over panel falls through to transcript.
	f.Dialog = &Dialog{
		ID:     "inline-short",
		Kind:   "approval",
		Title:  "Approve read",
		Inline: true,
		Body:   "read notes.md",
	}
	m.apply(f)
	m.View()
	panelRegion = findRegion("panel")
	trTop = m.transcript.top
	m.mouse(tea.MouseMsg{X: panelRegion.x + 2, Y: panelRegion.y + 1, Button: tea.MouseButtonWheelUp})
	if m.transcript.top >= trTop {
		t.Fatalf("wheel over non-scrollable inline panel did not fall back to transcript: top %d->%d", trTop, m.transcript.top)
	}

	// Modal dialog: wheel at (0,0) outside modal bounds scrolls the modal dialog.
	f.Dialog = &Dialog{
		ID:    "modal",
		Kind:  "help",
		Title: "Help",
		Body:  strings.Repeat("help line\n", 40),
	}
	m.apply(f)
	m.View()
	trTop = m.transcript.top
	m.mouse(tea.MouseMsg{X: 0, Y: 0, Button: tea.MouseButtonWheelDown})
	if m.panel.offset == 0 || m.transcript.top != trTop {
		t.Fatalf("wheel outside modal bounds did not scroll modal: panel.offset=%d transcript %d->%d", m.panel.offset, trTop, m.transcript.top)
	}

	// Command palette: wheel at (0,0) outside menu bounds moves selection without closing menu.
	f.Dialog = nil
	m.apply(f)
	m.Update(tea.KeyMsg{Type: tea.KeyCtrlP})
	m.View()
	page := m.menu.current()
	if page == nil || page.row != 0 {
		t.Fatalf("expected menu open at row 0, got %+v", page)
	}
	m.mouse(tea.MouseMsg{X: 0, Y: 0, Button: tea.MouseButtonWheelDown})
	if m.menu.current() != page || page.row != 1 {
		t.Fatalf("wheel outside palette bounds: open=%v row=%d", m.menu.current() != nil, page.row)
	}
	m.mouse(tea.MouseMsg{X: 0, Y: 0, Button: tea.MouseButtonWheelLeft})
	if m.menu.current() != page || page.row != 1 {
		t.Fatalf("horizontal wheel changed palette state: open=%v row=%d", m.menu.current() != nil, page.row)
	}
}

func TestPaneLinkOpensPalettePage(t *testing.T) {
	m := &client{width: 140, height: 24}
	m.apply(Frame{Version: protocolVersion, Model: "bench", ShowPane: true, Pane: PaneState{Snapshots: true}})
	m.View()
	m.dispatch(Action{Kind: "open-page", Value: "checkpoints"})
	if page := m.menu.current(); page == nil || page.kind != "checkpoints" {
		t.Fatalf("expected the Checkpoints page, got %+v", page)
	}

	// A dialog blocks the palette, so the link does nothing.
	m.menu = launcher{}
	m.apply(Frame{Version: protocolVersion, Model: "bench", Dialog: &Dialog{ID: "d", Kind: "help"}})
	m.dispatch(Action{Kind: "open-page", Value: "checkpoints"})
	if m.menu.current() != nil {
		t.Fatal("palette opened over a dialog")
	}
}

func TestPaneTitlePreparesRename(t *testing.T) {
	var sent bytes.Buffer
	m := &client{width: 140, height: 24, writer: json.NewEncoder(&sent)}
	f := chatFrame()
	f.ShowPane = true
	m.apply(f)
	m.View()
	handled, action := m.sidebar.Click(0)
	if !handled {
		t.Fatal("title was not clickable")
	}
	m.dispatch(action)
	if got := m.composer.Text(); got != "/rename " {
		t.Fatalf("rename draft = %q", got)
	}
	m.composer.SetText("unfinished message")
	m.dispatch(action)
	if got := m.composer.Text(); got != "unfinished message" {
		t.Fatalf("overwrote draft with %q", got)
	}
	if sent.Len() != 0 {
		t.Fatalf("sent command before entering a name: %s", sent.String())
	}
}

func TestTipsOnWelcomeAndUnderDraft(t *testing.T) {
	m := &client{width: 80, height: 24}
	f := chatFrame()
	f.Hint = "Ctrl+P opens the command palette."
	f.TipID = "welcome"
	entries := f.Entries
	f.Entries = nil
	m.apply(f)
	check := func(welcome bool) {
		t.Helper()
		view := ansi.Strip(m.View())
		row := strings.Split(view, "\n")[m.height-1]
		if strings.Count(view, "Tip  "+f.Hint) != 1 || strings.Contains(row, f.Hint) == welcome {
			t.Fatalf("unexpected tip placement:\n%s", view)
		}
		for _, r := range m.regions {
			if r.name == "dismiss" {
				a := m.mouse(tea.MouseMsg{X: r.x, Y: r.y, Button: tea.MouseButtonLeft, Action: tea.MouseActionPress})
				if a.Kind != "dismiss" || a.ID != f.TipID {
					t.Fatalf("skip tip: %+v", a)
				}
				return
			}
		}
		t.Fatal("no skip button")
	}
	check(true)
	f.Entries = entries
	m.apply(f)
	m.composer.SetText("keep this draft")
	check(false)
	if m.composer.Text() != "keep this draft" {
		t.Fatal("lost draft")
	}
	m.notice = "Copied"
	if view := ansi.Strip(m.View()); strings.Contains(view, f.Hint) || !strings.Contains(view, m.notice) {
		t.Fatal("tip obscures notice")
	}
	m.notice, m.compact = "", true
	if strings.Contains(ansi.Strip(m.View()), f.Hint) {
		t.Fatal("compact layout should hide tips")
	}
}

func TestTipAndPaneActionsFitTogether(t *testing.T) {
	m := &client{width: 120, height: 24}
	f := chatFrame()
	f.Hint = "Ctrl+P → Message actions lets you edit, copy or bookmark a message."
	f.ShowPane, f.Pane.Snapshots = true, true
	f.Pane.Messages, f.Pane.ToolStats.Failed = 2, 1
	f.Pane.Plan = []struct{ Content, Status string }{{"Task", "pending"}}
	m.apply(f)
	row := strings.Split(ansi.Strip(m.View()), "\n")[m.height-1]
	for _, label := range []string{"Ctrl+O", "/plan", "/diff", "/context", "Alt+←", f.Hint, "×"} {
		if !strings.Contains(row, label) {
			t.Fatalf("missing %q in %q", label, row)
		}
	}
	m.width = 38
	row = strings.Split(ansi.Strip(m.View()), "\n")[m.height-1]
	if ansi.StringWidth(row) > m.width || !strings.Contains(row, "…") || !strings.Contains(row, "×") {
		t.Fatalf("narrow tip %q", row)
	}
}

func TestBlocksEventExpandsAndCollapsesExistingAndNewBlocks(t *testing.T) {
	m := &client{width: 90, height: 30}
	entries := []Entry{
		{ID: "a1", Role: "assistant", Model: "demo", Thinking: "secret thought", Body: "working"},
		{ID: "b1", Role: "batch", Title: "✗ 2 in parallel · 1 done, 1 failed · 2.0s", State: "failed"},
		{ID: "t1", Role: "tool", Title: "✓ read_file  a.py", Body: "Arguments: {}\n\nResult:\nalpha", State: "done", Group: "b1"},
		{ID: "t2", Role: "tool", Title: "✗ search_files", Body: "Arguments: {}\n\nResult:\nboom", State: "failed", Group: "b1"},
		{ID: "s1", Role: "shell", Title: "✓ echo hi", Body: "$ echo hi\nhi-output", State: "done"},
	}
	f := chatFrame()
	f.Thinking = "fold"
	f.Tools = false
	f.Entries = entries
	m.apply(f)

	// Manually expand one tool and fold the batch to verify /blocks clears manual overrides.
	m.transcript.overrides["t1"] = true
	m.transcript.overrides["b1"] = false
	m.transcript.dirty = true

	// /blocks expand clears overrides and expands thinking, batches, tools and shells.
	f.Thinking = "show"
	f.Tools = true
	f.BatchesCollapsed = false
	f.Events = []Action{{Kind: "blocks", Value: "expand"}}
	m.apply(f)
	view := ansi.Strip(m.transcript.View(90, 30, Palette{}))
	for _, want := range []string{"secret thought", "alpha", "boom", "hi-output"} {
		if !strings.Contains(view, want) {
			t.Fatalf("missing %q after /blocks expand:\n%s", want, view)
		}
	}

	// New blocks arriving later inherit the expanded state.
	f.Events = nil
	f.Start = len(entries)
	f.Entries = []Entry{
		{ID: "a2", Role: "assistant", Model: "demo", Thinking: "new thought", Body: "next"},
		{ID: "t3", Role: "tool", Title: "✓ read_file  c.py", Body: "Arguments: {}\n\nResult:\ngamma", State: "done"},
	}
	m.apply(f)
	view = ansi.Strip(m.transcript.View(90, 40, Palette{}))
	for _, want := range []string{"new thought", "gamma"} {
		if !strings.Contains(view, want) {
			t.Fatalf("new block not expanded (%q):\n%s", want, view)
		}
	}

	// /blocks collapse collapses existing thinking, batches, tools and shells.
	f.Start = 0
	f.Entries = nil
	f.Thinking = "fold"
	f.Tools = false
	f.BatchesCollapsed = true
	f.Events = []Action{{Kind: "blocks", Value: "collapse"}}
	m.apply(f)
	view = ansi.Strip(m.transcript.View(90, 40, Palette{}))
	for _, hidden := range []string{"secret thought", "new thought", "alpha", "boom", "hi-output", "gamma", "read_file  a.py"} {
		if strings.Contains(view, hidden) {
			t.Fatalf("unexpected %q after /blocks collapse:\n%s", hidden, view)
		}
	}
	if !strings.Contains(view, "+ ✗ 2 in parallel") {
		t.Fatalf("batch not collapsed:\n%s", view)
	}

	// Alt+Left (failure jump) unfolds a batch collapsed via BatchesCollapsed.
	m.transcript.Key(tea.KeyMsg{Type: tea.KeyLeft, Alt: true})
	view = ansi.Strip(m.transcript.View(90, 40, Palette{}))
	if !strings.Contains(view, "search_files") {
		t.Fatalf("failure jump did not unfold collapsed batch:\n%s", view)
	}

	// A transcript reset preserves BatchesCollapsed for new sessions/replays.
	f.Events = []Action{{Kind: "reset"}}
	f.Start = 0
	f.Entries = []Entry{
		{ID: "b2", Role: "batch", Title: "✓ 2 in parallel", State: "done"},
		{ID: "t4", Role: "tool", Title: "✓ read_file  d.py", Body: "delta", State: "done", Group: "b2"},
	}
	m.apply(f)
	view = ansi.Strip(m.transcript.View(90, 20, Palette{}))
	if strings.Contains(view, "read_file") || !strings.Contains(view, "+ ✓ 2 in parallel") {
		t.Fatalf("collapsed batch mode lost after reset:\n%s", view)
	}
}

func TestPaletteRunsBlocksDirectlyAndPreparesContinue(t *testing.T) {
	m := &client{width: 90, height: 24}
	f := chatFrame()
	f.Commands = []Command{
		{Name: "/blocks", Description: "expand or collapse all chat blocks"},
		{Name: "/continue", Description: "continue after resume or stop"},
	}
	m.apply(f)
	items := m.rootItems()
	var blocksAction, continueAction Action
	for _, item := range items {
		switch item.label {
		case "/blocks":
			blocksAction = item.action
		case "/continue":
			continueAction = item.action
		}
	}
	if blocksAction.Kind != "command" || blocksAction.Value != "/blocks" {
		t.Fatalf("unexpected /blocks palette action: %+v", blocksAction)
	}
	if continueAction.Kind != "prepare" || continueAction.Value != "/continue" {
		t.Fatalf("unexpected /continue palette action: %+v", continueAction)
	}
}
