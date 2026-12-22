package main

import (
	"strings"
	"testing"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/x/ansi"
)

func batchFixture() []Entry {
	return []Entry{
		{ID: "a", Role: "assistant", Model: "demo", Body: "looking"},
		{ID: "g", Role: "batch", Title: "✗ 2 in parallel · 1 done, 1 failed · 4s", State: "failed"},
		{ID: "t1", Role: "tool", Title: "✓ read_file  a.py · 1s", Body: "needle", State: "done", Group: "g", Millis: 1000},
		{ID: "t2", Role: "tool", Title: "✗ search_files · 4s", Body: "boom", State: "failed", Group: "g", Millis: 4000},
		{ID: "t3", Role: "tool", Title: "✓ write_file  b.py", State: "done"},
	}
}

func TestBatchRowsShowBarsAndFold(t *testing.T) {
	var tr Transcript
	tr.Set(batchFixture(), "fold", false)
	view := ansi.Strip(tr.View(80, 20, Palette{}))
	for _, want := range []string{
		"  − ✗ 2 in parallel · 1 done, 1 failed · 4s",
		"    + ██░░░░░░ ✓ read_file  a.py · 1s",
		"    + ████████ ✗ search_files · 4s",
		"  + ✓ write_file b.py",
	} {
		if !strings.Contains(strings.Join(strings.Fields(view), " "), strings.Join(strings.Fields(want), " ")) {
			t.Fatalf("missing %q in\n%s", want, view)
		}
	}
	if strings.Contains(ansi.Strip(tr.View(40, 20, Palette{})), "█") {
		t.Fatal("bars should leave narrow terminals to the call")
	}
	tr.View(80, 20, Palette{})

	tr.focus = transcriptPart{id: "g"}
	transcriptKey(t, &tr, tea.KeyEnter)
	view = ansi.Strip(tr.View(80, 20, Palette{}))
	if strings.Contains(view, "read_file") || !strings.Contains(view, "+ ✗ 2 in parallel") || !strings.Contains(view, "write_file") {
		t.Fatalf("not folded:\n%s", view)
	}
	if !tr.Focused() {
		t.Fatal("folding lost the focus")
	}
	// New output and Ctrl+O keep the fold.
	entries := append(batchFixture(), Entry{ID: "b", Role: "assistant", Body: "next"})
	tr.Set(entries, "fold", true)
	if view = ansi.Strip(tr.View(80, 20, Palette{})); strings.Contains(view, "read_file") {
		t.Fatalf("fold was lost:\n%s", view)
	}
}

func TestFailuresAndFindOpenAFoldedBatch(t *testing.T) {
	for name, open := range map[string]func(*Transcript){
		"failure": func(tr *Transcript) { tr.Key(tea.KeyMsg{Type: tea.KeyLeft, Alt: true}) },
		"find": func(tr *Transcript) {
			tr.Key(tea.KeyMsg{Type: tea.KeyCtrlF})
			tr.Key(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune("needle")})
		},
	} {
		t.Run(name, func(t *testing.T) {
			var tr Transcript
			tr.Set(batchFixture(), "fold", false)
			tr.View(80, 20, Palette{})
			tr.focus = transcriptPart{id: "g"}
			transcriptKey(t, &tr, tea.KeyEnter)
			open(&tr)
			if view := ansi.Strip(tr.View(80, 20, Palette{})); !strings.Contains(view, "search_files") {
				t.Fatalf("still folded:\n%s", view)
			}
		})
	}
}

func TestFinishedBarShrinksAsTheBatchRunsOn(t *testing.T) {
	var tr Transcript
	entries := batchFixture()
	tr.Set(entries, "fold", false)
	tr.View(80, 20, Palette{})
	entries[3].Millis = 8000
	tr.Set(entries, "fold", false)
	if view := ansi.Strip(tr.View(80, 20, Palette{})); !strings.Contains(view, "█░░░░░░░ ✓ read_file") {
		t.Fatalf("stale bar:\n%s", view)
	}
}
