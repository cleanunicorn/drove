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
		{ID: "g", Role: "batch", Title: "✗ 2 in parallel · 1 done, 1 failed · 4.0s", State: "failed"},
		{ID: "t1", Role: "tool", Title: "✓ read_file  a.py · 1.0s", Body: "needle", State: "done", Group: "g", Duration: "1.0s", Millis: 1000},
		{ID: "t2", Role: "tool", Title: "✗ search_files · 4.0s", Body: "boom", State: "failed", Group: "g", Duration: "4.0s", Millis: 4000},
		{ID: "t3", Role: "tool", Title: "✓ write_file  b.py", State: "done"},
	}
}

func TestBatchRowsAlignTimesAndFold(t *testing.T) {
	var tr Transcript
	tr.Set(batchFixture(), "fold", false)
	view := ansi.Strip(tr.View(80, 20, Palette{}))
	for _, want := range []string{
		"  − ✗ 2 in parallel · 1 done, 1 failed · 4.0s",
		"    +  1.0s  ✓ read_file a.py",
		"    +  4.0s  ✗ search_files",
		"  + ✓ write_file b.py",
	} {
		if !strings.Contains(view, want) {
			t.Fatalf("missing %q in\n%s", want, view)
		}
	}
	if strings.Contains(view, " · 1.0s") {
		t.Fatalf("time shown twice:\n%s", view)
	}
	if view := ansi.Strip(tr.View(40, 20, Palette{})); !strings.Contains(view, "+ ✓ read_file a.py · 1.0s") {
		t.Fatalf("narrow terminals should keep the time at the end:\n%s", view)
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

func TestQuickBatchKeepsTimesAtTheEnd(t *testing.T) {
	var tr Transcript
	entries := batchFixture()
	entries[2].Title, entries[2].Duration, entries[2].Millis = "✓ read_file  a.py · 8ms", "8ms", 8
	entries[3].Title, entries[3].Duration, entries[3].Millis = "✗ search_files · 999ms", "999ms", 999
	tr.Set(entries, "fold", false)
	view := ansi.Strip(tr.View(80, 20, Palette{}))
	if !strings.Contains(view, "+ ✓ read_file a.py · 8ms") || !strings.Contains(view, "+ ✗ search_files · 999ms") {
		t.Fatalf("quick batch has a time column:\n%s", view)
	}
}

func TestTimeColumnWaitsForTheWholeBatch(t *testing.T) {
	var tr Transcript
	entries := batchFixture()
	entries[1].Active = true
	entries[3].Title, entries[3].State, entries[3].Active = "⟳ search_files · running 3s", "running", true
	entries[3].Duration, entries[3].Millis = "", 0
	tr.Set(entries, "fold", false)
	view := ansi.Strip(tr.View(80, 20, Palette{}))
	if !strings.Contains(view, "+ ✓ read_file a.py · 1.0s") || !strings.Contains(view, "+ ⟳ search_files · running 3s") {
		t.Fatalf("column appeared while a call was running:\n%s", view)
	}

	entries = batchFixture()
	tr.Set(entries, "fold", false)
	view = ansi.Strip(tr.View(80, 20, Palette{}))
	if !strings.Contains(view, "+  1.0s  ✓ read_file a.py") || !strings.Contains(view, "+  4.0s  ✗ search_files") {
		t.Fatalf("finished batch has no column:\n%s", view)
	}

	// A call that never ran has no time, but stays aligned.
	entries[2].Title, entries[2].Duration, entries[2].Millis = "⊘ read_file not run", "", 0
	tr.Set(entries, "fold", false)
	if view = ansi.Strip(tr.View(80, 20, Palette{})); !strings.Contains(view, "+        ⊘ read_file not run") {
		t.Fatalf("untimed call is not aligned:\n%s", view)
	}
}

func TestTimeColumnFitsMinutesAndLongCalls(t *testing.T) {
	var tr Transcript
	entries := batchFixture()
	entries[2].Title = "✓ read_file  " + strings.Repeat("long/", 30) + " → 9 lines · 1.0s"
	entries[2].ToolHelp = "Reads a file"
	entries[3].Title, entries[3].Duration, entries[3].Millis = "✗ search_files · 1m 05s", "1m 05s", 65_400
	tr.Set(entries, "fold", false)
	view := ansi.Strip(tr.View(80, 20, Palette{}))
	if !strings.Contains(view, "+   1.0s  ✓ read_file long/") || !strings.Contains(view, "… [?]") ||
		!strings.Contains(view, "+ 1m 05s  ✗ search_files") {
		t.Fatalf("times are not aligned:\n%s", view)
	}
}
