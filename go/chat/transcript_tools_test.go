package main

import (
	"strings"
	"testing"

	"github.com/charmbracelet/lipgloss"
	"github.com/charmbracelet/x/ansi"
	"github.com/muesli/termenv"
)

var toolPalette = Palette{
	Text: "#dddddd", Accent: "#88aaff", Muted: "#777777", Good: "#00ff00", Bad: "#ff0000",
	Surface: "#181c24", Background: "#11141a", Dark: true,
}

func withTrueColor(t *testing.T) {
	t.Helper()
	previous := lipgloss.ColorProfile()
	lipgloss.SetColorProfile(termenv.TrueColor)
	t.Cleanup(func() { lipgloss.SetColorProfile(previous) })
}

func styledLine(t *testing.T, styled, plain string) string {
	t.Helper()
	for _, line := range strings.Split(styled, "\n") {
		if ansi.Strip(line) == plain {
			return line
		}
	}
	t.Fatalf("no line %q in %q", plain, styled)
	return ""
}

func TestToolBodyHighlightsReadDiffAndCommand(t *testing.T) {
	withTrueColor(t)
	read := "0.1s\nArguments: {\"path\": \"src/app/main.go\"}\n\nResult:\n1| package main\n2| \n3| func main() {}\n[total lines: 3]"
	styled := styleToolBody(read, toolPalette)
	if ansi.Strip(styled) != read {
		t.Fatalf("highlighting changed the text: %q", ansi.Strip(styled))
	}
	// Go keywords get their own color; the line number stays muted.
	line := styledLine(t, styled, "3| func main() {}")
	if !strings.HasPrefix(line, "\x1b[38;2;119;119;119m3| ") || strings.Count(line, "\x1b[") < 4 {
		t.Fatalf("read not highlighted: %q", line)
	}

	diff := "Arguments: {\"path\": \"x.py\"}\n\nDiff (+1 -1):\n--- a/x.py\n+++ b/x.py\n@@ -1 +1 @@\n-x = 1\n+x = \"two\"\n\nResult:\nok"
	styled = styleToolBody(diff, toolPalette)
	if ansi.Strip(styled) != diff {
		t.Fatalf("highlighting changed the text: %q", ansi.Strip(styled))
	}
	if !strings.HasPrefix(styledLine(t, styled, "+x = \"two\""), "\x1b[38;2;0;255;0m+") ||
		!strings.HasPrefix(styledLine(t, styled, "-x = 1"), "\x1b[38;2;255;0;0m-") {
		t.Fatalf("diff markers not colored: %q", styled)
	}
	// A plain "ok" result is not a numbered read and stays literal.
	if styledLine(t, styled, "ok") != "ok" {
		t.Fatal("plain result was styled")
	}

	// A finished shell call puts its timing line before the command.
	for _, shell := range []string{"$ ls -la | grep go\nmain.go", "Started 10:00:00 · ended 10:00:01 · 1s\n$ ls -la | grep go\nmain.go"} {
		styled = styleToolBody(shell, toolPalette)
		if ansi.Strip(styled) != shell || !strings.Contains(styledLine(t, styled, "$ ls -la | grep go"), "\x1b[") ||
			styledLine(t, styled, "main.go") != "main.go" {
			t.Fatalf("command not highlighted: %q", styled)
		}
	}
	// "$ " deeper in the output is not a command.
	if styled = styleToolBody("Started 10:00:00\nout\n$ not a command", toolPalette); strings.Contains(styled, "\x1b[") {
		t.Fatalf("output styled as command: %q", styled)
	}

	// A removed SQL comment "-- x" shows as "--- x" inside a hunk: still a removal.
	sql := "Diff (+0 -1):\n--- a/q.sql\n+++ b/q.sql\n@@ -1,2 +1 @@\n--- old comment\n SELECT 1;"
	styled = styleToolBody(sql, toolPalette)
	if line := styledLine(t, styled, "--- old comment"); !strings.HasPrefix(line, "\x1b[38;2;255;0;0m-\x1b[0m") {
		t.Fatalf("removed comment treated as header: %q", line)
	}
}

func TestToolBodyLeavesUnknownOutputLiteral(t *testing.T) {
	withTrueColor(t)
	for _, body := range []string{
		// A tool with a path whose result is not a numbered read.
		"Arguments: {\"path\": \"src\"}\n\nResult:\nsrc/a.go:3: func a()\n12| looks numbered",
		// Diff without a file name, and a result that mentions a diff header.
		"Arguments: not json\n\nResult:\nDiff (+1 -0):\n+added",
		"literal [red] **body**",
	} {
		styled := styleToolBody(body, toolPalette)
		if ansi.Strip(styled) != body {
			t.Fatalf("text changed: %q", ansi.Strip(styled))
		}
		for _, line := range strings.Split(styled, "\n") {
			plain := ansi.Strip(line)
			if strings.HasPrefix(plain, "Arguments: ") || plain == "Result:" {
				continue
			}
			if line != plain {
				t.Fatalf("unexpected styling on %q: %q", plain, line)
			}
		}
	}
}

func TestToolBodyWithoutColors(t *testing.T) {
	previous := lipgloss.ColorProfile()
	lipgloss.SetColorProfile(termenv.Ascii)
	defer lipgloss.SetColorProfile(previous)
	body := "Arguments: {\"path\": \"main.go\"}\n\nResult:\n1| package main\n[total lines: 1]"
	if got := styleToolBody(body, toolPalette); got != body {
		t.Fatalf("ascii terminal got escapes: %q", got)
	}
}

func TestTranscriptExpandedToolIsHighlighted(t *testing.T) {
	withTrueColor(t)
	var tr Transcript
	body := "Arguments: {\"path\": \"main.go\"}\n\nResult:\n1| package main\n[total lines: 1]"
	tr.Set([]Entry{{ID: "read", Role: "tool", Title: "✓ read_file main.go", Body: body, State: "done", Expanded: true}}, "", true)
	view := tr.View(60, 10, toolPalette)
	if !strings.Contains(ansi.Strip(view), "1| package main") || !strings.Contains(view, "\x1b[38;2;119;119;119m1| ") {
		t.Fatalf("expanded read not highlighted: %q", view)
	}
}

func TestDiffLexesOldAndNewSidesSeparately(t *testing.T) {
	withTrueColor(t)
	// The removed line opens a string that the added line does not, so lexing
	// both together would color the context line after them as a string.
	diff := "Diff (+1 -1):\n--- a/x.py\n+++ b/x.py\n@@ -1,2 +1,2 @@\n-a = \"\"\"\n+a = 1\n b = 2"
	styled := styleToolBody(diff, toolPalette)
	if ansi.Strip(styled) != diff {
		t.Fatalf("highlighting changed the text: %q", ansi.Strip(styled))
	}
	want := highlightCode("a = 1\nb = 2", "x.py", toolPalette)
	if got := styledLine(t, styled, " b = 2"); got != tint(toolPalette.Muted, " ")+want[1] {
		t.Fatalf("context line lexed with the old side:\n got %q\nwant %q", got, want[1])
	}
	old := highlightCode("a = \"\"\"\nb = 2", "x.py", toolPalette)
	if got := styledLine(t, styled, "-a = \"\"\""); got != tint(toolPalette.Bad, "-")+old[0] {
		t.Fatalf("removed line not lexed with the old side: %q", got)
	}
}

func TestHighlightCodeIsCachedPerTheme(t *testing.T) {
	withTrueColor(t)
	src := "package main // cache probe"
	first := highlightCode(src, "go", toolPalette)
	key := highlightKey{src, "go", toolPalette, termenv.TrueColor}
	highlights.Lock()
	_, cached := highlights.done[key]
	highlights.Unlock()
	if first == nil || !cached {
		t.Fatal("result not cached")
	}
	// Callers own the returned slice; changing it must not change the cache.
	first[0] = "changed"
	if again := highlightCode(src, "go", toolPalette); again[0] == "changed" {
		t.Fatal("cache shares its slice with callers")
	}
	light := toolPalette
	light.Dark, light.Background = false, "#ffffff"
	if dark, other := highlightCode(src, "go", toolPalette), highlightCode(src, "go", light); dark[0] == other[0] {
		t.Fatal("theme change reused the cached colors")
	}
	lipgloss.SetColorProfile(termenv.Ascii)
	if highlightCode(src, "go", toolPalette) != nil {
		t.Fatal("color profile change reused the cached colors")
	}
}

func TestHighlightCodeKeepsRowsWhenLexerAddsNewline(t *testing.T) {
	withTrueColor(t)
	for _, src := range []string{"x := 1 // note", "x := 1 // note\n", "package main\n\nfunc f() {} // end"} {
		lines := highlightCode(src, "go", toolPalette)
		want := strings.Split(strings.TrimSuffix(src, "\n"), "\n")
		if len(lines) != len(want) {
			t.Fatalf("%q: got %d rows, want %d: %q", src, len(lines), len(want), lines)
		}
		for i := range want {
			if ansi.Strip(lines[i]) != want[i] || !strings.Contains(lines[i], "\x1b[") {
				t.Fatalf("%q row %d: %q", src, i, lines[i])
			}
		}
	}
}
