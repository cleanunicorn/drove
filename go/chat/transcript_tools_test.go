package main

import (
	"strings"
	"testing"

	tea "github.com/charmbracelet/bubbletea"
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
	styled := styleToolBody(read, "read_file", toolPalette)
	if ansi.Strip(styled) != strings.Replace(read, `Arguments: {"path": "src/app/main.go"}`, "Arguments:\n  Path  src/app/main.go", 1) {
		t.Fatalf("highlighting changed the text: %q", ansi.Strip(styled))
	}
	// Go keywords get their own color; the line number stays muted.
	line := styledLine(t, styled, "3| func main() {}")
	if !strings.HasPrefix(line, "\x1b[38;2;119;119;119m3| ") || strings.Count(line, "\x1b[") < 4 {
		t.Fatalf("read not highlighted: %q", line)
	}

	diff := "Arguments: {\"path\": \"x.py\"}\n\nDiff (+1 -1):\n--- a/x.py\n+++ b/x.py\n@@ -1 +1 @@\n-x = 1\n+x = \"two\"\n\nResult:\nok"
	styled = styleToolBody(diff, "edit_file", toolPalette)
	if ansi.Strip(styled) != strings.Replace(diff, `Arguments: {"path": "x.py"}`, "Arguments:\n  Path  x.py", 1) {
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
		styled = styleToolBody(shell, "shell_execute", toolPalette)
		if ansi.Strip(styled) != shell || !strings.Contains(styledLine(t, styled, "$ ls -la | grep go"), "\x1b[") ||
			styledLine(t, styled, "main.go") != "main.go" {
			t.Fatalf("command not highlighted: %q", styled)
		}
	}
	// "$ " deeper in the output is not a command.
	if styled = styleToolBody("Started 10:00:00\nout\n$ not a command", "shell_execute", toolPalette); strings.Contains(styled, "\x1b[") {
		t.Fatalf("output styled as command: %q", styled)
	}

	// A removed SQL comment "-- x" shows as "--- x" inside a hunk: still a removal.
	sql := "Diff (+0 -1):\n--- a/q.sql\n+++ b/q.sql\n@@ -1,2 +1 @@\n--- old comment\n SELECT 1;"
	styled = styleToolBody(sql, "edit_file", toolPalette)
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
		styled := styleToolBody(body, "", toolPalette)
		if ansi.Strip(styled) != strings.Replace(body, `Arguments: {"path": "src"}`, "Arguments:\n  Path  src", 1) {
			t.Fatalf("text changed: %q", ansi.Strip(styled))
		}
		for _, line := range strings.Split(styled, "\n") {
			plain := ansi.Strip(line)
			if strings.HasPrefix(plain, "Arguments:") || plain == "  Path  src" || plain == "Result:" {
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
	if got := styleToolBody(body, "read_file", toolPalette); got != "Arguments:\n  Path  main.go\n\nResult:\n1| package main\n[total lines: 1]" {
		t.Fatalf("ascii terminal got escapes: %q", got)
	}
}

func TestTruncatedReadStillHighlightsCode(t *testing.T) {
	withTrueColor(t)
	for _, sep := range []string{"", "\n"} {
		result := "1| package main\n2| func f\n… [output truncated]" + sep + "[total lines: 2]"
		styled := styleToolBody("Arguments: {\"path\":\"main.go\"}\n\nResult:\n"+result, "read_file", toolPalette)
		if !strings.HasSuffix(ansi.Strip(styled), result) || strings.Count(styledLine(t, styled, "1| package main"), "\x1b[") < 4 {
			t.Errorf("truncated read lost text or highlighting: %q", styled)
		}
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
	styled := styleToolBody(diff, "edit_file", toolPalette)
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

func TestTranscriptToolHelpAndArguments(t *testing.T) {
	withTrueColor(t)
	var tr Transcript
	entry := Entry{
		ID: "call", Role: "tool", ToolName: "read_file", State: "done",
		Title: "✓ read_file src/世界.go · 1s", ToolHelp: "Reads lines from a file.",
		OutputID: "abc123",
		Body:     "Arguments: {\n\n  \"path\":\"src/\\u4e16\\u754c.go\", \"start_line\":3,\n  \"end_line\":5\n}\n\nResult:\n3| func f() {}",
	}
	tr.Set([]Entry{entry}, "", false)
	folded := ansi.Strip(tr.View(80, 14, toolPalette))
	if !strings.Contains(folded, "1s [?]") || strings.Contains(folded, "Reads lines") || strings.Contains(folded, entry.OutputID) {
		t.Fatalf("unexpected folded call:\n%s", folded)
	}
	hit := tea.MouseMsg{Button: tea.MouseButtonLeft, X: ansi.StringWidth(strings.Split(folded, "?")[0])}
	tr.Mouse(hit)
	hit.Action = tea.MouseActionRelease
	tr.Mouse(hit)
	view := ansi.Strip(tr.View(80, 14, toolPalette))
	for _, want := range []string{"? Reads lines from a file.", "Output ID abc123 · model can request excerpts",
		"Path        src/世界.go", "Start line  3", "End line    5", "3| func f() {}"} {
		if !strings.Contains(view, want) {
			t.Fatalf("missing %q:\n%s", want, view)
		}
	}
	// Copy the visible value by drag, or the original body with Ctrl+Y.
	hit = tea.MouseMsg{Button: tea.MouseButtonLeft, X: 16, Y: 4}
	tr.Mouse(hit)
	hit.X, hit.Action = 28, tea.MouseActionRelease
	if got := tr.Mouse(hit); got.Kind != "copy" || got.Value != "src/世界.go" {
		t.Fatalf("drag copied %#v", got)
	}
	transcriptKey(t, &tr, tea.KeyTab)
	if got := transcriptKey(t, &tr, tea.KeyCtrlY); got.Kind != "copy" || got.Value != entry.Body {
		t.Fatalf("raw copy changed: %#v", got)
	}
	for _, width := range []int{50, 29, 6, 1} {
		for line := range strings.SplitSeq(tr.View(width, 12, toolPalette), "\n") {
			if ansi.StringWidth(line) > width {
				t.Fatalf("width %d overflow: %q", width, line)
			}
		}
	}
}

func TestFindToolHelpLabelsAndDecodedValues(t *testing.T) {
	entry := Entry{ID: "call", Role: "tool", Title: "✓ read_file", ToolHelp: "Reads lines from a file.", OutputID: "abc123",
		Body: `Arguments: {"path":"caf\u00e9.py","start_line":3}`}
	for _, query := range []string{"start line", "start_line", "café", "reads lines", "abc123"} {
		var tr Transcript
		tr.Set([]Entry{entry}, "", false)
		tr.View(60, 12, toolPalette)
		transcriptKey(t, &tr, tea.KeyCtrlF)
		tr.Key(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune(query)})
		view := ansi.Strip(tr.View(60, 12, toolPalette))
		if !strings.Contains(view, "1/1") || !strings.Contains(view, "café.py") {
			t.Fatalf("%q did not reveal the call:\n%s", query, view)
		}
	}
}

func TestNestedToolArgumentsAndLiteralFallback(t *testing.T) {
	withTrueColor(t)
	body := `Arguments: {"path":"x.py","edits":[{"old_string":"a = 1\n\nResult:\n    line","new_string":"a = 2","replace_all":false},{"old_string":"b","new_string":""}],"limit":1234567890123456789}

Result:
Arguments: {"not":"a heading"}`
	styled := styleToolBody(body, "edit_file", toolPalette)
	want := `Arguments:
  Path   x.py
  Edits
    1.
      Old string
        a = 1

        Result:
            line
      New string   a = 2
      Replace all  false
    2.
      Old string   b
      New string   (empty)
  Limit  1234567890123456789

Result:
Arguments: {"not":"a heading"}`
	if got := ansi.Strip(styled); got != want {
		t.Fatalf("got %q, want %q", got, want)
	}
	for _, body := range []string{
		`Arguments: {"path": "unfinished`,
		`Arguments: {"x": 1} trailing text`,
		`Arguments: {"x": 1,}`,
		`Arguments: {42: 1}`,
		`Arguments: {"x":` + strings.Repeat("[", 30) + "0" + strings.Repeat("]", 30) + "}",
		"$ echo\nArguments: {\"from\":\"output\"}\n\nResult:\nraw",
	} {
		if got := ansi.Strip(styleToolBody(body, "", toolPalette)); got != body {
			t.Fatalf("literal changed: %q", got)
		}
	}
	if got := ansi.Strip(styleToolBody("Arguments: {}", "list_files", toolPalette)); got != "Arguments: (none)" {
		t.Fatal(got)
	}
	controls := `Arguments: {"command":"printf \"\u001b]52;c;payload\u0007\"","\u001b[31mfoo":"\u009b31m"}`
	if got := styleToolBody(controls, "shell_execute", toolPalette); strings.Contains(got, "\x1b]") || strings.ContainsAny(got, "\a\u009b") || strings.Contains(got, "\x1b[31m") {
		t.Fatalf("argument escape reached terminal: %q", got)
	}
}

func TestToolResultSyntaxKeepsLiteralText(t *testing.T) {
	withTrueColor(t)
	for _, test := range []struct{ name, body, line string }{
		{"shell_execute", "$ echo\nSTDOUT:\n{\"ok\": true}\n\nSTDERR:\nwarning\nReturn code: 1", `{"ok": true}`},
		{"shell_execute", "$ git diff\ndiff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -1 +1 @@\n-x\n+y", "+y"},
		{"shell_execute", "Output so far:\n[true, false, 1]", "[true, false, 1]"},
		{"search_files", "Result:\nx.go-3- package main\nx.go:4: func f() {}\n--\nx.py:8: def g():", "x.go:4: func f() {}"},
		{"edit_file", "Result:\nSuccessfully edited x.py\n--- a/x.py\n+++ b/x.py\n@@ -1 +1 @@\n-x\n+y", "+y"},
		{"fetch_url", "Result:\n{\n  \"a\": 123\n}\n", `  "a": 123`},
		{"read_tool_output", "Result:\n1:23| {\"key\": 5}\n[More available with start_line=2, start_column=1.]", `1:23| {"key": 5}`},
	} {
		styled := styleToolBody(test.body, test.name, toolPalette)
		if got := ansi.Strip(styled); got != test.body {
			t.Errorf("%s text changed to %q", test.name, got)
		}
		if line := styledLine(t, styled, test.line); !strings.Contains(line, "\x1b[") {
			t.Errorf("%s not highlighted: %q", test.name, line)
		}
	}
}

func TestToolHighlightLimitsKeepAllText(t *testing.T) {
	withTrueColor(t)
	large := strings.Repeat("x", maxHighlightBytes+1)
	body := "Arguments: {\"path\":\"x.go\", \"content\":\"" + large + "\"}"
	got := styleToolBody(body, "write_file", toolPalette)
	if !strings.HasSuffix(got, "  "+large) {
		t.Fatal("oversized argument was highlighted or truncated")
	}
	// write_file can repeat the entire argument in its diff, even for one line.
	addition := "+var x = \"" + large + "\""
	diff := []string{addition}
	styleDiff(diff, "x.go", toolPalette)
	if diff[0] != tint(toolPalette.Good, addition) {
		t.Fatal("oversized diff was lexed or truncated")
	}
	if command := "$ echo " + large; styleToolBody(command, "shell_execute", toolPalette) != command {
		t.Fatal("oversized command was lexed or truncated")
	}
	var snippets toolSnippets
	for range maxHighlights / 2 {
		if snippets.highlight("func f() {}", "go", toolPalette) == nil {
			t.Fatal("small snippet was not highlighted")
		}
	}
	if snippets.highlight("func g() {}", "go", toolPalette) != nil {
		t.Fatal("too many separately highlighted snippets")
	}
}
