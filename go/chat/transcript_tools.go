package main

import (
	"encoding/json"
	"path"
	"regexp"
	"slices"
	"strings"
	"sync"
	"time"

	glam "github.com/charmbracelet/glamour/ansi"
	"github.com/charmbracelet/lipgloss"
	"github.com/charmbracelet/x/ansi"
	"github.com/muesli/termenv"
)

// highlightCode colors src with the theme's Chroma style. language is a
// fence name, alias or file name ("main.go", "Makefile"). It returns nil when
// the terminal has no colors or highlighting would change the text, so callers
// can always fall back to the plain lines.
func highlightCode(src, language string, p Palette) []string {
	if len(src)+len(language) > maxHighlightBytes {
		// A user can still expand a large Markdown code block. The viewer
		// keeps its own copy while open, so don't retain it here too.
		return highlightUncached(src, language, p)
	}
	key := highlightKey{src, language, p, lipgloss.ColorProfile()}
	highlights.Lock()
	lines, ok := highlights.done[key]
	highlights.Unlock()
	if !ok {
		lines = highlightUncached(src, language, p)
		highlights.Lock()
		if len(highlights.done) >= maxHighlights {
			clear(highlights.done)
		}
		highlights.done[key] = lines
		highlights.Unlock()
	}
	return slices.Clone(lines)
}

// A running tool re-renders on every tick because its title shows the elapsed
// time, while its arguments and diff stay the same. Remember recent results so
// the same source is lexed once per theme. Arguments can exceed the tool
// output limit, so bound both the number and size of cached inputs.
const (
	maxHighlights     = 64
	maxHighlightBytes = 64 << 10
)

// An edit list or a search spanning many files can contain thousands of
// separate snippets. Keep the rest literal once this section uses its share
// of the cache, so one call cannot evict itself on every redraw.
type toolSnippets struct{ count, size int }

func (s *toolSnippets) highlight(src, language string, p Palette) []string {
	size := len(src) + len(language)
	if s.count >= maxHighlights/2 || s.size+size > maxHighlightBytes {
		return nil
	}
	s.count++
	s.size += size
	return highlightCode(src, language, p)
}

type highlightKey struct {
	src, language string
	palette       Palette
	profile       termenv.Profile
}

var highlights = struct {
	sync.Mutex
	done map[highlightKey][]string
}{done: make(map[highlightKey][]string)}

func highlightUncached(src, language string, p Palette) []string {
	options := markdownOptions(0, p)
	if options.Styles.CodeBlock.Theme == "" || strings.TrimSpace(src) == "" {
		return nil
	}
	options.Styles.CodeBlock.Indent, options.Styles.CodeBlock.Margin = nil, nil
	options.Styles.CodeBlock.BlockPrefix, options.Styles.CodeBlock.BlockSuffix = "", ""
	elem := glam.CodeBlockElement{Code: src, Language: panelLine(language)}
	var out strings.Builder
	if elem.Render(&out, glam.NewRenderContext(options)) != nil {
		return nil
	}
	highlighted := styledMarkdown(out.String())
	// Some lexers end a line comment with its newline and add one when the
	// source lacks it ("x // note" in Go). Accept that extra newline only.
	if plain := ansi.Strip(highlighted); plain != src && plain != src+"\n" {
		return nil
	}
	// Keep one row per source line. A highlighter may append a style reset
	// after the final newline, which only ends the last row's colors.
	rows := strings.Count(strings.TrimSuffix(src, "\n"), "\n") + 1
	return strings.Split(highlighted, "\n")[:rows]
}

// A read_file result or an excerpt from read_tool_output, e.g. "12:7| code".
var numberedLine = regexp.MustCompile(`^(\d+(?::\d+)?\| )(.*)$`)

// Python's format_tool_body supplies one argument object, an optional diff,
// then the result or live output. The controller may prepend a timing line.
func splitToolTiming(body string) (string, string) {
	first, rest, ok := strings.Cut(body, "\n")
	if !ok {
		return "", body
	}
	if strings.HasPrefix(first, "Started ") {
		return first + "\n", rest
	}
	if strings.HasPrefix(rest, "Arguments: ") {
		if _, err := time.ParseDuration(first); err == nil {
			return first + "\n", rest
		}
	}
	return "", body
}

func styleToolBody(body, name string, p Palette) string {
	timing, body := splitToolTiming(safeText(body))
	heading := lipgloss.NewStyle().Bold(true).Foreground(p.Text)
	var out strings.Builder
	out.WriteString(timing)
	var file string
	if raw, ok := strings.CutPrefix(body, "Arguments: "); ok {
		args, rest, valid := parseToolArguments(raw)
		if !valid {
			return timing + body
		}
		for _, arg := range args {
			if arg.depth == 1 && arg.key == "path" {
				file = path.Base(strings.ReplaceAll(arg.value, "\\", "/"))
			}
		}
		out.WriteString(heading.Render("Arguments:") + args.render(file, p))
		if rest == "" {
			return out.String()
		}
		out.WriteString("\n\n")
		body = rest
	}

	lines := strings.Split(body, "\n")
	if command, ok := strings.CutPrefix(lines[0], "$ "); ok {
		// Plain shell calls and ! commands already look like a terminal.
		var snippets toolSnippets
		if styled := snippets.highlight(command, "bash", p); len(styled) == 1 {
			lines[0] = tint(p.Muted, "$ ") + styled[0]
		}
		styleToolResult(lines[1:], name, file, p)
		return out.String() + strings.Join(lines, "\n")
	}
	at := 0
	if strings.HasPrefix(lines[0], "Diff (") && strings.HasSuffix(lines[0], "):") {
		lines[0] = heading.Render(lines[0])
		at++
		for at < len(lines) && lines[at] != "" {
			at++
		}
		styleDiff(lines[1:at], file, p)
		at++
	}
	if at < len(lines) && (lines[at] == "Result:" || lines[at] == "Output so far:") {
		lines[at] = heading.Render(lines[at])
		styleToolResult(lines[at+1:], name, file, p)
	}
	return out.String() + strings.Join(lines, "\n")
}

// Only color recognizable output formats. Never render tool output as Markdown
// or scan it a second time for argument and result headings.
func styleToolResult(lines []string, name, file string, p Palette) {
	if len(lines) == 0 {
		return
	}
	switch {
	case name == "search_files":
		styleSearchMatches(lines, p)
	case name == "edit_file" && len(lines) >= 3 && strings.HasPrefix(lines[0], "Successfully edited ") &&
		strings.HasPrefix(lines[1], "--- ") && strings.HasPrefix(lines[2], "+++ "):
		styleDiff(lines[1:], file, p)
	case name == "shell_execute" && lines[0] == "STDOUT:":
		lines[0] = tint(p.Muted, lines[0])
		lines = lines[1:]
		if last := len(lines) - 1; last >= 0 && strings.HasPrefix(lines[last], "Return code: ") {
			color := p.Bad
			if lines[last] == "Return code: 0" {
				color = p.Good
			}
			lines[last] = tint(color, lines[last])
			lines = lines[:last]
		}
		if err := slices.Index(lines, "STDERR:"); err >= 0 {
			lines[err] = tint(p.Warn, lines[err])
			styleStructuredOutput(lines[err+1:], p)
			lines = lines[:err]
		}
		styleStructuredOutput(lines, p)
	case (name == "read_tool_output" || file != "") && numberedLine.MatchString(lines[0]):
		styleNumbered(lines, file, p)
	default:
		styleStructuredOutput(lines, p)
	}
}

func styleStructuredOutput(lines []string, p Palette) {
	src := strings.Join(lines, "\n")
	if len(src) > maxHighlightBytes {
		return
	}
	trimmed := strings.TrimSpace(src)
	language := ""
	switch {
	case (strings.HasPrefix(trimmed, "{") || strings.HasPrefix(trimmed, "[")) && json.Valid([]byte(trimmed)):
		language = "json"
	case strings.HasPrefix(trimmed, "diff --git ") || strings.HasPrefix(trimmed, "--- ") && strings.Contains(trimmed, "\n+++ "):
		language = "diff"
	default:
		return
	}
	copy(lines, highlightCode(src+"\n", language, p))
}

// search_files returns path:line: code for hits and path-line- code for context.
var searchMatch = regexp.MustCompile(`^(.+?)(:\d+: |-\d+- )(.*)$`)

func styleSearchMatches(lines []string, p Palette) {
	var snippets toolSnippets
	for start := 0; start < len(lines); {
		match := searchMatch.FindStringSubmatch(lines[start])
		if match == nil {
			start++
			continue
		}
		file := match[1]
		var code []string
		for i := start; i < len(lines); i++ {
			parts := searchMatch.FindStringSubmatch(lines[i])
			if parts == nil || parts[1] != file {
				break
			}
			color := p.Accent
			if parts[2][0] == '-' {
				color = p.Muted
			}
			lines[i] = tint(color, file+parts[2])
			code = append(code, parts[3])
		}
		if styled := snippets.highlight(strings.Join(code, "\n")+"\n", path.Base(file), p); len(styled) == len(code) {
			code = styled
		}
		for i, snippet := range code {
			lines[start+i] += snippet
		}
		start += len(code)
	}
}

// styleDiff colors a unified diff in place. Headers are bold, hunks use the
// accent, and each changed or context line keeps its code highlighted after a
// colored marker. The old side (context and removed lines) and the new side
// (context and added lines) are each lexed as one source, so a change that
// opens or closes a string or comment colors each side as its own file would.
func styleDiff(lines []string, file string, p Palette) {
	if file == "" {
		for _, line := range lines {
			if name, ok := strings.CutPrefix(line, "+++ "); ok {
				// "+++ b/src/main.go" or "+++ b/main.go\t2026-01-01 …"
				name, _, _ = strings.Cut(name, "\t")
				if name = strings.TrimSpace(name); name != "" && name != "/dev/null" {
					file = path.Base(name)
				}
				break
			}
		}
	}
	// Each side lists the rows it shows, in order.
	var old, updated struct {
		code []string
		rows []int
	}
	var rows []int
	inHunk := false
	for i, line := range lines {
		switch {
		case strings.HasPrefix(line, "@@"):
			inHunk = true
			lines[i] = tint(p.Accent, line)
		// Inside a hunk, "--- x" is a removed "-- x" line (an SQL or Lua comment).
		case !inHunk && (strings.HasPrefix(line, "+++ ") || strings.HasPrefix(line, "--- ")):
			lines[i] = lipgloss.NewStyle().Bold(true).Foreground(p.Muted).Render(line)
		case strings.HasPrefix(line, "+") || strings.HasPrefix(line, "-") || strings.HasPrefix(line, " "):
			rows = append(rows, i)
			if line[0] != '+' {
				old.code, old.rows = append(old.code, line[1:]), append(old.rows, i)
			}
			if line[0] != '-' {
				updated.code, updated.rows = append(updated.code, line[1:]), append(updated.rows, i)
			}
		default:
			lines[i] = tint(p.Muted, line) // "… (+N more diff lines)", "\ No newline at end of file"
		}
	}
	// Removed lines take the old side's colors; added and context lines the new side's.
	styled := make(map[int]string, len(rows))
	if file != "" {
		var snippets toolSnippets
		for _, side := range []struct {
			code []string
			rows []int
		}{old, updated} {
			if out := snippets.highlight(strings.Join(side.code, "\n"), file, p); len(out) == len(side.rows) {
				for k, i := range side.rows {
					styled[i] = out[k]
				}
			}
		}
	}
	for _, i := range rows {
		marker, color := lines[i][:1], p.Muted
		switch marker {
		case "+":
			color = p.Good
		case "-":
			color = p.Bad
		}
		if code, ok := styled[i]; ok {
			lines[i] = tint(color, marker) + code
		} else {
			lines[i] = tint(color, lines[i])
		}
	}
}

// styleNumbered highlights numbered file reads and saved excerpts. Every line
// before the optional footer must carry a number.
func styleNumbered(lines []string, file string, p Palette) {
	end := len(lines)
	for end > 0 && (lines[end-1] == "" || strings.HasPrefix(lines[end-1], "[") ||
		strings.HasPrefix(lines[end-1], "… [output truncated]")) {
		end--
	}
	if end == 0 {
		return
	}
	prefixes := make([]string, end)
	code := make([]string, end)
	for i, line := range lines[:end] {
		m := numberedLine.FindStringSubmatch(line)
		if m == nil {
			return
		}
		prefixes[i], code[i] = m[1], m[2]
	}
	if file == "" {
		styleStructuredOutput(code, p)
	} else if styled := highlightCode(strings.Join(code, "\n")+"\n", file, p); len(styled) == end {
		code = styled
	}
	for i := range code {
		lines[i] = tint(p.Muted, prefixes[i]) + code[i]
	}
	for i := end; i < len(lines); i++ {
		lines[i] = tint(p.Muted, lines[i])
	}
}
