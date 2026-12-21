package main

import (
	"encoding/json"
	"path"
	"regexp"
	"strings"

	glam "github.com/charmbracelet/glamour/ansi"
	"github.com/charmbracelet/lipgloss"
	"github.com/charmbracelet/x/ansi"
)

// highlightCode colors src with the theme's Chroma style. language is a
// fence name, alias or file name ("main.go", "Makefile"). It returns nil when
// the terminal has no colors or highlighting would change the text, so callers
// can always fall back to the plain lines.
func highlightCode(src, language string, p Palette) []string {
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
	if ansi.Strip(highlighted) != src {
		return nil
	}
	lines := strings.Split(highlighted, "\n")
	if strings.HasSuffix(src, "\n") {
		// A highlighter may append a style reset after the final newline.
		lines = lines[:len(lines)-1]
	}
	return lines
}

// A read_file result line: "12| code".
var numberedLine = regexp.MustCompile(`^(\d+\| )(.*)$`)

// styleToolBody colors an expanded tool body as built by Python's
// format_tool_body: "Arguments: {json}", then an optional "Diff (+a -b):"
// unified diff, then "Result:" or "Output so far:". It colors diffs and
// numbered file reads by the file's language and a leading "$ command".
// Anything it does not recognize stays literal.
func styleToolBody(body string, p Palette) string {
	lines := strings.Split(strings.ReplaceAll(body, "\t", "    "), "\n")
	file := ""
	for i := 0; i < len(lines); i++ {
		line := lines[i]
		switch {
		// Shell calls start with "Started … · ended …" once they run, then "$ command".
		case strings.HasPrefix(line, "$ ") && (i == 0 || i == 1 && strings.HasPrefix(lines[0], "Started ")):
			if styled := highlightCode(line[2:], "bash", p); len(styled) == 1 {
				lines[i] = tint(p.Muted, "$ ") + styled[0]
			}
		case strings.HasPrefix(line, "Arguments: "):
			end := i + 1
			for end < len(lines) && lines[end] != "" {
				end++
			}
			file = toolFile(strings.Join(append([]string{line[len("Arguments: "):]}, lines[i+1:end]...), "\n"))
			for j := i; j < end; j++ {
				lines[j] = tint(p.Muted, lines[j])
			}
			i = end - 1
		case strings.HasPrefix(line, "Diff (") && strings.HasSuffix(line, "):"):
			lines[i] = lipgloss.NewStyle().Bold(true).Foreground(p.Text).Render(line)
			end := i + 1
			for end < len(lines) && lines[end] != "" {
				end++
			}
			styleDiff(lines[i+1:end], file, p)
			i = end - 1
		case line == "Result:" || line == "Output so far:":
			lines[i] = lipgloss.NewStyle().Bold(true).Foreground(p.Text).Render(line)
			if line == "Result:" && file != "" {
				styleNumbered(lines[i+1:], file, p)
			}
			return strings.Join(lines, "\n")
		}
	}
	return strings.Join(lines, "\n")
}

// toolFile returns the base name of the "path" argument, which Chroma uses to
// pick a lexer. Arguments that are not a JSON object have no file.
func toolFile(arguments string) string {
	var args struct {
		Path string `json:"path"`
	}
	if json.Unmarshal([]byte(arguments), &args) != nil || args.Path == "" {
		return ""
	}
	return path.Base(strings.ReplaceAll(args.Path, `\`, "/"))
}

// styleDiff colors a unified diff in place. Headers are bold, hunks use the
// accent, and each changed or context line keeps its code highlighted after a
// colored marker. Old and new lines are lexed together, which is close enough
// for display and keeps multi-line strings and comments in step.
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
	var code []string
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
			code = append(code, line[1:])
			rows = append(rows, i)
		default:
			lines[i] = tint(p.Muted, line) // "… (+N more diff lines)", "\ No newline at end of file"
		}
	}
	var styled []string
	if file != "" {
		styled = highlightCode(strings.Join(code, "\n"), file, p)
	}
	for k, i := range rows {
		marker, color := lines[i][:1], p.Muted
		switch marker {
		case "+":
			color = p.Good
		case "-":
			color = p.Bad
		}
		switch {
		case len(styled) == len(rows):
			lines[i] = tint(color, marker) + styled[k]
		case marker == " ":
			lines[i] = tint(p.Muted, lines[i])
		default:
			lines[i] = tint(color, lines[i])
		}
	}
}

// styleNumbered highlights a numbered read_file result. Every line before the
// trailing "[total lines: …]" or "[more lines: …]" footer must carry a number,
// so other tools that happen to take a path argument stay literal.
func styleNumbered(lines []string, file string, p Palette) {
	end := len(lines)
	for end > 0 && (lines[end-1] == "" || strings.HasPrefix(lines[end-1], "[")) {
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
	styled := highlightCode(strings.Join(code, "\n"), file, p)
	if len(styled) != end {
		return
	}
	for i := range styled {
		lines[i] = tint(p.Muted, prefixes[i]) + styled[i]
	}
	for i := end; i < len(lines); i++ {
		lines[i] = tint(p.Muted, lines[i])
	}
}
