package main

import (
	"encoding/json"
	"fmt"
	"strconv"
	"strings"

	"github.com/charmbracelet/x/ansi"
)

// Walk in call order, including repeated keys. Nested edits and checklist
// items get numbered groups, while a multiline value keeps its own indentation.
type toolArgument struct {
	depth      int
	key, value string
}

type toolArguments []toolArgument

// Read exactly the first JSON object. Splitting on a blank line would break
// pretty-printed calls, and splitting decoded strings could mistake their
// contents for a result. Incomplete calls stay literal until the object closes.
func parseToolArguments(raw string) (toolArguments, string, bool) {
	dec := json.NewDecoder(strings.NewReader(raw))
	dec.UseNumber()
	var fields toolArguments
	var read func(string, int) bool
	read = func(key string, depth int) bool {
		if depth > 16 {
			return false
		}
		token, err := dec.Token()
		if err != nil || depth == 0 && token != json.Delim('{') {
			return false
		}
		row := toolArgument{depth: depth, key: key}
		switch value := token.(type) {
		case json.Delim:
			if depth > 0 {
				if !dec.More() {
					row.value = "(empty)"
				}
				fields = append(fields, row)
			}
			for n := 1; dec.More(); n++ {
				label := strconv.Itoa(n) + "."
				if value == '{' {
					k, err := dec.Token()
					text, ok := k.(string)
					if err != nil || !ok {
						return false
					}
					label = panelLine(text)
				}
				if !read(label, depth+1) {
					return false
				}
			}
			_, err = dec.Token()
			return err == nil
		case string:
			row.value = safeText(value)
			if row.value == "" {
				row.value = "(empty)"
			}
		case nil:
			row.value = "null"
		default:
			row.value = fmt.Sprint(value)
		}
		fields = append(fields, row)
		return true
	}
	if !read("", 0) {
		return nil, "", false
	}
	tail := raw[dec.InputOffset():]
	rest := strings.TrimLeft(tail, " \n\t")
	if rest == "" {
		return fields, "", true
	}
	gap := strings.TrimSuffix(tail, rest)
	section := strings.HasPrefix(rest, "Result:\n") || strings.HasPrefix(rest, "Output so far:\n") || strings.HasPrefix(rest, "Diff (")
	if !strings.HasSuffix(gap, "\n\n") || !section {
		return nil, "", false
	}
	return fields, rest, true
}

func (a toolArgument) label() string {
	label := strings.ReplaceAll(a.key, "_", " ")
	if label == "url" {
		return "URL"
	}
	if len(label) > 0 && label[0] >= 'a' && label[0] <= 'z' {
		label = strings.ToUpper(label[:1]) + label[1:]
	}
	if prefix, ok := strings.CutSuffix(label, " id"); ok {
		return prefix + " ID"
	}
	return label
}

func (args toolArguments) render(file string, p Palette) string {
	if len(args) == 0 {
		return " " + tint(p.Muted, "(none)")
	}
	widths := map[int]int{}
	for _, arg := range args {
		if arg.value != "" && !strings.ContainsRune(arg.value, '\n') {
			widths[arg.depth] = min(20, max(widths[arg.depth], ansi.StringWidth(arg.label())))
		}
	}
	var out strings.Builder
	var snippets toolSnippets
	for _, arg := range args {
		indent := strings.Repeat("  ", arg.depth)
		label := arg.label()
		out.WriteString("\n" + indent + tint(p.Accent, label))
		if arg.value == "" {
			continue
		}
		value := arg.value
		language := ""
		switch arg.key {
		case "command":
			language = "bash"
		case "old_string", "new_string", "content":
			language = file
		}
		if language != "" && len(value) < maxHighlightBytes {
			if styled := snippets.highlight(value+"\n", language, p); styled != nil {
				value = strings.Join(styled, "\n")
			}
		}
		if strings.ContainsRune(arg.value, '\n') {
			for line := range strings.SplitSeq(value, "\n") {
				out.WriteByte('\n')
				if ansi.StringWidth(line) > 0 {
					out.WriteString(indent + "  ")
				}
				out.WriteString(line)
			}
		} else {
			out.WriteString(strings.Repeat(" ", max(2, 2+widths[arg.depth]-ansi.StringWidth(label))) + value)
		}
	}
	return out.String()
}
