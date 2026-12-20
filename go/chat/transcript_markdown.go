package main

import (
	"bytes"
	"regexp"
	"slices"
	"strings"

	glam "github.com/charmbracelet/glamour/ansi"
	"github.com/charmbracelet/glamour/styles"
	"github.com/charmbracelet/lipgloss"
	"github.com/charmbracelet/x/ansi"
	"github.com/muesli/termenv"
	"github.com/yuin/goldmark"
	"github.com/yuin/goldmark/ast"
	"github.com/yuin/goldmark/extension"
	"github.com/yuin/goldmark/parser"
	"github.com/yuin/goldmark/renderer"
	"github.com/yuin/goldmark/text"
	"github.com/yuin/goldmark/util"
)

// Render literal tags in chat. Both code copying and rendering use the same
// GFM parser with its inline and block HTML parsers disabled.
var chatMarkdown = newChatMarkdown()

func newChatMarkdown() goldmark.Markdown {
	withoutHTML := func(item util.PrioritizedValue) bool {
		return item.Value == parser.NewHTMLBlockParser() || item.Value == parser.NewRawHTMLParser()
	}
	p := parser.NewParser(
		parser.WithBlockParsers(slices.DeleteFunc(parser.DefaultBlockParsers(), withoutHTML)...),
		parser.WithInlineParsers(slices.DeleteFunc(parser.DefaultInlineParsers(), withoutHTML)...),
		parser.WithParagraphTransformers(parser.DefaultParagraphTransformers()...),
	)
	return goldmark.New(goldmark.WithParser(p), goldmark.WithExtensions(extension.GFM))
}

type codeBlock struct{ language, code string }

// Use source segments, not the terminal's wrapped or highlighted representation.
// This includes unclosed, indented and nested blocks and preserves whitespace.
func codeBlocks(source string) []codeBlock {
	src := []byte(source)
	doc := chatMarkdown.Parser().Parse(text.NewReader(src))
	var blocks []codeBlock
	walkCode(doc, src, func(language string, lines *text.Segments) {
		var b strings.Builder
		for i := 0; i < lines.Len(); i++ {
			line := lines.At(i)
			line.ForceNewline = false
			b.Write(line.Value(src))
		}
		blocks = append(blocks, codeBlock{language, b.String()})
	})
	return blocks
}

func walkCode(doc ast.Node, src []byte, visit func(string, *text.Segments)) {
	_ = ast.Walk(doc, func(n ast.Node, entering bool) (ast.WalkStatus, error) {
		if entering {
			switch node := n.(type) {
			case *ast.CodeBlock:
				visit("", node.Lines())
			case *ast.FencedCodeBlock:
				visit(string(node.Language(src)), node.Lines())
			}
		}
		return ast.WalkContinue, nil
	})
}

type markdownKey struct {
	kind             ast.NodeKind
	language, source string
}

type markdownView struct {
	renderer renderer.Renderer
	previous map[markdownKey]markdownPart
}

type markdownPart struct {
	lines   []string
	headers []codeHeader
}

func markdownOptions(width int, p Palette) glam.Options {
	dark := p.Dark
	if !dark && p.Background != "" {
		// Older controllers only send the colors.
		r, g, b, _ := p.Background.RGBA()
		dark = r+g+b <= 3*32767
	}
	style, syntax := styles.LightStyleConfig, "modus-operandi"
	if dark {
		style, syntax = styles.DarkStyleConfig, "modus-vivendi"
	}
	noMargin := uint(0)
	style.Document.Margin = &noMargin
	style.Document.Color = nil
	if p.Accent != "" {
		accent, surface := string(p.Accent), string(p.Surface)
		style.Heading.Color = &accent
		style.H1.Color, style.H1.BackgroundColor = &accent, nil
		style.H6.Color = &accent
		style.LinkText.Color, style.Link.Color = &accent, &accent
		inline := accent
		if !dark && p.Text != "" {
			// Light themes can have a bright accent on a gray surface.
			inline = string(p.Text)
		}
		style.Code.Color, style.Code.BackgroundColor = &inline, &surface
	}
	// Glamour registers its bundled syntax colors under a single process-wide
	// name. Use separate high-contrast Chroma themes so switching or previewing
	// a theme also recolors code that was already on screen.
	style.CodeBlock.Chroma = nil
	style.CodeBlock.Color = nil
	profile := lipgloss.ColorProfile()
	formatter := "terminal256"
	switch {
	case profile == termenv.Ascii:
		syntax = ""
	case p.Background == "" || profile == termenv.ANSI:
		// Bold and italic tokens inherit the terminal's own foreground.
		syntax = "bw"
	case profile == termenv.TrueColor:
		formatter = "terminal16m"
	}
	style.CodeBlock.Theme = syntax
	return glam.Options{
		Styles: style, WordWrap: max(width, 12), ColorProfile: profile,
		ChromaFormatter: formatter, PreserveNewLines: true,
	}
}

func (md *markdownView) reset(width int, p Palette) {
	options := markdownOptions(width, p)
	// Reserve a row inside Glamour's layout, including nested quotes and
	// lists. clean strips NUL from the input before parsing.
	options.Styles.CodeBlock.BlockPrefix = "\x00\n"
	md.renderer = renderer.NewRenderer(renderer.WithNodeRenderers(
		util.Prioritized(glam.NewRenderer(options), 1000),
	))
	md.previous = nil
}

// Only SGR styling may reach the terminal. An HTML entity in Markdown can
// decode to a control after the initial sanitization, so filter the result too.
var markdownControls = regexp.MustCompile("\x1b\\[[0-9;:]*m|[\\x00-\\x08\\x0b-\\x1f\\x7f-\\x{9f}]")

func styledMarkdown(s string) string {
	return markdownControls.ReplaceAllStringFunc(s, func(token string) string {
		if strings.HasPrefix(token, "\x1b[") {
			return token
		}
		return ""
	})
}

func transcriptLines(value string, width int) []string {
	value = strings.ReplaceAll(value, "\t", "    ")
	return strings.Split(ansi.Hardwrap(value, width, true), "\n")
}

func layoutMarkdown(value string, doc ast.Node, source []byte, width int, p Palette) markdownPart {
	value = strings.Trim(value, "\n")
	var part markdownPart
	if value == "" {
		return part
	}
	var languages []string
	if strings.ContainsRune(value, 0) {
		walkCode(doc, source, func(language string, _ *text.Segments) {
			languages = append(languages, language)
		})
	}
	if len(languages) == 0 || strings.Count(value, "\x00") != len(languages) {
		part.lines = transcriptLines(styledMarkdown(value), width)
		return part
	}
	for row := range strings.SplitSeq(value, "\n") {
		if strings.ContainsRune(row, 0) {
			line, header := codeHeading(languages[len(part.headers)], width, p, "Expand")
			header.row = len(part.lines)
			part.headers = append(part.headers, header)
			part.lines = append(part.lines, line)
		} else {
			row = styledMarkdown(row)
			// Glamour pads to the full width before tabs expand. Remove
			// that padding so each tab doesn't produce a blank wrapped row.
			if strings.ContainsRune(row, '\t') || width < 12 {
				row = ansi.Truncate(row, ansi.StringWidth(strings.TrimRight(ansi.Strip(row), " ")), "")
			}
			if len(part.lines) == 0 && strings.TrimSpace(ansi.Strip(row)) == "" {
				continue
			}
			part.lines = append(part.lines, transcriptLines(row, width)...)
		}
	}
	if n := len(part.lines); n > 0 && strings.TrimSpace(ansi.Strip(part.lines[n-1])) == "" {
		part.lines = part.lines[:n-1]
	}
	return part
}

// Reparse the whole message so setext headings, table delimiters and link
// definitions can change earlier markup. Reuse only independently renderable
// blocks from the previous frame. Re-highlighting every finished fence made
// long replies expensive in the initial prototype.
func (md *markdownView) render(r *renderedEntry, width int, p Palette) {
	active := r.entry.Active
	src := []byte(clean(r.entry.Body))
	doc := chatMarkdown.Parser().Parse(text.NewReader(src))

	var cache map[markdownKey]markdownPart
	if active {
		cache = make(map[markdownKey]markdownPart)
	}
	start := len(r.lines)
	for n := doc.FirstChild(); n != nil; n = doc.FirstChild() {
		sub := ast.NewDocument()
		doc.RemoveChild(doc, n)
		sub.AppendChild(sub, n)
		key := markdownKey{}
		if active || len(md.previous) > 0 {
			switch node := n.(type) {
			case *ast.FencedCodeBlock:
				key = markdownKey{n.Kind(), string(node.Language(src)), string(node.Lines().Value(src))}
			case *ast.CodeBlock:
				key = markdownKey{kind: n.Kind(), source: string(node.Lines().Value(src))}
			case *ast.Paragraph:
				body := node.Lines().Value(src)
				if len(body) > 0 && !bytes.ContainsRune(body, '[') {
					key = markdownKey{kind: n.Kind(), source: string(body)}
				}
			}
		}
		part, ok := md.previous[key]
		if !ok {
			var out bytes.Buffer
			if err := md.renderer.Render(&out, src, sub); err != nil {
				r.headers = nil
				r.lines = append(r.lines[:start], transcriptLines(string(src), width)...)
				return
			}
			part = layoutMarkdown(out.String(), sub, src, width, p)
		}
		if active && key.kind != 0 {
			cache[key] = part
		}
		if len(part.lines) == 0 {
			continue
		}
		if len(r.lines) > start {
			r.lines = append(r.lines, "")
		}
		for _, header := range part.headers {
			header.row += len(r.lines)
			r.headers = append(r.headers, header)
		}
		r.lines = append(r.lines, part.lines...)
	}
	md.previous = cache
}
