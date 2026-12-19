package main

import (
	"bytes"
	"regexp"
	"slices"
	"strings"

	glam "github.com/charmbracelet/glamour/ansi"
	"github.com/charmbracelet/glamour/styles"
	"github.com/charmbracelet/lipgloss"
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
	content := func(lines *text.Segments) string {
		var b strings.Builder
		for i := 0; i < lines.Len(); i++ {
			line := lines.At(i)
			line.ForceNewline = false
			b.Write(line.Value(src))
		}
		return b.String()
	}
	_ = ast.Walk(doc, func(n ast.Node, entering bool) (ast.WalkStatus, error) {
		if entering {
			switch node := n.(type) {
			case *ast.CodeBlock:
				blocks = append(blocks, codeBlock{"", content(node.Lines())})
			case *ast.FencedCodeBlock:
				blocks = append(blocks, codeBlock{string(node.Language(src)), content(node.Lines())})
			}
		}
		return ast.WalkContinue, nil
	})
	return blocks
}

type markdownKey struct {
	kind             ast.NodeKind
	language, source string
}

type markdownView struct {
	renderer renderer.Renderer
	previous map[markdownKey]string
}

func (md *markdownView) reset(width int, p Palette) {
	style := styles.DarkStyleConfig
	if p.Background != "" {
		r, g, b, _ := p.Background.RGBA()
		if r+g+b > 3*32767 {
			style = styles.LightStyleConfig
		}
	}
	noMargin := uint(0)
	style.Document.Margin = &noMargin
	style.Document.Color = nil
	if p.Accent != "" {
		accent := string(p.Accent)
		style.Heading.Color = &accent
		style.LinkText.Color = &accent
	}
	md.renderer = renderer.NewRenderer(renderer.WithNodeRenderers(
		util.Prioritized(glam.NewRenderer(glam.Options{
			Styles: style, WordWrap: max(width, 12), ColorProfile: lipgloss.ColorProfile(), PreserveNewLines: true,
		}), 1000),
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

// Reparse the whole message so setext headings, table delimiters and link
// definitions can change earlier markup. Reuse only independently renderable
// blocks from the previous frame. Re-highlighting every finished fence made
// long replies expensive in the initial prototype.
func (md *markdownView) render(source string, active bool) string {
	src := []byte(clean(source))
	doc := chatMarkdown.Parser().Parse(text.NewReader(src))

	var cache map[markdownKey]string
	if active {
		cache = make(map[markdownKey]string)
	}
	var parts []string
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
				return clean(source)
			}
			part = strings.Trim(styledMarkdown(out.String()), "\n")
		}
		if active && key.kind != 0 {
			cache[key] = part
		}
		if part != "" {
			parts = append(parts, part)
		}
	}
	md.previous = cache
	return strings.Join(parts, "\n\n")
}
