package main

import (
	"fmt"
	"strconv"
	"strings"

	"github.com/charmbracelet/bubbles/viewport"
	tea "github.com/charmbracelet/bubbletea"
	glam "github.com/charmbracelet/glamour/ansi"
	"github.com/charmbracelet/lipgloss"
	"github.com/charmbracelet/x/ansi"
	"github.com/charmbracelet/x/cellbuf"
)

// Positions are terminal cells relative to the rendered message. Keep the
// controls on one line even with a long or double-width language name.
type codeHeader struct {
	row, copyX, actionX int
}

func codeHeading(language string, width int, p Palette, action string) (string, codeHeader) {
	label := panelLine(language)
	if label == "" {
		label = "plain"
	}
	buttons := "Copy  " + action
	if width >= 24 {
		width-- // leave a cell between the actions and a side pane
	}
	room := width - len(buttons) - 2
	header := codeHeader{copyX: -1, actionX: -1}
	if room < 1 {
		return ansi.Truncate(label, width, "…"), header
	}
	label = ansi.Truncate(label, room, "…")
	rule := strings.Repeat("─", max(0, room-ansi.StringWidth(label)))
	header.copyX = width - len(buttons)
	header.actionX = header.copyX + len("Copy  ")
	style := lipgloss.NewStyle().Bold(true).Foreground(p.Text)
	link := style
	if p.Dark || p.Background == "" {
		link = link.Foreground(p.Accent)
	}
	return style.Render(label) + " " + tint(p.Muted, rule) + " " + link.Render(buttons), header
}

func (h codeHeader) copyHit(x int) bool {
	return h.copyX >= 0 && x >= h.copyX && x < h.copyX+len("Copy")
}

func (h codeHeader) actionHit(x int, action string) bool {
	return h.actionX >= 0 && x >= h.actionX && x < h.actionX+len(action)
}

func (b codeBlock) copy() Action {
	return Action{Kind: "copy", ID: "code", Value: b.code}
}

func (t *Transcript) headerClick(r renderedEntry, index, x int) Action {
	h := r.headers[index]
	if !h.copyHit(x) && !h.actionHit(x, "Expand") {
		return Action{}
	}
	t.selection.Clear()
	// Read the original segments only on demand. A streamed block may be
	// incomplete and the displayed lines have already lost tabs and CRs.
	blocks := codeBlocks(r.entry.Body)
	if len(blocks) != len(r.headers) {
		return Action{Kind: "toast", Value: "Could not locate this code block. Use Ctrl+B to choose one."}
	}
	if h.copyHit(x) {
		return blocks[index].copy()
	}
	t.expandCode(blocks[index])
	return Action{}
}

// OpenCode prefers the focused message, falling back to the latest code in
// the conversation. Ctrl+B stays scoped strictly to the focused message.
func (t *Transcript) OpenCode() Action {
	t.layout()
	var blocks []codeBlock
	if item := t.target(t.focus); item != nil {
		blocks = codeBlocks(t.entries[item.index].Body)
	}
	for i := len(t.entries) - 1; i >= 0 && len(blocks) == 0; i-- {
		e := t.entries[i]
		if (t.Focused() && e.ID == t.focus.id) || (e.Role != "assistant" && e.Role != "user") {
			continue
		}
		if strings.Contains(e.Body, "```") || strings.Contains(e.Body, "~~~") ||
			strings.Contains(e.Body, "    ") || strings.Contains(e.Body, "\t") {
			blocks = codeBlocks(e.Body)
		}
	}
	switch len(blocks) {
	case 0:
		return Action{Kind: "toast", Value: "No code blocks in this conversation."}
	case 1:
		t.expandCode(blocks[0])
	default:
		t.blocks, t.blockIndex = blocks, 0
	}
	return Action{}
}

// Keep a snapshot of the exact source while streaming continues underneath.
// The Bubbles viewport owns both scroll axes. Draw line numbers separately so
// horizontal scrolling and copying selected text never include the gutter.
type codeViewer struct {
	block         codeBlock
	port          viewport.Model
	numbers, wrap bool
	palette       Palette
	styled        []string
	sourceLines   []int
	header        codeHeader
	gutter        int
	visible       []string
	selection     TextSelection
}

func (t *Transcript) expandCode(block codeBlock) {
	t.viewer = &codeViewer{block: block, port: viewport.New(0, 0), numbers: true}
}

func (t *Transcript) viewerKey(k tea.KeyMsg) Action {
	v := t.viewer
	if k.Paste {
		return Action{}
	}
	switch k.String() {
	case "esc":
		t.viewer = nil
	case "c", "ctrl+y":
		return v.block.copy()
	case "n":
		v.numbers = !v.numbers
	case "w":
		v.wrap = !v.wrap
		v.port.Width = 0 // reflow without highlighting again
	case "home", "ctrl+home":
		v.port.GotoTop()
	case "end", "ctrl+end":
		v.port.GotoBottom()
	default:
		v.port, _ = v.port.Update(k)
	}
	v.selection.Clear()
	return Action{}
}

func (t *Transcript) viewerMouse(m tea.MouseMsg) Action {
	v := t.viewer
	if tea.MouseEvent(m).IsWheel() {
		v.selection.Clear()
		v.port, _ = v.port.Update(m)
		return Action{}
	}
	if m.Y == 0 && v.header.row == 0 && m.Action == tea.MouseActionPress && m.Button == tea.MouseButtonLeft {
		if v.header.copyHit(m.X) {
			return v.block.copy()
		}
		if v.header.actionHit(m.X, "Back") {
			t.viewer = nil
		}
		return Action{}
	}
	m.X -= v.gutter
	if v.header.row == 0 {
		m.Y--
	}
	if (m.Y < 0 || m.Y >= len(v.visible)) && !v.selection.Dragging() {
		return Action{}
	}
	return v.selection.Mouse(m, v.visible)
}

// Render the block directly so markup inside it stays literal. Disable
// Glamour margins and wrapping, leaving those to the viewport.
func (v *codeViewer) highlight(p Palette) {
	src := strings.ReplaceAll(clean(v.block.code), "\t", "    ")
	trailingNewline := strings.HasSuffix(src, "\n")
	options := markdownOptions(0, p)
	options.Styles.CodeBlock.Indent, options.Styles.CodeBlock.Margin = nil, nil
	options.Styles.CodeBlock.BlockPrefix, options.Styles.CodeBlock.BlockSuffix = "", ""
	elem := glam.CodeBlockElement{Code: src, Language: panelLine(v.block.language)}
	var out strings.Builder
	if options.Styles.CodeBlock.Theme != "" && elem.Render(&out, glam.NewRenderContext(options)) == nil {
		highlighted := styledMarkdown(out.String())
		if ansi.Strip(highlighted) == src {
			src = highlighted
		}
	}
	v.styled = strings.Split(src, "\n")
	if trailingNewline {
		// A highlighter may append a style reset after the final newline.
		v.styled = v.styled[:len(v.styled)-1]
	}
	v.palette = p
}

func (v *codeViewer) reflow(width int) {
	// Keep the same source line at the top after toggling wrap or resizing.
	top := 1
	if v.port.YOffset < len(v.sourceLines) {
		top = v.sourceLines[v.port.YOffset]
	}
	var lines []string
	v.sourceLines = v.sourceLines[:0]
	offset := 0
	for i, line := range v.styled {
		if i+1 == top {
			offset = len(lines)
		}
		if v.wrap {
			line = ansi.Hardwrap(line, width, true)
		}
		for row := range strings.SplitSeq(line, "\n") {
			lines = append(lines, row)
			v.sourceLines = append(v.sourceLines, i+1)
		}
	}
	v.port.Width = width
	content := strings.Join(lines, "\n")
	if strings.ContainsRune(content, '\x1b') {
		// The viewport can start mid-token. Carry active colors across
		// existing newlines without adding word breaks to the code.
		content = cellbuf.Wrap(content, len(content), "")
	}
	v.port.SetContent(content)
	v.port.SetYOffset(offset)
	v.port.SetXOffset(0)
	v.port.SetHorizontalStep(4)
	v.selection.Clear()
}

func (v *codeViewer) view(width, height int, p Palette) string {
	if v.styled == nil || v.palette != p {
		v.highlight(p)
		v.port.Width = 0
	}
	v.gutter = 0
	if size := len(strconv.Itoa(len(v.styled))) + 2; v.numbers && width >= size+4 {
		v.gutter = size
	}
	v.port.Height = max(1, height-2)
	if v.port.Width != width-v.gutter {
		v.reflow(width - v.gutter)
	}
	v.port.SetYOffset(v.port.YOffset)
	rows := make([]string, 0, height)
	v.header = codeHeader{row: -1, copyX: -1, actionX: -1}
	if height > 1 {
		line, header := codeHeading(v.block.language, width, p, "Back")
		v.header = header
		rows = append(rows, line)
	}
	v.visible = strings.Split(v.port.View(), "\n")
	for i, line := range v.visible {
		index := v.port.YOffset + i
		prefix := ""
		if v.gutter > 0 && index < len(v.sourceLines) {
			prefix = strings.Repeat(" ", v.gutter)
			if index == 0 || v.sourceLines[index] != v.sourceLines[index-1] {
				prefix = tint(p.Muted, fmt.Sprintf("%*d  ", v.gutter-2, v.sourceLines[index]))
			}
		}
		rows = append(rows, prefix+v.selection.Highlight(line, i))
	}
	if height > 2 {
		hint := "Esc back · c copy · n numbers · w wrap · ↑↓ scroll"
		if !v.wrap {
			hint += " · ←→ pan"
		}
		rows = append(rows, tint(p.Text, ansi.Truncate(hint, width, "…")))
	}
	return strings.Join(rows, "\n")
}
