package main

import (
	"fmt"
	"path"
	"slices"
	"sort"
	"strings"
	"unicode"
	"unicode/utf8"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"
	"github.com/charmbracelet/x/ansi"
	"github.com/rivo/uniseg"
)

// Bubble Tea 1.x exposes unknown CSI sequences as fmt.Stringer values.
// Map Kitty CSI-u and xterm modifyOtherKeys Shift+Enter to Ctrl+J.
func csiString(sequence string) string { return fmt.Sprintf("?CSI%+v?", []byte(sequence)) }

func normalizeEnter(msg tea.Msg) tea.Msg {
	if _, ok := msg.(tea.KeyMsg); ok {
		return msg
	}
	if seq, ok := msg.(fmt.Stringer); ok {
		switch seq.String() {
		case csiString("13;2u"), csiString("13;2:1u"), csiString("27;2;13~"):
			return tea.KeyMsg{Type: tea.KeyCtrlJ}
		}
	}
	return msg
}

// Editing positions are byte offsets on grapheme boundaries. The display and
// vertical cursor motion share the same cell map, including soft wraps.
type draft struct {
	text           string
	cursor, anchor int
}

func (d draft) selection() (int, int) {
	return min(d.cursor, d.anchor), max(d.cursor, d.anchor)
}

type caret struct{ offset, row, col int }

type suggestion struct {
	Command
	alias string
}

type Composer struct {
	HasImages, Blurred bool
	draft
	undo, redo []draft
	layoutText string
	width, top int
	points     []caret

	history []string
	back    int // distance from end of history, zero for the unsent draft
	saved   string
	// Keep the listing ID through local edits, undo and history navigation.
	checkpoint string

	commands   []Command
	files      []string
	mentioning bool
	items      []suggestion
	highlight  int
	hit        []int // option index for each rendered menu line
}

func (c *Composer) Configure(commands []Command, history []string) {
	if commands != nil && !slices.EqualFunc(commands, c.commands, func(a, b Command) bool {
		return a.Name == b.Name && a.Description == b.Description && a.NeedsArg == b.NeedsArg && a.Confirm == b.Confirm && slices.Equal(a.Aliases, b.Aliases)
	}) {
		c.commands = commands
		if c.Completing() && !c.mentioning {
			c.complete()
		}
	}
	if history != nil {
		if c.back > 0 && (c.back > len(history) || history[len(history)-c.back] != c.text) {
			c.back, c.saved = 0, ""
		}
		c.history = history
	}
}

func (c *Composer) Text() string { return c.text }

func editText(value string) string {
	s := strings.ReplaceAll(value, "\r\n", "\n")
	return clean(strings.ReplaceAll(s, "\r", "\n"))
}

// A replacement from the controller (undo, history pick or rejected submit)
// starts a fresh edit. In particular it must not reopen a dismissed menu.
func (c *Composer) SetText(value string) {
	c.setDraft(value)
	c.back, c.saved = 0, ""
	c.checkpoint = ""
}

func (c *Composer) preparedRewind() bool {
	if c.checkpoint == "" {
		return false
	}
	words := strings.Fields(c.text)
	return len(words) > 0 && (strings.EqualFold(words[0], "/undo") || strings.EqualFold(words[0], "/rewind"))
}

func (c *Composer) invalidateCheckpoint() {
	if c.preparedRewind() {
		c.SetText("")
	} else if c.checkpoint != "" {
		// An unrelated edit may still have the old command in its undo stack.
		// Never let a restored command become an ordinary unguarded submit.
		c.checkpoint = "expired"
	}
}

func (c *Composer) setDraft(value string) {
	text := editText(value)
	c.draft = draft{text, len(text), len(text)}
	c.undo, c.redo = nil, nil
	c.top = 0
	c.dismiss()
}

func (c *Composer) move(pos int, selecting bool) {
	c.cursor = pos
	if !selecting {
		c.anchor = pos
	}
}

func (c *Composer) replace(start, end int, value string) {
	if start == end && value == "" {
		return
	}
	// Bound the history retained after large pastes. Always allow one undo.
	c.undo = append(c.undo, c.draft)
	size := len(c.text)
	for i := len(c.undo) - 2; i >= 0; i-- {
		size += len(c.undo[i].text)
		if len(c.undo)-i > 100 || size > 4<<20 {
			clear(c.undo[:i+1])
			c.undo = c.undo[i+1:]
			break
		}
	}
	c.redo = nil
	c.text = c.text[:start] + value + c.text[end:]
	c.move(start+len(value), false)
	c.back, c.saved = 0, ""
}

func (c *Composer) Insert(value string) {
	if text := editText(value); text != "" {
		a, b := c.selection()
		c.replace(a, b, text)
		c.complete()
	}
}

func (c *Composer) restore(from, to *[]draft) {
	if n := len(*from); n > 0 {
		*to = append(*to, c.draft)
		c.draft = (*from)[n-1]
		(*from)[n-1] = draft{}
		*from = (*from)[:n-1]
		c.back, c.saved = 0, ""
	}
}

func (c *Composer) layout(width int) int {
	if width == 0 {
		width = 78
	}
	if c.width != width || c.layoutText != c.text {
		c.width, c.layoutText = width, c.text
		c.points = c.points[:0]
		row, col := 0, 0
		for g := uniseg.NewGraphemes(c.text); g.Next(); {
			start, _ := g.Positions()
			w := g.Width()
			if g.Str() == "\t" {
				w = 4
			}
			if col > 0 && col+w > width {
				row++
				col = 0
			}
			c.points = append(c.points, caret{start, row, col})
			if g.Str() == "\n" {
				row++
				col = 0
			} else {
				col += w
			}
		}
		c.points = append(c.points, caret{len(c.text), row, col})
	}
	// A newly inserted combining mark or ZWJ can join adjacent graphemes.
	index := sort.Search(len(c.points), func(i int) bool { return c.points[i].offset >= c.cursor })
	if c.cursor != c.points[index].offset {
		c.move(c.points[index].offset, false)
	}
	return index
}

func (c *Composer) pointAt(row, col int) int {
	i := sort.Search(len(c.points), func(i int) bool {
		p := c.points[i]
		return p.row > row || p.row == row && p.col > col
	})
	return max(0, i-1)
}

func (c *Composer) adjacent(step int, word bool) int {
	i := c.layout(c.width)
	if !word {
		return c.points[max(0, min(i+step, len(c.points)-1))].offset
	}
	// Move over whitespace and the next word in the chosen direction.
	seenWord := false
	for i+step >= 0 && i+step < len(c.points) {
		offset := c.points[min(i, i+step)].offset
		r, _ := utf8.DecodeRuneInString(c.text[offset:])
		space := unicode.IsSpace(r)
		if space && seenWord {
			break
		}
		seenWord = !space
		i += step
	}
	return c.points[i].offset
}

func (c *Composer) line() (int, int) {
	left := strings.LastIndexByte(c.text[:c.cursor], '\n') + 1
	right := strings.IndexByte(c.text[c.cursor:], '\n')
	if right < 0 {
		return left, len(c.text)
	}
	return left, c.cursor + right
}

func (c *Composer) vertical(older, selecting, queued bool) Action {
	i := c.layout(c.width)
	p := c.points[i]
	row := p.row + 1
	if older {
		row = p.row - 1
	}
	if row >= 0 && row <= c.points[len(c.points)-1].row {
		c.move(c.points[c.pointAt(row, p.col)].offset, selecting)
		c.dismiss()
		return Action{}
	}
	if selecting {
		return Action{}
	}
	// Only the visual boundaries of a draft can move through history.
	if older {
		if c.back == 0 && queued && strings.TrimSpace(c.text) == "" {
			return Action{Kind: "takeback"}
		}
		if c.back >= len(c.history) {
			return Action{}
		}
		if c.back == 0 {
			c.saved = c.text
		}
		c.back++
		c.setDraft(c.history[len(c.history)-c.back])
		c.layout(c.width)
		c.move(c.points[c.pointAt(0, c.width)].offset, false)
	} else if c.back > 0 {
		c.back--
		if c.back == 0 {
			c.setDraft(c.saved)
			c.saved = ""
		} else {
			c.setDraft(c.history[len(c.history)-c.back])
		}
	}
	return Action{}
}

// The server supplies a git-aware, bounded file listing for each new mention.
// Rank locally while typing to avoid a round trip on every character.
func (c *Composer) SetFiles(files []string) {
	c.files = files
	if c.mentioning {
		c.complete()
	}
}

func (c *Composer) mention() (int, string, bool) {
	before := c.text[:c.cursor]
	start := 0
	if i := strings.LastIndexFunc(before, unicode.IsSpace); i >= 0 {
		_, size := utf8.DecodeRuneInString(before[i:])
		start = i + size
	}
	if start >= len(before) || before[start] != '@' {
		return 0, "", false
	}
	return start, before[start+1:], true
}

func matchFiles(query string, files []string) []suggestion {
	type match struct {
		rank, length int
		name         string
	}
	var matches []match
	query = strings.ToLower(query)
	for _, file := range files {
		rank := 0
		if query != "" {
			s := strings.ToLower(file)
			switch {
			case strings.Contains(path.Base(s), query):
			case strings.Contains(s, query):
				rank = 1
			default:
				rank = 2
				for _, ch := range query {
					i := strings.IndexRune(s, ch)
					if i < 0 {
						rank = -1
						break
					}
					s = s[i+utf8.RuneLen(ch):]
				}
			}
		}
		if rank >= 0 {
			matches = append(matches, match{rank, utf8.RuneCountInString(file), file})
			if query == "" && len(matches) == 20 {
				break
			}
		}
	}
	if query != "" {
		slices.SortFunc(matches, func(a, b match) int {
			if a.rank != b.rank {
				return a.rank - b.rank
			}
			if a.length != b.length {
				return a.length - b.length
			}
			return strings.Compare(a.name, b.name)
		})
	}
	var out []suggestion
	for _, m := range matches[:min(20, len(matches))] {
		out = append(out, suggestion{Command: Command{Name: m.name}})
	}
	return out
}

func (c *Composer) dismiss() {
	c.items, c.hit = nil, nil
	c.highlight = 0
	c.mentioning = false
}

func (c *Composer) Completing() bool { return len(c.items) > 0 }

func (c *Composer) Hint() string {
	if !c.Completing() {
		return ""
	}
	if c.mentioning {
		return "↑↓ choose · Enter or Tab insert · Esc close"
	}
	return "↑↓ choose · Enter run · Tab fill in · Esc close"
}

func (c *Composer) complete() Action {
	wasMentioning := c.mentioning
	c.dismiss()
	if !strings.HasPrefix(c.text, "/") || strings.Contains(c.text, "\n") {
		if _, query, ok := c.mention(); ok {
			c.mentioning = true
			c.items = matchFiles(query, c.files)
			if !wasMentioning {
				return Action{Kind: "files"}
			}
		}
		return Action{}
	}
	prefix := strings.ToLower(c.text)
	names := make(map[string]bool, len(c.commands))
	for _, cmd := range c.commands {
		names[cmd.Name] = true
	}
	var aliases []suggestion
	for _, cmd := range c.commands {
		if strings.HasPrefix(cmd.Name, prefix) {
			c.items = append(c.items, suggestion{Command: cmd})
			continue
		}
		for _, alias := range cmd.Aliases {
			if !names[alias] && strings.HasPrefix(alias, prefix) {
				aliases = append(aliases, suggestion{cmd, alias})
				break
			}
		}
	}
	c.items = append(c.items, aliases...)
	// A full command wins over longer names. A real command or skill can
	// shadow an alias, which is why we check exact names first.
	for i, item := range c.items {
		if item.Name == prefix || !names[prefix] && slices.Contains(item.Aliases, prefix) {
			c.highlight = i
			break
		}
	}
	return Action{}
}

// A path can follow closed quotes, including a previous file completion.
// Decline complex shell syntax whose quoting is ambiguous here.
func canQuoteShellPath(prefix string) bool {
	var quote byte
	for i := 0; i < len(prefix); i++ {
		ch := prefix[i]
		switch {
		case ch == quote:
			quote = 0
		case quote == '\'':
			continue
		case ch == '\\':
			i++
			if i == len(prefix) {
				return false
			}
		case ch == '`' || ch == '$':
			return false
		case quote == 0 && (ch == '\'' || ch == '"'):
			quote = ch
		case quote == 0 && (ch == '#' || strings.HasPrefix(prefix[i:], "<<")):
			// Comments and here-documents change how quotes are parsed.
			return false
		}
	}
	return quote == 0
}

// Both @ completion and the workspace picker insert untrusted file names.
// Submission trims the whole draft before interpreting shell and slash commands.
func (c *Composer) insertPath(name string) Action {
	start, end := c.selection()
	if pos, _, ok := c.mention(); ok && start == end {
		start = pos
	}
	name = editText(name)
	before := c.text[:start]
	switch prefix := strings.TrimSpace(before); {
	case prefix == "":
		if trimmed := strings.TrimSpace(name); strings.HasPrefix(trimmed, "!") || strings.HasPrefix(trimmed, "/") {
			name = "./" + name
		}
	case strings.HasPrefix(prefix, "!"):
		// Treat each path as one shell word. Avoid guessing how to escape
		// inside an existing quoted string, substitution or escape sequence.
		if !canQuoteShellPath(before) {
			c.dismiss()
			return Action{Kind: "toast", Value: "Insert paths outside shell quotes and substitutions"}
		}
		name = "'" + strings.ReplaceAll(name, "'", "'\\''") + "'"
	}
	if prev, _ := utf8.DecodeLastRuneInString(before); start > 0 && !unicode.IsSpace(prev) {
		name = " " + name
	}
	c.replace(start, end, name+" ")
	c.dismiss()
	return Action{}
}

func (c *Composer) accept(tab bool) Action {
	if c.Completing() {
		item := c.items[c.highlight]
		if c.mentioning {
			return c.insertPath(item.Name)
		}
		lower := strings.ToLower(c.text)
		exact := item.Name == lower || (slices.Contains(item.Aliases, lower) &&
			!slices.ContainsFunc(c.commands, func(cmd Command) bool { return cmd.Name == lower }))
		if tab || !exact {
			name := item.Name
			if !tab && item.NeedsArg {
				name += " "
			}
			c.replace(0, len(c.text), name)
			c.dismiss()
			if tab || item.NeedsArg || item.Confirm {
				return Action{}
			}
		}
	}
	text := strings.TrimSpace(c.text)
	if text == "" && !c.HasImages {
		return Action{}
	}
	action := Action{Kind: "submit", Value: text}
	if c.preparedRewind() {
		action.Kind, action.ID = "rewind", c.checkpoint
	}
	c.SetText("")
	return action
}

// Route only possible image drops to the controller, which validates paths
// and file contents. Ordinary bracketed pastes stay entirely in the editor.
func possibleImageDrop(s string) bool {
	if len(s) > 4*8192 || utf8.RuneCountInString(s) > 8192 {
		return false
	}
	s = strings.TrimRight(strings.TrimSpace(s), "'\"")
	switch strings.ToLower(path.Ext(s)) {
	case ".png", ".jpg", ".jpeg", ".gif", ".webp":
		return true
	}
	return false
}

// Key consumes editor shortcuts only. Application navigation, focus and
// cancellation fall through to the parent after completion has first refusal.
func (c *Composer) Key(key tea.KeyMsg, queued bool) (bool, Action) {
	if key.Alt && key.Type != tea.KeyEnter && key.Type != tea.KeyBackspace && key.Type != tea.KeyDelete {
		return false, Action{}
	}
	if c.Completing() {
		switch key.Type {
		case tea.KeyEsc:
			c.dismiss()
			return true, Action{}
		case tea.KeyTab:
			return true, c.accept(true)
		case tea.KeyUp:
			c.highlight = max(0, c.highlight-1)
			return true, Action{}
		case tea.KeyDown:
			c.highlight = min(len(c.items)-1, c.highlight+1)
			return true, Action{}
		}
	}
	a, b := c.selection()
	switch key.Type {
	case tea.KeyEnter, tea.KeyCtrlJ:
		if key.Type == tea.KeyEnter && !key.Alt {
			return true, c.accept(false)
		}
		c.Insert("\n")
		return true, Action{Kind: "newline"}
	case tea.KeyRunes, tea.KeySpace:
		text := string(key.Runes)
		if key.Type == tea.KeySpace {
			text = " "
		}
		if key.Paste && possibleImageDrop(text) {
			return true, Action{Kind: "paste", Value: text}
		}
		if value := editText(text); value != "" {
			c.replace(a, b, value)
		}
		if !key.Paste && text == "\n" {
			c.dismiss()
			return true, Action{Kind: "newline"}
		}
	case tea.KeyCtrlR:
		return true, Action{Kind: "history"}
	case tea.KeyCtrlV:
		return true, Action{Kind: "clipboard"}
	case tea.KeyCtrlX:
		if a == b {
			a, b = c.line()
			b = min(b+1, len(c.text))
		}
		cut := c.text[a:b]
		c.replace(a, b, "")
		c.dismiss()
		return true, Action{Kind: "copy", Value: cut}
	case tea.KeyCtrlZ:
		c.restore(&c.undo, &c.redo)
	case tea.KeyCtrlY:
		c.restore(&c.redo, &c.undo)
	case tea.KeyUp, tea.KeyDown, tea.KeyShiftUp, tea.KeyShiftDown:
		older := key.Type == tea.KeyUp || key.Type == tea.KeyShiftUp
		selecting := key.Type == tea.KeyShiftUp || key.Type == tea.KeyShiftDown
		return true, c.vertical(older, selecting, queued)
	case tea.KeyLeft, tea.KeyShiftLeft, tea.KeyCtrlLeft, tea.KeyCtrlShiftLeft:
		selecting := key.Type == tea.KeyShiftLeft || key.Type == tea.KeyCtrlShiftLeft
		pos := c.adjacent(-1, key.Type == tea.KeyCtrlLeft || key.Type == tea.KeyCtrlShiftLeft)
		if a != b && !selecting {
			pos = a
		}
		c.move(pos, selecting)
	case tea.KeyRight, tea.KeyShiftRight, tea.KeyCtrlRight, tea.KeyCtrlShiftRight:
		selecting := key.Type == tea.KeyShiftRight || key.Type == tea.KeyCtrlShiftRight
		pos := c.adjacent(1, key.Type == tea.KeyCtrlRight || key.Type == tea.KeyCtrlShiftRight)
		if a != b && !selecting {
			pos = b
		}
		c.move(pos, selecting)
	case tea.KeyCtrlA, tea.KeyHome, tea.KeyShiftHome:
		start, _ := c.line()
		c.move(start, key.Type == tea.KeyShiftHome)
	case tea.KeyCtrlE, tea.KeyEnd, tea.KeyShiftEnd:
		_, end := c.line()
		c.move(end, key.Type == tea.KeyShiftEnd)
	case tea.KeyF6:
		c.anchor, c.cursor = c.line()
	case tea.KeyF7:
		c.anchor, c.cursor = 0, len(c.text)
	case tea.KeyBackspace, tea.KeyCtrlH, tea.KeyCtrlW:
		if a == b {
			a = c.adjacent(-1, key.Type == tea.KeyCtrlW || key.Alt)
		}
		c.replace(a, b, "")
	case tea.KeyDelete, tea.KeyCtrlD:
		if a == b {
			b = c.adjacent(1, key.Alt)
		}
		c.replace(a, b, "")
	case tea.KeyCtrlU:
		start, _ := c.line()
		c.replace(start, c.cursor, "")
	case tea.KeyCtrlK:
		_, end := c.line()
		if end == c.cursor && end < len(c.text) {
			end++
		}
		c.replace(c.cursor, end, "")
	default:
		return false, Action{}
	}
	return true, c.complete()
}

func (c *Composer) Click(x, y int) Action {
	if y < 0 {
		return Action{}
	}
	if y < len(c.hit) {
		c.highlight = c.hit[y]
		return c.accept(false)
	}
	c.layout(c.width)
	row := c.top + y - len(c.hit)
	c.move(c.points[c.pointAt(row, max(0, x-2))].offset, false)
	c.dismiss()
	return Action{}
}

func (c *Composer) Drag(x, y int) {
	c.layout(c.width)
	row := c.top + max(0, y-len(c.hit))
	c.move(c.points[c.pointAt(row, max(0, x-2))].offset, true)
}

// A command description may include the usage, as "/rename NAME — ...".
func (item suggestion) description() (args, desc string) {
	desc = strings.Join(strings.Fields(clean(item.Description)), " ")
	if usage, rest, ok := strings.Cut(desc, " — "); ok && (usage == item.Name || strings.HasPrefix(usage, item.Name+" ")) {
		args = strings.TrimPrefix(usage, item.Name)
		desc = rest
	}
	if item.alias != "" {
		desc = item.alias + " · " + desc
	}
	return
}

func (c *Composer) menu(width, height int, p Palette) []string {
	c.hit = nil
	if height <= 0 || !c.Completing() {
		return nil
	}
	column := 12
	for _, item := range c.items {
		args, _ := item.description()
		column = max(column, ansi.StringWidth(item.Name+args))
	}
	column = min(24, column)
	var lines []string
	var selected int
	strong := lipgloss.NewStyle().Foreground(p.Accent).Bold(true)
	muted := lipgloss.NewStyle().Foreground(p.Muted)
	for i, item := range c.items {
		if i < c.highlight-height || i > c.highlight+height {
			continue
		}
		if i == c.highlight {
			selected = len(lines)
		}
		label := strings.NewReplacer("\n", " ", "\t", " ").Replace(clean(item.Name))
		args, desc := item.description()
		prefix := "  "
		if i == c.highlight {
			prefix = strong.Render("› ")
		}
		left := label
		if !c.mentioning {
			if strings.HasPrefix(label, strings.ToLower(c.text)) && c.text != "" {
				n := len(strings.ToLower(c.text))
				left = strong.Underline(true).Render(label[:n]) + strong.Render(label[n:])
			} else {
				left = strong.Render(label)
			}
			left += lipgloss.NewStyle().Italic(true).Render(args)
		}
		full := prefix + left
		if desc != "" {
			usage := ansi.StringWidth(label + args)
			indent := max(column, usage) + 4
			if i == c.highlight && width-indent >= 12 {
				desc = ansi.Wrap(desc, width-indent, "")
			}
			for j, line := range strings.Split(desc, "\n") {
				if j == 0 {
					full += strings.Repeat(" ", indent-usage-2)
				} else {
					full = strings.Repeat(" ", indent)
				}
				full += muted.Render(line)
				lines = append(lines, ansi.Truncate(full, width, "…"))
				c.hit = append(c.hit, i)
			}
		} else {
			lines = append(lines, ansi.Truncate(full, width, "…"))
			c.hit = append(c.hit, i)
		}
	}
	// Keep the highlighted row and its expanded description in view.
	end := selected + 1
	for end < len(c.hit) && c.hit[end] == c.highlight {
		end++
	}
	start := max(0, min(selected, end-height))
	last := min(start+height, len(lines))
	c.hit = c.hit[start:last]
	return lines[start:last]
}

func (c *Composer) View(width, maxHeight int, busy bool, p Palette) string {
	if width < 1 || maxHeight < 1 {
		return ""
	}
	idx := c.layout(max(1, width-3)) // prompt and cursor
	rows := c.points[len(c.points)-1].row + 1
	height := min(maxHeight, rows, 6)
	if c.Completing() && maxHeight > 1 {
		height = min(height, maxHeight-1)
	}
	c.top = max(0, min(c.top, rows-height, c.points[idx].row))
	c.top = max(c.top, c.points[idx].row-height+1)
	lines := c.menu(width, min(maxHeight-height, 6), p)
	color := p.Accent
	if busy {
		color = p.Warn
	}
	prompt := lipgloss.NewStyle().Foreground(color).Bold(true).Render("❯ ")
	cursor := lipgloss.NewStyle().Reverse(true)
	selected := lipgloss.NewStyle().Foreground(p.Accent).Reverse(true)
	a, b := c.selection()
	k := c.pointAt(c.top, 0)
	for row := c.top; row < c.top+height; row++ {
		var line strings.Builder
		if row == c.top {
			line.WriteString(prompt)
		} else {
			line.WriteString("  ")
		}
		if c.text == "" {
			placeholder := "Message…"
			if !c.Blurred {
				line.WriteString(cursor.Render("M"))
				placeholder = placeholder[1:]
			}
			line.WriteString(lipgloss.NewStyle().Foreground(p.Muted).Render(placeholder))
		} else {
			for ; k < len(c.points) && c.points[k].row == row; k++ {
				pos := c.points[k].offset
				glyph := ""
				if k+1 < len(c.points) {
					glyph = c.text[pos:c.points[k+1].offset]
				}
				switch glyph {
				case "\t":
					glyph = "    "
				case "\n":
					glyph = ""
				}
				if k == idx && !c.Blurred {
					if glyph == "" {
						glyph = " "
					}
					line.WriteString(cursor.Render(glyph))
				} else if a <= pos && pos < b {
					line.WriteString(selected.Render(glyph))
				} else {
					line.WriteString(glyph)
				}
			}
		}
		lines = append(lines, ansi.Truncate(line.String(), width, ""))
	}
	return strings.Join(lines, "\n")
}
