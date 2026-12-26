package main

import (
	"fmt"
	"math"
	"strconv"
	"strings"

	"github.com/charmbracelet/lipgloss"
	"github.com/charmbracelet/x/ansi"
)

// PaneState mirrors the session counters in drove.tui.pane. Optional counts
// distinguish a measured zero from a provider that did not report usage.
type PaneState struct {
	Title, Location, Generated, Speed, Outcome, TTFT string
	ContextUsed                                      *int `json:"context_used"`
	ContextEstimated                                 bool `json:"context_estimated"`
	Resumed                                          bool
	ContextTotal                                     *int     `json:"context_total"`
	Threshold                                        *float64 `json:"threshold"`
	CompactStatus                                    string   `json:"compact_status"`
	InputTokens                                      string   `json:"input_tokens"`
	TotalTokens                                      string   `json:"total_tokens"`
	CostUSD                                          string   `json:"cost_usd"`
	SinceFork                                        bool     `json:"since_fork"`
	Turns, Compactions, Messages, Queued, Warnings   int
	Snapshots, Unsafe                                bool
	Files                                            *int
	AllowAll                                         bool   `json:"allow_all"`
	AllowLimits                                      bool   `json:"allow_limits"`
	LastReplyAt                                      string `json:"last_reply_at"`
	PromptTokens                                     *int   `json:"prompt_tokens"`
	CompletionTokens                                 *int   `json:"completion_tokens"`
	LastCostUSD                                      string `json:"last_cost_usd"`
	ToolStats                                        struct {
		Calls, Failed, Timed int
		TotalMS              int `json:"total_ms"`
		LastMS               int `json:"last_ms"`
	} `json:"tool_stats"`
	Plan []struct{ Content, Status string }
}

func panelLine(s string) string {
	return strings.Join(strings.Fields(clean(s)), " ")
}

func panelTruncate(s string, w int) string {
	size := ansi.StringWidth(s)
	if size <= w {
		return s
	}
	return ansi.Cut(s, 0, w/2) + "…" + ansi.Cut(s, size-(w-1)/2, size)
}

func panelCount(n int) string {
	s := strconv.Itoa(n)
	for i := len(s) - 3; i > 0; i -= 3 {
		s = s[:i] + "," + s[i:]
	}
	return s
}

func panelDuration(ms float64) string {
	switch {
	case ms < 1000:
		return fmt.Sprintf("%.0fms", ms)
	case ms < 60000:
		return fmt.Sprintf("%.1fs", ms/1000)
	default:
		return fmt.Sprintf("%dm %02ds", int(ms)/60000, int(ms)/1000%60)
	}
}

// allowLabel names Allow all, or that some tools still ask while it is on.
func (s PaneState) allowLabel() string {
	if s.AllowLimits {
		return "Allow most"
	}
	return "Allow all"
}

func panelPlural(n int, noun string) string {
	if n != 1 {
		noun += "s"
	}
	return fmt.Sprintf("%d %s", n, noun)
}

// The pane can redraw on every keystroke or stream event. Reuse its gradient
// until a measurement, resize or theme change affects the bar.
type paneSection struct {
	id, label string
}

var paneSections = []paneSection{
	{"context", "Context"},
	{"last_request", "Last request"},
	{"plan", "Plan"},
	{"tools", "Tools"},
	{"session", "Session"},
	{"workspace", "Workspace"},
}

// A paneHit maps a rendered row to a section toggle or to an action, so the
// figures in the pane open the view that explains or changes them.
type paneHit struct {
	row    int
	kind   string // "section" or "action"
	target string
	action Action
}

type sidePane struct {
	meter     contextMeter
	width     int
	palette   Palette
	bar       string
	collapsed map[string]bool
	hits      []paneHit
	offset    int
	resizing  bool
}

func (v *sidePane) IsCollapsed(id string) bool {
	return v.collapsed[id]
}

func (v *sidePane) Toggle(id string) {
	if v.collapsed == nil {
		v.collapsed = map[string]bool{}
	}
	v.collapsed[id] = !v.collapsed[id]
}

func (v *sidePane) SetAllCollapsed(collapsed bool) bool {
	changed := false
	if v.collapsed == nil {
		v.collapsed = map[string]bool{}
	}
	for _, section := range paneSections {
		changed = changed || v.collapsed[section.id] != collapsed
		v.collapsed[section.id] = collapsed
	}
	return changed
}

func (v *sidePane) Click(localY int) (bool, Action) {
	if localY < 0 {
		return false, Action{}
	}
	row := localY + v.offset
	for _, hit := range v.hits {
		if hit.row != row {
			continue
		}
		switch hit.kind {
		case "section":
			v.Toggle(hit.target)
			return true, Action{tip: "sections"}
		case "action":
			return true, hit.action
		}
	}
	return false, Action{}
}

func wrapText(text string, width int) []string {
	if width <= 0 {
		return []string{""}
	}
	var out []string
	for _, para := range strings.Split(clean(text), "\n") {
		para = strings.ReplaceAll(para, "\t", "    ")
		if para == "" {
			out = append(out, "")
			continue
		}
		wrapped := ansi.Wrap(para, width, "")
		for _, line := range strings.Split(wrapped, "\n") {
			if ansi.StringWidth(line) > width {
				out = append(out, strings.Split(ansi.Hardwrap(line, width, true), "\n")...)
			} else {
				out = append(out, line)
			}
		}
	}
	if len(out) == 0 {
		return []string{""}
	}
	return out
}

func planItemStyle(status string, p Palette) (glyph string, glyphColor, textColor lipgloss.Color, bold bool) {
	switch status {
	case "completed":
		return "✓", p.Good, p.Muted, false
	case "in_progress":
		return "▸", p.Accent, p.Text, true
	default:
		return "○", p.Muted, p.Text, false
	}
}

func planProgressBar(done, total, width int, p Palette) string {
	if width <= 0 || total <= 0 {
		return ""
	}
	fraction := max(0, min(1, float64(done)/float64(total)))
	eighths := int(math.Round(fraction * float64(width*8)))
	if fraction > 0 && eighths == 0 {
		eighths = 1
	}
	full, part := eighths/8, eighths%8
	fillColor := p.Primary
	if done >= total {
		fillColor = p.Good
	}
	fillStyle := lipgloss.NewStyle().Foreground(fillColor)
	emptyStyle := lipgloss.NewStyle().Foreground(p.Muted)
	var b strings.Builder
	if full > 0 {
		b.WriteString(fillStyle.Render(strings.Repeat("█", full)))
	}
	if full < width {
		if part > 0 {
			b.WriteString(fillStyle.Render(string(contextMeterEighths[part])))
		} else {
			b.WriteString(emptyStyle.Render("░"))
		}
		if rest := width - full - 1; rest > 0 {
			b.WriteString(emptyStyle.Render(strings.Repeat("░", rest)))
		}
	}
	return b.String()
}

func (v *sidePane) lines(s PaneState, width int, p Palette) []string {
	w := max(1, width-4)
	if p.Background == "" {
		// ANSI bright black may be indistinguishable from the terminal background.
		p.Muted = p.Text
	}
	v.hits = v.hits[:0]
	var lines []string
	add := func(text string, color lipgloss.Color, bold bool) {
		style := lipgloss.NewStyle().Foreground(color).Bold(bold)
		for _, line := range strings.Split(ansi.Hardwrap(clean(text), w, true), "\n") {
			lines = append(lines, style.Render(line))
		}
	}
	pair := func(label, value string, color lipgloss.Color) {
		if value == "" {
			return
		}
		label, value = panelLine(label), panelLine(value)
		padding := max(1, w-ansi.StringWidth(label)-ansi.StringWidth(value))
		add(label+strings.Repeat(" ", padding)+value, color, false)
	}
	styledPair := func(left, right string) {
		padding := max(1, w-ansi.StringWidth(left)-ansi.StringWidth(right))
		row := left + strings.Repeat(" ", padding) + right
		lines = append(lines, strings.Split(ansi.Hardwrap(row, w, true), "\n")...)
	}
	// link makes every row that draw appends open a; the first match wins in
	// Click, so a narrower link inside a wider one must be added first.
	link := func(a Action, draw func()) {
		start := len(lines)
		draw()
		for row := start; row < len(lines); row++ {
			v.hits = append(v.hits, paneHit{row: row, kind: "action", action: a})
		}
	}
	// linkPair underlines the label so rows that open something look different.
	linkPair := func(a Action, label, value string, color lipgloss.Color) {
		if value == "" {
			return
		}
		label, value = panelLine(label), panelLine(value)
		padding := max(1, w-ansi.StringWidth(label)-ansi.StringWidth(value))
		style := lipgloss.NewStyle().Foreground(color)
		row := style.Underline(true).Render(label) + style.Render(strings.Repeat(" ", padding)+value)
		link(a, func() { lines = append(lines, strings.Split(ansi.Hardwrap(row, w, true), "\n")...) })
	}
	command := func(cmd string) Action { return Action{Kind: "command", Value: cmd} }
	page := func(kind string) Action { return Action{Kind: "open-page", Value: kind} }
	anySection := false
	prevCollapsed := false
	heading := func(id, label, detail string, detailColor lipgloss.Color) bool {
		if !anySection {
			lines = append(lines, "")
			anySection = true
		} else if !prevCollapsed {
			lines = append(lines, "")
		}
		collapsed := v.collapsed[id]
		prevCollapsed = collapsed
		glyph := "▾ "
		if collapsed {
			glyph = "▸ "
		}
		left := glyph + strings.ToUpper(label) + " "
		suffix := ""
		if detail != "" {
			suffix = " " + panelLine(detail)
		}
		ruleLen := max(0, w-ansi.StringWidth(left)-ansi.StringWidth(suffix))
		if detailColor == "" {
			detailColor = p.Text
		}
		header := lipgloss.NewStyle().Foreground(p.Muted).Bold(true).Render(left) +
			lipgloss.NewStyle().Foreground(p.Muted).Render(strings.Repeat("─", ruleLen)) +
			lipgloss.NewStyle().Foreground(detailColor).Render(suffix)
		v.hits = append(v.hits, paneHit{row: len(lines), kind: "section", target: id})
		lines = append(lines, ansi.Truncate(header, w, "…"))
		return !collapsed
	}

	title := panelLine(s.Title)
	if title == "" {
		title = "New conversation"
	}
	link(Action{Kind: "prepare", Value: "/rename "}, func() { add(panelTruncate(title, 2*w), p.Text, true) })
	if s.Location != "" {
		add(panelTruncate(panelLine(s.Location), w), p.Muted, false)
	}
	label, speed := "Generated", s.Speed
	if s.SinceFork {
		label = "Since fork"
	}
	if speed == "" {
		speed = "—"
	}
	link(page("dashboard"), func() {
		if ansi.StringWidth(s.Generated+speed)+2 > w {
			pair(label, s.Generated, p.Good)
			pair("Speed", speed, p.Accent)
		} else {
			pair(label, "Last speed", p.Muted)
			pair(s.Generated, speed, p.Accent)
		}
		if s.CostUSD != "" {
			pair("Token cost", s.CostUSD, p.Accent)
			pair("Total spent", s.TotalTokens, p.Text)
		} else {
			pair("Token cost", s.TotalTokens, p.Text)
		}
		pair("Input", s.InputTokens, p.Text)
		if s.TotalTokens != "" || s.CostUSD != "" || s.InputTokens != "" {
			pair("Output", s.Generated, p.Text)
		}
	})

	prefix := ""
	if s.ContextEstimated {
		prefix = "~"
	}
	ctxDetail := ""
	ctxDetailColor := p.Text
	if v.collapsed["context"] && s.ContextUsed != nil {
		if meter, ok := s.meter(); ok {
			ctxDetail = fmt.Sprintf("%s%.0f%%", prefix, meter.fraction*100)
			if meter.warning() {
				ctxDetailColor = p.Warn
			}
		} else {
			ctxDetail = prefix + panelCount(*s.ContextUsed) + " tok"
		}
	}
	if heading("context", "Context", ctxDetail, ctxDetailColor) {
		link(command("/context"), func() {
			colour := p.Muted
			distance := s.CompactStatus
			threshold, setting := 1.0, "off"
			if s.Threshold != nil {
				threshold = *s.Threshold
				setting = strconv.FormatFloat(threshold*100, 'f', -1, 64) + "%"
			}
			switch {
			case s.ContextUsed == nil:
				add("Not reported yet", p.Muted, false)
				if s.ContextTotal != nil && *s.ContextTotal > 0 {
					add("Window "+panelCount(*s.ContextTotal)+" tokens", p.Text, false)
				}
			case s.ContextTotal == nil || *s.ContextTotal <= 0:
				add(prefix+panelCount(*s.ContextUsed)+" tokens · size unknown", p.Text, false)
			default:
				used, total := *s.ContextUsed, *s.ContextTotal
				meter, _ := s.meter()
				if meter.warning() {
					colour = p.Warn
				}
				counts := tint(p.Text, prefix+panelCount(used)) + tint(p.Muted, " / "+panelCount(total))
				styledPair(counts, meter.percent(p, false))
				if v.meter != meter || v.width != w || v.palette != p || v.bar == "" {
					v.meter, v.width, v.palette, v.bar = meter, w, p, meter.bar(w, p)
				}
				lines = append(lines, v.bar)
				if distance == "" {
					left := int(math.Ceil(float64(total)*threshold)) - used
					switch {
					case s.Threshold == nil:
						distance = prefix + panelCount(max(0, left)) + " tok free in window"
					case left > 0:
						distance = prefix + panelCount(left) + " tok to threshold"
					case s.ContextEstimated:
						distance = "Est. threshold reached"
					default:
						distance = "Threshold reached"
					}
				}
			}
			if s.ContextEstimated && s.ContextUsed != nil {
				estimate := "Estimated after compaction"
				if s.Resumed {
					estimate = "Estimated on resume"
				}
				add(estimate, p.Muted, false)
			}
			if s.Threshold != nil {
				styledPair(tint(p.Text, "Auto-compact"), tint(p.Accent, setting))
			} else {
				pair("Auto-compact", setting, p.Text)
			}
			if distance != "" {
				if s.CompactStatus != "" {
					colour = p.Warn
				}
				add(panelLine(distance), colour, false)
			}
		})
	}

	replyDetail := ""
	replyDetailColor := p.Text
	if v.collapsed["last_request"] && s.LastReplyAt != "" {
		replyDetail = s.LastReplyAt
		if s.Outcome == "Failed" {
			replyDetailColor = p.Bad
		} else if s.Outcome == "Stopped" {
			replyDetailColor = p.Warn
		}
	}
	if heading("last_request", "Last request", replyDetail, replyDetailColor) {
		link(command("/info"), func() {
			if s.LastReplyAt == "" {
				add("None yet", p.Muted, false)
			} else {
				color := p.Text
				if s.Outcome == "Failed" {
					color = p.Bad
				}
				if s.Outcome == "Stopped" {
					color = p.Warn
				}
				pair(s.Outcome, s.LastReplyAt, color)
				var in, out string
				if s.PromptTokens != nil {
					in = panelCount(*s.PromptTokens) + " tok"
				}
				if s.CompletionTokens != nil {
					out = panelCount(*s.CompletionTokens) + " tok"
				}
				combined := strings.TrimSuffix(in, " tok") + " / " + out
				if in != "" && out != "" && len(combined)+len("In / out ") <= w {
					pair("In / out", combined, p.Text)
				} else {
					pair("Input", in, p.Text)
					pair("Output", out, p.Text)
				}
				pair("Cost", s.LastCostUSD, p.Accent)
				pair("First token of turn", s.TTFT, p.Text)
			}
		})
	}
	if len(s.Plan) > 0 {
		done := 0
		for _, item := range s.Plan {
			if item.Status == "completed" {
				done++
			}
		}
		planColor := p.Text
		if done == len(s.Plan) {
			planColor = p.Good
		}
		if heading("plan", "Plan", fmt.Sprintf("%d/%d", done, len(s.Plan)), planColor) {
			textW := max(1, w-2)
			for _, item := range s.Plan {
				glyph, glyphColor, textColor, bold := planItemStyle(item.Status, p)
				glyphStyle := lipgloss.NewStyle().Foreground(glyphColor).Bold(bold)
				textStyle := lipgloss.NewStyle().Foreground(textColor).Bold(bold)
				wrapped := wrapText(panelLine(item.Content), textW)
				for i, line := range wrapped {
					var rendered string
					if w <= 2 {
						rendered = textStyle.Render(ansi.Truncate(line, w, ""))
					} else if i == 0 {
						rendered = glyphStyle.Render(glyph+" ") + textStyle.Render(line)
					} else {
						rendered = "  " + textStyle.Render(line)
					}
					lines = append(lines, ansi.Truncate(rendered, w, ""))
				}
			}
			full := tint(p.Accent, "↗") + tint(p.Muted, " Full plan · /plan")
			v.hits = append(v.hits, paneHit{row: len(lines), kind: "action", action: command("/plan")})
			lines = append(lines, ansi.Truncate(full, w, "…"))
		}
	}
	stats := s.ToolStats
	if stats.Calls > 0 {
		toolColor := p.Text
		if stats.Failed > 0 {
			toolColor = p.Bad
		}
		if heading("tools", "Tools", panelPlural(stats.Calls, "call"), toolColor) {
			link(Action{Kind: "tools", Value: "expand"}, func() {
				if stats.Timed > 0 {
					pair("Total time", panelDuration(float64(stats.TotalMS)), p.Text)
					avg := panelDuration(float64(stats.TotalMS) / float64(stats.Timed))
					last := panelDuration(float64(stats.LastMS))
					if len("Avg / last ")+len(avg)+len(last)+3 <= w {
						pair("Avg / last", avg+" · "+last, p.Text)
					} else {
						pair("Avg time", avg, p.Text)
						pair("Last tool", last, p.Text)
					}
				} else if stats.Failed == 0 {
					pair("Timing", "Not recorded", p.Muted)
				}
			})
			if stats.Failed > 0 {
				linkPair(Action{Kind: "failure"}, "Failed", strconv.Itoa(stats.Failed), p.Bad)
			}
		}
	}

	if heading("session", "Session", panelPlural(s.Turns, "turn"), p.Text) {
		linkPair(page("outline"), "In context", panelPlural(s.Messages, "message"), p.Text)
		linkPair(command("/context"), "Compactions", strconv.Itoa(s.Compactions), p.Text)
		if s.Queued > 0 {
			pair("Queued", strconv.Itoa(s.Queued), p.Warn)
		}
	}

	wsDetail := ""
	wsColor := p.Text
	if v.collapsed["workspace"] {
		switch {
		case s.Unsafe:
			wsDetail, wsColor = "UNSAFE", p.Bad
		case s.AllowAll:
			wsDetail, wsColor = s.allowLabel(), p.Warn
		}
	}
	if heading("workspace", "Workspace", wsDetail, wsColor) {
		if s.Files != nil {
			linkPair(command("/diff"), "Last turn files", strconv.Itoa(*s.Files), p.Text)
		}
		if s.Snapshots {
			linkPair(page("checkpoints"), "Snapshots", "On", p.Text)
		} else {
			pair("Snapshots", "Off", p.Text)
		}
		permissions := command("/permissions")
		switch {
		case s.Unsafe:
			linkPair(permissions, "Permissions", "Off · UNSAFE", p.Bad)
		case s.AllowAll:
			linkPair(permissions, "Permissions", s.allowLabel(), p.Warn)
		default:
			linkPair(permissions, "Permissions", "By rule", p.Text)
		}
	}
	if s.Warnings > 0 {
		link(command("/info"), func() { add(panelPlural(s.Warnings, "warning")+" · see Info", p.Warn, false) })
	}
	return lines
}

func (v *sidePane) MaxOffset(state PaneState, width, height int, p Palette) int {
	return max(0, len(v.lines(state, width, p))-height)
}

func (v *sidePane) View(state PaneState, width, height, offset int, p Palette) string {
	if width <= 0 || height <= 0 {
		return ""
	}
	lines := v.lines(state, width, p)
	offset = max(0, min(offset, len(lines)-height))
	v.offset = offset
	result := make([]string, height)
	borderColor := p.Muted
	if v.resizing {
		borderColor = p.Accent
	}
	border := lipgloss.NewStyle().Foreground(borderColor).Render("│")
	w := max(1, width-4)
	for i := range result {
		row := ""
		if i+offset < len(lines) {
			row = ansi.Truncate(lines[i+offset], w, "")
		}
		row += strings.Repeat(" ", w-ansi.StringWidth(row))
		indicator := " "
		if i == 0 && offset > 0 {
			indicator = "↑"
		}
		if i == height-1 && offset+height < len(lines) {
			indicator = "↓"
		}
		result[i] = ansi.Truncate(border+" "+row+" "+indicator, width, "")
	}
	return strings.Join(result, "\n")
}
