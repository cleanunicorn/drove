package main

import (
	"cmp"
	"fmt"
	"math"
	"strings"
	"time"

	"github.com/charmbracelet/bubbles/progress"
	"github.com/charmbracelet/lipgloss"
	"github.com/charmbracelet/x/ansi"
)

// Span is measured in seconds from the first streamed delta on the controller.
// The final snapshot includes deltas coalesced with the completion frame.
type requestStream struct {
	ID, Events, Elapsed, Quiet int
	Active                     bool
	Span                       float64
}

// Keep only the counters and 60 stream samples. Frames can also
// contain large transcript updates, which the dashboard never needs.
type dashboard struct {
	model, activity          string
	pane                     PaneState
	streaming                bool
	elapsed, quiet           int
	request, pulse, baseline int
	sampledAt                float64
	since                    time.Time
	rates                    []float64
	bar                      progress.Model
}

func (d *dashboard) Observe(f Frame) {
	d.observeAt(f, time.Now())
}

func (d *dashboard) observeAt(f Frame, now time.Time) {
	// A model switch, fork or history reset invalidates the last request.
	if f.Model != d.model || (d.pane.LastReplyAt != "" && f.Pane.LastReplyAt == "") {
		*d = dashboard{}
	}
	d.model, d.activity, d.pane = f.Model, f.Activity, f.Pane
	if s := f.Stream; s != nil {
		if d.request != s.ID {
			// A second request can begin before Go sees the previous one end.
			d.request = s.ID
			d.rates = d.rates[:0]
			d.baseline, d.sampledAt = 1, 0
		}
		d.pulse, d.streaming = s.Events, s.Active
		d.elapsed, d.quiet = s.Elapsed, s.Quiet
		d.sample(s.Span)
		return
	}

	// Older controllers only expose a turn pulse while an activity is visible.
	d.elapsed, d.quiet = f.Elapsed, f.Quiet
	if !f.Busy || f.Phase == "" {
		d.streaming = false
		return
	}
	waiting := f.Pulse == 0 || f.Phase == "waiting_after_tool"
	if !d.streaming || f.Pulse < d.pulse || waiting {
		d.rates = d.rates[:0]
		d.since = time.Time{}
	}
	d.pulse = f.Pulse
	d.streaming = true
	if waiting {
		return
	}
	if d.since.IsZero() {
		d.baseline, d.since, d.sampledAt = f.Pulse, now, 0
		return
	}
	d.sample(now.Sub(d.since).Seconds())
}

func (d *dashboard) sample(span float64) {
	// Keep the event count for shorter streams without extrapolating a rate.
	if elapsed := span - d.sampledAt; elapsed >= 1 {
		if len(d.rates) == 60 {
			copy(d.rates, d.rates[1:])
			d.rates = d.rates[:len(d.rates)-1]
		}
		d.rates = append(d.rates, float64(d.pulse-d.baseline)/elapsed)
		d.baseline, d.sampledAt = d.pulse, span
	}
}

func streamGraph(rates []float64, width int) string {
	rates = rates[max(0, len(rates)-width):]
	var peak float64
	for _, rate := range rates {
		peak = max(peak, rate)
	}
	var b strings.Builder
	for _, rate := range rates {
		if rate == 0 {
			b.WriteRune('·')
		} else {
			b.WriteRune('▁' + rune(math.Round(7*rate/peak)))
		}
	}
	return b.String()
}

func (d *dashboard) View(width, height int, p Palette) string {
	if width <= 0 || height <= 0 {
		return ""
	}
	border := width >= 8 && height >= 6
	w := width
	if border {
		w, height = width-4, height-2
	}
	var rows []string
	pair := func(label, value string, color lipgloss.Color) {
		value = panelLine(value)
		room := max(1, w-ansi.StringWidth(value)-1)
		rows = append(rows, fit(tint(color, ansi.Truncate(label, room, "…")), room)+" "+tint(p.Text, value))
	}
	heading := lipgloss.NewStyle().Foreground(p.Accent).Bold(true).Render("Live inference")
	if w >= 24 {
		heading = fit(heading, w-9) + tint(p.Muted, "Esc close")
	}
	rows = append(rows, heading)
	if d.model != "" && height >= 10 {
		rows = append(rows, tint(p.Muted, panelTruncate(panelLine(d.model), w)))
	}
	timing := ""
	if d.streaming {
		timing = fmt.Sprintf("%ds elapsed", d.elapsed)
		if d.quiet > 0 {
			timing += fmt.Sprintf(" · %ds quiet", d.quiet)
		}
	}
	pair(cmp.Or(panelLine(d.activity), "Idle"), timing, p.Good)
	title, rate := "Last stream", "No samples"
	if d.streaming {
		title, rate = "Live stream", "Sampling…"
	}
	if d.pulse > 0 && w >= 40 {
		title += " · " + panelPlural(d.pulse, "event")
	}
	if n := len(d.rates); n > 0 {
		rate = fmt.Sprintf("%.1f events/s", d.rates[n-1])
	}
	pair(title, rate, p.Accent)
	if len(d.rates) > 0 {
		rows = append(rows, tint(p.Good, streamGraph(d.rates, w)))
	}

	s := d.pane
	if s.LastReplyAt == "" {
		pair("Last request", "None yet", p.Accent)
	} else {
		pair("Last request", s.Outcome+" · "+s.LastReplyAt, p.Accent)
		pair("Generation speed", cmp.Or(s.Speed, "—"), p.Muted)
		pair("First token of turn", cmp.Or(s.TTFT, "—"), p.Muted)
		tokens := func(n *int) string {
			if n == nil {
				return "—"
			}
			return panelCount(*n)
		}
		pair("Input / output tokens", tokens(s.PromptTokens)+" / "+tokens(s.CompletionTokens), p.Muted)
		if s.LastCostUSD != "" {
			pair("Request cost", s.LastCostUSD, p.Muted)
		}
	}
	if s.ContextUsed == nil && s.ContextTotal != nil && *s.ContextTotal > 0 {
		pair("Context window", panelCount(*s.ContextTotal)+" tokens", p.Accent)
	} else if s.ContextUsed != nil {
		value := panelCount(*s.ContextUsed)
		if s.ContextEstimated {
			value = "~" + value
		}
		if s.ContextTotal != nil && *s.ContextTotal > 0 {
			fraction := float64(*s.ContextUsed) / float64(*s.ContextTotal)
			pair("Context", fmt.Sprintf("%s / %s · %.0f%%", value, panelCount(*s.ContextTotal), fraction*100), p.Accent)
			color := p.Good
			if fraction >= 0.95 || (s.Threshold != nil && fraction+0.05 >= *s.Threshold) {
				color = p.Warn
			}
			if d.bar.Width == 0 {
				d.bar = progress.New(progress.WithoutPercentage(), progress.WithColorProfile(lipgloss.ColorProfile()))
			}
			d.bar.Width = w
			d.bar.FullColor, d.bar.EmptyColor = string(color), string(p.Muted)
			rows = append(rows, d.bar.ViewAs(fraction))
		} else {
			pair("Context", value+" tokens", p.Accent)
		}
	}

	rows = rows[:min(len(rows), height)]
	for i, row := range rows {
		rows[i] = fit(row, w)
		if border {
			rows[i] = tint(p.Accent, "│ ") + rows[i] + tint(p.Accent, " │")
		}
	}
	body := strings.Join(rows, "\n")
	if !border {
		return body
	}
	rule := strings.Repeat("─", width-2)
	return tint(p.Accent, "╭"+rule+"╮") + "\n" + body + "\n" + tint(p.Accent, "╰"+rule+"╯")
}
