package main

import (
	"strings"
	"testing"
	"time"

	"github.com/charmbracelet/x/ansi"
)

func TestDashboardStreamRates(t *testing.T) {
	var d dashboard
	f := Frame{Busy: true, Phase: "waiting", Activity: "Waiting for the first token…"}
	start := time.Unix(1, 0)
	d.observeAt(f, start)
	f.Phase, f.Activity, f.Pulse = "replying", "Replying…", 1
	d.observeAt(f, start.Add(5*time.Second))
	f.Pulse = 10
	d.observeAt(f, start.Add(5500*time.Millisecond))
	f.Pulse, f.Elapsed = 31, 7
	d.observeAt(f, start.Add(7*time.Second))
	d.observeAt(f, start.Add(8*time.Second))
	f.Pulse = 61
	d.observeAt(f, start.Add(9*time.Second))
	view := ansi.Strip(d.View(64, 20, Palette{}))
	for _, s := range []string{"Live inference", "Replying…", "7s elapsed", "61 events", "30.0 events/s", "▅·█"} {
		if !strings.Contains(view, s) {
			t.Fatalf("missing %q in %s", s, view)
		}
	}
	if strings.Contains(view, "tok/s") {
		t.Fatal("pulse counted as tokens")
	}

	f.Phase, f.Activity, f.Pulse = "", "Running tool…", 0
	d.observeAt(f, start.Add(10*time.Second))
	if !strings.Contains(d.View(64, 20, Palette{}), "Last stream") {
		t.Fatal("tool run should pause sampling")
	}
	f.Phase, f.Pulse = "waiting_after_tool", 100
	d.observeAt(f, start.Add(40*time.Second))
	f.Phase, f.Pulse = "thinking", 105
	d.observeAt(f, start.Add(42*time.Second))
	f.Pulse = 111
	d.observeAt(f, start.Add(43*time.Second))
	if len(d.rates) != 1 || d.rates[0] != 6 {
		t.Fatalf("tool gap included in rates %v", d.rates)
	}
}

func TestDashboardHistoryBoundAndReset(t *testing.T) {
	var d dashboard
	f := Frame{Busy: true, Phase: "replying"}
	for i := 1; i <= 121; i++ {
		f.Pulse += i
		d.observeAt(f, time.Unix(int64(i), 0))
	}
	if len(d.rates) != 60 || d.rates[0] != 62 || d.rates[59] != 121 {
		t.Fatal(d.rates)
	}
	d.Observe(Frame{Pane: PaneState{LastReplyAt: "12:24:00"}})
	if !strings.Contains(d.View(60, 16, Palette{}), "121.0 events/s") {
		t.Fatal("last stream unavailable after reply")
	}
	d.Observe(Frame{})
	if len(d.rates) > 0 || d.pulse > 0 {
		t.Fatal("stream retained on history reset")
	}
}

func TestDashboardReportedMetrics(t *testing.T) {
	var d dashboard
	used, total, zero := 1500, 6000, 0
	d.Observe(Frame{Model: "model 界\n\x1b[2J", Pane: PaneState{
		LastReplyAt: "12:24:00", Outcome: "Ended", TTFT: "1.25s", Speed: "42.4 tok/s",
		PromptTokens: &zero, LastCostUSD: "$0.01", ContextEstimated: true,
		ContextUsed: &used, ContextTotal: &total,
	}})
	view := ansi.Strip(d.View(64, 20, Palette{}))
	for _, want := range []string{"Ended · 12:24:00", "1.25s", "42.4 tok/s", "0 / —", "$0.01", "~1,500 / 6,000 · 25%"} {
		if !strings.Contains(view, want) {
			t.Fatalf("missing %q in %s", want, view)
		}
	}
	if !strings.Contains(view, strings.Repeat("━", 14)+"●"+strings.Repeat("─", 45)) {
		t.Fatal(view)
	}
	for _, w := range []int{1, 7, 8, 24, 48, 64} {
		for _, h := range []int{1, 5, 6, 9, 20} {
			view := d.View(w, h, Palette{})
			if strings.Contains(view, "\x1b[2J") || len(strings.Split(view, "\n")) > h {
				t.Fatalf("unsafe or overflowing view %dx%d %q", w, h, view)
			}
			for _, row := range strings.Split(view, "\n") {
				if ansi.StringWidth(row) != w {
					t.Fatalf("bad width for %dx%d row %q", w, h, row)
				}
			}
		}
	}
	d.Observe(Frame{Pane: PaneState{ContextUsed: &used}})
	view = ansi.Strip(d.View(64, 20, Palette{}))
	if !strings.Contains(view, "1,500 tokens") || strings.ContainsAny(view, "%━●┃◆") {
		t.Fatal(view)
	}
}

func TestDashboardRequestSnapshots(t *testing.T) {
	var d dashboard
	// Activity hides the phase and pulse when the model streams tool arguments.
	f := Frame{Busy: true, Activity: "Preparing write_file…", Stream: &requestStream{
		ID: 1, Active: true, Events: 13, Span: 1.5, Elapsed: 3,
	}}
	d.Observe(f)
	view := ansi.Strip(d.View(68, 18, Palette{}))
	for _, want := range []string{"Live stream · 13 events", "8.0 events/s", "3s elapsed"} {
		if !strings.Contains(view, want) {
			t.Fatalf("missing %q: %s", want, view)
		}
	}
	// The final events can arrive with the approval, even with no live frame.
	f.Activity = "Awaiting approval"
	f.Stream = &requestStream{ID: 1, Events: 20, Span: 2.5}
	d.Observe(f)
	d.Observe(f)
	if d.streaming || d.pulse != 20 || len(d.rates) != 2 || d.rates[1] != 7 {
		t.Fatal(d.streaming, d.pulse, d.rates)
	}
	// A short request coalesced entirely into an idle frame still has an
	// accurate count. A larger count must not keep the previous rate graph.
	d.Observe(Frame{Stream: &requestStream{ID: 2, Events: 23, Span: 0.01}})
	view = ansi.Strip(d.View(68, 18, Palette{}))
	if !strings.Contains(view, "Last stream · 23 events") || !strings.Contains(view, "No samples") || len(d.rates) != 0 {
		t.Fatal(view)
	}
	d.Observe(Frame{Stream: &requestStream{}})
	if d.pulse != 0 || len(d.rates) != 0 {
		t.Fatal("stream retained across a reset")
	}
}
