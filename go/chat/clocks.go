package main

import (
	"strings"
	"time"

	"github.com/charmbracelet/bubbles/progress"
	"github.com/charmbracelet/bubbles/stopwatch"
	"github.com/charmbracelet/bubbles/timer"
	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"
	"github.com/charmbracelet/x/ansi"
)

type clockNotice string

type clocks struct {
	timer    timer.Model
	duration time.Duration
	deadline time.Time
	bar      progress.Model

	watch   stopwatch.Model
	started time.Time
	elapsed time.Duration
}

func (c *clocks) TimerActive() bool      { return c.duration > 0 }
func (c *clocks) StopwatchActive() bool  { return c.watch.ID() != 0 }
func (c *clocks) TimerRunning() bool     { return c.timer.Running() }
func (c *clocks) StopwatchRunning() bool { return !c.started.IsZero() }

// A terminal handoff ends the Bubble Tea program but time keeps passing.
func (c *clocks) restart() tea.Cmd {
	var countdown, watch tea.Cmd
	if c.TimerRunning() {
		if left := time.Until(c.deadline); left > 0 {
			countdown = c.runTimer(left)
		} else {
			countdown = c.finishTimer()
		}
	}
	if c.StopwatchRunning() {
		watch = c.watch.Init()
	}
	return tea.Batch(countdown, watch)
}

// Each run gets a fresh Bubbles ID so a tick already in flight before a
// pause, reset or clear cannot start a second chain of ticks.
func (c *clocks) runTimer(d time.Duration) tea.Cmd {
	c.deadline = time.Now().Add(d)
	c.timer = timer.NewWithInterval(d, min(time.Second, d))
	return c.timer.Init()
}

func (c *clocks) finishTimer() tea.Cmd {
	notice := clockNotice("Timer finished · " + c.duration.String())
	c.Action("timer-clear", "")
	return func() tea.Msg { return notice }
}

func (c *clocks) Action(kind, value string) tea.Cmd {
	switch kind {
	case "timer-start":
		d, err := time.ParseDuration(strings.TrimSpace(value))
		if err != nil || d <= 0 {
			return func() tea.Msg { return clockNotice("Use a positive duration such as 30s or 5m") }
		}
		c.duration = d
		c.bar = progress.New(progress.WithoutPercentage(), progress.WithColorProfile(lipgloss.ColorProfile()))
		return c.runTimer(d)
	case "timer-toggle":
		if !c.TimerActive() {
			return nil
		}
		if !c.TimerRunning() {
			return c.runTimer(c.timer.Timeout)
		}
		c.timer.Timeout = time.Until(c.deadline)
		if c.timer.Timedout() {
			return c.finishTimer()
		}
		c.timer, _ = c.timer.Update(c.timer.Stop()())
	case "timer-clear":
		c.timer, c.duration = timer.Model{}, 0
	case "stopwatch-start":
		c.elapsed = 0
		c.watch = stopwatch.New()
		c.started = time.Now()
		return c.watch.Init()
	case "stopwatch-toggle":
		if !c.StopwatchActive() {
			return nil
		}
		if !c.StopwatchRunning() {
			c.started = time.Now()
			return c.watch.Init()
		}
		c.elapsed += time.Since(c.started)
		c.started = time.Time{}
		c.watch = stopwatch.New()
	case "stopwatch-clear":
		c.watch, c.started, c.elapsed = stopwatch.Model{}, time.Time{}, 0
	}
	return nil
}

func (c *clocks) Update(msg tea.Msg) tea.Cmd {
	var cmd tea.Cmd
	switch msg := msg.(type) {
	case timer.TickMsg:
		if !c.TimerRunning() || msg.ID != c.timer.ID() {
			return nil
		}
		// Account for delayed rendering and schedule a shorter final tick.
		left := time.Until(c.deadline)
		if left <= 0 {
			return c.finishTimer()
		}
		c.timer.Interval = min(time.Second, left)
		c.timer, cmd = c.timer.Update(msg)
		c.timer.Timeout = left
	case stopwatch.StartStopMsg, stopwatch.TickMsg:
		c.watch, cmd = c.watch.Update(msg)
	}
	return cmd
}

func (c *clocks) View(width int, p Palette) string {
	if width <= 0 {
		return ""
	}
	var countdown, watch string
	if c.StopwatchActive() {
		d := c.elapsed
		if c.StopwatchRunning() {
			d += max(c.watch.Elapsed(), time.Since(c.started))
		}
		watch = tint(p.Accent, "Stopwatch ") + d.Truncate(time.Second).String()
		if !c.StopwatchRunning() {
			watch += tint(p.Warn, " paused")
		}
	}
	if c.TimerActive() {
		left := c.timer.Timeout
		countdown = tint(p.Accent, "Timer ") + ((left - time.Nanosecond).Truncate(time.Second) + time.Second).String()
		if !c.TimerRunning() {
			countdown += tint(p.Warn, " paused")
		}
		if watch != "" {
			watch = "  ·  " + watch
		}
		if room := width - ansi.StringWidth(countdown) - ansi.StringWidth(watch) - 1; room >= 4 {
			bar := c.bar
			bar.Width = min(14, room)
			bar.FullColor, bar.EmptyColor = string(p.Good), string(p.Muted)
			countdown += " " + bar.ViewAs(1-float64(left)/float64(c.duration))
		}
	}
	return ansi.Truncate(countdown+watch, width, "")
}
