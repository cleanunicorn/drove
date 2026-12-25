package main

import (
	"io"
	"strings"
	"testing"
	"testing/synctest"
	"time"

	"github.com/charmbracelet/bubbles/stopwatch"
	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/x/ansi"
)

func TestClocksTimer(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		var c clocks
		if c.TimerActive() || c.StopwatchActive() || c.View(80, Palette{}) != "" {
			t.Fatal("idle clocks visible")
		}
		first := c.Action("timer-start", " 2.5s ")
		for _, invalid := range []string{"abc", "-5m", "0"} {
			if _, ok := c.Action("timer-start", invalid)().(clockNotice); !ok || !c.TimerRunning() {
				t.Fatal("bad timer input should show a notice and preserve the current timer")
			}
		}
		next := c.Update(first())
		if row := ansi.Strip(c.View(80, Palette{})); !strings.Contains(row, "█░") || !strings.Contains(row, "2s") {
			t.Fatalf("expected partial progress, got %q", row)
		}
		c.Action("timer-toggle", "")
		if !c.TimerActive() || c.TimerRunning() || !strings.Contains(c.View(80, Palette{}), "paused") {
			t.Fatal("timer did not pause")
		}
		time.Sleep(time.Minute)
		start := time.Now()
		tick := c.Action("timer-toggle", "")
		if cmd := c.Update(next()); cmd != nil {
			t.Fatal("stale tick after resume")
		}
		tick = c.Update(tick())
		last := tick()
		notice := c.Update(last)()
		if _, ok := notice.(clockNotice); !ok || c.TimerActive() || time.Since(start) != 1500*time.Millisecond {
			t.Fatalf("bad completion after %v: %v", time.Since(start), notice)
		}
		if c.Update(last) != nil {
			t.Fatal("duplicate completion")
		}
	})
}

func TestClocksStopwatch(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		var c clocks
		c.Action("stopwatch-start", "")
		stale := stopwatch.TickMsg{ID: c.watch.ID()}
		time.Sleep(1500 * time.Millisecond)
		c.Action("stopwatch-toggle", "")
		time.Sleep(time.Minute)
		if !c.StopwatchActive() || c.StopwatchRunning() || !strings.Contains(ansi.Strip(c.View(80, Palette{})), "1s paused") {
			t.Fatal("stopwatch did not pause")
		}
		c.Action("stopwatch-toggle", "")
		time.Sleep(500 * time.Millisecond)
		if !c.StopwatchRunning() || !strings.Contains(c.View(80, Palette{}), "2s") || c.Update(stale) != nil {
			t.Fatal("bad stopwatch resume")
		}
		c.Action("stopwatch-start", "")
		if !strings.Contains(c.View(80, Palette{}), "0s") {
			t.Fatal("stopwatch did not reset")
		}
		c.Action("stopwatch-clear", "")
		if c.StopwatchActive() || c.StopwatchRunning() || c.Update(stale) != nil {
			t.Fatal("stopwatch did not clear")
		}
	})
}

func TestClocksAfterTerminalHandoff(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		var c clocks
		c.Action("timer-start", "10s")
		c.Action("stopwatch-start", "")
		time.Sleep(3 * time.Second)
		if c.restart() == nil || c.timer.Timeout != 7*time.Second || !c.StopwatchRunning() {
			t.Fatal("running clocks did not carry over")
		}
		c.Action("stopwatch-toggle", "")
		time.Sleep(8 * time.Second)
		if _, ok := c.restart()().(clockNotice); !ok || c.TimerActive() || c.StopwatchRunning() {
			t.Fatal("timer expiration or stopwatch pause lost")
		}
	})
}

// Exercise the real asynchronous Bubbles start and tick commands together.
type clockProgram struct{ c clocks }

func (m *clockProgram) Init() tea.Cmd {
	return tea.Batch(m.c.Action("timer-start", "8s"), m.c.Action("stopwatch-start", ""),
		tea.Tick(2500*time.Millisecond, func(time.Time) tea.Msg { return tea.Quit() }))
}

func (m *clockProgram) Update(msg tea.Msg) (tea.Model, tea.Cmd) { return m, m.c.Update(msg) }
func (m *clockProgram) View() string                            { return m.c.View(80, Palette{}) }

func TestClocksTogether(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		m := &clockProgram{}
		p := tea.NewProgram(m, tea.WithInput(nil), tea.WithOutput(io.Discard), tea.WithoutRenderer(), tea.WithoutSignalHandler())
		if _, err := p.Run(); err != nil {
			t.Fatal(err)
		}
		if m.c.watch.Elapsed() != 2*time.Second || m.c.timer.Timeout != 6*time.Second {
			t.Fatalf("unexpected clocks: %s", m.View())
		}
		for w := 0; w <= 80; w++ {
			if row := m.c.View(w, Palette{}); ansi.StringWidth(row) > w || strings.Contains(row, "\n") {
				t.Fatalf("bad width %d: %q", w, row)
			}
		}
		time.Sleep(time.Second) // Let outstanding Bubble Tea commands exit.
	})
}
