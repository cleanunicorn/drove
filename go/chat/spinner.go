package main

import (
	"strings"
	"time"

	tea "github.com/charmbracelet/bubbletea"
)

const spinnerInterval = 100 * time.Millisecond

var spinnerFrames = []rune("⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏")

type spinnerTick int

// activitySpinner paces the activity row's braille marker at a fixed 100 ms
// cadence without skipping frames. It runs throughout a wait, then advances
// only while new stream events keep arriving.
type activitySpinner struct {
	id      spinnerTick
	frame   int
	pulse   int
	started bool // stays true during a stream pause
	running bool // a tick is pending
}

func (s *activitySpinner) Glyph() rune {
	return spinnerFrames[s.frame]
}

func (s *activitySpinner) reset() {
	// Invalidate any pending tick, including across consecutive turns.
	*s = activitySpinner{id: s.id + 1}
}

func (s *activitySpinner) startOrAdvance(pulse int) tea.Cmd {
	// A paused stream has already waited a full tick, so it can advance now.
	if s.started {
		s.frame = (s.frame + 1) % len(spinnerFrames)
	}
	s.started = true
	s.pulse = pulse
	s.id++
	s.running = true
	id := s.id
	return tea.Tick(spinnerInterval, func(time.Time) tea.Msg { return id })
}

func (s *activitySpinner) Observe(f Frame, quitting bool) tea.Cmd {
	if f.Phase == "" || quitting {
		s.reset()
		return nil
	}
	if strings.HasPrefix(f.Phase, "waiting") {
		s.pulse = f.Pulse
		if s.running {
			return nil
		}
		return s.startOrAdvance(f.Pulse)
	}
	if f.Pulse < s.pulse {
		s.pulse = 0
	}
	if s.running || f.Pulse <= s.pulse {
		return nil
	}
	return s.startOrAdvance(f.Pulse)
}

func (s *activitySpinner) Tick(msg spinnerTick, f Frame, quitting bool) tea.Cmd {
	if !s.running || msg != s.id {
		return nil
	}
	if f.Phase == "" || quitting {
		s.reset()
		return nil
	}
	if strings.HasPrefix(f.Phase, "waiting") || f.Pulse > s.pulse {
		return s.startOrAdvance(f.Pulse)
	}
	// Stream stopped producing events: freeze until new data arrives.
	s.running = false
	return nil
}
