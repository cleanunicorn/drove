package main

import (
	"strings"
	"time"

	tea "github.com/charmbracelet/bubbletea"
)

const (
	spinnerInterval   = 100 * time.Millisecond
	quietAfterSeconds = 5
)

var spinnerFrames = []rune("⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏")

type spinnerTick struct {
	id int
	at time.Time
}

// activitySpinner paces the activity row's braille marker at a fixed 100 ms
// cadence without skipping frames. It runs during waiting phases until a stall
// and during streaming phases only while new events keep arriving.
type activitySpinner struct {
	id      int
	frame   int
	pulse   int
	at      time.Time
	running bool
}

func (s *activitySpinner) Glyph() rune {
	return spinnerFrames[s.frame%len(spinnerFrames)]
}

func (s *activitySpinner) schedule(delay time.Duration) tea.Cmd {
	s.id++
	s.running = true
	id := s.id
	return tea.Tick(delay, func(t time.Time) tea.Msg {
		return spinnerTick{id: id, at: t}
	})
}

func (s *activitySpinner) stop() {
	s.id++
	s.running = false
}

func (s *activitySpinner) reset() {
	s.stop()
	s.frame = 0
	s.pulse = 0
	s.at = time.Time{}
}

func (s *activitySpinner) advance(at time.Time, pulse int) {
	s.frame = (s.frame + 1) % len(spinnerFrames)
	s.at = at
	s.pulse = pulse
}

func (s *activitySpinner) startOrAdvance(now time.Time, pulse int) tea.Cmd {
	if s.at.IsZero() {
		s.at = now
		s.pulse = pulse
		return s.schedule(spinnerInterval)
	}
	elapsed := max(0, now.Sub(s.at))
	if elapsed >= spinnerInterval {
		s.advance(now, pulse)
		return s.schedule(spinnerInterval)
	}
	return s.schedule(spinnerInterval - elapsed)
}

func (s *activitySpinner) Observe(f Frame, quitting bool) tea.Cmd {
	return s.observeAt(f, quitting, time.Now())
}

func (s *activitySpinner) observeAt(f Frame, quitting bool, now time.Time) tea.Cmd {
	if f.Phase == "" || quitting {
		s.reset()
		return nil
	}
	if strings.HasPrefix(f.Phase, "waiting") {
		s.pulse = f.Pulse
		if f.Quiet >= quietAfterSeconds {
			s.stop()
			return nil
		}
		if s.running {
			return nil
		}
		return s.startOrAdvance(now, f.Pulse)
	}
	if f.Pulse < s.pulse {
		s.pulse = 0
	}
	if s.running || f.Pulse <= s.pulse {
		return nil
	}
	return s.startOrAdvance(now, f.Pulse)
}

func (s *activitySpinner) Tick(msg spinnerTick, f Frame, quitting bool) tea.Cmd {
	if !s.running || msg.id != s.id {
		return nil
	}
	if f.Phase == "" || quitting {
		s.reset()
		return nil
	}
	if strings.HasPrefix(f.Phase, "waiting") {
		s.pulse = f.Pulse
		if f.Quiet >= quietAfterSeconds {
			s.stop()
			return nil
		}
		s.advance(msg.at, f.Pulse)
		return s.schedule(spinnerInterval)
	}
	if f.Pulse > s.pulse {
		s.advance(msg.at, f.Pulse)
		return s.schedule(spinnerInterval)
	}
	// Stream stopped producing events: freeze until new data arrives.
	s.stop()
	return nil
}
