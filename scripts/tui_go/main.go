// Command tui_go is a benchmark peer for the chat TUI. It accepts synthetic
// fixtures from the local benchmark server only. No tools or persistent state.
package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"log"
	"net"
	"net/http"
	"net/url"
	"os"
	"strings"
	"time"

	"github.com/charmbracelet/bubbles/textinput"
	"github.com/charmbracelet/bubbles/viewport"
	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/glamour"
	"github.com/charmbracelet/glamour/styles"
	"github.com/charmbracelet/lipgloss"
)

const fps = 60

type message struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

type delta struct {
	text string
	done bool
	err  error
}

// Read the same OpenAI-compatible SSE data lines as the Textual control.
func stream(ctx context.Context, endpoint string, messages []message, out chan<- delta) error {
	body, err := json.Marshal(map[string]any{"model": "bench", "messages": messages, "stream": true})
	if err != nil {
		return err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint+"/v1/chat/completions", bytes.NewReader(body))
	if err != nil {
		return err
	}
	req.Header.Set("Content-Type", "application/json")
	client := http.Client{
		Timeout:       30 * time.Second,
		CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse },
	}
	resp, err := client.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return errors.New(resp.Status)
	}
	scan := bufio.NewScanner(resp.Body)
	for scan.Scan() {
		line, ok := strings.CutPrefix(scan.Text(), "data:")
		if !ok {
			continue
		}
		line = strings.TrimSpace(line)
		if line == "[DONE]" {
			return nil
		}
		var event struct {
			Choices []struct{ Delta struct{ Content string } }
		}
		if err := json.Unmarshal([]byte(line), &event); err != nil {
			return err
		}
		if len(event.Choices) == 0 || event.Choices[0].Delta.Content == "" {
			continue
		}
		select {
		case out <- delta{text: event.Choices[0].Delta.Content}:
		case <-ctx.Done():
			return ctx.Err()
		}
	}
	if err := scan.Err(); err != nil {
		return err
	}
	return errors.New("SSE ended without [DONE]")
}

// Let the network reader run independently. Coalesce pending deltas when
// the display is busy, preserving all text including the last frame.
func receive(events <-chan delta, earliest time.Time) tea.Cmd {
	return func() tea.Msg {
		frame := <-events
		time.Sleep(time.Until(earliest))
		for !frame.done && len(events) > 0 {
			d := <-events
			frame.text += d.text
			frame.done, frame.err = d.done, d.err
		}
		return frame
	}
}

type chat struct {
	ctx      context.Context
	endpoint string
	messages []message
	input    textinput.Model
	view     viewport.Model
	markdown *glamour.TermRenderer
	events   <-chan delta
	history  string // rendered completed messages, invalidated by width changes
	err      error
}

func (m *chat) Init() tea.Cmd {
	m.view = viewport.New(0, 0)
	m.input = textinput.New()
	m.input.Prompt = "❯ "
	m.input.Placeholder = "Message…"
	return m.input.Focus()
}

var heading = lipgloss.NewStyle().Bold(true).Foreground(lipgloss.Color("39"))

func (m *chat) render(msg message) string {
	if msg.Role == "user" {
		return heading.Render("› You") + "\n" + lipgloss.NewStyle().Width(m.view.Width).Render(msg.Content)
	}
	body, err := m.markdown.Render(msg.Content)
	if err != nil {
		m.err = err
	}
	return heading.Render("● Assistant") + "\n" + strings.Trim(body, "\n")
}

func (m *chat) refresh(follow bool) {
	content := m.history
	if m.events != nil {
		content += m.render(m.messages[len(m.messages)-1])
	}
	m.view.SetContent(strings.TrimRight(content, "\n"))
	if follow {
		m.view.GotoBottom()
	} else {
		m.view.SetYOffset(m.view.YOffset)
	}
}

func (m *chat) resize(size tea.WindowSizeMsg) {
	follow := m.view.AtBottom()
	m.view.Height = max(1, size.Height-3)
	if size.Width != m.view.Width {
		m.view.Width = max(8, size.Width)
		m.input.Width = m.view.Width - 4
		// Use the terminal foreground for prose. Otherwise Glamour emits a
		// separate color/reset pair for every space used to pad a line.
		style := styles.DarkStyleConfig
		style.Document.Color = nil
		m.markdown, m.err = glamour.NewTermRenderer(glamour.WithStyles(style),
			glamour.WithWordWrap(m.view.Width-2), glamour.WithPreservedNewLines())
		if m.err != nil {
			return
		}
		completed := m.messages
		if m.events != nil {
			completed = completed[:len(completed)-1]
		}
		var b strings.Builder
		for _, msg := range completed {
			b.WriteString(m.render(msg))
			b.WriteString("\n\n")
		}
		m.history = b.String()
	}
	m.refresh(follow)
}

func (m *chat) submit() tea.Cmd {
	if m.events != nil || m.input.Value() == "" || m.markdown == nil {
		return nil
	}
	user := message{"user", m.input.Value()}
	m.input.Reset()
	m.history += m.render(user) + "\n\n"
	m.messages = append(m.messages, user, message{Role: "assistant"})
	events := make(chan delta, 128)
	m.events = events
	go func(messages []message) {
		err := stream(m.ctx, m.endpoint, messages, events)
		select {
		case events <- delta{done: true, err: err}:
		case <-m.ctx.Done():
		}
	}(m.messages[:len(m.messages)-1])
	m.refresh(true)
	return receive(events, time.Time{})
}

func (m *chat) Update(msg tea.Msg) (tea.Model, tea.Cmd) {
	var cmd tea.Cmd
	switch v := msg.(type) {
	case tea.WindowSizeMsg:
		m.resize(v)
	case delta:
		if v.err != nil {
			m.err = v.err
			return m, tea.Quit
		}
		next := time.Now().Add(time.Second / fps)
		reply := &m.messages[len(m.messages)-1]
		reply.Content += v.text
		if v.done {
			m.history += m.render(*reply) + "\n\n"
			m.events = nil
		} else {
			cmd = receive(m.events, next)
		}
		m.refresh(m.view.AtBottom())
	case tea.MouseMsg:
		m.view, cmd = m.view.Update(v)
	case tea.KeyMsg:
		switch v.Type {
		case tea.KeyCtrlQ, tea.KeyCtrlC:
			return m, tea.Quit
		case tea.KeyCtrlHome:
			m.view.GotoTop()
		case tea.KeyCtrlEnd:
			m.view.GotoBottom()
		case tea.KeyPgUp:
			m.view.PageUp()
		case tea.KeyPgDown:
			m.view.PageDown()
		case tea.KeyEnter:
			cmd = m.submit()
		default:
			m.input, cmd = m.input.Update(v)
		}
	default:
		m.input, cmd = m.input.Update(v)
	}
	if m.err != nil {
		return m, tea.Quit
	}
	return m, cmd
}

func (m *chat) View() string {
	if m.markdown == nil {
		return ""
	}
	status := "Ready"
	if m.events != nil {
		status = "Replying"
	}
	return heading.Render("drove chat") + "\n" + m.view.View() + "\n" + status + "\n" + m.input.View()
}

func run(endpoint, history string) error {
	u, err := url.Parse(endpoint)
	if err != nil || u.Scheme != "http" || !net.ParseIP(u.Hostname()).IsLoopback() || u.User != nil {
		return errors.New("expected an HTTP loopback IP endpoint")
	}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	m := &chat{ctx: ctx, endpoint: strings.TrimRight(endpoint, "/")}
	if history != "" {
		b, err := os.ReadFile(history)
		if err != nil {
			return err
		}
		if err := json.Unmarshal(b, &m.messages); err != nil {
			return err
		}
	}
	_, err = tea.NewProgram(m, tea.WithAltScreen(), tea.WithFPS(fps), tea.WithMouseCellMotion()).Run()
	if err != nil {
		return err
	}
	if m.err != nil {
		return fmt.Errorf("chat: %w", m.err)
	}
	return nil
}

func main() {
	endpoint := flag.String("endpoint", "", "Loopback benchmark server URL")
	history := flag.String("history", "", "Synthetic session JSON")
	flag.Parse()
	if err := run(*endpoint, *history); err != nil {
		log.Fatal(err)
	}
}
