package main

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"syscall"
	"time"

	"github.com/atotto/clipboard"
	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/x/term"
)

type failure struct{ err error }
type dismissToast int
type pasted string
type hover string

type client struct {
	reviewRequired bool
	lastEdit       time.Time
	inputID        uint64
	submitting     string
	paste          pendingPaste
	logo           *Logo
	pose           int
	reader         *json.Decoder
	writer         *json.Encoder
	err            error
	terminalID     string
	resume         tea.Cmd

	frame          Frame
	entries        []Entry
	palettes       map[string]Palette
	preview        string
	width, height  int
	transcript     Transcript
	composer       Composer
	panel          Panel
	sidebar        sidePane
	menu           launcher
	clocks         clocks
	spinner        activitySpinner
	dashboard      dashboard
	bookmarks      map[string]bool
	compact        bool
	resizing       bool
	paneCols       int
	paneOffset     int
	selection      TextSelection
	regions        []region
	lines          []string
	dragging       bool
	focus          string
	hovered        hover
	notice, copied string
	toastID        int
	tipShown       bool
	quitting       bool
}

func (m *client) receive() tea.Msg {
	var frame Frame
	if err := m.reader.Decode(&frame); err != nil {
		return failure{err}
	}
	return frame
}

func (m *client) Init() tea.Cmd {
	if m.resume == nil {
		return m.receive
	}
	// Restart the timers whose ticks belonged to the previous program.
	resume := m.resume
	m.resume = nil
	return tea.Batch(resume, m.clocks.restart(), m.advanceLogo(m.pose))
}

func (m *client) toast(s string) tea.Cmd {
	m.notice = panelLine(s)
	m.toastID++
	id := m.toastID
	return tea.Tick(4*time.Second, func(time.Time) tea.Msg { return dismissToast(id) })
}

func (d *Dialog) isPermissionPrompt() bool {
	return d != nil && (d.Kind == "approval" || d.Kind == "project")
}

func (m *client) apply(f Frame) tea.Cmd {
	if f.Version != protocolVersion || f.Start < 0 || f.Start > len(m.entries) {
		m.err = errors.New("incompatible terminal protocol")
		return tea.Quit
	}
	if f.Bye {
		m.quitting = true
		return tea.Quit
	}
	if f.Palettes != nil {
		m.palettes = f.Palettes
	}
	away := m.terminalID != ""
	dialogChanged := (f.Dialog == nil) != (m.frame.Dialog == nil) || (f.Dialog != nil && m.frame.Dialog.ID != f.Dialog.ID)
	permission := f.Dialog.isPermissionPrompt()
	if dialogChanged {
		m.reviewRequired = permission && (m.composer.Text() != "" || time.Since(m.lastEdit) < 400*time.Millisecond ||
			m.transcript.Capturing() || m.menu.current() != nil || m.frame.Dialog != nil || m.paste.active())
		if f.Dialog != nil {
			m.menu = launcher{}
			m.resizing, m.dragging = false, false
			if m.transcript.ViewingCode() {
				m.transcript.Blur()
			}
			m.paste.interrupt()
		}
		m.preview = ""
		m.hovered = ""
		m.focus = ""
		m.selection.Clear()
	}
	if f.Entries != nil {
		m.entries = append(m.entries[:f.Start], f.Entries...)
	}
	if (f.Busy && !m.frame.Busy) || f.Pane.Queued > m.frame.Pane.Queued {
		// Both the list and any prepared /undo N are relative to the latest turn.
		if page := m.menu.current(); page != nil && page.kind == "checkpoints" {
			m.menu = launcher{}
		}
		m.composer.invalidateCheckpoint()
	}
	if !f.ShowPane {
		m.resizing = false
	}
	if f.TipID != m.frame.TipID {
		m.tipShown = false
	}
	m.frame = f
	m.panel.Set(f.Dialog)
	m.panel.pane = f.Pane
	m.composer.Configure(f.Commands, f.History)
	if f.Commands != nil {
		m.refreshMenu()
	}
	m.composer.HasImages = len(f.Images) > 0
	var cmds []tea.Cmd
	if f.Logo != nil {
		m.logo = f.Logo
		if len(m.entries) == 0 && f.Dialog == nil {
			cmds = append(cmds, m.advanceLogo(0))
		} else {
			m.pose = len(f.Logo.Poses)
		}
	}
	for _, e := range f.Events {
		switch e.Kind {
		case "terminal-start":
			if e.ID == "" || m.terminalID != "" {
				m.err = errors.New("invalid terminal handoff")
				return tea.Quit
			}
			m.terminalID = e.ID
			m.paste = pendingPaste{}
			m.resizing, m.dragging = false, false
			m.spinner.reset()
		case "terminal-end":
			if e.ID == m.terminalID {
				m.terminalID = ""
			}
		case "submitted":
			if e.ID == m.submitting {
				m.submitting = ""
			}
		case "paste-result", "paste-rejected":
			if e.ID != "" && e.ID == m.paste.id {
				m.composer.Insert(e.Value)
				cmds = append(cmds, m.finishPaste(e.Kind == "paste-result"))
			}
		case "files":
			m.composer.SetFiles(e.Values)
			m.menuFiles(e.Values)
		case "checkpoints":
			m.menuCheckpoints(e)
		case "history", "draft":
			// Preserve follow-up edits on a rejected submit. A buffered
			// Enter must not execute a newly restored command prefix.
			m.paste.interrupt()
			if draft := m.composer.Text(); e.Kind == "draft" && (draft != "" || m.paste.active()) {
				e.Value += "\n" + draft
			}
			m.composer.SetText(e.Value)
			m.reviewRequired = permission
			m.transcript.Blur()
		case "focus":
			if !m.transcript.Capturing() {
				m.transcript.Blur()
			}
			m.focus = ""
		case "toast":
			cmds = append(cmds, m.toast(e.Value))
		case "bell":
			if m.terminalID == "" {
				fmt.Fprint(os.Stdout, "\a")
			}
		case "reset":
			// /new can be acknowledged before the project prompt arrives,
			// while the first key of the next draft is still buffered.
			if dialogChanged && f.Dialog != nil && f.Dialog.Kind == "project" {
				m.reviewRequired = true
			}
			m.paste.interrupt()
			m.composer.invalidateCheckpoint()
			m.transcript = Transcript{}
			m.dashboard = dashboard{}
			m.spinner.reset()
			m.menu = launcher{}
			m.bookmarks = nil
			m.paneOffset = 0
			m.sidebar.offset = 0
		}
	}
	// Enter clears the editor before Python accepts or restores the draft.
	// A prompt arriving in that gap must not capture the next typed letter.
	if dialogChanged && permission && m.submitting != "" {
		m.reviewRequired = true
	}
	m.dashboard.Observe(f)
	m.transcript.Set(m.entries, f.Thinking, f.Tools)
	if f.Follow {
		m.transcript.Follow()
	}
	if permission && (away || m.terminalID != "") {
		// The user has not seen this prompt. Do not let the first letter they
		// type after returning answer it.
		m.reviewRequired = true
	}
	if m.terminalID != "" {
		// Stop scheduling socket reads. The handoff loop takes over the decoder.
		m.notice = "" // The toast's dismissal timer won't run while detached.
		return tea.Quit
	}
	if cmd := m.spinner.Observe(f, m.quitting); cmd != nil {
		cmds = append(cmds, cmd)
	}
	if f.Dialog != nil && f.Dialog.Kind == "update" && m.composer.Text() != "" {
		cmds = append(cmds, m.dispatch(Action{Kind: "answer", ID: f.Dialog.ID}))
	}
	cmds = append(cmds, m.receive)
	return tea.Batch(cmds...)
}

// Only send the feature name, never a draft, search query or file path.
func (m *client) tipUse(name string) tea.Cmd {
	if name == "" || !m.frame.TrackTips {
		return nil
	}
	return m.send(Action{Kind: "tip-use", Value: name})
}

func (m *client) dispatch(a Action) tea.Cmd {
	if quit := m.tipUse(a.tip); quit != nil {
		return quit
	}
	switch a.Kind {
	case "":
		return nil
	case "palette":
		if m.openMenu() {
			return m.tipUse("palette")
		}
		return nil
	case "prepare":
		if m.paste.active() || m.frame.Dialog != nil || m.transcript.Capturing() {
			return nil
		}
		return m.dispatch(m.chooseItem(a))
	case "open-page":
		// The side pane links straight to a palette page such as Checkpoints.
		if !m.openMenu() {
			return nil
		}
		return m.dispatch(m.subMenu(a.Value))
	case "palette-clipboard":
		return m.menuClipboard()
	case "timer-start":
		previous := m.clocks.timer.ID()
		cmd := m.clocks.Action(a.Kind, a.Value)
		if m.clocks.timer.ID() != previous {
			return tea.Batch(cmd, m.tipUse("timer"))
		}
		return cmd
	case "stopwatch-start":
		return tea.Batch(m.clocks.Action(a.Kind, a.Value), m.tipUse("stopwatch"))
	case "timer-toggle", "timer-clear", "stopwatch-toggle", "stopwatch-clear":
		return m.clocks.Action(a.Kind, a.Value)
	case "preview":
		m.preview = a.Value
		return nil
	case "toast":
		return m.toast(a.Value)
	case "focus":
		m.focus = ""
		m.transcript.Blur()
		return nil
	case "follow":
		m.transcript.Blur()
		return m.dispatch(m.transcript.Follow())
	case "failure":
		_, result := m.transcript.Key(tea.KeyMsg{Type: tea.KeyLeft, Alt: true})
		return m.dispatch(result)
	case "send":
		if m.paste.active() {
			m.paste.keys = append(m.paste.keys, tea.KeyMsg{Type: tea.KeyEnter})
			return nil
		}
		_, a = m.composer.Key(tea.KeyMsg{Type: tea.KeyEnter}, m.frame.Pane.Queued > 0)
		return m.dispatch(a)
	case "clipboard":
		m.paste.reading = true
		last := m.copied
		return func() tea.Msg {
			if s, err := clipboard.ReadAll(); err == nil && s != "" {
				return pasted(s)
			}
			return pasted(last)
		}
	case "copy":
		if a.Value == "" {
			return nil
		}
		m.copied = a.Value
		// OSC 52 transports only base64. The parent also handles native copy for
		// terminals which do not support this sequence.
		fmt.Fprintf(os.Stdout, "\x1b]52;c;%s\a", base64.StdEncoding.EncodeToString([]byte(a.Value)))
	case "quit":
		m.quitting = true
		m.spinner.reset()
	case "stop":
		m.paste.interrupt()
	case "paste":
		a.ID = m.nextInputID()
		m.paste.id = a.ID
	case "submit":
		a.ID = m.nextInputID()
		m.submitting = a.ID
		m.lastEdit = time.Time{}
		m.focus = ""
		m.transcript.Blur()
		m.notice = ""
	}
	return m.send(a)
}

func (m *client) send(a Action) tea.Cmd {
	if m.writer != nil {
		// All sends are serialized by Update so a fast Enter/Escape pair retains order.
		if err := m.writer.Encode(a); err != nil {
			m.err = err
			return tea.Quit
		}
	}
	if a.Kind == "copy" && a.ID != "" {
		return m.toast("Copied " + a.ID)
	}
	return nil
}

func (m *client) key(k tea.KeyMsg) Action {
	if k.Type == tea.KeyCtrlQ || (k.Type == tea.KeyCtrlC && (m.frame.Dialog == nil || m.frame.Dialog.Inline)) {
		return Action{Kind: "quit"}
	}
	// A prompt can arrive just before the palette shortcut. Keep search
	// keystrokes in the composer until the user tabs to the prompt.
	if k.Type == tea.KeyCtrlP && m.frame.Dialog.isPermissionPrompt() {
		m.reviewRequired = true
		return Action{}
	}
	if m.paste.active() && k.Type != tea.KeyEsc && (m.frame.Dialog == nil || m.reviewRequired) {
		m.paste.keys = append(m.paste.keys, k)
		return Action{}
	}
	if k.Type == tea.KeyCtrlCloseBracket && m.menu.current() == nil && !m.transcript.Capturing() {
		// The controller reads the same key in the shell to return here.
		if m.frame.Dialog != nil {
			return Action{Kind: "toast", Value: "Answer or close the prompt before you switch to Bash."}
		}
		return Action{Kind: "command", Value: "/shell"}
	}
	if m.frame.Dialog != nil {
		if m.reviewRequired {
			switch k.Type {
			case tea.KeyTab:
				m.reviewRequired = false
			case tea.KeyEsc, tea.KeyPgUp, tea.KeyPgDown:
				return m.panel.Key(k)
			default:
				m.editLocally(k)
			}
			return Action{}
		}
		return m.panel.Key(k)
	}
	if m.menu.current() != nil {
		return m.menuKey(k)
	}
	if m.transcript.Capturing() {
		_, a := m.transcript.Key(k)
		return a
	}
	switch k.Type {
	case tea.KeyCtrlP:
		return Action{Kind: "palette"}
	case tea.KeyF1:
		return Action{Kind: "command", Value: "/help"}
	case tea.KeyF2:
		return Action{Kind: "pane"}
	case tea.KeyCtrlO:
		return Action{Kind: "tools"}
	case tea.KeyCtrlF, tea.KeyCtrlEnd, tea.KeyPgUp, tea.KeyPgDown, tea.KeyCtrlHome:
		m.focus = ""
		_, a := m.transcript.Key(k)
		return a
	}
	if k.Alt && (k.Type == tea.KeyLeft || k.Type == tea.KeyRight || k.Type == tea.KeyUp || k.Type == tea.KeyDown) {
		m.focus = ""
		_, a := m.transcript.Key(k)
		return a
	}
	if k.Type == tea.KeyTab || k.Type == tea.KeyShiftTab {
		if k.Type == tea.KeyTab && m.composer.Completing() && !m.transcript.Focused() && m.focus == "" {
			_, a := m.composer.Key(k, false)
			return a
		}
		return m.cycle(k)
	}
	if m.focus != "" {
		for _, r := range m.regions {
			if r.name == m.focus && (k.Type == tea.KeyEnter || k.Type == tea.KeySpace ||
				(r.action.Kind == "remove-image" && (k.Type == tea.KeyDelete || k.Type == tea.KeyBackspace))) {
				m.focus = ""
				return r.action
			}
		}
		m.focus = ""
	}
	if m.transcript.Focused() {
		if ok, a := m.transcript.Key(k); ok {
			return a
		}
		m.transcript.Blur()
	}
	before := m.composer.Text()
	if ok, a := m.composer.Key(k, m.frame.Pane.Queued > 0); ok {
		if before != m.composer.Text() {
			m.lastEdit = time.Now()
		}
		return a
	}
	if k.Type == tea.KeyEsc {
		return Action{Kind: "stop"}
	}
	return Action{}
}

func (m *client) Update(msg tea.Msg) (tea.Model, tea.Cmd) {
	if m.terminalID != "" {
		// Discard any keys still queued while Bubble Tea processes the quit.
		return m, nil
	}
	cmd := m.handle(msg)
	// A local action can reveal an offered tip without a new frame. Only
	// acknowledge it once, even if the palette opens and closes repeatedly.
	if !m.tipShown && m.frame.TipID != "" && m.err == nil && m.tipVisible() {
		if quit := m.send(Action{Kind: "tip-shown", Value: m.frame.TipID}); quit != nil {
			return m, quit
		}
		m.tipShown = true
	}
	return m, cmd
}

func (m *client) handle(msg tea.Msg) tea.Cmd {
	switch v := msg.(type) {
	case Frame:
		return m.apply(v)
	case failure:
		m.err = v.err
		return tea.Quit
	case tea.WindowSizeMsg:
		m.hovered = ""
		m.resizing = false
		m.width, m.height = max(1, v.Width), max(1, v.Height)
		return m.dispatch(Action{Kind: "resize", Value: fmt.Sprintf("%dx%d", m.width, m.height)})
	case nextPose:
		return m.advanceLogo(int(v))
	case spinnerTick:
		return m.spinner.Tick(v, m.frame, m.quitting)
	case clockNotice:
		m.refreshMenu()
		return m.toast(string(v))
	case dismissToast:
		if m.toastID == int(v) {
			m.notice = ""
		}
	case pasted:
		return m.clipboardResult(string(v))
	case menuPasted:
		return m.menuClipboardResult(v)
	case tea.KeyMsg:
		m.hovered = ""
		if !m.quitting && m.frame.Version != 0 {
			return m.dispatch(m.key(v))
		}
	case hover:
		m.hovered = v
	case tea.MouseMsg:
		m.hovered = ""
		if !m.quitting && m.frame.Version != 0 {
			return m.dispatch(m.mouse(v))
		}
	default:
		return m.clocks.Update(msg)
	}
	return nil
}

const (
	// Reset stale extended mouse formats (UTF-8, URXVT, SGR-Pixels) that a
	// prior TUI in a multiplexer pane (such as Herdr) may have left active,
	// and enable normal/button-event fallbacks right before Bubble Tea enables
	// any-event (?1003h) + SGR (?1006h).
	mouseModeSetup = "\x1b[?1005l\x1b[?1015l\x1b[?1016l\x1b[?1000h\x1b[?1002h"
)

var (
	cellMotionMouseOn  = []byte("\x1b[?1002h")
	cellMotionMouseOff = []byte("\x1b[?1002l")
	anyEventMouseOn    = []byte("\x1b[?1003h")
	anyEventMouseOff   = []byte("\x1b[?1003l")
)

// mouseModeOutput wraps stdout while preserving term.File so Bubble Tea still
// detects TTY size. Intercepting Bubble Tea's ?1002h/?1002l and ?1003h/?1003l
// writes ensures mouse mode setup runs after raw mode + alt screen are active
// and ?1000l is emitted before alt-screen exit and ECHO restoration.
type mouseModeOutput struct {
	file       *os.File
	cellMotion bool
	anyEvent   bool
}

var _ term.File = (*mouseModeOutput)(nil)

func (o *mouseModeOutput) Read(p []byte) (int, error) { return o.file.Read(p) }
func (o *mouseModeOutput) Fd() uintptr                { return o.file.Fd() }
func (o *mouseModeOutput) Close() error               { return o.file.Close() }

func (o *mouseModeOutput) Write(p []byte) (int, error) {
	if len(p) == len(anyEventMouseOn) {
		switch {
		case bytes.Equal(p, cellMotionMouseOn):
			if _, err := io.WriteString(o.file, mouseModeSetup); err != nil {
				return 0, err
			}
			o.cellMotion = true
			return len(p), nil
		case bytes.Equal(p, cellMotionMouseOff):
			if !o.cellMotion {
				break
			}
			if _, err := io.WriteString(o.file, "\x1b[?1000l\x1b[?1002l"); err != nil {
				return 0, err
			}
			o.cellMotion = false
			return len(p), nil
		case bytes.Equal(p, anyEventMouseOn):
			if _, err := io.WriteString(o.file, mouseModeSetup+"\x1b[?1003h"); err != nil {
				return 0, err
			}
			o.anyEvent = true
			return len(p), nil
		case bytes.Equal(p, anyEventMouseOff):
			if !o.anyEvent {
				break
			}
			if _, err := io.WriteString(o.file, "\x1b[?1000l\x1b[?1003l"); err != nil {
				return 0, err
			}
			o.anyEvent = false
			return len(p), nil
		}
	}
	return o.file.Write(p)
}

func run(conn io.ReadWriter) error {
	m := &client{reader: json.NewDecoder(conn), writer: json.NewEncoder(conn)}
	if err := m.writer.Encode(Action{Kind: "ready", Value: fmt.Sprint(protocolVersion), Values: []string{"terminal", "tip-use"}}); err != nil {
		return err
	}
	for !m.quitting {
		if err := m.runUI(); err != nil {
			return err
		}
		if m.terminalID == "" || m.quitting {
			return nil
		}
		if err := m.handoff(); err != nil {
			return err
		}
	}
	return nil
}

func (m *client) runUI() error {
	in, err := openFramedInput()
	if err != nil {
		return err
	}
	defer in.Close()
	out := &mouseModeOutput{file: os.Stdout}
	_, err = tea.NewProgram(m, tea.WithInput(in), tea.WithOutput(out), tea.WithAltScreen(),
		tea.WithMouseAllMotion(), tea.WithFilter(filterMotion), tea.WithFPS(60)).Run()
	if err != nil {
		return err
	}
	return m.err
}

// Run has restored the terminal and runUI has closed and joined the separate
// read-ahead goroutine. Only now can the controller safely start reading keys.
// Keep applying transcript patches, without a renderer or a terminal reader.
func (m *client) handoff() error {
	var ready string
	for m.terminalID != "" && !m.quitting {
		// The controller can coalesce one end and the next start in a frame.
		if m.terminalID != ready {
			ready = m.terminalID
			if err := m.writer.Encode(Action{Kind: "terminal-ready", ID: ready}); err != nil {
				return err
			}
		}
		var f Frame
		if err := m.reader.Decode(&f); err != nil {
			return err
		}
		cmd := m.apply(f)
		if m.err != nil {
			return m.err
		}
		if m.terminalID == "" {
			// The matching end frame schedules the next receive exactly once.
			m.resume = cmd
		}
	}
	return nil
}

func main() {
	if len(os.Args) > 1 && isToolCommand(os.Args[1]) {
		os.Exit(runToolCommand(os.Args[1], os.Args[2:]))
	}
	fd := flag.Int("fd", -1, "inherited chat controller socket")
	flag.Parse()
	if *fd < 3 {
		fmt.Fprintln(os.Stderr, "Start this client with drove chat.")
		os.Exit(2)
	}
	// Do not pass the private agent connection to clipboard helpers.
	syscall.CloseOnExec(*fd)
	conn := os.NewFile(uintptr(*fd), "drove-controller")
	if conn == nil {
		os.Exit(2)
	}
	err := run(conn)
	conn.Close()
	if err != nil {
		fmt.Fprintln(os.Stderr, "Lost the Drove chat controller.")
		os.Exit(1)
	}
}
