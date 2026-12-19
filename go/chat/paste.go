package main

import (
	"strconv"
	"time"

	tea "github.com/charmbracelet/bubbletea"
)

// Keep the editor at the original cursor and selection until the clipboard
// read or image check resolves. Esc and quit bypass this queue.
type pendingPaste struct {
	id          string
	reading     bool
	interrupted bool
	keys        []tea.KeyMsg
}

func (p pendingPaste) active() bool { return p.reading || p.id != "" }

func (p *pendingPaste) interrupt() {
	if p.active() {
		p.interrupted = true
	}
}

func (m *client) nextInputID() string {
	m.inputID++
	return strconv.FormatUint(m.inputID, 10)
}

// A queued letter or Tab must never become a permission decision. Keep edits
// local if a prompt appeared while waiting, or if attaching a file failed.
func (m *client) editLocally(k tea.KeyMsg) {
	switch k.Type {
	case tea.KeyRunes, tea.KeySpace, tea.KeyBackspace, tea.KeyDelete, tea.KeyLeft, tea.KeyRight:
		if k.Paste {
			m.composer.Insert(string(k.Runes))
		} else {
			m.composer.Key(k, false)
		}
	}
}

func (m *client) clipboardResult(value string) tea.Cmd {
	if !m.paste.reading || m.quitting {
		return nil
	}
	m.paste.reading = false
	if !m.paste.interrupted && possibleImageDrop(value) {
		return m.dispatch(Action{Kind: "paste", Value: value})
	}
	m.composer.Insert(value)
	return m.finishPaste(value != "")
}

func (m *client) finishPaste(ok bool) tea.Cmd {
	p := m.paste
	m.paste = pendingPaste{}
	if m.quitting {
		return nil
	}
	m.lastEdit = time.Now()
	if m.frame.Dialog != nil && m.frame.Dialog.Kind == "approval" {
		m.reviewRequired = true
	}
	var cmds []tea.Cmd
	for _, k := range p.keys {
		if !ok || p.interrupted || m.frame.Dialog != nil {
			m.editLocally(k)
		} else {
			// A second paste starts its own wait and holds the remaining keys.
			cmds = append(cmds, m.dispatch(m.key(k)))
		}
	}
	return tea.Batch(cmds...)
}
