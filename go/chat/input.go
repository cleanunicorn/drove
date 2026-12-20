package main

import (
	"bytes"
	"io"
	"os"
	"strconv"
	"sync"
	"time"
	"unicode/utf8"

	"github.com/charmbracelet/x/term"
	"github.com/muesli/cancelreader"
)

const (
	defaultEscTimeout = 25 * time.Millisecond
	maxCSILen         = 64
	maxPendingBytes   = 64 << 10
)

var (
	bpStart        = []byte("\x1b[200~")
	bpEnd          = []byte("\x1b[201~")
	shiftEnterSeqs = [][]byte{
		[]byte("\x1b[13;2u"),
		[]byte("\x1b[13;2:1u"),
		[]byte("\x1b[27;2;13~"),
	}
)

type inputChunk struct {
	data []byte
	err  error
}

// framedInput wraps a raw terminal stream so Bubble Tea's fixed 256-byte input
// reader never receives an escape sequence or UTF-8 rune cut across a read
// boundary. Bubble Tea 1.x parses a truncated SGR mouse sequence such as
// "\x1b[<32;54;51" as Alt+[ followed by literal "<32;54;51M" runes, leaking
// mouse drags into the composer during heavy redraws or split PTY reads.
type framedInput struct {
	ch         chan inputChunk
	stop       chan struct{}
	done       chan struct{}
	escTimeout time.Duration
	cancel     func()

	pending    []byte
	pendingErr error
	inPaste    bool
	closeOnce  sync.Once
}

func newFramedInput(r io.Reader, escTimeout time.Duration, cancel func()) *framedInput {
	fi := &framedInput{
		ch:         make(chan inputChunk, 16),
		stop:       make(chan struct{}),
		done:       make(chan struct{}),
		escTimeout: escTimeout,
		cancel:     cancel,
	}
	go func() {
		defer close(fi.done)
		buf := make([]byte, 4096)
		for {
			n, err := r.Read(buf)
			if n > 0 {
				cp := append([]byte(nil), buf[:n]...)
				select {
				case fi.ch <- inputChunk{data: cp}:
				case <-fi.stop:
					return
				}
			}
			if err != nil {
				select {
				case fi.ch <- inputChunk{err: err}:
				case <-fi.stop:
				}
				return
			}
		}
	}()
	return fi
}

func (fi *framedInput) Close() error {
	fi.closeOnce.Do(func() {
		close(fi.stop)
		if fi.cancel != nil {
			fi.cancel()
		}
		<-fi.done
	})
	return nil
}

func (fi *framedInput) accept(chunk inputChunk) {
	if len(chunk.data) > 0 {
		fi.pending = append(fi.pending, chunk.data...)
	}
	if chunk.err != nil && fi.pendingErr == nil {
		fi.pendingErr = chunk.err
	}
}

func (fi *framedInput) drain() {
	for fi.pendingErr == nil && len(fi.pending) < maxPendingBytes {
		select {
		case chunk := <-fi.ch:
			fi.accept(chunk)
		default:
			return
		}
	}
}

func (fi *framedInput) Read(p []byte) (int, error) {
	if len(p) == 0 {
		return 0, nil
	}
	// Bubble Tea sets canHaveMoreData = (n == len(buf)) and defers trailing
	// runes when a read fills its 256-byte buffer. Staying strictly below
	// len(p) ensures complete events flush immediately while bracketed paste
	// still reassembles across chunks.
	limit := len(p)
	if limit > 1 {
		limit--
	}

	fi.drain()
	if len(fi.pending) == 0 {
		if fi.pendingErr != nil {
			return 0, fi.pendingErr
		}
		select {
		case chunk := <-fi.ch:
			fi.accept(chunk)
		case <-fi.stop:
			return 0, io.EOF
		}
		fi.drain()
		if len(fi.pending) == 0 {
			return 0, fi.pendingErr
		}
	}

	if !fi.inPaste {
		fi.normalizePending()
	}
	n, pasteAfter := fi.measureChunk(limit)

	if n == 0 && fi.pendingErr == nil && fi.escTimeout > 0 {
		timer := time.NewTimer(fi.escTimeout)
		defer timer.Stop()
	wait:
		for n == 0 && fi.pendingErr == nil {
			select {
			case chunk := <-fi.ch:
				fi.accept(chunk)
				fi.drain()
				if !fi.inPaste {
					fi.normalizePending()
				}
				n, pasteAfter = fi.measureChunk(limit)
			case <-timer.C:
				break wait
			case <-fi.stop:
				return 0, io.EOF
			}
		}
	}

	if n == 0 {
		// Timed out or reached EOF on a prefix such as lone Esc or Alt+[.
		n = min(len(fi.pending), limit)
		pasteAfter = fi.inPaste
	}

	copied := copy(p, fi.pending[:n])
	fi.pending = append(fi.pending[:0], fi.pending[copied:]...)
	if len(fi.pending) == 0 && cap(fi.pending) > 8192 {
		fi.pending = nil
	}
	fi.inPaste = pasteAfter
	return copied, nil
}

func (fi *framedInput) measureChunk(limit int) (int, bool) {
	pos := 0
	paste := fi.inPaste
	for pos < len(fi.pending) {
		rem := fi.pending[pos:]
		if paste {
			if rem[0] == '\x1b' {
				if bytes.HasPrefix(rem, bpEnd) {
					if pos+len(bpEnd) > limit {
						if pos == 0 {
							return limit, paste
						}
						break
					}
					pos += len(bpEnd)
					paste = false
					// End the chunk right after paste-end so any trailing
					// sequences run through normalizePending on the next Read.
					break
				}
				if bytes.HasPrefix(bpEnd, rem) {
					// Incomplete paste-end sequence at tail of buffer.
					break
				}
				if pos+1 > limit {
					break
				}
				pos++
				continue
			}
			w, complete := utf8CharLen(rem)
			if !complete {
				break
			}
			if pos+w > limit {
				if pos == 0 {
					return limit, paste
				}
				break
			}
			pos += w
			continue
		}

		w, complete, splitAfter := nextSequence(rem)
		if !complete {
			break
		}
		if pos+w > limit {
			if pos == 0 {
				return limit, paste
			}
			break
		}
		if bytes.Equal(rem[:w], bpStart) {
			paste = true
		}
		pos += w
		if splitAfter {
			break
		}
	}
	return pos, paste
}

func utf8CharLen(b []byte) (int, bool) {
	if b[0] < utf8.RuneSelf {
		return 1, true
	}
	if !utf8.FullRune(b) {
		return 0, false
	}
	_, w := utf8.DecodeRune(b)
	return w, true
}

func isStandaloneAfterEsc(seq []byte) bool {
	if len(seq) < 3 || seq[0] != '\x1b' || seq[1] != '[' {
		return false
	}
	// Mouse reports, bracketed paste markers, focus reports, and Kitty CSI-u /
	// Shift+Enter sequences are never Alt-prefixed in Bubble Tea; delivering
	// "\x1b" together with them makes Bubble Tea match "\x1b\x1b" and leak
	// the trailing "[..." bytes as literal runes.
	if seq[2] == '<' || seq[2] == 'M' || seq[len(seq)-1] == 'u' {
		return true
	}
	if _, _, _, ok := parseURXVTMouse(seq); ok {
		return true
	}
	if bytes.Equal(seq, bpStart) || bytes.Equal(seq, bpEnd) || isShiftEnterCSI(seq) {
		return true
	}
	return len(seq) == 3 && (seq[2] == 'I' || seq[2] == 'O')
}

func nextSequence(b []byte) (width int, complete, splitAfter bool) {
	if len(b) == 0 {
		return 0, false, false
	}
	if b[0] != '\x1b' {
		w, ok := utf8CharLen(b)
		return w, ok, false
	}
	if len(b) == 1 {
		return 0, false, false
	}
	if b[1] == '\x1b' {
		if len(b) >= 3 && b[2] == '\x1b' {
			return 1, true, true
		}
		// Avoid waiting for a full mouse sequence when Esc was followed by
		// SGR ("\x1b[<") or X10 ("\x1b[M") mouse input.
		if len(b) >= 4 && b[2] == '[' && (b[3] == '<' || b[3] == 'M') {
			return 1, true, true
		}
		w, ok := nextSingleEscLen(b[1:])
		if !ok {
			return 0, false, false
		}
		if isStandaloneAfterEsc(b[1 : 1+w]) {
			return 1, true, true
		}
		return 1 + w, true, false
	}
	w, ok := nextSingleEscLen(b)
	return w, ok, false
}

func nextSingleEscLen(b []byte) (int, bool) {
	if len(b) < 2 {
		return 0, false
	}
	switch b[1] {
	case '[':
		return csiLen(b)
	case 'O':
		if len(b) < 3 {
			return 0, false
		}
		return 3, true
	default:
		w, complete := utf8CharLen(b[1:])
		if !complete {
			return 0, false
		}
		return 1 + w, true
	}
}

func csiLen(b []byte) (int, bool) {
	if len(b) < 3 {
		return 0, false
	}
	switch b[2] {
	case '<':
		// SGR mouse reports (ESC [ < Cb ; Cx ; Cy M/m) may carry signed
		// negative coordinates from terminals such as libghostty-vt when the
		// pointer is outside the viewport. '-' (0x2D) is not a standard CSI
		// parameter byte, so scan SGR mouse syntax explicitly before falling
		// back to generic CSI parsing (e.g. Kitty pop ESC [ < 1 u).
		i := 3
		hasMinus := false
		for i < len(b) && i < maxCSILen {
			c := b[i]
			if (c >= '0' && c <= '9') || c == ';' {
				i++
				continue
			}
			if c == '-' {
				hasMinus = true
				i++
				continue
			}
			break
		}
		if i >= maxCSILen {
			return i, true
		}
		if i >= len(b) {
			return 0, false
		}
		if b[i] == 'M' || b[i] == 'm' {
			return i + 1, true
		}
		if hasMinus {
			if b[i] >= 0x40 && b[i] <= 0x7E {
				return i + 1, true
			}
			return i, true
		}
	case 'M':
		// X10 mouse: ESC [ M Cb Cx Cy (6 bytes).
		if len(b) < 6 {
			return 0, false
		}
		return 6, true
	case '[':
		// Linux console function keys: ESC [ [ A..E (4 bytes).
		if len(b) < 4 {
			return 0, false
		}
		return 4, true
	case 'O':
		// Focus-out is ESC [ O (3 bytes); DECCKM/urxvt arrows are ESC [ O A..D / a..d (4 bytes).
		if len(b) == 3 {
			return 0, false
		}
		switch b[3] {
		case 'A', 'B', 'C', 'D', 'a', 'b', 'c', 'd':
			return 4, true
		}
		return 3, true
	}
	i := 2
	for i < len(b) && i < maxCSILen && b[i] >= 0x30 && b[i] <= 0x3F {
		i++
	}
	// urxvt Shift+Home / Shift+End terminate with '$' (ESC [ 7 $, ESC [ 8 $).
	if i == 3 && (b[2] == '7' || b[2] == '8') && i < len(b) && b[i] == '$' {
		return 4, true
	}
	for i < len(b) && i < maxCSILen && b[i] >= 0x20 && b[i] <= 0x2F {
		i++
	}
	if i >= maxCSILen {
		return i, true
	}
	if i >= len(b) {
		return 0, false
	}
	if b[i] >= 0x40 && b[i] <= 0x7E {
		return i + 1, true
	}
	// Unexpected byte inside CSI (e.g. another ESC starting a fresh sequence):
	// return up to it so parsing never stalls.
	return i, true
}

// parseSGRMotion matches an SGR mouse motion sequence (ESC [ < Cb ; Cx ; Cy M/m)
// whose motion bit (32) is set and wheel bit (64) is clear.
func parseSGRMotion(seq []byte) (cb int, term byte, ok bool) {
	if len(seq) < 9 || seq[0] != '\x1b' || seq[1] != '[' || seq[2] != '<' {
		return 0, 0, false
	}
	term = seq[len(seq)-1]
	if term != 'M' && term != 'm' {
		return 0, 0, false
	}
	body := seq[3 : len(seq)-1]
	parts, val, digits := 0, 0, 0
	for i := 0; i < len(body); i++ {
		c := body[i]
		if c >= '0' && c <= '9' {
			if parts == 0 {
				val = val*10 + int(c-'0')
				if val > 255 {
					return 0, 0, false
				}
			}
			digits++
		} else if c == ';' && digits > 0 && parts < 2 {
			if parts == 0 {
				cb = val
			}
			parts++
			digits = 0
		} else {
			return 0, 0, false
		}
	}
	if parts != 2 || digits == 0 || cb&32 == 0 || cb&64 != 0 {
		return 0, 0, false
	}
	return cb, term, true
}

func isShiftEnterCSI(seq []byte) bool {
	for _, s := range shiftEnterSeqs {
		if bytes.Equal(seq, s) {
			return true
		}
	}
	return false
}

func appendSGRMouse(dst []byte, cb, cx, cy int, term byte) []byte {
	dst = append(dst, '\x1b', '[', '<')
	dst = strconv.AppendInt(dst, int64(cb), 10)
	dst = append(dst, ';')
	dst = strconv.AppendInt(dst, int64(cx), 10)
	dst = append(dst, ';')
	dst = strconv.AppendInt(dst, int64(cy), 10)
	dst = append(dst, term)
	return dst
}

// parseURXVTMouse matches a URXVT (?1015h) mouse sequence (ESC [ Cb ; Cx ; Cy M)
// and returns the SGR-equivalent button code (Cb - 32) and 1-based coordinates.
func parseURXVTMouse(seq []byte) (sgrCB, cx, cy int, ok bool) {
	if len(seq) < 9 || seq[0] != '\x1b' || seq[1] != '[' || seq[len(seq)-1] != 'M' {
		return 0, 0, 0, false
	}
	body := seq[2 : len(seq)-1]
	var vals [3]int
	part, digits := 0, 0
	for i := 0; i < len(body); i++ {
		c := body[i]
		if c >= '0' && c <= '9' {
			if vals[part] > 1_000_000 {
				return 0, 0, 0, false
			}
			vals[part] = vals[part]*10 + int(c-'0')
			digits++
		} else if c == ';' && digits > 0 && part < 2 {
			part++
			digits = 0
		} else {
			return 0, 0, 0, false
		}
	}
	if part != 2 || digits == 0 || vals[0] < 32 || vals[0] > 287 {
		return 0, 0, 0, false
	}
	return vals[0] - 32, max(vals[1], 1), max(vals[2], 1), true
}

// urxvtToSGR converts a URXVT (?1015h) mouse sequence into an SGR (?1006h)
// mouse sequence so Bubble Tea v1 parses wheel, click, release, and motion
// events even if a multiplexer leaves mode 1015 enabled on reattach.
func urxvtToSGR(seq []byte) ([]byte, bool) {
	cb, cx, cy, ok := parseURXVTMouse(seq)
	if !ok {
		return nil, false
	}
	term := byte('M')
	if cb&(128|64|32) == 0 && cb&3 == 3 {
		term = 'm'
	}
	return appendSGRMouse(nil, cb, cx, cy, term), true
}

// normalizeSignedSGR clamps negative coordinates in an SGR mouse report to 1
// so Bubble Tea's unsigned SGR mouse regex parses reports emitted when the
// pointer is outside the viewport.
func normalizeSignedSGR(seq []byte) ([]byte, bool) {
	if len(seq) < 9 || seq[0] != '\x1b' || seq[1] != '[' || seq[2] != '<' || bytes.IndexByte(seq, '-') < 0 {
		return nil, false
	}
	term := seq[len(seq)-1]
	if term != 'M' && term != 'm' {
		return nil, false
	}
	body := seq[3 : len(seq)-1]
	var vals [3]int
	var neg [3]bool
	part, digits := 0, 0
	for i := 0; i < len(body); i++ {
		c := body[i]
		if c == '-' && digits == 0 && !neg[part] && part > 0 {
			neg[part] = true
			continue
		}
		if c >= '0' && c <= '9' {
			if vals[part] > 1_000_000 {
				return nil, false
			}
			vals[part] = vals[part]*10 + int(c-'0')
			digits++
		} else if c == ';' && digits > 0 && part < 2 {
			part++
			digits = 0
		} else {
			return nil, false
		}
	}
	if part != 2 || digits == 0 || vals[0] > 255 {
		return nil, false
	}
	cx := vals[1]
	if neg[1] || cx < 1 {
		cx = 1
	}
	cy := vals[2]
	if neg[2] || cy < 1 {
		cy = 1
	}
	return appendSGRMouse(nil, vals[0], cx, cy, term), true
}

// normalizePending rewrites URXVT (?1015h) and signed-coordinate SGR mouse
// reports to standard SGR, collapses consecutive complete SGR mouse motion
// events with identical button/modifier flags into the latest event, and maps
// Kitty CSI-u / modifyOtherKeys Shift+Enter to Ctrl+J before Bubble Tea slices
// an uncopied unknownCSISequenceMsg out of its reused read buffer. Presses,
// releases, wheels, keys, bracketed pastes, and any incomplete trailing bytes
// stay intact.
func (fi *framedInput) normalizePending() {
	if len(fi.pending) < 7 {
		return
	}
	var out []byte
	pos := 0
	hasPrev := false
	prevStart, prevCB := 0, 0
	var prevTerm byte
	for pos < len(fi.pending) {
		w, complete, _ := nextSequence(fi.pending[pos:])
		if !complete {
			break
		}
		seq := fi.pending[pos : pos+w]
		if bytes.Equal(seq, bpStart) {
			break
		}
		if isShiftEnterCSI(seq) {
			if out == nil {
				out = append([]byte(nil), fi.pending[:pos]...)
			}
			out = append(out, '\n')
			hasPrev = false
			pos += w
			continue
		}
		rewritten := false
		if sgr, ok := urxvtToSGR(seq); ok {
			seq, rewritten = sgr, true
		} else if sgr, ok := normalizeSignedSGR(seq); ok {
			seq, rewritten = sgr, true
		}
		if cb, term, ok := parseSGRMotion(seq); ok {
			if hasPrev && cb == prevCB && term == prevTerm {
				if out == nil {
					out = append([]byte(nil), fi.pending[:prevStart]...)
				} else {
					out = out[:prevStart]
				}
				prevStart = len(out)
				out = append(out, seq...)
				pos += w
				continue
			}
			if rewritten || out != nil {
				if out == nil {
					out = append([]byte(nil), fi.pending[:pos]...)
				}
				prevStart = len(out)
				out = append(out, seq...)
			} else {
				prevStart = pos
			}
			hasPrev, prevCB, prevTerm = true, cb, term
			pos += w
			continue
		}
		hasPrev = false
		if rewritten || out != nil {
			if out == nil {
				out = append([]byte(nil), fi.pending[:pos]...)
			}
			out = append(out, seq...)
		}
		pos += w
	}
	if out != nil {
		out = append(out, fi.pending[pos:]...)
		fi.pending = out
	}
}

// ttyFramedInput implements term.File (so Bubble Tea enters and restores raw
// mode on the underlying TTY) while intentionally omitting Name() so
// cancelreader falls back to our framed Read method instead of reading raw
// bytes directly from the file descriptor.
type ttyFramedInput struct {
	*framedInput
	file     *os.File
	cr       cancelreader.CancelReader
	ownsFile bool
	once     sync.Once
}

var _ term.File = (*ttyFramedInput)(nil)

func (t *ttyFramedInput) Write(p []byte) (int, error) { return t.file.Write(p) }
func (t *ttyFramedInput) Fd() uintptr                 { return t.file.Fd() }

func (t *ttyFramedInput) Close() error {
	var err error
	t.once.Do(func() {
		_ = t.framedInput.Close()
		err = t.cr.Close()
		if t.ownsFile {
			if cerr := t.file.Close(); err == nil {
				err = cerr
			}
		}
	})
	return err
}

func openFramedInput() (*ttyFramedInput, error) {
	f := os.Stdin
	ownsFile := false
	if !term.IsTerminal(f.Fd()) {
		tty, err := os.Open("/dev/tty")
		if err != nil {
			return nil, err
		}
		f = tty
		ownsFile = true
	}
	cr, err := cancelreader.NewReader(f)
	if err != nil {
		if ownsFile {
			_ = f.Close()
		}
		return nil, err
	}
	return &ttyFramedInput{
		framedInput: newFramedInput(cr, defaultEscTimeout, func() { cr.Cancel() }),
		file:        f,
		cr:          cr,
		ownsFile:    ownsFile,
	}, nil
}
