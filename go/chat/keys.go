package main

import (
	"bytes"
	"strconv"
	"unicode"
	"unicode/utf8"
)

const (
	// Without these modes most terminals send Shift+Enter as a plain Enter.
	// Terminals ignore the one they don't know. The Kitty flags are
	// "disambiguate" (1) and "alternate keys" (4), which adds the US-layout key
	// that Ctrl shortcuts need on non-Latin layouts. XTMODKEYS level 1 covers
	// xterm and tmux, and leaves keys with a traditional encoding alone.
	// Kitty keeps its flags per screen, so push and pop on the alternate one.
	keyModeSetup = "\x1b[>5u\x1b[>4;1m"
	keyModeReset = "\x1b[>4m\x1b[<1u"

	modShift = 1
	modAlt   = 2
	modCtrl  = 4
	modLocks = 64 | 128 // Caps Lock and Num Lock

	keypadFirst = 57399 // Kitty's code for keypad 0.
	keypadEnter = 57414
	keypadLeft  = 57417
)

// escKey is an Esc press that is complete by itself. It stays in this form
// until Read delivers it alone: a bare "\x1b" would turn a key that arrived
// right after it into an Alt combination.
var escKey = []byte("\x1b[27u")

var keypadMotion = [...]string{"D", "C", "A", "B", "5~", "6~", "H", "F", "2~", "3~"}

func isModifyOtherKeys(seq []byte) bool {
	return bytes.HasPrefix(seq, []byte("\x1b[27;")) && seq[len(seq)-1] == '~'
}

// legacyKey rewrites a Kitty CSI-u, modifyOtherKeys or lock-modified key to the
// traditional bytes Bubble Tea v1 understands, and Shift+Enter to Ctrl+J. It
// reports false for keys that need no change or have no traditional form.
// Bubble Tea ignores the latter.
func legacyKey(seq []byte) ([]byte, bool) {
	if len(seq) < 3 || seq[0] != '\x1b' || seq[1] != '[' {
		return nil, false
	}
	final := seq[len(seq)-1]
	switch final {
	case 'u', '~', 'A', 'B', 'C', 'D', 'F', 'H', 'P', 'Q', 'R', 'S':
	default:
		return nil, false
	}
	params, ok := keyParams(seq[2 : len(seq)-1])
	if !ok {
		return nil, false
	}
	other := isModifyOtherKeys(seq)
	if (other && params[2][0] == 0) || params[1][1] == 3 { // 3 is a key release.
		return nil, false
	}
	mods := max(params[1][0], 1) - 1
	locked := mods&modLocks != 0
	mods &^= modLocks
	switch {
	case other:
		return encodeKey([3]int{params[2][0]}, mods)
	case final == 'u':
		return encodeKey(params[0], mods)
	case final == '~' && params[0][0] == 13 && mods != 0:
		return motionKey("R", mods), true // Kitty's modified F3.
	case final == '~' && locked:
		return motionKey(strconv.Itoa(params[0][0])+"~", mods), true
	case final != '~' && (locked || len(seq) == 3 && final >= 'P'):
		return motionKey(string(final), mods), true
	}
	return nil, false
}

// keyParams reads up to three parameters with up to three subparameters each.
// Kitty may append more of either, which don't change the key.
func keyParams(body []byte) (params [3][3]int, ok bool) {
	p, sub := 0, 0
	for _, c := range body {
		switch {
		case c == ';':
			p, sub = p+1, 0
		case c == ':':
			sub++
		case c < '0' || c > '9':
			return params, false
		case p < 3 && sub < 3:
			if params[p][sub] = params[p][sub]*10 + int(c-'0'); params[p][sub] > unicode.MaxRune {
				return params, false
			}
		}
	}
	return params, true
}

// motionKey encodes an arrow, editing or function key, such as "A" or "5~".
func motionKey(key string, mods int) []byte {
	number, final := key[:len(key)-1], key[len(key)-1:]
	if mods == 0 {
		if final >= "P" && final <= "S" {
			return []byte("\x1bO" + final)
		}
		return []byte("\x1b[" + key)
	}
	if number == "" {
		number = "1"
	}
	return []byte("\x1b[" + number + ";" + strconv.Itoa(mods+1) + final)
}

// encodeKey takes Kitty's key, shifted key and US-layout key.
func encodeKey(codes [3]int, mods int) ([]byte, bool) {
	key := codes[0]
	if mods > modShift|modAlt|modCtrl {
		return nil, false
	}
	switch {
	case key == keypadEnter:
		key = '\r'
	case key >= keypadFirst && key < keypadLeft:
		key = int("0123456789./*-+\r=,"[key-keypadFirst])
	case key >= keypadLeft && key < keypadLeft+len(keypadMotion):
		return motionKey(keypadMotion[key-keypadLeft], mods), true
	case key >= 0xE000 && key <= 0xF8FF:
		return nil, false // Another functional key, such as Caps Lock.
	}

	shift, alt, ctrl := mods&modShift != 0, mods&modAlt != 0, mods&modCtrl != 0
	var out []byte
	switch key {
	case '\r':
		if shift && !ctrl {
			return []byte{'\n'}, true
		}
		out = []byte{'\r'}
	case '\t':
		out = []byte{'\t'}
		if shift {
			out = []byte("\x1b[Z")
		}
	case '\b', 0x7F:
		out = []byte{0x7F}
		if ctrl {
			out = []byte{'\b'}
		}
	case '\x1b':
		return escKey, !alt
	default:
		if key < ' ' || key > 0x7F && key < 0xA0 || !utf8.ValidRune(rune(key)) {
			return nil, false
		}
		if ctrl {
			c, ok := controlByte(key, shift)
			if !ok && codes[2] >= '@' {
				c, ok = controlByte(codes[2], shift)
			}
			if !ok {
				return nil, false
			}
			if c == '\x1b' {
				return escKey, !alt
			}
			out = []byte{c}
			break
		}
		r := rune(key)
		if shift {
			r = unicode.ToUpper(r)
			if codes[1] >= ' ' {
				r = rune(codes[1])
			}
		}
		if alt && (r == '[' || r == 'O') {
			return nil, false // Would start an escape sequence with the next key.
		}
		out = utf8.AppendRune(nil, r)
	}
	if alt {
		out = append([]byte{'\x1b'}, out...)
	}
	return out, true
}

// controlByte maps Ctrl combinations as terminals traditionally do. It leaves
// out Ctrl+Shift+letter so that copying with Ctrl+Shift+C cannot quit chat.
func controlByte(key int, shift bool) (byte, bool) {
	letter := key >= 'a' && key <= 'z' || key >= 'A' && key <= 'Z'
	switch {
	case letter && shift:
		return 0, false
	case letter, key >= '[' && key <= '_', key == '@', key == ' ':
		return byte(key) & 0x1F, true
	case key >= '3' && key <= '7':
		return byte(key-'3') + 0x1B, true
	}
	return 0, false
}
