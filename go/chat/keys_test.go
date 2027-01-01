package main

import (
	"bytes"
	"strings"
	"testing"
	"time"
)

func TestLegacyKey(t *testing.T) {
	for in, want := range map[string]string{
		// Enter in each protocol, with and without locks.
		"\x1b[13;2u": "\n", "\x1b[13;2:1u": "\n", "\x1b[27;2;13~": "\n",
		"\x1b[13;66u": "\n", "\x1b[13;194u": "\n", "\x1b[57414;2u": "\n",
		"\x1b[13;129u": "\r", "\x1b[57414u": "\r", "\x1b[13;5u": "\r", "\x1b[27;5;13~": "\r",
		"\x1b[13;3u": "\x1b\r",
		// Keys the modes change as a side effect.
		"\x1b[27u": "\x1b[27u", "\x1b[27;129u": "\x1b[27u", "\x1b[91;5u": "\x1b[27u",
		"\x1b[99;5u": "\x03", "\x1b[99;133u": "\x03", "\x1b[113;5u": "\x11", "\x1b[93;5u": "\x1d",
		"\x1b[27;5;93~": "\x1d", "\x1b[32;5u": "\x00", "\x1b[106;5u": "\n",
		"\x1b[9;2u": "\x1b[Z", "\x1b[127;5u": "\b", "\x1b[127;3u": "\x1b\x7f",
		"\x1b[97;3u": "\x1ba", "\x1b[97:65;4u": "\x1bA", "\x1b[49:33;4u": "\x1b!",
		"\x1b[99;7u": "\x1b\x03",
		// A Cyrillic layout reports the US-layout key for Ctrl shortcuts.
		"\x1b[1089::99;5u": "\x03", "\x1b[1092::97;3u": "\x1bф",
		"\x1b[43::93;5u": "\x1d", // German, where that key is +.
		// Functional keys.
		"\x1b[P": "\x1bOP", "\x1b[S": "\x1bOS", "\x1b[1;129P": "\x1bOP", "\x1b[13;2~": "\x1b[1;2R",
		"\x1b[1;129A": "\x1b[A", "\x1b[1;131A": "\x1b[1;3A", "\x1b[5;129~": "\x1b[5~",
		"\x1b[57419u": "\x1b[A", "\x1b[57424;2u": "\x1b[1;2F", "\x1b[57421;5u": "\x1b[5;5~", "\x1b[57400u": "1",
	} {
		if got, ok := legacyKey([]byte(in)); !ok || string(got) != want {
			t.Errorf("legacyKey(%q) = %q, %v, want %q", in, got, ok, want)
		}
	}
	for _, in := range []string{
		"\x1b[A", "\x1b[1;2A", "\x1b[5~", "\x1b[13~", "\x1b[3;3~", "\x1b[Z", "\x1b[200~", "\x1b[I",
		"\x1b[99;6u", "\x1b[27;6;67~", "\x1b[1089:1057:99;6u", // Ctrl+Shift+C must not quit.
		"\x1b[13;2:3u",              // Release.
		"\x1b[13;9u", "\x1b[57358u", // Super, Caps Lock.
		"\x1b[91;3u", "\x1b[27;3u", "\x1b[1089;5u", "\x1b[u", "\x1b[27;2~", "\x1b[99999999u", "\x1b[?5u",
	} {
		if got, ok := legacyKey([]byte(in)); ok {
			t.Errorf("legacyKey(%q) = %q, want no rewrite", in, got)
		}
	}
}

func TestFramedInputKeepsExtendedKeysApart(t *testing.T) {
	// One burst: Esc must not become Alt+x, Alt+Esc or Alt+[. tmux sends the
	// first one as a raw byte.
	payload := "\x1b\x1b[27;2;13~a\x1b[27ux\x1b[27u\x1b[27u[\x1b[13;2u\nb\x1b[1;129A\x1b[93;5u" +
		"\x1b[200~\x1b[27u\x1b[13;2u\x1b[201~\x1b[27u\x1b[113;5u"
	fi := newFramedInput(bytes.NewReader([]byte(payload)), 25*time.Millisecond, nil)
	defer fi.Close()

	var got []string
	for _, k := range runThroughBubbleTea(t, fi).keys {
		got = append(got, k.String())
	}
	want := []string{"esc", "ctrl+j", "a", "esc", "x", "esc", "esc", "[", "ctrl+j", "ctrl+j", "b", "up", "ctrl+]",
		"[\x1b[27u\x1b[13;2u]", "esc"}
	if strings.Join(got, ",") != strings.Join(want, ",") {
		t.Fatalf("keys = %q, want %q", got, want)
	}
}
