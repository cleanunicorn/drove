//go:build !unix

package status

import "os"

// TerminalSize returns ok=false on platforms without TIOCGWINSZ.
func TerminalSize(f *os.File) (width, height int, ok bool) {
	return 0, 0, false
}
