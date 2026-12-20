package status

import (
	"fmt"
	"io"
	"net/netip"
	"strconv"
	"strings"
	"unicode/utf8"
)

const (
	ansiReset      = "\x1b[0m"
	ansiBold       = "\x1b[1m"
	ansiDim        = "\x1b[2m"
	ansiRedBold    = "\x1b[1;31m"
	ansiGreen      = "\x1b[32m"
	ansiYellowBold = "\x1b[1;33m"
	ansiCyan       = "\x1b[36m"
	ansiCyanBold   = "\x1b[1;36m"
)

type RenderOptions struct {
	Verbose bool
	Watch   bool
	Color   bool
}

// ExposureNote describes a non-loopback bind address, or returns "" when only
// this machine can connect. Mirrors Python's `_exposure_note`.
func ExposureNote(listen string) string {
	host := ""
	if idx := strings.LastIndex(listen, ":"); idx >= 0 {
		host = listen[:idx]
	}
	host = strings.Trim(host, "[]")
	if host == "" || host == "0.0.0.0" || host == "::" {
		return fmt.Sprintf("listening on all interfaces (%s)", listen)
	}
	if host == "localhost" {
		return ""
	}
	if addr, err := netip.ParseAddr(host); err == nil && addr.IsLoopback() {
		return ""
	}
	return fmt.Sprintf("listening on %s", listen)
}

// FormatDuration formats seconds into a human-readable duration string.
func FormatDuration(seconds float64) string {
	s := int64(seconds)
	if s < 60 {
		return fmt.Sprintf("%ds", s)
	}
	if s < 3600 {
		return fmt.Sprintf("%dm %ds", s/60, s%60)
	}
	h := s / 3600
	m := (s % 3600) / 60
	return fmt.Sprintf("%dh %dm", h, m)
}

// FormatBytes formats bytes into a human-readable size string.
func FormatBytes(b int64) string {
	if b >= 1_073_741_824 {
		return fmt.Sprintf("%.1f GB", float64(b)/1_073_741_824)
	}
	if b >= 1_048_576 {
		return fmt.Sprintf("%.1f MB", float64(b)/1_048_576)
	}
	return fmt.Sprintf("%.0f KB", float64(b)/1024)
}

// FormatIntComma formats an integer with comma thousands separators.
func FormatIntComma(n int64) string {
	neg := n < 0
	s := strconv.FormatInt(n, 10)
	if neg {
		s = s[1:]
	}
	if len(s) <= 3 {
		if neg {
			return "-" + s
		}
		return s
	}
	var b strings.Builder
	if neg {
		b.WriteByte('-')
	}
	rem := len(s) % 3
	if rem > 0 {
		b.WriteString(s[:rem])
	}
	for i := rem; i < len(s); i += 3 {
		if i > 0 {
			b.WriteByte(',')
		}
		b.WriteString(s[i : i+3])
	}
	return b.String()
}

// FormatPythonFloat formats a float to match Python's str(float) (e.g. 0.0 -> "0.0").
func FormatPythonFloat(v float64) string {
	s := strconv.FormatFloat(v, 'f', -1, 64)
	if !strings.Contains(s, ".") {
		s += ".0"
	}
	return s
}

func style(text, code string, color bool) string {
	if !color || code == "" || text == "" {
		return text
	}
	return code + text + ansiReset
}

func padRight(s string, width int) string {
	n := utf8.RuneCountInString(s)
	if n >= width {
		return s
	}
	return s + strings.Repeat(" ", width-n)
}

func writeHeading(w io.Writer, title, detail string, color bool) {
	fmt.Fprintf(w, "%s / %s\n", style("drove", ansiCyanBold, color), style(title, ansiBold, color))
	if detail != "" {
		fmt.Fprintln(w, style(detail, ansiDim, color))
	}
	fmt.Fprintln(w)
}

func writeSection(w io.Writer, title string, color bool) {
	fmt.Fprintln(w)
	fmt.Fprintln(w, style(title, ansiCyanBold, color))
}

func writeHint(w io.Writer, msg string, color bool) {
	fmt.Fprintln(w, style(msg, ansiDim, color))
}

type fieldRow struct {
	label string
	value string
}

func writeFields(w io.Writer, rows []fieldRow, color bool) {
	if len(rows) == 0 {
		return
	}
	maxLabel := 0
	maxVal := 0
	for _, r := range rows {
		if n := utf8.RuneCountInString(r.label); n > maxLabel {
			maxLabel = n
		}
		if n := utf8.RuneCountInString(r.value); n > maxVal {
			maxVal = n
		}
	}
	for _, r := range rows {
		label := style(padRight(r.label, maxLabel), ansiDim, color)
		val := padRight(r.value, maxVal)
		fmt.Fprintf(w, "%s  %s\n", label, val)
	}
}

func writeSimpleTable(w io.Writer, headers []string, rows [][]string, firstColCyan, color bool) {
	widths := make([]int, len(headers))
	for i, h := range headers {
		widths[i] = utf8.RuneCountInString(h)
	}
	for _, row := range rows {
		for i, cell := range row {
			if n := utf8.RuneCountInString(cell); n > widths[i] {
				widths[i] = n
			}
		}
	}

	var hb strings.Builder
	hb.WriteByte(' ')
	for i, h := range headers {
		if i > 0 {
			hb.WriteString("  ")
		}
		hb.WriteString(style(padRight(h, widths[i]), ansiBold, color))
	}
	hb.WriteByte(' ')
	fmt.Fprintln(w, hb.String())

	totalWidth := 2 + 2*(len(headers)-1)
	for _, cw := range widths {
		totalWidth += cw
	}
	fmt.Fprintln(w, strings.Repeat("─", totalWidth))

	for _, row := range rows {
		var rb strings.Builder
		rb.WriteByte(' ')
		for i, cell := range row {
			if i > 0 {
				rb.WriteString("  ")
			}
			padded := padRight(cell, widths[i])
			if i == 0 && firstColCyan {
				padded = style(padded, ansiCyan, color)
			}
			rb.WriteString(padded)
		}
		rb.WriteByte(' ')
		fmt.Fprintln(w, rb.String())
	}
}

// Render writes the formatted status report matching Python's `_print_status`.
func Render(w io.Writer, baseURL string, p Payload, opts RenderOptions) {
	color := opts.Color
	writeHeading(w, "Server", baseURL+"/v1", color)

	var summary strings.Builder
	summary.WriteString(style(fmt.Sprintf("running · up %s", FormatDuration(p.Server.UptimeSeconds)), ansiGreen, color))
	activeText := fmt.Sprintf(" · %s active requests", FormatIntComma(p.Requests.Active))
	if p.Requests.Active != 0 {
		summary.WriteString(style(activeText, ansiBold, color))
	} else {
		summary.WriteString(activeText)
	}
	if p.Requests.Errors != 0 {
		errText := fmt.Sprintf(" · %s errors since startup", FormatIntComma(p.Requests.Errors))
		summary.WriteString(style(errText, ansiYellowBold, color))
	}
	fmt.Fprintln(w, summary.String())

	if exposure := ExposureNote(p.Server.Listen); exposure != "" {
		fmt.Fprintln(w, exposure)
	}

	writeSection(w, fmt.Sprintf("Loaded models · %d", len(p.Models)), color)
	if len(p.Models) > 0 {
		headers := []string{"MODEL", "ACTIVITY", "IDLE UNLOAD IN"}
		if opts.Verbose {
			headers = append(headers, "LOADED", "IDLE / LIMIT")
		}
		rows := make([][]string, 0, len(p.Models))
		for _, m := range p.Models {
			activity := "idle"
			if m.ActiveRequests != 0 {
				activity = fmt.Sprintf("%d active", m.ActiveRequests)
			}
			unload := "—"
			if m.ActiveRequests == 0 && m.IdleTimeoutSeconds != nil && *m.IdleTimeoutSeconds > 0 {
				if m.IdleSeconds >= float64(*m.IdleTimeoutSeconds) {
					unload = "due"
				} else {
					unload = "~" + FormatDuration(float64(*m.IdleTimeoutSeconds)-m.IdleSeconds)
				}
			}
			row := []string{m.Name, activity, unload}
			if opts.Verbose {
				loaded := "—"
				if m.LoadedSeconds != nil {
					loaded = FormatDuration(*m.LoadedSeconds)
				}
				limitLabel := "—"
				if m.IdleTimeoutSeconds != nil {
					if *m.IdleTimeoutSeconds <= 0 {
						limitLabel = "never"
					} else {
						limitLabel = FormatDuration(float64(*m.IdleTimeoutSeconds))
					}
				}
				row = append(row, loaded, fmt.Sprintf("%s / %s", FormatDuration(m.IdleSeconds), limitLabel))
			}
			rows = append(rows, row)
		}
		writeSimpleTable(w, headers, rows, true, color)
	} else {
		writeHint(w, "No models loaded. Models start on the first request.", color)
	}

	for _, pair := range []struct {
		label   string
		metrics AudioMetrics
	}{
		{"Transcription", p.Audio.Transcriptions},
		{"Speech", p.Audio.Speech},
	} {
		if pair.metrics.Requests != 0 {
			writeFields(w, []fieldRow{{
				label: pair.label,
				value: fmt.Sprintf(
					"%s requests · %.1fs audio · %.1fs processing",
					FormatIntComma(pair.metrics.Requests),
					pair.metrics.AudioSeconds,
					pair.metrics.ProcessingSeconds,
				),
			}}, color)
		}
	}

	if !opts.Verbose {
		if p.Requests.Total != 0 {
			writeHint(w, fmt.Sprintf("%s requests since startup", FormatIntComma(p.Requests.Total)), color)
		}
		writeHint(w, "Use --verbose for process, timing, and token details.", color)
		if opts.Watch {
			writeHint(w, "Watching · Ctrl+C to stop", color)
		}
		return
	}

	writeSection(w, "Connection", color)
	writeFields(w, []fieldRow{{label: "Listen", value: p.Server.Listen}}, color)

	if p.Process.Present {
		writeSection(w, "Processes", color)
		var entries []ProcessEntry
		if p.Process.Legacy != nil {
			name := "backend"
			if len(p.Models) == 1 {
				name = p.Models[0].Name
			}
			entries = []ProcessEntry{{Name: name, Stats: *p.Process.Legacy}}
		} else {
			entries = p.Process.Entries
		}
		procRows := make([][]string, 0, len(entries))
		for _, e := range entries {
			procRows = append(procRows, []string{
				e.Name,
				FormatBytes(e.Stats.MemoryRSSBytes),
				FormatPythonFloat(e.Stats.CPUPercent) + "%",
			})
		}
		writeSimpleTable(w, []string{"PROCESS", "MEMORY (RSS)", "CPU"}, procRows, false, color)
	}

	writeSection(w, "Traffic since startup", color)
	traffic := []fieldRow{
		{
			label: "Requests",
			value: fmt.Sprintf(
				"%s total · %s active · %s errors",
				FormatIntComma(p.Requests.Total),
				FormatIntComma(p.Requests.Active),
				FormatIntComma(p.Requests.Errors),
			),
		},
		{
			label: "Tokens",
			value: fmt.Sprintf(
				"%s in · %s out · %s total",
				FormatIntComma(p.Tokens.Prompt),
				FormatIntComma(p.Tokens.Completion),
				FormatIntComma(p.Tokens.Total),
			),
		},
	}
	if p.Tokens.Speed.LastTokPerSec != nil {
		val := fmt.Sprintf("%.1f tok/s last", *p.Tokens.Speed.LastTokPerSec)
		if p.Tokens.Speed.AvgTokPerSec != nil {
			val += fmt.Sprintf(" · %.1f tok/s avg", *p.Tokens.Speed.AvgTokPerSec)
		}
		traffic = append(traffic, fieldRow{label: "Speed", value: val})
	}
	if p.Tokens.TTFT.LastSeconds != nil {
		val := fmt.Sprintf("%.3f s last", *p.Tokens.TTFT.LastSeconds)
		if p.Tokens.TTFT.AvgSeconds != nil {
			val += fmt.Sprintf(" · %.3f s avg", *p.Tokens.TTFT.AvgSeconds)
		}
		traffic = append(traffic, fieldRow{label: "TTFT", value: val})
	}
	writeFields(w, traffic, color)

	if opts.Watch {
		fmt.Fprintln(w)
		writeHint(w, "Watching · Ctrl+C to stop", color)
	}
}

// RenderOffline prints the offline server heading and warning.
func RenderOffline(stdout, stderr io.Writer, baseURL string, colorStdout, colorStderr bool) {
	writeHeading(stdout, "Server status", baseURL, colorStdout)
	fmt.Fprintf(stderr, "%sServer is not running.\n", style("Warning: ", ansiYellowBold, colorStderr))
	fmt.Fprintf(stderr, "%sStart the server: drove server\n", style("Next: ", ansiBold, colorStderr))
}

// RenderError prints a connection or HTTP error notice to stderr.
func RenderError(stderr io.Writer, err error, colorStderr bool) {
	fmt.Fprintf(stderr, "%sFailed to connect: %s\n", style("Error: ", ansiRedBold, colorStderr), err.Error())
	fmt.Fprintf(stderr, "%sCheck drove server status and the endpoint URL.\n", style("Next: ", ansiBold, colorStderr))
}
