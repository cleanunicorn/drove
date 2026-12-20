package status

import (
	"context"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"os"
	"os/signal"
	"strconv"
	"strings"
	"syscall"
	"time"
)

const (
	defaultWatchSeconds = 2.0
	// Matches Python's 64-bit threading.TIMEOUT_MAX (~9.22e9s) and fits in time.Duration.
	maxWatchSeconds = 9_223_372_036.0
)

// UsageError indicates invalid CLI arguments and maps to exit code 2.
type UsageError struct {
	Msg string
}

func (e *UsageError) Error() string { return e.Msg }

type Options struct {
	ConfigPath string
	Host       string
	Port       int
	Verbose    bool
	Watch      *float64
}

// ParseArgs parses `drove-helper status` flags, including the optional-value
// `--watch` / `-w` flag whose semantics mirror Python's `_OptionalValueCommand`.
func ParseArgs(args []string) (Options, error) {
	var opts Options
	for i := 0; i < len(args); i++ {
		arg := args[i]
		switch {
		case arg == "--verbose" || arg == "-V":
			opts.Verbose = true
		case arg == "--config" || arg == "-c":
			if i+1 >= len(args) {
				return Options{}, &UsageError{Msg: fmt.Sprintf("option %s requires an argument", arg)}
			}
			i++
			opts.ConfigPath = args[i]
		case strings.HasPrefix(arg, "--config="):
			opts.ConfigPath = strings.TrimPrefix(arg, "--config=")
		case arg == "--host":
			if i+1 >= len(args) {
				return Options{}, &UsageError{Msg: "option --host requires an argument"}
			}
			i++
			opts.Host = args[i]
		case strings.HasPrefix(arg, "--host="):
			opts.Host = strings.TrimPrefix(arg, "--host=")
		case arg == "--port":
			if i+1 >= len(args) {
				return Options{}, &UsageError{Msg: "option --port requires an argument"}
			}
			i++
			p, err := parsePortFlag(args[i])
			if err != nil {
				return Options{}, err
			}
			opts.Port = p
		case strings.HasPrefix(arg, "--port="):
			p, err := parsePortFlag(strings.TrimPrefix(arg, "--port="))
			if err != nil {
				return Options{}, err
			}
			opts.Port = p
		case arg == "--watch" || arg == "-w":
			val := defaultWatchSeconds
			if i+1 < len(args) {
				next := args[i+1]
				if parsed, err := strconv.ParseFloat(next, 64); err == nil || errors.Is(err, strconv.ErrRange) {
					i++
					val = parsed
				} else if !strings.HasPrefix(next, "-") {
					return Options{}, &UsageError{Msg: fmt.Sprintf("invalid value for %s: %q is not a valid float", arg, next)}
				}
			}
			if err := validateWatchInterval(val); err != nil {
				return Options{}, err
			}
			v := val
			opts.Watch = &v
		case strings.HasPrefix(arg, "--watch="):
			raw := strings.TrimPrefix(arg, "--watch=")
			val, err := strconv.ParseFloat(raw, 64)
			if err != nil && !errors.Is(err, strconv.ErrRange) {
				return Options{}, &UsageError{Msg: fmt.Sprintf("invalid value for --watch: %q is not a valid float", raw)}
			}
			if err := validateWatchInterval(val); err != nil {
				return Options{}, err
			}
			v := val
			opts.Watch = &v
		default:
			return Options{}, &UsageError{Msg: fmt.Sprintf("unknown argument: %s", arg)}
		}
	}
	return opts, nil
}

func parsePortFlag(raw string) (int, error) {
	p, err := strconv.Atoi(raw)
	if err != nil || p <= 0 || p > 65535 {
		return 0, &UsageError{Msg: fmt.Sprintf("invalid value for --port: %q", raw)}
	}
	return p, nil
}

func validateWatchInterval(v float64) error {
	if math.IsNaN(v) || math.IsInf(v, 0) || v <= 0 {
		return &UsageError{Msg: "Watch interval must be a finite number greater than zero."}
	}
	if v > maxWatchSeconds {
		return &UsageError{Msg: fmt.Sprintf("Watch interval is too large for this platform (maximum %g seconds).", maxWatchSeconds)}
	}
	return nil
}

// RunDeps allows tests to override environment, HTTP client, and TTY detection.
type RunDeps struct {
	Client        *http.Client
	Getenv        func(string) string
	IsStdoutTTY   func() bool
	IsStderrTTY   func() bool
	InstallSignal bool
}

// Run executes the status command and returns the process exit code (0, 1, or 2).
func Run(ctx context.Context, args []string, stdout, stderr io.Writer, deps RunDeps) int {
	getenv := deps.Getenv
	if getenv == nil {
		getenv = os.Getenv
	}
	noColor := getenv("NO_COLOR") != ""
	stdoutTTY := deps.IsStdoutTTY != nil && deps.IsStdoutTTY()
	stderrTTY := deps.IsStderrTTY != nil && deps.IsStderrTTY()
	colorStdout := stdoutTTY && !noColor
	colorStderr := stderrTTY && !noColor

	opts, err := ParseArgs(args)
	if err != nil {
		fmt.Fprintln(stderr, err.Error())
		var usageErr *UsageError
		if errors.As(err, &usageErr) {
			return 2
		}
		return 1
	}

	baseURL, err := ResolveBaseURL(opts.ConfigPath, opts.Host, opts.Port, getenv)
	if err != nil {
		fmt.Fprintf(stderr, "%s%s\n", style("Error: ", ansiRedBold, colorStderr), err.Error())
		return 1
	}

	if opts.Watch == nil {
		return runOnce(ctx, deps.Client, baseURL, stdout, stderr, RenderOptions{
			Verbose: opts.Verbose,
			Watch:   false,
			Color:   colorStdout,
		}, colorStderr)
	}

	if deps.InstallSignal {
		var stop context.CancelFunc
		ctx, stop = signal.NotifyContext(ctx, os.Interrupt, syscall.SIGTERM)
		defer stop()
	}

	interval := time.Duration(*opts.Watch * float64(time.Second))
	for {
		if stdoutTTY {
			io.WriteString(stdout, "\x1b[2J\x1b[H")
		}
		_ = runOnce(ctx, deps.Client, baseURL, stdout, stderr, RenderOptions{
			Verbose: opts.Verbose,
			Watch:   true,
			Color:   colorStdout,
		}, colorStderr)

		if ctx.Err() != nil {
			return 0
		}

		timer := time.NewTimer(interval)
		select {
		case <-ctx.Done():
			timer.Stop()
			return 0
		case <-timer.C:
		}
	}
}

func runOnce(
	ctx context.Context,
	client *http.Client,
	baseURL string,
	stdout, stderr io.Writer,
	opts RenderOptions,
	colorStderr bool,
) int {
	payload, err := Fetch(ctx, client, baseURL)
	if err != nil {
		if ctx.Err() != nil {
			return 0
		}
		var connErr *ConnectError
		if errors.As(err, &connErr) {
			RenderOffline(stdout, stderr, baseURL, opts.Color, colorStderr)
			return 1
		}
		RenderError(stderr, err, colorStderr)
		return 1
	}
	Render(stdout, baseURL, payload, opts)
	return 0
}

// IsTerminalFile reports whether f is a character device (TTY).
func IsTerminalFile(f *os.File) bool {
	if f == nil {
		return false
	}
	info, err := f.Stat()
	if err != nil {
		return false
	}
	return info.Mode()&os.ModeCharDevice != 0
}
