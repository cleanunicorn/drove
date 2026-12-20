package status

import (
	"bytes"
	"context"
	"encoding/json"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync/atomic"
	"testing"
)

func fixturePath(t *testing.T, name string) string {
	t.Helper()
	return filepath.Join("..", "..", "..", "tests", "fixtures", "status", name)
}

func readFixture(t *testing.T, name string) []byte {
	t.Helper()
	data, err := os.ReadFile(fixturePath(t, name))
	if err != nil {
		t.Fatalf("read fixture %s: %v", name, err)
	}
	return data
}

func testEnv(extra map[string]string) func(string) string {
	base := map[string]string{
		"NO_COLOR":     "1",
		"DROVE_CONFIG": "/nonexistent/drove-test-config.toml",
	}
	for k, v := range extra {
		base[k] = v
	}
	return func(key string) string { return base[key] }
}

func serverHostPort(t *testing.T, rawURL string) (string, string) {
	t.Helper()
	trimmed := strings.TrimPrefix(rawURL, "http://")
	host, port, err := net.SplitHostPort(trimmed)
	if err != nil {
		t.Fatalf("split host/port %q: %v", rawURL, err)
	}
	return host, port
}

func TestExposureVariantsFixture(t *testing.T) {
	type variant struct {
		Name         string  `json:"name"`
		Listen       string  `json:"listen"`
		ExpectedNote *string `json:"expected_note"`
	}
	var cases []variant
	if err := json.Unmarshal(readFixture(t, "exposure_variants.json"), &cases); err != nil {
		t.Fatal(err)
	}
	for _, tc := range cases {
		t.Run(tc.Name, func(t *testing.T) {
			got := ExposureNote(tc.Listen)
			want := ""
			if tc.ExpectedNote != nil {
				want = *tc.ExpectedNote
			}
			if got != want {
				t.Errorf("ExposureNote(%q) = %q, want %q", tc.Listen, got, want)
			}
		})
	}
}

func TestConfigPrecedence(t *testing.T) {
	dir := t.TempDir()
	cfgPath := filepath.Join(dir, "drove.toml")
	if err := os.WriteFile(cfgPath, []byte("listen_host = \"0.0.0.0\"\nlisten_port = 9001\n"), 0600); err != nil {
		t.Fatal(err)
	}

	// Config file with 0.0.0.0 rewrites to 127.0.0.1.
	got, err := ResolveBaseURL(cfgPath, "", 0, testEnv(nil))
	if err != nil || got != "http://127.0.0.1:9001" {
		t.Fatalf("config resolve = (%q, %v), want http://127.0.0.1:9001", got, err)
	}

	// Env overrides config file.
	got, err = ResolveBaseURL(cfgPath, "", 0, testEnv(map[string]string{
		"DROVE_LISTEN_HOST": "10.0.0.2",
		"DROVE_LISTEN_PORT": "9002",
	}))
	if err != nil || got != "http://10.0.0.2:9002" {
		t.Fatalf("env resolve = (%q, %v), want http://10.0.0.2:9002", got, err)
	}

	// CLI flags override env.
	got, err = ResolveBaseURL(cfgPath, "localhost", 9003, testEnv(map[string]string{
		"DROVE_LISTEN_HOST": "10.0.0.2",
		"DROVE_LISTEN_PORT": "9002",
	}))
	if err != nil || got != "http://localhost:9003" {
		t.Fatalf("flag resolve = (%q, %v), want http://localhost:9003", got, err)
	}

	// Invalid TOML returns error.
	badCfg := filepath.Join(dir, "bad.toml")
	if err := os.WriteFile(badCfg, []byte("listen_port = [unclosed\n"), 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := ResolveBaseURL(badCfg, "", 0, testEnv(nil)); err == nil {
		t.Fatal("expected error for invalid TOML")
	}
}

func TestParseArgsWatchVariants(t *testing.T) {
	for _, tc := range []struct {
		args    []string
		want    float64
		verbose bool
	}{
		{[]string{"--watch"}, 2.0, false},
		{[]string{"-w", "0.25"}, 0.25, false},
		{[]string{"--watch", "5", "--watch"}, 2.0, false},
		{[]string{"-w", "5", "-w"}, 2.0, false},
		{[]string{"--watch", "--watch", "0.25"}, 0.25, false},
		{[]string{"--watch", "5", "--watch", "-V"}, 2.0, true},
	} {
		opts, err := ParseArgs(tc.args)
		if err != nil {
			t.Fatalf("ParseArgs(%v) failed: %v", tc.args, err)
		}
		if opts.Watch == nil || *opts.Watch != tc.want || opts.Verbose != tc.verbose {
			t.Errorf("ParseArgs(%v) = (watch=%v, verbose=%v), want (%v, %v)", tc.args, opts.Watch, opts.Verbose, tc.want, tc.verbose)
		}
	}

	for _, bad := range []string{"0", "-1", "-0.5", "nan", "inf", "-inf", "1e999", "-1e999", "1e300"} {
		if _, err := ParseArgs([]string{"--watch", bad}); err == nil {
			t.Errorf("expected error for --watch %s", bad)
		}
	}
}

func TestRenderFixturesOverHTTP(t *testing.T) {
	for _, fixture := range []string{
		"empty.json",
		"loaded_single_legacy_process.json",
		"loaded_multi_process_and_audio.json",
	} {
		raw := readFixture(t, fixture)
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path != "/status" {
				http.NotFound(w, r)
				return
			}
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write(raw)
		}))
		t.Cleanup(srv.Close)

		host, port := serverHostPort(t, srv.URL)
		for _, verbose := range []bool{false, true} {
			args := []string{"--host", host, "--port", port}
			if verbose {
				args = append(args, "--verbose")
			}
			var out, errBuf bytes.Buffer
			code := Run(context.Background(), args, &out, &errBuf, RunDeps{
				Client: srv.Client(),
				Getenv: testEnv(nil),
			})
			if code != 0 || errBuf.Len() != 0 {
				t.Fatalf("%s (verbose=%v): code=%d stderr=%q", fixture, verbose, code, errBuf.String())
			}
			text := out.String()
			if strings.Contains(text, "\x1b") {
				t.Errorf("%s (verbose=%v): unexpected ANSI escape in non-TTY output", fixture, verbose)
			}
			if !strings.Contains(text, "drove / Server\nhttp://"+host+":"+port+"/v1\n\n") {
				t.Errorf("%s: missing heading in:\n%s", fixture, text)
			}
			if fixture == "loaded_multi_process_and_audio.json" {
				if !strings.Contains(text, "[red]org/model-a") {
					t.Errorf("expected literal brackets in output:\n%s", text)
				}
				if verbose {
					if !strings.Contains(text, "3.0 GB") || !strings.Contains(text, "250.0 MB") || !strings.Contains(text, "512 KB") {
						t.Errorf("expected formatted RSS values in:\n%s", text)
					}
					procSection := strings.Split(strings.Split(text, "Processes")[1], "Traffic since startup")[0]
					if strings.Contains(procSection, "org/model-no-limit") {
						t.Errorf("null process entry should be omitted:\n%s", procSection)
					}
				}
			}
		}
	}
}

func TestOfflineAndHTTPErrors(t *testing.T) {
	// Closed loopback port -> exit 1 with offline warning.
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	port := strconv.Itoa(ln.Addr().(*net.TCPAddr).Port)
	_ = ln.Close()

	var out, errBuf bytes.Buffer
	code := Run(context.Background(), []string{"--host", "127.0.0.1", "--port", port}, &out, &errBuf, RunDeps{
		Getenv: testEnv(nil),
	})
	if code != 1 {
		t.Fatalf("offline exit code = %d, want 1", code)
	}
	if !strings.Contains(out.String(), "drove / Server status") ||
		!strings.Contains(errBuf.String(), "Warning: Server is not running.") ||
		!strings.Contains(errBuf.String(), "Next: Start the server: drove server") {
		t.Errorf("unexpected offline output:\nstdout=%q\nstderr=%q", out.String(), errBuf.String())
	}

	// HTTP 500 -> exit 1 with Failed to connect error.
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Error(w, "boom", http.StatusInternalServerError)
	}))
	defer srv.Close()
	host, srvPort := serverHostPort(t, srv.URL)
	out.Reset()
	errBuf.Reset()
	code = Run(context.Background(), []string{"--host", host, "--port", srvPort}, &out, &errBuf, RunDeps{
		Client: srv.Client(),
		Getenv: testEnv(nil),
	})
	if code != 1 {
		t.Fatalf("http 500 exit code = %d, want 1", code)
	}
	if !strings.Contains(errBuf.String(), "Error: Failed to connect:") ||
		!strings.Contains(errBuf.String(), "Next: Check drove server status and the endpoint URL.") {
		t.Errorf("unexpected HTTP 500 stderr: %q", errBuf.String())
	}
}

func TestInvalidWatchRejectsBeforeRequest(t *testing.T) {
	var hits atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits.Add(1)
	}))
	defer srv.Close()
	host, port := serverHostPort(t, srv.URL)

	var out, errBuf bytes.Buffer
	code := Run(context.Background(), []string{"--host", host, "--port", port, "--watch", "0"}, &out, &errBuf, RunDeps{
		Client: srv.Client(),
		Getenv: testEnv(nil),
	})
	if code != 2 {
		t.Fatalf("invalid watch exit code = %d, want 2", code)
	}
	if hits.Load() != 0 {
		t.Errorf("expected 0 HTTP requests, got %d", hits.Load())
	}
}

func TestWatchLoopCancellationAndTTYClear(t *testing.T) {
	raw := readFixture(t, "empty.json")
	var hits atomic.Int32
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if hits.Add(1) >= 3 {
			cancel()
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write(raw)
	}))
	defer srv.Close()
	host, port := serverHostPort(t, srv.URL)

	// Pipe mode: no clear screen escapes, exits 0 cleanly on cancel.
	var out, errBuf bytes.Buffer
	code := Run(ctx, []string{"--host", host, "--port", port, "--watch", "0.01"}, &out, &errBuf, RunDeps{
		Client:      srv.Client(),
		Getenv:      testEnv(nil),
		IsStdoutTTY: func() bool { return false },
	})
	if code != 0 || errBuf.Len() != 0 {
		t.Fatalf("watch exit=(%d, %q), want (0, \"\")", code, errBuf.String())
	}
	if strings.Contains(out.String(), "\x1b") {
		t.Errorf("unexpected ANSI escape in pipe watch output: %q", out.String())
	}
	if strings.Count(out.String(), "Watching · Ctrl+C to stop") < 2 {
		t.Errorf("expected at least 2 watch snapshots:\n%s", out.String())
	}

	// TTY mode: clears screen before each refresh.
	hits.Store(0)
	ctx2, cancel2 := context.WithCancel(context.Background())
	defer cancel2()
	srv2 := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if hits.Add(1) >= 2 {
			cancel2()
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write(raw)
	}))
	defer srv2.Close()
	host2, port2 := serverHostPort(t, srv2.URL)
	out.Reset()
	errBuf.Reset()
	code = Run(ctx2, []string{"--host", host2, "--port", port2, "--watch", "0.01"}, &out, &errBuf, RunDeps{
		Client:      srv2.Client(),
		Getenv:      testEnv(nil),
		IsStdoutTTY: func() bool { return true },
	})
	if code != 0 || errBuf.Len() != 0 {
		t.Fatalf("tty watch exit=(%d, %q), want (0, \"\")", code, errBuf.String())
	}
	if !strings.Contains(out.String(), "\x1b[2J\x1b[H") {
		t.Errorf("expected TTY clear escape in watch output: %q", out.String())
	}
}

func TestWatchTTYLogoBanner(t *testing.T) {
	raw := readFixture(t, "empty.json")
	runTTYWatch := func(t *testing.T, extraArgs []string, envExtra map[string]string, width, height int) string {
		t.Helper()
		var hits atomic.Int32
		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if hits.Add(1) >= 2 {
				cancel()
			}
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write(raw)
		}))
		defer srv.Close()
		host, port := serverHostPort(t, srv.URL)

		args := append([]string{"--host", host, "--port", port, "--watch", "0.01"}, extraArgs...)
		var out, errBuf bytes.Buffer
		code := Run(ctx, args, &out, &errBuf, RunDeps{
			Client:       srv.Client(),
			Getenv:       testEnv(envExtra),
			IsStdoutTTY:  func() bool { return true },
			TerminalSize: func() (int, int, bool) { return width, height, true },
		})
		if code != 0 || errBuf.Len() != 0 {
			t.Fatalf("tty watch exit=(%d, %q), want (0, \"\")", code, errBuf.String())
		}
		return out.String()
	}

	// Standard 80x24 non-verbose shows the block logo above the report.
	normal := runTTYWatch(t, nil, map[string]string{"DROVE_LOGO": "block", "DROVE_LOGO_ANIMATION": "0"}, 80, 24)
	if !strings.Contains(normal, "▄█▀████") || !strings.Contains(normal, "▄▄▄██") {
		t.Errorf("expected block logo + wordmark in 80x24 TTY watch:\n%s", normal)
	}

	// Short 80x24 verbose omits the logo so the verbose report stays visible.
	verboseShort := runTTYWatch(t, []string{"--verbose"}, map[string]string{"DROVE_LOGO": "block", "DROVE_LOGO_ANIMATION": "0"}, 80, 24)
	if strings.Contains(verboseShort, "▄█▀████") {
		t.Errorf("expected logo hidden in short 80x24 verbose TTY:\n%s", verboseShort)
	}
	if !strings.Contains(verboseShort, "Traffic since startup") {
		t.Errorf("expected verbose report in 80x24 TTY:\n%s", verboseShort)
	}

	// Tall 80x40 verbose shows both the logo and verbose report.
	verboseTall := runTTYWatch(t, []string{"--verbose"}, map[string]string{"DROVE_LOGO": "block", "DROVE_LOGO_ANIMATION": "0"}, 80, 40)
	if !strings.Contains(verboseTall, "▄█▀████") || !strings.Contains(verboseTall, "Traffic since startup") {
		t.Errorf("expected both logo and verbose report in 80x40 TTY:\n%s", verboseTall)
	}

	// DROVE_LOGO=off suppresses the banner even on a tall TTY.
	disabled := runTTYWatch(t, nil, map[string]string{"DROVE_LOGO": "off", "DROVE_LOGO_ANIMATION": "0"}, 80, 40)
	if strings.Contains(disabled, "▄█▀████") {
		t.Errorf("expected no logo when DROVE_LOGO=off:\n%s", disabled)
	}

	// All 11 logo styles render non-empty frames at width 80 and respect narrow widths.
	for _, name := range logoStyleOrder {
		frame, h := renderLogoFrame(name, 80, logoPose{reveal: 5}, false)
		if frame == "" || h == 0 {
			t.Errorf("style %q rendered empty frame at width 80", name)
		}
		narrow, _ := renderLogoFrame(name, 5, logoPose{reveal: 5}, false)
		if narrow != "" {
			t.Errorf("style %q should return empty frame at width 5", name)
		}
	}
}
