package main

import (
	"bufio"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"syscall"
	"testing"
	"time"

	"github.com/cleanunicorn/drove/go/internal/proxy"
)

func TestDroveProxyEnvTokenReadyFDAndGracefulShutdown(t *testing.T) {
	const expectedToken = "env-secret-token"
	ctrlSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get(proxy.ProxyTokenHeader) != expectedToken {
			http.Error(w, `{"detail":"unauthorized"}`, http.StatusUnauthorized)
			return
		}
		if r.URL.Path == "/health" {
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, `{"status":"ok"}`)
			return
		}
		http.NotFound(w, r)
	}))
	defer ctrlSrv.Close()

	bin := filepath.Join(t.TempDir(), "drove-proxy")
	build := exec.Command("go", "build", "-o", bin, ".")
	if out, err := build.CombinedOutput(); err != nil {
		t.Fatalf("go build failed: %v\n%s", err, out)
	}

	rPipe, wPipe, err := os.Pipe()
	if err != nil {
		t.Fatalf("os.Pipe: %v", err)
	}
	defer rPipe.Close()

	cmd := exec.Command(
		bin,
		"--listen", "127.0.0.1:0",
		"--control-url", ctrlSrv.URL,
		"--ready-fd", "3",
	)
	cmd.ExtraFiles = []*os.File{wPipe}
	cmd.Env = append(os.Environ(), controlTokenEnv+"="+expectedToken)
	if err := cmd.Start(); err != nil {
		_ = wPipe.Close()
		t.Fatalf("start drove-proxy: %v", err)
	}
	_ = wPipe.Close()

	addrLine, err := bufio.NewReader(rPipe).ReadString('\n')
	if err != nil {
		_ = cmd.Process.Kill()
		_ = cmd.Wait()
		t.Fatalf("read ready-fd: %v", err)
	}
	addr := strings.TrimSpace(addrLine)
	if addr == "" {
		_ = cmd.Process.Kill()
		_ = cmd.Wait()
		t.Fatal("empty ready address")
	}

	resp, err := http.Get("http://" + addr + "/health")
	if err != nil {
		_ = cmd.Process.Kill()
		_ = cmd.Wait()
		t.Fatalf("GET /health: %v", err)
	}
	body, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK || !strings.Contains(string(body), `"ok"`) {
		_ = cmd.Process.Kill()
		_ = cmd.Wait()
		t.Fatalf("GET /health = %d %q", resp.StatusCode, string(body))
	}

	if err := cmd.Process.Signal(syscall.SIGTERM); err != nil {
		t.Fatalf("SIGTERM: %v", err)
	}
	done := make(chan error, 1)
	go func() { done <- cmd.Wait() }()
	select {
	case err := <-done:
		if err != nil {
			t.Fatalf("drove-proxy exited with error on SIGTERM: %v", err)
		}
	case <-time.After(5 * time.Second):
		_ = cmd.Process.Kill()
		t.Fatal("drove-proxy did not exit cleanly on SIGTERM")
	}
}
