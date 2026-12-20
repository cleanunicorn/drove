package main

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/cleanunicorn/drove/go/internal/status"
)

func TestInventory(t *testing.T) {
	root := t.TempDir()
	if err := os.WriteFile(filepath.Join(root, "example.gguf"), []byte("GGUF"), 0600); err != nil {
		t.Fatal(err)
	}
	data, err := json.Marshal(request{Version: 1, Root: root})
	if err != nil {
		t.Fatal(err)
	}
	var out bytes.Buffer
	if err := run([]string{"inventory"}, bytes.NewReader(data), &out); err != nil {
		t.Fatal(err)
	}
	const want = `{"version":1,"entries":[{"name":"example","primary":"example.gguf","total_bytes":4}],"incomplete":[]}`
	if strings.TrimSpace(out.String()) != want {
		t.Errorf("unexpected response: %s", out.String())
	}
}

func TestInvalidRequestsHaveNoOutput(t *testing.T) {
	for _, tc := range []struct {
		command string
		input   string
	}{
		{"unknown", `{"version":1,"root":"/"}`},
		{"inventory", ""},
		{"inventory", "{"},
		{"inventory", `{"version":1,"root":"./models"}`},
		{"inventory", `{"version":2,"root":"/"}`},
		{"inventory", `{"version":1,"root":"/","unsupported":1}`},
		{"inventory", `{"version":1,"root":"/"} {}`},
		{"inventory", `{"version":1,"root":"/"}` + strings.Repeat(" ", maxRequest)},
	} {
		var out bytes.Buffer
		if err := run([]string{tc.command}, strings.NewReader(tc.input), &out); err == nil || out.Len() != 0 {
			t.Errorf("expected failure without output for %.60q", tc.input)
		}
	}
}

func TestStatusSubcommandDispatch(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"server":{"uptime_seconds":5,"listen":"127.0.0.1:8080"},"models":[],"requests":{"total":0,"active":0,"errors":0},"tokens":{"prompt":0,"completion":0,"total":0}}`))
	}))
	defer srv.Close()

	hostPort := strings.TrimPrefix(srv.URL, "http://")
	host, port, _ := strings.Cut(hostPort, ":")
	var out, errBuf bytes.Buffer
	code := status.Run(context.Background(), []string{"--host", host, "--port", port}, &out, &errBuf, status.RunDeps{
		Client: srv.Client(),
		Getenv: func(k string) string {
			if k == "NO_COLOR" {
				return "1"
			}
			return ""
		},
	})
	if code != 0 || errBuf.Len() != 0 {
		t.Fatalf("status dispatch failed: code=%d stderr=%q", code, errBuf.String())
	}
	if !strings.Contains(out.String(), "running · up 5s · 0 active requests") {
		t.Errorf("unexpected status output:\n%s", out.String())
	}
}
