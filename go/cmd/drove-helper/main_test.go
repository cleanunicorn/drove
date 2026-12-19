package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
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
