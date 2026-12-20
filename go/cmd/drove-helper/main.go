// Command drove-helper runs local read-only helper subcommands for Drove.
package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"unicode/utf8"

	"github.com/cleanunicorn/drove/go/internal/inventory"
	"github.com/cleanunicorn/drove/go/internal/status"
)

const (
	version    = 1
	maxRequest = 64 << 10
)

type request struct {
	Version int    `json:"version"`
	Root    string `json:"root"`
}

type response struct {
	Version int `json:"version"`
	inventory.Snapshot
}

func run(args []string, input io.Reader, output io.Writer) error {
	if len(args) != 1 || args[0] != "inventory" {
		return errors.New("usage: drove-helper <inventory|status>")
	}

	data, err := io.ReadAll(io.LimitReader(input, maxRequest+1))
	if err != nil || len(data) > maxRequest || !utf8.Valid(data) {
		return errors.New("invalid request")
	}
	var req request
	decoder := json.NewDecoder(bytes.NewReader(data))
	decoder.DisallowUnknownFields()
	if decoder.Decode(&req) != nil || decoder.Decode(new(any)) != io.EOF ||
		req.Version != version || !filepath.IsAbs(req.Root) || strings.ContainsRune(req.Root, 0) {
		return errors.New("expected one v1 inventory request with an absolute root")
	}

	snapshot, err := inventory.Scan(req.Root)
	if err != nil {
		return errors.New("could not scan model directory")
	}
	return json.NewEncoder(output).Encode(response{Version: version, Snapshot: snapshot})
}

func main() {
	args := os.Args[1:]
	if len(args) > 0 && args[0] == "status" {
		code := status.Run(context.Background(), args[1:], os.Stdout, os.Stderr, status.RunDeps{
			IsStdoutTTY:   func() bool { return status.IsTerminalFile(os.Stdout) },
			IsStderrTTY:   func() bool { return status.IsTerminalFile(os.Stderr) },
			TerminalSize:  func() (int, int, bool) { return status.TerminalSize(os.Stdout) },
			InstallSignal: true,
		})
		os.Exit(code)
	}
	if err := run(args, os.Stdin, os.Stdout); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
