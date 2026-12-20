// Command drove-helper reads one local inventory request from stdin and exits.
package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"unicode/utf8"

	"github.com/cleanunicorn/drove/go/internal/inventory"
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
		return errors.New("usage: drove-helper inventory")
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
	if err := run(os.Args[1:], os.Stdin, os.Stdout); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
