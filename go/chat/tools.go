package main

// Standalone screens that reuse the chat client's terminal code:
//
//	drove-chat observe --fd N   the observe request browser (`drove observe`)
//	drove-chat pick --fd N      choose one option (`drove models download`, `drove integrate`)
//	drove-chat checklist --fd N choose several options (`drove integrate`)
//	drove-chat observe-page     one page of observe records as JSON, for parity tests
//
// Python passes one ToolRequest line over the inherited socket. The client
// answers "ready" before it takes the terminal, so Python can fall back to
// its own screen when this binary is too old or broken, and sends one final
// ToolReply when the screen closes.

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"syscall"

	tea "github.com/charmbracelet/bubbletea"
)

const toolProtocolVersion = 1

// A request carries display text and a directory path, never record data.
const maxToolRequestBytes = 1 << 20

type ToolRequest struct {
	Version int
	Kind    string
	Palette Palette

	// observe
	Dir            string
	Model          string
	LoggingEnabled bool

	// pick, checklist
	Title    string
	Guidance string
	Options  []PickOption
	Selected string
	Back     bool // Esc returns to a previous screen instead of cancelling.

	// checklist
	Checked    []string
	EnterPicks bool // Enter with nothing checked chooses the highlighted option.
}

type PickOption struct {
	ID, Label string
	Separator bool
}

type ToolReply struct {
	Kind   string   // ready, done, chosen, back, cancelled
	Value  string   `json:",omitempty"`
	Values []string `json:",omitempty"` // checklist
}

func isToolCommand(name string) bool {
	return name == "observe" || name == "pick" || name == "checklist" || name == "observe-page"
}

func runToolCommand(name string, args []string) int {
	if name == "observe-page" {
		return observePageCommand(os.Stdin, os.Stdout)
	}
	flags := flag.NewFlagSet(name, flag.ContinueOnError)
	fd := flags.Int("fd", -1, "inherited drove socket")
	if err := flags.Parse(args); err != nil {
		return 2
	}
	if *fd < 3 {
		fmt.Fprintf(os.Stderr, "Start this screen with drove %s.\n", map[string]string{"observe": "observe", "pick": "models download", "checklist": "integrate"}[name])
		return 2
	}
	syscall.CloseOnExec(*fd)
	conn := os.NewFile(uintptr(*fd), "drove-controller")
	if conn == nil {
		return 2
	}
	defer conn.Close()
	if err := runTool(name, conn); err != nil {
		fmt.Fprintln(os.Stderr, "drove "+name+": "+err.Error())
		return 1
	}
	return 0
}

func readToolRequest(r io.Reader, kind string) (ToolRequest, error) {
	var req ToolRequest
	dec := json.NewDecoder(io.LimitReader(r, maxToolRequestBytes))
	if err := dec.Decode(&req); err != nil {
		return req, errors.New("invalid request")
	}
	if req.Version != toolProtocolVersion || req.Kind != kind {
		return req, errors.New("incompatible request")
	}
	switch kind {
	case "observe":
		if !filepath.IsAbs(req.Dir) {
			return req, errors.New("observe directory must be absolute")
		}
	case "pick", "checklist":
		if len(req.Options) == 0 {
			return req, errors.New("no options to pick from")
		}
	}
	return req, nil
}

func runTool(kind string, conn io.ReadWriter) error {
	req, err := readToolRequest(conn, kind)
	if err != nil {
		return err
	}
	enc := json.NewEncoder(conn)
	if err := enc.Encode(ToolReply{Kind: "ready", Value: fmt.Sprint(toolProtocolVersion)}); err != nil {
		return err
	}
	in, err := openFramedInput()
	if err != nil {
		return err
	}
	defer in.Close()
	var model tea.Model
	switch kind {
	case "observe":
		model = newObserveModel(req)
	default:
		model = newPickModel(req)
	}
	out := &mouseModeOutput{file: os.Stdout}
	final, err := tea.NewProgram(model, tea.WithInput(in), tea.WithOutput(out), tea.WithAltScreen(), tea.WithMouseCellMotion()).Run()
	if err != nil {
		return err
	}
	reply := ToolReply{Kind: "done"}
	if p, ok := final.(*pickModel); ok {
		reply = p.reply()
	} else if o, ok := final.(*observeModel); ok {
		o.stop()
	}
	return enc.Encode(reply)
}

// observe-page: {"Version":1,"Dir":"/abs","Model":"","Query":"","Offset":0,"Limit":100}
// on stdin; one JSON page on stdout. No terminal, no writes.
type observePageRequest struct {
	Version       int
	Dir           string
	Model, Query  string
	Offset, Limit int
}

func observePageCommand(r io.Reader, w io.Writer) int {
	var req observePageRequest
	if err := json.NewDecoder(io.LimitReader(r, maxToolRequestBytes)).Decode(&req); err != nil ||
		req.Version != toolProtocolVersion || !filepath.IsAbs(req.Dir) || req.Offset < 0 || req.Limit < 0 {
		fmt.Fprintln(os.Stderr, "invalid request")
		return 2
	}
	var (
		page  []observeEntry
		total int
		err   error
	)
	if req.Query != "" {
		page, total, err = searchRecordsPage(context.Background(), req.Dir, req.Query, req.Model, req.Offset, req.Limit)
	} else {
		page, total, err = listRecordsPage(context.Background(), req.Dir, req.Model, req.Offset, req.Limit)
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, "unable to read requests")
		return 1
	}
	records := make([]map[string]any, 0, len(page))
	for _, e := range page {
		records = append(records, map[string]any{"path": e.Path, "record": recordDict(e.Record)})
	}
	if err := json.NewEncoder(w).Encode(map[string]any{"version": toolProtocolVersion, "total": total, "records": records}); err != nil {
		return 1
	}
	return 0
}

// recordDict matches observe._record_to_dict; headers are [name, value] pairs to keep their order.
func recordDict(r ObserveRecord) map[string]any {
	pairs := func(hs []Header) [][2]string {
		out := make([][2]string, 0, len(hs))
		for _, h := range hs {
			out = append(out, [2]string{h.Name, h.Value})
		}
		return out
	}
	var model, body any
	if r.HasModel {
		model = r.Model
	}
	if r.HasRequestBody {
		body = r.RequestBody
	}
	return map[string]any{
		"id": r.ID, "timestamp": r.Timestamp, "model": model, "endpoint": r.Endpoint, "method": r.Method,
		"request_headers": pairs(r.RequestHeaders), "request_body": body,
		"response_status": r.ResponseStatus, "response_headers": pairs(r.ResponseHeaders),
		"response_body": r.ResponseBody, "response_body_raw": r.ResponseBodyRaw,
		"tokens_prompt": r.TokensPrompt, "tokens_completion": r.TokensCompletion,
		"tokens_per_second": r.TokensPerSecond, "ttft_seconds": r.TTFTSeconds,
		"duration_seconds": r.DurationSeconds,
	}
}
