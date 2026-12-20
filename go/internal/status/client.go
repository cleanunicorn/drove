package status

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"syscall"
	"time"
)

const (
	defaultRequestTimeout = 5 * time.Second
	maxStatusResponseSize = 4 << 20 // 4 MiB
)

// ConnectError indicates the server could not be reached (e.g. connection refused).
type ConnectError struct {
	Err error
}

func (e *ConnectError) Error() string { return e.Err.Error() }
func (e *ConnectError) Unwrap() error { return e.Err }

// HTTPError indicates a non-2xx HTTP status, timeout, or invalid JSON response.
type HTTPError struct {
	Err error
}

func (e *HTTPError) Error() string { return e.Err.Error() }
func (e *HTTPError) Unwrap() error { return e.Err }

type Payload struct {
	Server   ServerInfo   `json:"server"`
	Models   []ModelInfo  `json:"models"`
	Process  ProcessField `json:"process"`
	Requests RequestsInfo `json:"requests"`
	Audio    AudioInfo    `json:"audio"`
	Tokens   TokensInfo   `json:"tokens"`
}

type ServerInfo struct {
	UptimeSeconds float64 `json:"uptime_seconds"`
	Listen        string  `json:"listen"`
}

type ModelInfo struct {
	Name               string   `json:"name"`
	LoadedSeconds      *float64 `json:"loaded_seconds"`
	IdleSeconds        float64  `json:"idle_seconds"`
	IdleTimeoutSeconds *int64   `json:"idle_timeout_seconds"`
	ActiveRequests     int64    `json:"active_requests"`
}

type ProcessStats struct {
	MemoryRSSBytes int64   `json:"memory_rss_bytes"`
	CPUPercent     float64 `json:"cpu_percent"`
}

type ProcessEntry struct {
	Name  string
	Stats ProcessStats
}

// ProcessField decodes either null, a legacy single-process object
// (`{"memory_rss_bytes": ..., "cpu_percent": ...}`), or an ordered map of
// process names to nullable ProcessStats.
type ProcessField struct {
	Present bool
	Legacy  *ProcessStats
	Entries []ProcessEntry
}

func (p *ProcessField) UnmarshalJSON(data []byte) error {
	trimmed := bytes.TrimSpace(data)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		*p = ProcessField{}
		return nil
	}

	var probe map[string]json.RawMessage
	if err := json.Unmarshal(trimmed, &probe); err != nil {
		return err
	}
	if len(probe) == 0 {
		*p = ProcessField{}
		return nil
	}

	if _, isLegacy := probe["memory_rss_bytes"]; isLegacy {
		var stats ProcessStats
		if err := json.Unmarshal(trimmed, &stats); err != nil {
			return err
		}
		*p = ProcessField{Present: true, Legacy: &stats}
		return nil
	}

	// Preserve JSON key order by scanning tokens sequentially.
	dec := json.NewDecoder(bytes.NewReader(trimmed))
	tok, err := dec.Token()
	if err != nil {
		return err
	}
	if delim, ok := tok.(json.Delim); !ok || delim != '{' {
		return errors.New("expected JSON object for process")
	}
	var entries []ProcessEntry
	for dec.More() {
		keyTok, err := dec.Token()
		if err != nil {
			return err
		}
		name, ok := keyTok.(string)
		if !ok {
			return errors.New("expected string key in process map")
		}
		var raw json.RawMessage
		if err := dec.Decode(&raw); err != nil {
			return err
		}
		if bytes.Equal(bytes.TrimSpace(raw), []byte("null")) {
			continue
		}
		var stats ProcessStats
		if err := json.Unmarshal(raw, &stats); err != nil {
			return err
		}
		entries = append(entries, ProcessEntry{Name: name, Stats: stats})
	}
	*p = ProcessField{Present: true, Entries: entries}
	return nil
}

type RequestsInfo struct {
	Total  int64 `json:"total"`
	Active int64 `json:"active"`
	Errors int64 `json:"errors"`
}

type AudioInfo struct {
	Transcriptions AudioMetrics `json:"transcriptions"`
	Speech         AudioMetrics `json:"speech"`
}

type AudioMetrics struct {
	Requests          int64   `json:"requests"`
	AudioSeconds      float64 `json:"audio_seconds"`
	ProcessingSeconds float64 `json:"processing_seconds"`
}

type TokensInfo struct {
	Prompt     int64     `json:"prompt"`
	Completion int64     `json:"completion"`
	Total      int64     `json:"total"`
	Speed      SpeedInfo `json:"speed"`
	TTFT       TTFTInfo  `json:"ttft"`
}

type SpeedInfo struct {
	LastTokPerSec *float64 `json:"last_tok_per_sec"`
	AvgTokPerSec  *float64 `json:"avg_tok_per_sec"`
}

type TTFTInfo struct {
	LastSeconds *float64 `json:"last_seconds"`
	AvgSeconds  *float64 `json:"avg_seconds"`
}

// Fetch retrieves and decodes GET <baseURL>/status.
func Fetch(ctx context.Context, client *http.Client, baseURL string) (Payload, error) {
	if client == nil {
		client = &http.Client{Timeout: defaultRequestTimeout}
	}

	reqCtx, cancel := context.WithTimeout(ctx, defaultRequestTimeout)
	defer cancel()

	req, err := http.NewRequestWithContext(reqCtx, http.MethodGet, baseURL+"/status", nil)
	if err != nil {
		return Payload{}, &HTTPError{Err: err}
	}

	resp, err := client.Do(req)
	if err != nil {
		if ctx.Err() != nil {
			return Payload{}, ctx.Err()
		}
		if isConnectError(err) {
			return Payload{}, &ConnectError{Err: err}
		}
		return Payload{}, &HTTPError{Err: err}
	}
	defer resp.Body.Close()

	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return Payload{}, &HTTPError{
			Err: fmt.Errorf("Client error '%d %s' for url '%s/status'", resp.StatusCode, http.StatusText(resp.StatusCode), baseURL),
		}
	}

	body, err := io.ReadAll(io.LimitReader(resp.Body, maxStatusResponseSize+1))
	if err != nil {
		if ctx.Err() != nil {
			return Payload{}, ctx.Err()
		}
		return Payload{}, &HTTPError{Err: err}
	}
	if len(body) > maxStatusResponseSize {
		return Payload{}, &HTTPError{Err: errors.New("status response exceeded size limit")}
	}

	var payload Payload
	if err := json.Unmarshal(body, &payload); err != nil {
		return Payload{}, &HTTPError{Err: fmt.Errorf("invalid status JSON: %w", err)}
	}
	return payload, nil
}

func isConnectError(err error) bool {
	if errors.Is(err, context.DeadlineExceeded) {
		return false
	}
	var netErr net.Error
	if errors.As(err, &netErr) && netErr.Timeout() {
		return false
	}
	var opErr *net.OpError
	if errors.As(err, &opErr) && opErr.Op == "dial" {
		return true
	}
	if errors.Is(err, syscall.ECONNREFUSED) {
		return true
	}
	var urlErr *url.Error
	if errors.As(err, &urlErr) {
		return isConnectError(urlErr.Err)
	}
	return false
}
