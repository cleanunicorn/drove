package proxy

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net"
	"net/http"
	"strconv"
	"strings"
	"sync"
	"time"
)

const (
	// DefaultMaxRequestBodyBytes caps buffered request bodies (256 MiB) so a
	// pathological upload cannot exhaust proxy memory.
	DefaultMaxRequestBodyBytes int64 = 256 * 1024 * 1024

	// DefaultUpstreamTimeout bounds the wait for a worker's response headers.
	DefaultUpstreamTimeout = 300 * time.Second
)

// Options configures a streaming Proxy handler.
type Options struct {
	Control             *ControlClient
	MaxRequestBodyBytes int64
	UpstreamTimeout     time.Duration
	UpstreamTransport   *http.Transport
}

// Handler is the Go streaming HTTP proxy front-end for drove.
type Handler struct {
	control             *ControlClient
	maxRequestBodyBytes int64
	upstreamTimeout     time.Duration
	baseTransport       *http.Transport

	transportMu sync.Mutex
	transports  map[time.Duration]*http.Transport
}

// NewHandler creates a ready-to-serve streaming proxy handler.
func NewHandler(opts Options) *Handler {
	maxBody := opts.MaxRequestBodyBytes
	if maxBody <= 0 {
		maxBody = DefaultMaxRequestBodyBytes
	}
	timeout := opts.UpstreamTimeout
	if timeout <= 0 {
		timeout = DefaultUpstreamTimeout
	}
	transport := opts.UpstreamTransport
	if transport == nil {
		transport = &http.Transport{
			Proxy: nil,
			DialContext: (&net.Dialer{
				Timeout:   30 * time.Second,
				KeepAlive: 30 * time.Second,
			}).DialContext,
			MaxIdleConns:          128,
			MaxIdleConnsPerHost:   64,
			IdleConnTimeout:       90 * time.Second,
			ResponseHeaderTimeout: timeout,
			ExpectContinueTimeout: 1 * time.Second,
			DisableCompression:    true,
		}
	}
	return &Handler{
		control:             opts.Control,
		maxRequestBodyBytes: maxBody,
		upstreamTimeout:     timeout,
		baseTransport:       transport,
		transports:          map[time.Duration]*http.Transport{timeout: transport},
	}
}

const maxCachedTransports = 8

func (h *Handler) transportFor(headerTimeout time.Duration) *http.Transport {
	if headerTimeout <= 0 || headerTimeout == h.upstreamTimeout {
		return h.baseTransport
	}
	h.transportMu.Lock()
	defer h.transportMu.Unlock()
	if tr, ok := h.transports[headerTimeout]; ok {
		return tr
	}
	if len(h.transports) >= maxCachedTransports {
		for k, old := range h.transports {
			if k == h.upstreamTimeout {
				continue
			}
			old.CloseIdleConnections()
			delete(h.transports, k)
			break
		}
	}
	tr := h.baseTransport.Clone()
	tr.ResponseHeaderTimeout = headerTimeout
	h.transports[headerTimeout] = tr
	return tr
}

// CloseIdleConnections closes idle upstream and control-plane connections.
func (h *Handler) CloseIdleConnections() {
	h.transportMu.Lock()
	for _, tr := range h.transports {
		tr.CloseIdleConnections()
	}
	h.transportMu.Unlock()
	if h.control != nil {
		h.control.CloseIdleConnections()
	}
}

// ServeHTTP handles CORS, control routes, and streaming inference forwarding.
func (h *Handler) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	if applyCORS(w, r) {
		return
	}

	switch r.URL.Path {
	case "/health", "/status", "/v1/models":
		if r.Method == http.MethodGet {
			h.control.ForwardControl(w, r)
			return
		}
	case "/unload":
		if r.Method == http.MethodPost {
			h.control.ForwardControl(w, r)
			return
		}
		w.Header().Set("Allow", "POST")
		writeJSONError(w, http.StatusMethodNotAllowed, "Method not allowed; use POST /unload.")
		return
	}

	h.forward(w, r)
}

func (h *Handler) forward(w http.ResponseWriter, r *http.Request) {
	path := strings.TrimPrefix(r.URL.Path, "/")

	body, err := readBoundedBody(r.Body, h.maxRequestBodyBytes)
	if err != nil {
		if errors.Is(err, errBodyTooLarge) {
			writeJSONError(w, http.StatusRequestEntityTooLarge, "Request body exceeds proxy limit.")
			return
		}
		if r.Context().Err() != nil {
			w.WriteHeader(ClientClosedRequest)
			return
		}
		writeJSONError(w, http.StatusBadRequest, fmt.Sprintf("Failed to read request body: %v", err))
		return
	}

	modelVal, modelPresent := ExtractModel(r.Header.Get("Content-Type"), body)
	claimID := newClaimID()

	var releaseOnce sync.Once
	release := func(req ReleaseRequest) (message string) {
		releaseOnce.Do(func() {
			req.ClaimID = claimID
			req.Endpoint = path
			req.Method = r.Method
			message, _ = h.control.Release(req)
		})
		return message
	}

	claim, err := h.control.Claim(r.Context(), ClaimRequest{
		ClaimID:      claimID,
		Model:        modelVal,
		ModelPresent: modelPresent,
		Path:         path,
		Method:       r.Method,
	})
	if err != nil {
		var ctrlErr *ControlError
		if errors.As(err, &ctrlErr) {
			// Python already settled stats and did not hold a slot.
			w.Header().Set("Content-Type", ctrlErr.ContentType)
			w.WriteHeader(ctrlErr.StatusCode)
			_, _ = w.Write(ctrlErr.Body)
			return
		}
		// If the client disconnected mid-claim, release idempotently so a
		// racing claim on Python's side can never leak a slot.
		release(ReleaseRequest{Abandoned: true})
		if r.Context().Err() != nil {
			w.WriteHeader(ClientClosedRequest)
			return
		}
		writeJSONError(w, http.StatusBadGateway, fmt.Sprintf("Control plane error: %v", err))
		return
	}

	// releaseOnce makes this a fallback only for unexpected exits.
	defer release(ReleaseRequest{Abandoned: true})

	if r.Context().Err() != nil {
		release(ReleaseRequest{Abandoned: true})
		w.WriteHeader(ClientClosedRequest)
		return
	}

	var bodyRewritten bool
	if claim.UsedDefault && path == "v1/audio/speech" {
		body, bodyRewritten = InjectSpeechDefaultModel(r.Header.Get("Content-Type"), body, claim.Model)
	}

	upstreamURL := strings.TrimRight(claim.UpstreamURL, "/") + "/" + path
	if r.URL.RawQuery != "" {
		upstreamURL += "?" + r.URL.RawQuery
	}

	reqHeaderTimeout := h.upstreamTimeout
	if path == "v1/audio/speech" && claim.SpeechTimeoutSeconds > 0 {
		reqHeaderTimeout = time.Duration(claim.SpeechTimeoutSeconds * float64(time.Second))
	}

	upstreamReq, err := http.NewRequestWithContext(r.Context(), r.Method, upstreamURL, bytes.NewReader(body))
	if err != nil {
		release(ReleaseRequest{Error: true})
		writeJSONError(w, http.StatusBadGateway, fmt.Sprintf("Upstream error: %v", err))
		return
	}
	flatReqHeaders := copyHeaders(upstreamReq.Header, r.Header, false)
	if bodyRewritten {
		upstreamReq.Header.Del("Content-Length")
		delete(flatReqHeaders, "content-length")
		upstreamReq.ContentLength = int64(len(body))
	}

	var obsTimestamp string
	if claim.Observe {
		obsTimestamp = time.Now().Format("2006-01-02T15:04:05")
	}

	tr := h.transportFor(reqHeaderTimeout)
	upstreamStarted := time.Now()
	resp, err := tr.RoundTrip(upstreamReq)
	if err != nil {
		if r.Context().Err() != nil {
			release(ReleaseRequest{Abandoned: true})
			w.WriteHeader(ClientClosedRequest)
			return
		}
		reason := release(ReleaseRequest{Error: true})
		detail := fmt.Sprintf("Upstream error: %v", err)
		var netErr net.Error
		if reason != "" && !(errors.As(err, &netErr) && netErr.Timeout()) {
			detail = fmt.Sprintf("%s (%s)", reason, detail)
		}
		writeJSONError(w, http.StatusBadGateway, detail)
		return
	}
	defer resp.Body.Close()

	flatRespHeaders := copyHeaders(w.Header(), resp.Header, true)
	if path == "v1/chat/completions" && claim.ContextLength != nil {
		val := strconv.Itoa(*claim.ContextLength)
		w.Header().Set("X-Drove-Context-Length", val)
		flatRespHeaders["x-drove-context-length"] = val
	}

	w.WriteHeader(resp.StatusCode)
	flusher, canFlush := w.(http.Flusher)

	isAudio := isAudioEndpoint(path)
	var captured []byte
	if claim.Observe && !IsBinaryContentType(resp.Header.Get("Content-Type")) {
		captured = make([]byte, 0, 4096)
	}
	var tail *TailBuffer
	if !isAudio {
		tail = NewTailBuffer(UsageTailBytes)
	}

	tStart := time.Now()
	var tFirstChunk *time.Time
	totalBytes := 0
	buf := make([]byte, 32*1024)
	result := ReleaseRequest{ResponseStatus: resp.StatusCode}

	for {
		n, readErr := resp.Body.Read(buf)
		if n > 0 {
			chunk := buf[:n]
			if tFirstChunk == nil {
				now := time.Now()
				tFirstChunk = &now
			}
			totalBytes += n
			if captured != nil && len(captured) < MaxObserveBodyBytes {
				keep := min(len(chunk), MaxObserveBodyBytes-len(captured))
				captured = append(captured, chunk[:keep]...)
			}
			if tail != nil {
				tail.Write(chunk)
			}
			if _, writeErr := w.Write(chunk); writeErr != nil {
				result.Abandoned = true
				break
			}
			if canFlush {
				flusher.Flush()
			}
		}
		if readErr != nil {
			if !errors.Is(readErr, io.EOF) {
				result.Abandoned = r.Context().Err() != nil
				result.Error = !result.Abandoned
			}
			break
		}
	}

	// A disconnect releases the slot without recording completion metrics.
	if result.Abandoned || result.Error {
		reason := release(result)
		if result.Error {
			writeStreamError(w, resp.Header.Get("Content-Type"), reason)
		}
		return
	}

	tEnd := time.Now()
	result.DurationSeconds = tEnd.Sub(tStart).Seconds()
	result.UpstreamDurationSeconds = tEnd.Sub(upstreamStarted).Seconds()
	if tail != nil {
		if tFirstChunk != nil {
			ttft := tFirstChunk.Sub(tStart).Seconds()
			result.TTFTSeconds = &ttft
		}
		usage := ExtractUsage(tail.Bytes())
		result.PromptTokens = usage.Prompt
		result.CompletionTokens = usage.Completion
		result.TokensPerSecond = usage.Speed
	}
	if isAudio && resp.StatusCode >= 200 && resp.StatusCode < 300 {
		seconds, err := strconv.ParseFloat(resp.Header.Get("X-Drove-Audio-Seconds"), 64)
		if err == nil && seconds >= 0 && !math.IsInf(seconds, 0) {
			result.AudioSeconds = &seconds
		}
	}
	if claim.Observe {
		reqCapture := body[:min(len(body), MaxObserveBodyBytes)]
		result.Observe = &ObservePayload{
			Timestamp:        obsTimestamp,
			RequestHeaders:   flatReqHeaders,
			RequestBodyB64:   base64.StdEncoding.EncodeToString(reqCapture),
			RequestBodySize:  len(body),
			ResponseHeaders:  flatRespHeaders,
			ResponseBodyB64:  base64.StdEncoding.EncodeToString(captured),
			ResponseBodySize: totalBytes,
		}
	}
	release(result)
}

func writeStreamError(w http.ResponseWriter, contentType, reason string) {
	// Returning normally would end the response as if it were complete.
	if !strings.HasPrefix(strings.ToLower(contentType), "text/event-stream") {
		panic(http.ErrAbortHandler)
	}
	if reason == "" {
		reason = "Lost the connection to the model before it finished replying."
	}
	event, _ := json.Marshal(map[string]any{
		"error": map[string]any{"message": reason, "type": "server_error", "code": http.StatusBadGateway},
	})
	// The blank line ends any event the backend left half-written.
	_, _ = fmt.Fprintf(w, "\n\ndata: %s\n\n", event)
	if flusher, ok := w.(http.Flusher); ok {
		flusher.Flush()
	}
}

var errBodyTooLarge = errors.New("request body too large")

func readBoundedBody(r io.ReadCloser, limit int64) ([]byte, error) {
	if r == nil {
		return nil, nil
	}
	defer r.Close()
	data, err := io.ReadAll(io.LimitReader(r, limit+1))
	if err != nil {
		return nil, err
	}
	if int64(len(data)) > limit {
		return nil, errBodyTooLarge
	}
	return data, nil
}

func applyCORS(w http.ResponseWriter, r *http.Request) bool {
	origin := r.Header.Get("Origin")
	if origin == "" {
		return false
	}
	w.Header().Set("Access-Control-Allow-Origin", "*")
	if r.Method == http.MethodOptions && r.Header.Get("Access-Control-Request-Method") != "" {
		w.Header().Set("Access-Control-Allow-Methods", "DELETE, GET, HEAD, OPTIONS, PATCH, POST, PUT")
		if reqHeaders := r.Header.Get("Access-Control-Request-Headers"); reqHeaders != "" {
			w.Header().Set("Access-Control-Allow-Headers", reqHeaders)
		} else {
			w.Header().Set("Access-Control-Allow-Headers", "*")
		}
		w.Header().Set("Access-Control-Max-Age", "600")
		w.WriteHeader(http.StatusOK)
		return true
	}
	return false
}

func writeJSONError(w http.ResponseWriter, status int, detail string) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(map[string]string{"detail": detail})
}
