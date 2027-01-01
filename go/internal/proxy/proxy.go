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

	// Safety net: guarantee the claimed slot is released even on unexpected early return.
	settled := false
	defer func() {
		if !settled {
			release(ReleaseRequest{Abandoned: true})
		}
	}()

	if r.Context().Err() != nil {
		settled = true
		release(ReleaseRequest{Abandoned: true})
		w.WriteHeader(ClientClosedRequest)
		return
	}

	rawBody := body
	bodyRewritten := false
	if claim.UsedDefault && path == "v1/audio/speech" {
		if updated, ok := InjectSpeechDefaultModel(r.Header.Get("Content-Type"), rawBody, claim.Model); ok {
			rawBody = updated
			bodyRewritten = true
		}
	}

	upstreamURL := strings.TrimRight(claim.UpstreamURL, "/") + "/" + path
	if r.URL.RawQuery != "" {
		upstreamURL += "?" + r.URL.RawQuery
	}

	reqHeaderTimeout := h.upstreamTimeout
	if path == "v1/audio/speech" && claim.SpeechTimeoutSeconds > 0 {
		reqHeaderTimeout = time.Duration(claim.SpeechTimeoutSeconds * float64(time.Second))
	}

	upstreamCtx := r.Context()
	upstreamReq, err := http.NewRequestWithContext(upstreamCtx, r.Method, upstreamURL, bytes.NewReader(rawBody))
	if err != nil {
		settled = true
		release(ReleaseRequest{Error: true})
		writeJSONError(w, http.StatusBadGateway, fmt.Sprintf("Upstream error: %v", err))
		return
	}
	flatReqHeaders := copyHeaders(upstreamReq.Header, r.Header, false)
	if bodyRewritten {
		upstreamReq.Header.Del("Content-Length")
		delete(flatReqHeaders, "content-length")
		upstreamReq.ContentLength = int64(len(rawBody))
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
			settled = true
			release(ReleaseRequest{Abandoned: true})
			w.WriteHeader(ClientClosedRequest)
			return
		}
		settled = true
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
	captureObserve := claim.Observe && !IsBinaryContentType(resp.Header.Get("Content-Type"))

	var captured []byte
	if captureObserve {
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
	streamErr := false

	for {
		n, readErr := resp.Body.Read(buf)
		if n > 0 {
			chunk := buf[:n]
			if tFirstChunk == nil {
				now := time.Now()
				tFirstChunk = &now
			}
			totalBytes += n
			if captureObserve && len(captured) < MaxObserveBodyBytes {
				remain := MaxObserveBodyBytes - len(captured)
				if remain > len(chunk) {
					remain = len(chunk)
				}
				captured = append(captured, chunk[:remain]...)
			}
			if tail != nil {
				tail.Write(chunk)
			}
			if _, writeErr := w.Write(chunk); writeErr != nil {
				// Client disconnected mid-stream: release slot without recording error or completion metrics.
				settled = true
				release(ReleaseRequest{
					Abandoned:      true,
					ResponseStatus: resp.StatusCode,
				})
				return
			}
			if canFlush {
				flusher.Flush()
			}
		}
		if readErr != nil {
			if errors.Is(readErr, io.EOF) {
				break
			}
			if r.Context().Err() != nil {
				// Client disconnected mid-stream: release slot without recording error or completion metrics.
				settled = true
				release(ReleaseRequest{
					Abandoned:      true,
					ResponseStatus: resp.StatusCode,
				})
				return
			}
			streamErr = true
			break
		}
	}

	if streamErr {
		settled = true
		reason := release(ReleaseRequest{
			Error:          true,
			ResponseStatus: resp.StatusCode,
		})
		// Returning normally would end the response as if it were complete.
		if !strings.HasPrefix(strings.ToLower(resp.Header.Get("Content-Type")), "text/event-stream") {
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
		if canFlush {
			flusher.Flush()
		}
		return
	}

	tEnd := time.Now()
	duration := tEnd.Sub(tStart).Seconds()
	upstreamDuration := tEnd.Sub(upstreamStarted).Seconds()

	var ttft *float64
	if tFirstChunk != nil && !isAudio {
		v := tFirstChunk.Sub(tStart).Seconds()
		ttft = &v
	}

	var usage TokenUsage
	if !isAudio && tail != nil {
		usage = ExtractUsage(tail.Bytes())
	}

	var audioSeconds *float64
	if isAudio && resp.StatusCode >= 200 && resp.StatusCode < 300 {
		if raw := resp.Header.Get("X-Drove-Audio-Seconds"); raw != "" {
			if parsed, err := strconv.ParseFloat(raw, 64); err == nil && !math.IsNaN(parsed) && !math.IsInf(parsed, 0) && parsed >= 0 {
				v := parsed
				audioSeconds = &v
			}
		}
	}

	var obsPayload *ObservePayload
	if claim.Observe {
		reqCapture := rawBody
		if len(reqCapture) > MaxObserveBodyBytes {
			reqCapture = reqCapture[:MaxObserveBodyBytes]
		}
		obsPayload = &ObservePayload{
			Timestamp:        obsTimestamp,
			RequestHeaders:   flatReqHeaders,
			RequestBodyB64:   base64.StdEncoding.EncodeToString(reqCapture),
			RequestBodySize:  len(rawBody),
			ResponseHeaders:  flatRespHeaders,
			ResponseBodyB64:  base64.StdEncoding.EncodeToString(captured),
			ResponseBodySize: totalBytes,
		}
	}

	settled = true
	release(ReleaseRequest{
		ResponseStatus:          resp.StatusCode,
		DurationSeconds:         duration,
		TTFTSeconds:             ttft,
		UpstreamDurationSeconds: upstreamDuration,
		PromptTokens:            usage.Prompt,
		CompletionTokens:        usage.Completion,
		TokensPerSecond:         usage.Speed,
		AudioSeconds:            audioSeconds,
		Observe:                 obsPayload,
	})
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
