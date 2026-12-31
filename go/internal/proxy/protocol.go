package proxy

import (
	"bytes"
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"strings"
	"time"
)

const (
	// ProtocolVersion is the version of the private Go <-> Python proxy control protocol.
	ProtocolVersion = 1

	// ProxyTokenHeader authenticates requests on the private control socket.
	ProxyTokenHeader = "X-Drove-Proxy-Token"

	// MaxObserveBodyBytes matches drove.observe.MAX_BODY_BYTES (256 KiB).
	MaxObserveBodyBytes = 256 * 1024

	// MaxControlRequestBodyBytes caps control-plane POST bodies (e.g. POST /unload).
	MaxControlRequestBodyBytes int64 = 64 * 1024

	// ClientClosedRequest is nginx's status for a client that left before the response.
	ClientClosedRequest = 499
)

// ClaimRequest asks the Python control plane to ensure a model is running and reserve a slot.
type ClaimRequest struct {
	Version      int    `json:"version"`
	ClaimID      string `json:"claim_id"`
	Model        any    `json:"model,omitempty"`
	ModelPresent bool   `json:"model_present"`
	Path         string `json:"path"`
	Method       string `json:"method"`
}

// ClaimResponse is returned by POST /internal/v1/claim on success (HTTP 200).
type ClaimResponse struct {
	Version              int     `json:"version"`
	ClaimID              string  `json:"claim_id"`
	Model                string  `json:"model"`
	UsedDefault          bool    `json:"used_default"`
	UpstreamURL          string  `json:"upstream_url"`
	ContextLength        *int    `json:"context_length,omitempty"`
	SpeechTimeoutSeconds float64 `json:"speech_timeout_seconds"`
	Observe              bool    `json:"observe"`
}

// ObservePayload carries bounded request/response captures for Python's ObserveWriter.
type ObservePayload struct {
	Timestamp        string            `json:"timestamp"`
	RequestHeaders   map[string]string `json:"request_headers"`
	RequestBodyB64   string            `json:"request_body_b64"`
	RequestBodySize  int               `json:"request_body_size"`
	ResponseHeaders  map[string]string `json:"response_headers"`
	ResponseBodyB64  string            `json:"response_body_b64"`
	ResponseBodySize int               `json:"response_body_size"`
}

// ReleaseRequest settles a claimed slot and reports stream metrics to Python.
type ReleaseRequest struct {
	Version                 int             `json:"version"`
	ClaimID                 string          `json:"claim_id"`
	Abandoned               bool            `json:"abandoned"`
	Error                   bool            `json:"error"`
	Endpoint                string          `json:"endpoint"`
	Method                  string          `json:"method"`
	ResponseStatus          int             `json:"response_status"`
	DurationSeconds         float64         `json:"duration_seconds"`
	TTFTSeconds             *float64        `json:"ttft_seconds,omitempty"`
	UpstreamDurationSeconds float64         `json:"upstream_duration_seconds"`
	PromptTokens            int             `json:"prompt_tokens"`
	CompletionTokens        int             `json:"completion_tokens"`
	TokensPerSecond         *float64        `json:"tokens_per_second,omitempty"`
	AudioSeconds            *float64        `json:"audio_seconds,omitempty"`
	Observe                 *ObservePayload `json:"observe,omitempty"`
}

// ControlError is returned when the control plane rejects a claim with an HTTP error
// (e.g., 400 invalid model, 404 not found, 500 bad config, 503 startup failure).
type ControlError struct {
	StatusCode  int
	ContentType string
	Body        []byte
}

func (e *ControlError) Error() string {
	return fmt.Sprintf("control plane returned HTTP %d: %s", e.StatusCode, strings.TrimSpace(string(e.Body)))
}

// ControlClient talks to the Python control plane over a Unix socket or HTTP base URL.
type ControlClient struct {
	baseURL    string
	token      string
	httpClient *http.Client
}

// NewUnixControlClient creates a ControlClient communicating over a Unix domain socket.
func NewUnixControlClient(socketPath, token string) *ControlClient {
	transport := &http.Transport{
		DialContext: func(ctx context.Context, _, _ string) (net.Conn, error) {
			var d net.Dialer
			return d.DialContext(ctx, "unix", socketPath)
		},
		MaxIdleConns:        64,
		MaxIdleConnsPerHost: 64,
		IdleConnTimeout:     90 * time.Second,
	}
	return &ControlClient{
		baseURL: "http://drove-control",
		token:   token,
		httpClient: &http.Client{
			Transport: transport,
		},
	}
}

// NewHTTPControlClient creates a ControlClient communicating over a standard HTTP URL (for tests).
func NewHTTPControlClient(baseURL, token string) *ControlClient {
	return &ControlClient{
		baseURL: strings.TrimRight(baseURL, "/"),
		token:   token,
		httpClient: &http.Client{
			Transport: &http.Transport{
				MaxIdleConns:        64,
				MaxIdleConnsPerHost: 64,
				IdleConnTimeout:     90 * time.Second,
			},
		},
	}
}

// CloseIdleConnections releases idle connections on the underlying transport.
func (c *ControlClient) CloseIdleConnections() {
	c.httpClient.CloseIdleConnections()
}

// Claim calls POST /internal/v1/claim.
func (c *ControlClient) Claim(ctx context.Context, req ClaimRequest) (*ClaimResponse, error) {
	req.Version = ProtocolVersion
	payload, err := json.Marshal(req)
	if err != nil {
		return nil, fmt.Errorf("marshal claim request: %w", err)
	}
	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, c.baseURL+"/internal/v1/claim", bytes.NewReader(payload))
	if err != nil {
		return nil, err
	}
	httpReq.Header.Set("Content-Type", "application/json")
	if c.token != "" {
		httpReq.Header.Set(ProxyTokenHeader, c.token)
	}

	resp, err := c.httpClient.Do(httpReq)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if err != nil {
		return nil, err
	}
	if resp.StatusCode != http.StatusOK {
		ct := resp.Header.Get("Content-Type")
		if ct == "" {
			ct = "application/json"
		}
		return nil, &ControlError{
			StatusCode:  resp.StatusCode,
			ContentType: ct,
			Body:        body,
		}
	}

	var out ClaimResponse
	if err := json.Unmarshal(body, &out); err != nil {
		return nil, fmt.Errorf("decode claim response: %w", err)
	}
	if out.Version != ProtocolVersion {
		return nil, fmt.Errorf("unsupported control protocol version %d", out.Version)
	}
	parsedURL, err := url.Parse(out.UpstreamURL)
	if err != nil || (parsedURL.Scheme != "http" && parsedURL.Scheme != "https") || parsedURL.Host == "" {
		return nil, fmt.Errorf("control plane returned invalid upstream_url %q", out.UpstreamURL)
	}
	return &out, nil
}

// Release calls POST /internal/v1/release with a short detached timeout so cancelled
// client requests still settle their slot. For a failed request it returns Python's
// client-safe explanation of why the backend stopped answering, if any.
func (c *ControlClient) Release(req ReleaseRequest) (string, error) {
	req.Version = ProtocolVersion
	payload, err := json.Marshal(req)
	if err != nil {
		return "", fmt.Errorf("marshal release request: %w", err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()

	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, c.baseURL+"/internal/v1/release", bytes.NewReader(payload))
	if err != nil {
		return "", err
	}
	httpReq.Header.Set("Content-Type", "application/json")
	if c.token != "" {
		httpReq.Header.Set(ProxyTokenHeader, c.token)
	}

	resp, err := c.httpClient.Do(httpReq)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()
	body, _ := io.ReadAll(io.LimitReader(resp.Body, 64*1024))
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return "", fmt.Errorf("release returned HTTP %d", resp.StatusCode)
	}
	var out struct {
		Message string `json:"message"`
	}
	_ = json.Unmarshal(body, &out)
	return out.Message, nil
}

// ForwardControl forwards a control route (/health, /status, /v1/models, /unload) to Python.
func (c *ControlClient) ForwardControl(w http.ResponseWriter, r *http.Request) {
	var bodyReader io.Reader
	var contentLength int64
	if r.Method != http.MethodGet && r.Method != http.MethodHead && r.Body != nil {
		body, err := readBoundedBody(r.Body, MaxControlRequestBodyBytes)
		if err != nil {
			if errors.Is(err, errBodyTooLarge) {
				writeJSONError(w, http.StatusRequestEntityTooLarge, "Request body exceeds control route limit.")
				return
			}
			if r.Context().Err() != nil {
				w.WriteHeader(ClientClosedRequest)
				return
			}
			writeJSONError(w, http.StatusBadRequest, fmt.Sprintf("Failed to read request body: %v", err))
			return
		}
		if len(body) > 0 {
			bodyReader = bytes.NewReader(body)
			contentLength = int64(len(body))
		}
	}

	target := c.baseURL + r.URL.RequestURI()
	httpReq, err := http.NewRequestWithContext(r.Context(), r.Method, target, bodyReader)
	if err != nil {
		writeJSONError(w, http.StatusBadGateway, "control plane request error")
		return
	}
	if bodyReader != nil {
		httpReq.ContentLength = contentLength
		if ct := r.Header.Get("Content-Type"); ct != "" {
			httpReq.Header.Set("Content-Type", ct)
		}
	}
	if c.token != "" {
		httpReq.Header.Set(ProxyTokenHeader, c.token)
	}
	resp, err := c.httpClient.Do(httpReq)
	if err != nil {
		writeJSONError(w, http.StatusBadGateway, fmt.Sprintf("Control plane unavailable: %v", err))
		return
	}
	defer resp.Body.Close()

	copyHeaders(w.Header(), resp.Header, true)
	w.WriteHeader(resp.StatusCode)
	_, _ = io.Copy(w, resp.Body)
}

func newClaimID() string {
	var b [12]byte
	if _, err := rand.Read(b[:]); err != nil {
		return fmt.Sprintf("clm_%d", time.Now().UnixNano())
	}
	return "clm_" + hex.EncodeToString(b[:])
}
