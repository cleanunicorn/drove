package proxy

import (
	"bufio"
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

type fakeControl struct {
	mu           sync.Mutex
	upstreamURL  string
	contextLen   *int
	observe      bool
	usedDefault  bool
	resolvedName string
	claimStatus  int
	claimErrBody string
	claimDelay   time.Duration
	releaseMsg   string

	claims   []ClaimRequest
	releases []ReleaseRequest
	active   map[string]int

	unloadStatus   int
	unloadRespBody string
	unloadBodies   []string
	unloadCTs      []string
}

func newFakeControl(upstreamURL string) *fakeControl {
	return &fakeControl{
		upstreamURL:  upstreamURL,
		resolvedName: "test-model",
		claimStatus:  http.StatusOK,
		active:       make(map[string]int),
	}
}

func (f *fakeControl) server(t *testing.T, expectedToken string) *httptest.Server {
	t.Helper()
	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if expectedToken != "" && r.Header.Get(ProxyTokenHeader) != expectedToken {
			http.Error(w, `{"detail":"unauthorized"}`, http.StatusUnauthorized)
			return
		}
		switch r.URL.Path {
		case "/health":
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"status":"ok","models":["test-model"],"server_running":true}`))
		case "/status":
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"server":{"uptime_seconds":1.0}}`))
		case "/v1/models":
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"object":"list","data":[{"id":"test-model"}]}`))
		case "/unload":
			body, _ := io.ReadAll(r.Body)
			f.mu.Lock()
			f.unloadBodies = append(f.unloadBodies, string(body))
			f.unloadCTs = append(f.unloadCTs, r.Header.Get("Content-Type"))
			status := f.unloadStatus
			if status == 0 {
				status = http.StatusOK
			}
			respBody := f.unloadRespBody
			if respBody == "" {
				respBody = `{"unloaded":["test-model"],"busy":[],"not_loaded":[]}`
			}
			f.mu.Unlock()
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(status)
			_, _ = w.Write([]byte(respBody))
		case "/internal/v1/claim":
			var req ClaimRequest
			if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
				http.Error(w, `{"detail":"bad claim"}`, http.StatusBadRequest)
				return
			}
			f.mu.Lock()
			delay := f.claimDelay
			status := f.claimStatus
			errBody := f.claimErrBody
			f.claims = append(f.claims, req)
			f.mu.Unlock()

			if delay > 0 {
				select {
				case <-time.After(delay):
				case <-r.Context().Done():
					return
				}
			}

			if status != http.StatusOK {
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(status)
				_, _ = w.Write([]byte(errBody))
				return
			}

			f.mu.Lock()
			f.active[req.ClaimID]++
			resp := ClaimResponse{
				Version:              ProtocolVersion,
				ClaimID:              req.ClaimID,
				Model:                f.resolvedName,
				UsedDefault:          f.usedDefault,
				UpstreamURL:          f.upstreamURL,
				ContextLength:        f.contextLen,
				SpeechTimeoutSeconds: 30,
				Observe:              f.observe,
			}
			f.mu.Unlock()

			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(resp)

		case "/internal/v1/release":
			var req ReleaseRequest
			if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
				http.Error(w, `{"detail":"bad release"}`, http.StatusBadRequest)
				return
			}
			f.mu.Lock()
			f.releases = append(f.releases, req)
			delete(f.active, req.ClaimID)
			f.mu.Unlock()

			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(map[string]any{"released": true, "message": f.releaseMsg})
		default:
			http.NotFound(w, r)
		}
	}))
}

func waitForReleases(t *testing.T, ctrl *fakeControl, want int) []ReleaseRequest {
	t.Helper()
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		ctrl.mu.Lock()
		n := len(ctrl.releases)
		if n >= want {
			out := append([]ReleaseRequest(nil), ctrl.releases...)
			ctrl.mu.Unlock()
			return out
		}
		ctrl.mu.Unlock()
		time.Sleep(5 * time.Millisecond)
	}
	ctrl.mu.Lock()
	defer ctrl.mu.Unlock()
	t.Fatalf("timed out waiting for %d releases, got %d", want, len(ctrl.releases))
	return nil
}

func TestExtractModel(t *testing.T) {
	t.Run("json string", func(t *testing.T) {
		val, present := ExtractModel("application/json", []byte(`{"model":"qwen3","messages":[]}`))
		if !present || val != "qwen3" {
			t.Fatalf("got (%v, %v), want (qwen3, true)", val, present)
		}
	})
	t.Run("json null is present", func(t *testing.T) {
		val, present := ExtractModel("application/json; charset=utf-8", []byte(`{"model":null}`))
		if !present || val != nil {
			t.Fatalf("got (%v, %v), want (nil, true)", val, present)
		}
	})
	t.Run("json absent", func(t *testing.T) {
		_, present := ExtractModel("application/json", []byte(`{"messages":[]}`))
		if present {
			t.Fatalf("expected absent")
		}
	})
	t.Run("multipart form", func(t *testing.T) {
		var buf bytes.Buffer
		mw := multipart.NewWriter(&buf)
		_ = mw.WriteField("model", "whisper-tiny")
		_ = mw.Close()
		val, present := ExtractModel(mw.FormDataContentType(), buf.Bytes())
		if !present || val != "whisper-tiny" {
			t.Fatalf("got (%v, %v), want (whisper-tiny, true)", val, present)
		}
	})
	t.Run("multipart file is not a model name", func(t *testing.T) {
		for _, name := range []string{"model.txt", ""} {
			var buf bytes.Buffer
			mw := multipart.NewWriter(&buf)
			part, _ := mw.CreateFormFile("model", name)
			_, _ = part.Write([]byte("preferred"))
			_ = mw.Close()
			val, present := ExtractModel(mw.FormDataContentType(), buf.Bytes())
			if !present || val != nil {
				t.Fatalf("filename %q: got (%v, %v), want (nil, true)", name, val, present)
			}
		}
	})
}

func TestExtractUsage(t *testing.T) {
	t.Run("non-streaming json", func(t *testing.T) {
		u := ExtractUsage([]byte(`{"id":"1","usage":{"prompt_tokens":42,"completion_tokens":17}}`))
		if u.Prompt != 42 || u.Completion != 17 || u.Speed != nil {
			t.Fatalf("unexpected usage: %+v", u)
		}
	})
	t.Run("sse with llama timings", func(t *testing.T) {
		sse := strings.Join([]string{
			`data: {"choices":[{"delta":{"content":"hi"}}]}`,
			`data: {"choices":[],"timings":{"prompt_n":10,"predicted_n":5,"predicted_per_second":25.5}}`,
			`data: [DONE]`,
		}, "\n")
		u := ExtractUsage([]byte(sse))
		if u.Prompt != 10 || u.Completion != 5 || u.Speed == nil || *u.Speed != 25.5 {
			t.Fatalf("unexpected usage: %+v", u)
		}
	})
	t.Run("truncated large json trailing extraction", func(t *testing.T) {
		truncated := `...cut-in-the-middle...","usage": {"prompt_tokens": 100, "completion_tokens": 25}, "timings": {"predicted_per_second": 50.0}}`
		u := ExtractUsage([]byte(truncated))
		if u.Prompt != 100 || u.Completion != 25 || u.Speed == nil || *u.Speed != 50.0 {
			t.Fatalf("unexpected usage: %+v", u)
		}
	})
}

func TestControlPassthroughAndCORS(t *testing.T) {
	ctrl := newFakeControl("http://127.0.0.1:1")
	ctrlSrv := ctrl.server(t, "secret-token")
	defer ctrlSrv.Close()

	h := NewHandler(Options{Control: NewHTTPControlClient(ctrlSrv.URL, "secret-token")})
	proxySrv := httptest.NewServer(h)
	defer proxySrv.Close()

	for _, path := range []string{"/health", "/status", "/v1/models"} {
		req, _ := http.NewRequest(http.MethodGet, proxySrv.URL+path, nil)
		req.Header.Set("Origin", "http://example.test")
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatalf("GET %s: %v", path, err)
		}
		resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("GET %s status = %d, want 200", path, resp.StatusCode)
		}
		if got := resp.Header.Get("Access-Control-Allow-Origin"); got != "*" {
			t.Fatalf("GET %s CORS header = %q, want *", path, got)
		}
	}

	// Preflight OPTIONS
	pre, _ := http.NewRequest(http.MethodOptions, proxySrv.URL+"/v1/chat/completions", nil)
	pre.Header.Set("Origin", "http://example.test")
	pre.Header.Set("Access-Control-Request-Method", "POST")
	pre.Header.Set("Access-Control-Request-Headers", "Authorization, Content-Type")
	resp, err := http.DefaultClient.Do(pre)
	if err != nil {
		t.Fatalf("OPTIONS: %v", err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("OPTIONS status = %d, want 200", resp.StatusCode)
	}
	if resp.Header.Get("Access-Control-Allow-Origin") != "*" {
		t.Fatalf("missing CORS allow-origin")
	}
}

func TestSSEStreamingOrderingHeadersAndUsage(t *testing.T) {
	chunks := []string{
		"data: {\"choices\":[{\"delta\":{\"content\":\"one\"}}]}\n\n",
		"data: {\"choices\":[{\"delta\":{\"content\":\"two\"}}]}\n\n",
		"data: {\"choices\":[],\"usage\":{\"prompt_tokens\":12,\"completion_tokens\":2},\"timings\":{\"predicted_per_second\":40.0}}\n\n",
		"data: [DONE]\n\n",
	}

	var gotQuery, gotHopHeader string
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotQuery = r.URL.RawQuery
		gotHopHeader = r.Header.Get("Proxy-Authorization")
		w.Header().Set("Content-Type", "text/event-stream")
		w.Header().Set("X-Upstream", "ok")
		w.Header().Set("Keep-Alive", "timeout=5")
		w.WriteHeader(http.StatusOK)
		flusher := w.(http.Flusher)
		for _, c := range chunks {
			_, _ = io.WriteString(w, c)
			flusher.Flush()
			time.Sleep(5 * time.Millisecond)
		}
	}))
	defer backend.Close()

	ctxLen := 32768
	ctrl := newFakeControl(backend.URL)
	ctrl.contextLen = &ctxLen
	ctrl.observe = true
	ctrlSrv := ctrl.server(t, "tok")
	defer ctrlSrv.Close()

	h := NewHandler(Options{Control: NewHTTPControlClient(ctrlSrv.URL, "tok")})
	proxySrv := httptest.NewServer(h)
	defer proxySrv.Close()

	req, _ := http.NewRequest(
		http.MethodPost,
		proxySrv.URL+"/v1/chat/completions?foo=bar",
		strings.NewReader(`{"model":"test-model","stream":true}`),
	)
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Proxy-Authorization", "strip-me")

	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("POST failed: %v", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d, want 200", resp.StatusCode)
	}
	if resp.Header.Get("X-Drove-Context-Length") != "32768" {
		t.Fatalf("x-drove-context-length = %q, want 32768", resp.Header.Get("X-Drove-Context-Length"))
	}
	if resp.Header.Get("Keep-Alive") != "" {
		t.Fatalf("hop-by-hop Keep-Alive was not stripped")
	}
	if gotHopHeader != "" {
		t.Fatalf("hop-by-hop Proxy-Authorization was not stripped")
	}
	if gotQuery != "foo=bar" {
		t.Fatalf("query = %q, want foo=bar", gotQuery)
	}

	var received []string
	scanner := bufio.NewScanner(resp.Body)
	for scanner.Scan() {
		line := scanner.Text()
		if line != "" {
			received = append(received, line)
		}
	}
	if len(received) != 4 {
		t.Fatalf("got %d SSE lines, want 4: %v", len(received), received)
	}

	releases := waitForReleases(t, ctrl, 1)
	ctrl.mu.Lock()
	defer ctrl.mu.Unlock()
	if len(ctrl.active) != 0 {
		t.Fatalf("leaked active claims: %v", ctrl.active)
	}
	rel := releases[0]
	if rel.Error || rel.Abandoned {
		t.Fatalf("unexpected release flags: %+v", rel)
	}
	if rel.PromptTokens != 12 || rel.CompletionTokens != 2 {
		t.Fatalf("tokens = (%d, %d), want (12, 2)", rel.PromptTokens, rel.CompletionTokens)
	}
	if rel.TokensPerSecond == nil || *rel.TokensPerSecond != 40.0 {
		t.Fatalf("speed = %v, want 40.0", rel.TokensPerSecond)
	}
	if rel.TTFTSeconds == nil || *rel.TTFTSeconds < 0 {
		t.Fatalf("ttft = %v, want non-negative", rel.TTFTSeconds)
	}
	if rel.Observe == nil {
		t.Fatalf("expected observe payload")
	}
	decodedReq, _ := base64.StdEncoding.DecodeString(rel.Observe.RequestBodyB64)
	if !strings.Contains(string(decodedReq), "test-model") {
		t.Fatalf("unexpected observe request body: %q", string(decodedReq))
	}
}

func TestSpeechDefaultModelInjectionAndAudioStats(t *testing.T) {
	var seenBody map[string]any
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewDecoder(r.Body).Decode(&seenBody)
		w.Header().Set("Content-Type", "audio/wav")
		w.Header().Set("X-Drove-Audio-Seconds", "3.25")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte("RIFF\x00\x00\x00\x00WAVE"))
	}))
	defer backend.Close()

	ctrl := newFakeControl(backend.URL)
	ctrl.usedDefault = true
	ctrl.resolvedName = "kokoro-tts"
	ctrl.observe = true
	ctrlSrv := ctrl.server(t, "")
	defer ctrlSrv.Close()

	proxySrv := httptest.NewServer(NewHandler(Options{Control: NewHTTPControlClient(ctrlSrv.URL, "")}))
	defer proxySrv.Close()

	resp, err := http.Post(proxySrv.URL+"/v1/audio/speech", "application/json", strings.NewReader(`{"input":"hello"}`))
	if err != nil {
		t.Fatalf("POST speech failed: %v", err)
	}
	_, _ = io.ReadAll(resp.Body)
	resp.Body.Close()

	if seenBody["model"] != "kokoro-tts" {
		t.Fatalf("backend saw model=%v, want kokoro-tts", seenBody["model"])
	}

	releases := waitForReleases(t, ctrl, 1)
	rel := releases[0]
	if rel.AudioSeconds == nil || *rel.AudioSeconds != 3.25 {
		t.Fatalf("audio_seconds = %v, want 3.25", rel.AudioSeconds)
	}
	// Binary audio response body must NOT be captured into observe.
	if rel.Observe == nil || rel.Observe.ResponseBodyB64 != "" || rel.Observe.ResponseBodySize == 0 {
		t.Fatalf("binary observe capture wrong: %+v", rel.Observe)
	}
}

func TestClientDisconnectCancelsUpstreamAndReleasesOnce(t *testing.T) {
	upstreamCancelled := make(chan struct{}, 1)
	upstreamStarted := make(chan struct{}, 1)
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		upstreamStarted <- struct{}{}
		<-r.Context().Done()
		upstreamCancelled <- struct{}{}
	}))
	defer backend.Close()

	ctrl := newFakeControl(backend.URL)
	ctrlSrv := ctrl.server(t, "")
	defer ctrlSrv.Close()

	proxySrv := httptest.NewServer(NewHandler(Options{Control: NewHTTPControlClient(ctrlSrv.URL, "")}))
	defer proxySrv.Close()

	ctx, cancel := context.WithCancel(context.Background())
	req, _ := http.NewRequestWithContext(ctx, http.MethodPost, proxySrv.URL+"/v1/chat/completions", strings.NewReader(`{"model":"m"}`))
	req.Header.Set("Content-Type", "application/json")

	done := make(chan error, 1)
	go func() {
		_, err := http.DefaultClient.Do(req)
		done <- err
	}()

	<-upstreamStarted
	cancel()
	<-done

	select {
	case <-upstreamCancelled:
	case <-time.After(2 * time.Second):
		t.Fatal("upstream request was not cancelled on client disconnect")
	}

	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		ctrl.mu.Lock()
		nRel := len(ctrl.releases)
		nAct := len(ctrl.active)
		abandoned := nRel == 1 && ctrl.releases[0].Abandoned
		ctrl.mu.Unlock()
		if nRel == 1 && nAct == 0 && abandoned {
			return
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatalf("expected exactly 1 abandoned release and 0 active claims")
}

func TestStartupErrorDoesNotCallRelease(t *testing.T) {
	ctrl := newFakeControl("http://127.0.0.1:1")
	ctrl.claimStatus = http.StatusNotFound
	ctrl.claimErrBody = `{"detail":"Model 'missing' not found."}`
	ctrlSrv := ctrl.server(t, "")
	defer ctrlSrv.Close()

	proxySrv := httptest.NewServer(NewHandler(Options{Control: NewHTTPControlClient(ctrlSrv.URL, "")}))
	defer proxySrv.Close()

	resp, err := http.Post(proxySrv.URL+"/v1/chat/completions", "application/json", strings.NewReader(`{"model":"missing"}`))
	if err != nil {
		t.Fatalf("POST failed: %v", err)
	}
	body, _ := io.ReadAll(resp.Body)
	resp.Body.Close()

	if resp.StatusCode != http.StatusNotFound {
		t.Fatalf("status = %d, want 404", resp.StatusCode)
	}
	if !strings.Contains(string(body), "not found") {
		t.Fatalf("body = %q", string(body))
	}
	ctrl.mu.Lock()
	defer ctrl.mu.Unlock()
	if len(ctrl.releases) != 0 {
		t.Fatalf("expected 0 releases on rejected claim, got %d", len(ctrl.releases))
	}
}

func TestConcurrentStreamsZeroLeakedClaims(t *testing.T) {
	var streamCount atomic.Int32
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		id := streamCount.Add(1)
		w.Header().Set("Content-Type", "text/event-stream")
		flusher := w.(http.Flusher)
		for i := range 5 {
			_, _ = fmt.Fprintf(w, "data: {\"id\":%d,\"chunk\":%d}\n\n", id, i)
			flusher.Flush()
			time.Sleep(2 * time.Millisecond)
		}
		_, _ = io.WriteString(w, "data: {\"usage\":{\"prompt_tokens\":3,\"completion_tokens\":5}}\n\ndata: [DONE]\n\n")
		flusher.Flush()
	}))
	defer backend.Close()

	ctrl := newFakeControl(backend.URL)
	ctrlSrv := ctrl.server(t, "t")
	defer ctrlSrv.Close()

	proxySrv := httptest.NewServer(NewHandler(Options{Control: NewHTTPControlClient(ctrlSrv.URL, "t")}))
	defer proxySrv.Close()

	const workers = 24
	var wg sync.WaitGroup
	errs := make(chan error, workers)
	for range workers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			resp, err := http.Post(proxySrv.URL+"/v1/chat/completions", "application/json", strings.NewReader(`{"model":"m","stream":true}`))
			if err != nil {
				errs <- err
				return
			}
			_, err = io.ReadAll(resp.Body)
			resp.Body.Close()
			if err != nil || resp.StatusCode != http.StatusOK {
				errs <- fmt.Errorf("status=%d err=%v", resp.StatusCode, err)
			}
		}()
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Fatal(err)
	}

	releases := waitForReleases(t, ctrl, workers)
	ctrl.mu.Lock()
	defer ctrl.mu.Unlock()
	if len(ctrl.claims) != workers || len(releases) != workers || len(ctrl.active) != 0 {
		t.Fatalf("claims=%d releases=%d active=%d, want %d/%d/0", len(ctrl.claims), len(releases), len(ctrl.active), workers, workers)
	}
}

func TestConnectionNominatedHopByHopAndNoDuplicateCORS(t *testing.T) {
	var seenCustomHop string
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		seenCustomHop = r.Header.Get("X-Custom-Hop")
		w.Header().Set("Connection", "X-Resp-Hop")
		w.Header().Set("X-Resp-Hop", "drop-me")
		w.Header().Set("Access-Control-Allow-Origin", "*")
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"ok":true}`))
	}))
	defer backend.Close()

	ctrl := newFakeControl(backend.URL)
	ctrlSrv := ctrl.server(t, "")
	defer ctrlSrv.Close()

	proxySrv := httptest.NewServer(NewHandler(Options{Control: NewHTTPControlClient(ctrlSrv.URL, "")}))
	defer proxySrv.Close()

	req, _ := http.NewRequest(http.MethodPost, proxySrv.URL+"/v1/chat/completions", strings.NewReader(`{"model":"m"}`))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Origin", "http://client.test")
	req.Header.Set("Connection", "keep-alive, X-Custom-Hop")
	req.Header.Set("X-Custom-Hop", "secret-hop")

	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("POST failed: %v", err)
	}
	_, _ = io.ReadAll(resp.Body)
	resp.Body.Close()

	if seenCustomHop != "" {
		t.Fatalf("Connection-nominated request header leaked: %q", seenCustomHop)
	}
	if resp.Header.Get("X-Resp-Hop") != "" {
		t.Fatalf("Connection-nominated response header leaked: %q", resp.Header.Get("X-Resp-Hop"))
	}
	if got := resp.Header.Values("Access-Control-Allow-Origin"); len(got) != 1 || got[0] != "*" {
		t.Fatalf("CORS Allow-Origin duplicated or missing: %v", got)
	}
}

func TestMidStreamDisconnectMarksAbandoned(t *testing.T) {
	firstSent := make(chan struct{}, 1)
	releaseBackend := make(chan struct{})
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		w.Header().Set("Content-Type", "text/event-stream")
		flusher := w.(http.Flusher)
		_, _ = io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n")
		flusher.Flush()
		select {
		case firstSent <- struct{}{}:
		default:
		}
		select {
		case <-r.Context().Done():
		case <-releaseBackend:
		}
	}))
	defer func() {
		close(releaseBackend)
		backend.Close()
	}()

	ctrl := newFakeControl(backend.URL)
	ctrlSrv := ctrl.server(t, "")
	defer ctrlSrv.Close()

	proxySrv := httptest.NewServer(NewHandler(Options{Control: NewHTTPControlClient(ctrlSrv.URL, "")}))
	defer proxySrv.Close()

	ctx, cancel := context.WithCancel(context.Background())
	req, _ := http.NewRequestWithContext(ctx, http.MethodPost, proxySrv.URL+"/v1/chat/completions", strings.NewReader(`{"model":"m","stream":true}`))
	req.Header.Set("Content-Type", "application/json")

	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("POST failed: %v", err)
	}
	<-firstSent
	// Read first line then abort mid-stream.
	buf := make([]byte, 64)
	_, _ = resp.Body.Read(buf)
	cancel()
	resp.Body.Close()

	releases := waitForReleases(t, ctrl, 1)
	if !releases[0].Abandoned || releases[0].Error {
		t.Fatalf("mid-stream disconnect release = %+v, want Abandoned=true Error=false", releases[0])
	}
}

// dyingBackend sends headers and a partial body, then drops the connection.
func dyingBackend(contentType, partial string) *httptest.Server {
	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		if partial != "" {
			w.Header().Set("Content-Type", contentType)
			_, _ = io.WriteString(w, partial)
			w.(http.Flusher).Flush()
		}
		panic(http.ErrAbortHandler)
	}))
}

func TestBackendDeathIsReportedToClient(t *testing.T) {
	const reason = "the system ran out of memory"
	for _, tc := range []struct{ name, contentType, partial string }{
		{"event stream", "text/event-stream", "data: {\"choices\":[{\"delta\":{\"con"},
		{"plain body", "application/json", "{\"choices\":"},
		{"before headers", "", ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			backend := dyingBackend(tc.contentType, tc.partial)
			defer backend.Close()
			ctrl := newFakeControl(backend.URL)
			ctrl.releaseMsg = reason
			ctrlSrv := ctrl.server(t, "")
			defer ctrlSrv.Close()
			proxySrv := httptest.NewServer(NewHandler(Options{Control: NewHTTPControlClient(ctrlSrv.URL, "")}))
			defer proxySrv.Close()

			resp, err := http.Post(proxySrv.URL+"/v1/chat/completions", "application/json", strings.NewReader(`{"model":"m"}`))
			if err != nil {
				t.Fatalf("POST failed: %v", err)
			}
			defer resp.Body.Close()
			body, readErr := io.ReadAll(resp.Body)

			switch tc.name {
			case "event stream":
				want := tc.partial + "\n\ndata: {\"error\":{\"code\":502,\"message\":\"" + reason + "\",\"type\":\"server_error\"}}\n\n"
				if readErr != nil || string(body) != want {
					t.Fatalf("body = %q (err %v), want %q", body, readErr, want)
				}
			case "plain body":
				if readErr == nil {
					t.Fatalf("cut-off body %q read as complete", body)
				}
			case "before headers":
				if resp.StatusCode != http.StatusBadGateway || !strings.Contains(string(body), reason) {
					t.Fatalf("got HTTP %d %q", resp.StatusCode, body)
				}
			}
			if releases := waitForReleases(t, ctrl, 1); !releases[0].Error {
				t.Fatalf("release = %+v, want Error", releases[0])
			}
		})
	}
}

func TestRequestBodyTooLargeReturns413(t *testing.T) {
	ctrl := newFakeControl("http://127.0.0.1:1")
	ctrlSrv := ctrl.server(t, "")
	defer ctrlSrv.Close()

	h := NewHandler(Options{
		Control:             NewHTTPControlClient(ctrlSrv.URL, ""),
		MaxRequestBodyBytes: 16,
	})
	proxySrv := httptest.NewServer(h)
	defer proxySrv.Close()

	resp, err := http.Post(proxySrv.URL+"/v1/chat/completions", "application/json", strings.NewReader(`{"model":"too-long-payload"}`))
	if err != nil {
		t.Fatalf("POST failed: %v", err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusRequestEntityTooLarge {
		t.Fatalf("status = %d, want 413", resp.StatusCode)
	}
	ctrl.mu.Lock()
	defer ctrl.mu.Unlock()
	if len(ctrl.claims) != 0 {
		t.Fatalf("claims = %d, want 0", len(ctrl.claims))
	}
}

func TestInvalidUpstreamURLRejected(t *testing.T) {
	ctrl := newFakeControl("file:///etc/passwd")
	ctrlSrv := ctrl.server(t, "")
	defer ctrlSrv.Close()

	proxySrv := httptest.NewServer(NewHandler(Options{Control: NewHTTPControlClient(ctrlSrv.URL, "")}))
	defer proxySrv.Close()

	resp, err := http.Post(proxySrv.URL+"/v1/chat/completions", "application/json", strings.NewReader(`{"model":"m"}`))
	if err != nil {
		t.Fatalf("POST failed: %v", err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusBadGateway {
		t.Fatalf("status = %d, want 502", resp.StatusCode)
	}
	releases := waitForReleases(t, ctrl, 1)
	if !releases[0].Abandoned {
		t.Fatalf("expected abandoned release on invalid upstream_url, got %+v", releases[0])
	}
}

// startProxy serves a handler wired to ctrl and closes both with the test.
func startProxy(t *testing.T, ctrl *fakeControl, opts Options) *httptest.Server {
	t.Helper()
	ctrlSrv := ctrl.server(t, "")
	t.Cleanup(ctrlSrv.Close)
	opts.Control = NewHTTPControlClient(ctrlSrv.URL, "")
	proxySrv := httptest.NewServer(NewHandler(opts))
	t.Cleanup(proxySrv.Close)
	return proxySrv
}

func TestBodiesAreForwardedByteForByte(t *testing.T) {
	var form bytes.Buffer
	mw := multipart.NewWriter(&form)
	part, _ := mw.CreateFormFile("file", "audio.wav")
	_, _ = part.Write([]byte("RIFF\x00\xff\x80WAVE"))
	_ = mw.Close()

	cases := []struct {
		name, path, contentType string
		body                    []byte
		usedDefault             bool
	}{
		{"explicit speech model", "/v1/audio/speech", "application/json", []byte(`{ "model":"kokoro",  "input":"hi" }`), false},
		{"multipart with default model", "/v1/audio/transcriptions", mw.FormDataContentType(), form.Bytes(), true},
		{"plain text", "/v1/completions", "text/plain", []byte("plain text body"), false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			reply := []byte("RIFF\x00\xff\x80WAVE\x00\x01")
			seen := make(chan []byte, 1)
			backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				body, _ := io.ReadAll(r.Body)
				seen <- body
				w.Header().Set("Content-Type", "audio/wav")
				_, _ = w.Write(reply)
			}))
			defer backend.Close()
			ctrl := newFakeControl(backend.URL)
			ctrl.usedDefault = tc.usedDefault
			proxySrv := startProxy(t, ctrl, Options{})

			resp, err := http.Post(proxySrv.URL+tc.path, tc.contentType, bytes.NewReader(tc.body))
			if err != nil {
				t.Fatal(err)
			}
			defer resp.Body.Close()
			got, _ := io.ReadAll(resp.Body)
			if !bytes.Equal(got, reply) || resp.Header.Get("Content-Type") != "audio/wav" {
				t.Fatalf("reply changed: %q (%s)", got, resp.Header.Get("Content-Type"))
			}
			if body := <-seen; !bytes.Equal(body, tc.body) {
				t.Fatalf("backend saw %q, want %q", body, tc.body)
			}
		})
	}
}

func TestSpeechCanOutlastTheRegularTimeout(t *testing.T) {
	// Speech workers buffer synthesis before sending any headers.
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		select {
		case <-time.After(300 * time.Millisecond):
		case <-r.Context().Done():
		}
	}))
	defer backend.Close()

	for path, want := range map[string]int{
		"/v1/audio/speech":         http.StatusOK,
		"/v1/audio/transcriptions": http.StatusBadGateway,
		"/v1/chat/completions":     http.StatusBadGateway,
	} {
		ctrl := newFakeControl(backend.URL) // allows 30 seconds for speech
		proxySrv := startProxy(t, ctrl, Options{UpstreamTimeout: 50 * time.Millisecond})
		resp, err := http.Post(proxySrv.URL+path, "application/json", strings.NewReader(`{"model":"m"}`))
		if err != nil {
			t.Fatal(err)
		}
		resp.Body.Close()
		if resp.StatusCode != want {
			t.Errorf("%s: status = %d, want %d", path, resp.StatusCode, want)
		}
		if rel := waitForReleases(t, ctrl, 1)[0]; rel.Error != (want != http.StatusOK) {
			t.Errorf("%s: release error = %v", path, rel.Error)
		}
	}
}

func TestInvalidAudioDurationIsNotReported(t *testing.T) {
	for _, raw := range []string{"nan", "inf", "-1", "invalid", ""} {
		backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("X-Drove-Audio-Seconds", raw)
			_, _ = w.Write([]byte("{}"))
		}))
		ctrl := newFakeControl(backend.URL)
		proxySrv := startProxy(t, ctrl, Options{})
		resp, err := http.Post(proxySrv.URL+"/v1/audio/transcriptions", "application/json", strings.NewReader(`{"model":"m"}`))
		if err != nil {
			t.Fatal(err)
		}
		_, _ = io.Copy(io.Discard, resp.Body)
		resp.Body.Close()
		if rel := waitForReleases(t, ctrl, 1)[0]; rel.AudioSeconds != nil {
			t.Errorf("%q: audio_seconds = %v, want none", raw, *rel.AudioSeconds)
		}
		backend.Close()
	}
}

func TestDisconnectDuringColdStartIsNeverForwarded(t *testing.T) {
	var forwarded atomic.Int32
	backend := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) {
		forwarded.Add(1)
	}))
	defer backend.Close()
	ctrl := newFakeControl(backend.URL)
	ctrl.claimDelay = 10 * time.Second // the model is still starting
	proxySrv := startProxy(t, ctrl, Options{})

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	req, _ := http.NewRequestWithContext(ctx, http.MethodPost, proxySrv.URL+"/v1/chat/completions", strings.NewReader(`{"model":"m"}`))
	req.Header.Set("Content-Type", "application/json")
	done := make(chan struct{})
	go func() {
		defer close(done)
		if resp, err := http.DefaultClient.Do(req); err == nil {
			resp.Body.Close()
		}
	}()
	for deadline := time.Now().Add(2 * time.Second); ; time.Sleep(time.Millisecond) {
		ctrl.mu.Lock()
		claimed := len(ctrl.claims) == 1
		ctrl.mu.Unlock()
		if claimed {
			break
		}
		if time.Now().After(deadline) {
			t.Fatal("the proxy never claimed a model")
		}
	}
	cancel()
	<-done
	if rel := waitForReleases(t, ctrl, 1)[0]; !rel.Abandoned || rel.Error {
		t.Fatalf("release = %+v, want abandoned without an error", rel)
	}
	if n := forwarded.Load(); n != 0 {
		t.Fatalf("forwarded %d requests for a client that left", n)
	}
}

func TestLargeJSONReplyKeepsUsage(t *testing.T) {
	// The reply exceeds the usage tail, so its front is gone when usage is read.
	reply := `{"choices":[{"message":{"content":"` + strings.Repeat("z", UsageTailBytes+500_000) +
		`"}}],"usage":{"prompt_tokens":7,"completion_tokens":3},"timings":{"predicted_per_second":30.0}}`
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, reply)
	}))
	defer backend.Close()
	ctrl := newFakeControl(backend.URL)
	ctrl.observe = true
	proxySrv := startProxy(t, ctrl, Options{})
	resp, err := http.Post(proxySrv.URL+"/v1/chat/completions", "application/json", strings.NewReader(`{"model":"m"}`))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if got, _ := io.ReadAll(resp.Body); string(got) != reply {
		t.Fatalf("reply changed: got %d bytes, want %d", len(got), len(reply))
	}
	rel := waitForReleases(t, ctrl, 1)[0]
	if rel.PromptTokens != 7 || rel.CompletionTokens != 3 || rel.TokensPerSecond == nil || *rel.TokensPerSecond != 30 {
		t.Fatalf("usage = %d/%d %v", rel.PromptTokens, rel.CompletionTokens, rel.TokensPerSecond)
	}
	captured, _ := base64.StdEncoding.DecodeString(rel.Observe.ResponseBodyB64)
	if len(captured) != MaxObserveBodyBytes || rel.Observe.ResponseBodySize != len(reply) {
		t.Fatalf("captured %d of %d bytes", len(captured), rel.Observe.ResponseBodySize)
	}
}

func TestWorkersAreReachedWithoutEnvironmentProxies(t *testing.T) {
	// net/http never proxies loopback addresses, so check the setting itself.
	if NewHandler(Options{}).baseTransport.Proxy != nil {
		t.Fatal("requests to local workers must not use HTTP_PROXY")
	}
}

func TestUnloadControlRoute(t *testing.T) {
	ctrl := newFakeControl("http://127.0.0.1:1")
	proxySrv := startProxy(t, ctrl, Options{})

	// POST /unload with JSON body is forwarded to control plane without claiming.
	resp, err := http.Post(proxySrv.URL+"/unload", "application/json", strings.NewReader(`{"model":"qwen","force":true}`))
	if err != nil {
		t.Fatal(err)
	}
	body, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("POST /unload status = %d, body = %s", resp.StatusCode, body)
	}
	ctrl.mu.Lock()
	if len(ctrl.claims) != 0 {
		t.Fatalf("POST /unload must not claim a model, got %d claims", len(ctrl.claims))
	}
	if len(ctrl.unloadBodies) != 1 || ctrl.unloadBodies[0] != `{"model":"qwen","force":true}` {
		t.Fatalf("unload bodies = %v", ctrl.unloadBodies)
	}
	if len(ctrl.unloadCTs) != 1 || ctrl.unloadCTs[0] != "application/json" {
		t.Fatalf("unload content-types = %v", ctrl.unloadCTs)
	}
	ctrl.unloadStatus = http.StatusConflict
	ctrl.unloadRespBody = `{"unloaded":[],"busy":["qwen"],"not_loaded":[],"detail":"busy"}`
	ctrl.mu.Unlock()

	// Empty POST /unload forwards and preserves 409 Conflict from control plane.
	resp2, err := http.Post(proxySrv.URL+"/unload", "", nil)
	if err != nil {
		t.Fatal(err)
	}
	body2, _ := io.ReadAll(resp2.Body)
	resp2.Body.Close()
	if resp2.StatusCode != http.StatusConflict {
		t.Fatalf("empty POST /unload status = %d, want 409 (body=%s)", resp2.StatusCode, body2)
	}

	// Non-POST methods on /unload return 405 without claiming or loading a model.
	resp3, err := http.Get(proxySrv.URL + "/unload")
	if err != nil {
		t.Fatal(err)
	}
	resp3.Body.Close()
	if resp3.StatusCode != http.StatusMethodNotAllowed {
		t.Fatalf("GET /unload status = %d, want 405", resp3.StatusCode)
	}
	if !strings.Contains(resp3.Header.Get("Allow"), "POST") {
		t.Fatalf("GET /unload Allow header = %q, want POST", resp3.Header.Get("Allow"))
	}

	// Oversized POST /unload body is rejected with 413.
	huge := strings.Repeat("a", int(MaxControlRequestBodyBytes)+16)
	resp4, err := http.Post(proxySrv.URL+"/unload", "application/json", strings.NewReader(huge))
	if err != nil {
		t.Fatal(err)
	}
	resp4.Body.Close()
	if resp4.StatusCode != http.StatusRequestEntityTooLarge {
		t.Fatalf("oversized POST /unload status = %d, want 413", resp4.StatusCode)
	}

	ctrl.mu.Lock()
	defer ctrl.mu.Unlock()
	if len(ctrl.claims) != 0 {
		t.Fatalf("no /unload request may claim a model, got %d claims", len(ctrl.claims))
	}
}
