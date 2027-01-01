package proxy

import (
	"bytes"
	"encoding/json"
	"strings"
)

// UsageTailBytes is how much of a response is kept to read token usage, which sits at the end.
const UsageTailBytes = 1024 * 1024

// TokenUsage holds best-effort token counts and speed extracted from a response tail.
type TokenUsage struct {
	Prompt     int
	Completion int
	Speed      *float64
}

// TailBuffer keeps at most the last limit bytes written to it. It compacts only when
// it exceeds 2*limit, so the copying cost is amortized.
type TailBuffer struct {
	buf   []byte
	limit int
}

// NewTailBuffer creates a TailBuffer retaining at most limit trailing bytes.
func NewTailBuffer(limit int) *TailBuffer {
	if limit <= 0 {
		limit = UsageTailBytes
	}
	return &TailBuffer{limit: limit}
}

// Write appends p and compacts when the buffer exceeds 2*limit.
func (t *TailBuffer) Write(p []byte) {
	if len(p) == 0 {
		return
	}
	if len(p) >= t.limit {
		t.buf = append(t.buf[:0], p[len(p)-t.limit:]...)
		return
	}
	t.buf = append(t.buf, p...)
	if len(t.buf) > 2*t.limit {
		copy(t.buf, t.buf[len(t.buf)-t.limit:])
		t.buf = t.buf[:t.limit]
	}
}

// Bytes returns the last at most limit bytes written.
func (t *TailBuffer) Bytes() []byte {
	if len(t.buf) > t.limit {
		return t.buf[len(t.buf)-t.limit:]
	}
	return t.buf
}

// ExtractUsage reads token counts and speed from the end of a response, best effort.
func ExtractUsage(body []byte) TokenUsage {
	var out TokenUsage
	if len(body) == 0 {
		return out
	}

	// 1. Non-streaming plain JSON object with top-level "usage" / "timings".
	var top map[string]any
	if err := json.Unmarshal(body, &top); err == nil && top != nil {
		extractTokensFromObj(top, &out)
	}

	// 2. Streaming SSE: scan backwards for the last `data: ` line containing usage/timings.
	if out.Completion == 0 {
		lines := bytes.Split(body, []byte("\n"))
		for i := len(lines) - 1; i >= 0; i-- {
			stripped := strings.TrimSpace(string(lines[i]))
			if !strings.HasPrefix(stripped, "data: ") || stripped == "data: [DONE]" {
				continue
			}
			var data map[string]any
			if err := json.Unmarshal([]byte(stripped[6:]), &data); err != nil || data == nil {
				continue
			}
			extractTokensFromObj(data, &out)
			if out.Completion > 0 {
				break
			}
		}
	}

	// 3. Non-streaming JSON body longer than UsageTailBytes arrives cut at the front;
	// its trailing "usage" and "timings" objects are still whole, so decode them.
	if out.Completion == 0 {
		extractTrailingObjects(string(body), &out)
	}

	return out
}

func extractTokensFromObj(data map[string]any, out *TokenUsage) {
	// Both decoding paths use encoding/json's default float64 for numbers.
	// Missing or nonnumeric fields count as zero.
	count := func(v any) int {
		n, _ := v.(float64)
		return int(n)
	}
	usage, _ := data["usage"].(map[string]any)
	if v := count(usage["prompt_tokens"]); v != 0 {
		out.Prompt = v
	}
	if v := count(usage["completion_tokens"]); v != 0 {
		out.Completion = v
	}

	timings, _ := data["timings"].(map[string]any)
	if out.Prompt == 0 {
		out.Prompt = count(timings["prompt_n"])
	}
	if out.Completion == 0 {
		out.Completion = count(timings["predicted_n"])
	}
	if speed, ok := timings["predicted_per_second"].(float64); ok && speed > 0 {
		out.Speed = &speed
	}
}

func extractTrailingObjects(text string, out *TokenUsage) {
	for _, key := range []string{"usage", "timings"} {
		needle := `"` + key + `"`
		idx := strings.LastIndex(text, needle)
		if idx < 0 {
			continue
		}
		_, value, _ := strings.Cut(text[idx+len(needle):], ":")
		value = strings.TrimLeft(value, " \t\r\n")
		if !strings.HasPrefix(value, "{") {
			continue
		}
		dec := json.NewDecoder(strings.NewReader(value))
		var obj map[string]any
		if err := dec.Decode(&obj); err != nil || obj == nil {
			continue
		}
		extractTokensFromObj(map[string]any{key: obj}, out)
	}
}
