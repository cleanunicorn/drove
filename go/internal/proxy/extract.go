package proxy

import (
	"bytes"
	"encoding/json"
	"io"
	"mime"
	"mime/multipart"
	"net/http"
	"strings"
)

// hopByHop lists headers that apply to one connection and are never forwarded.
var hopByHop = map[string]struct{}{
	"connection":          {},
	"keep-alive":          {},
	"proxy-authenticate":  {},
	"proxy-authorization": {},
	"te":                  {},
	"trailers":            {},
	"transfer-encoding":   {},
	"upgrade":             {},
	"host":                {},
}

var textContentTypes = map[string]struct{}{
	"application/json":                  {},
	"application/x-ndjson":              {},
	"application/x-www-form-urlencoded": {},
	"application/xml":                   {},
}

// ExtractModel reads the raw "model" field from a JSON or multipart/form-data body,
// distinguishing an absent field (present == false) from an explicit value (including null).
func ExtractModel(contentTypeHeader string, body []byte) (value any, present bool) {
	if len(body) == 0 {
		return nil, false
	}
	if strings.Contains(contentTypeHeader, "application/json") {
		var obj map[string]any
		if err := json.Unmarshal(body, &obj); err != nil || obj == nil {
			return nil, false
		}
		v, ok := obj["model"]
		return v, ok
	}
	if strings.Contains(contentTypeHeader, "multipart/form-data") {
		_, params, err := mime.ParseMediaType(contentTypeHeader)
		if err != nil {
			return nil, false
		}
		boundary := params["boundary"]
		if boundary == "" {
			return nil, false
		}
		mr := multipart.NewReader(bytes.NewReader(body), boundary)
		for {
			part, err := mr.NextPart()
			if err != nil {
				return nil, false
			}
			if part.FormName() == "model" {
				// FileName returns "" both for text fields and for uploads with filename="".
				_, disposition, _ := mime.ParseMediaType(part.Header.Get("Content-Disposition"))
				if _, isFile := disposition["filename"]; isFile {
					// An uploaded file is not a model name; the control plane rejects null.
					_ = part.Close()
					return nil, true
				}
				raw, err := io.ReadAll(io.LimitReader(part, 4096))
				_ = part.Close()
				if err != nil {
					return nil, false
				}
				return string(raw), true
			}
			_ = part.Close()
		}
	}
	return nil, false
}

// InjectSpeechDefaultModel names the default model in a v1/audio/speech body, which the
// speech worker requires.
// Returns the (possibly updated) body and whether the body was rewritten.
func InjectSpeechDefaultModel(contentTypeHeader string, body []byte, model string) ([]byte, bool) {
	if !strings.Contains(contentTypeHeader, "application/json") {
		return body, false
	}
	var obj map[string]any
	if err := json.Unmarshal(body, &obj); err != nil || obj == nil {
		return body, false
	}
	obj["model"] = model
	rewritten, err := json.Marshal(obj)
	if err != nil {
		return body, false
	}
	return rewritten, true
}

func isHopByHop(name string) bool {
	_, ok := hopByHop[strings.ToLower(name)]
	return ok
}

// connectionNominated returns any header names listed in Connection headers (RFC 7230 §6.1).
func connectionNominated(h http.Header) map[string]struct{} {
	vals := h.Values("Connection")
	if len(vals) == 0 {
		return nil
	}
	nominated := make(map[string]struct{})
	for _, val := range vals {
		for token := range strings.SplitSeq(val, ",") {
			name := strings.ToLower(strings.TrimSpace(token))
			if name != "" {
				nominated[name] = struct{}{}
			}
		}
	}
	return nominated
}

// copyHeaders copies headers from src to dst, stripping hop-by-hop headers and
// Connection-nominated headers. When skipExistingCORS is true, an upstream
// Access-Control-Allow-Origin is skipped if dst already has one (from applyCORS).
func copyHeaders(dst, src http.Header, skipExistingCORS bool) map[string]string {
	nominated := connectionNominated(src)
	hasCORS := skipExistingCORS && dst.Get("Access-Control-Allow-Origin") != ""
	flat := make(map[string]string, len(src))
	for k, vals := range src {
		lower := strings.ToLower(k)
		if isHopByHop(lower) {
			continue
		}
		if _, ok := nominated[lower]; ok {
			continue
		}
		if hasCORS && lower == "access-control-allow-origin" {
			continue
		}
		for _, v := range vals {
			dst.Add(k, v)
		}
		if len(vals) > 0 {
			flat[lower] = strings.Join(vals, ", ")
		}
	}
	return flat
}

// IsBinaryContentType mirrors drove.observe.is_binary_content_type.
func IsBinaryContentType(ct string) bool {
	if ct == "" {
		return false
	}
	mediaType := strings.ToLower(strings.TrimSpace(strings.Split(ct, ";")[0]))
	if mediaType == "" || strings.HasPrefix(mediaType, "text/") {
		return false
	}
	if _, ok := textContentTypes[mediaType]; ok {
		return false
	}
	if strings.HasSuffix(mediaType, "+json") || strings.HasSuffix(mediaType, "+xml") {
		return false
	}
	return true
}

func isAudioEndpoint(path string) bool {
	return path == "v1/audio/transcriptions" || path == "v1/audio/speech"
}
