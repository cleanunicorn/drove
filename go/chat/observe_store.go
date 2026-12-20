package main

// Read-only access to the request records that `drove server` writes when
// observe logging is on. This mirrors the readers in src/drove/observe.py:
// the same directory walk, newest-first order, page totals and search
// fields. tests/test_go_observe_parity.py runs both on the same trees.

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"unicode/utf8"
)

// Python reads a whole record with json.loads; the writer caps records at 1 MiB.
// Anything far larger is not a record drove wrote and is skipped unread.
const maxObserveRecordBytes = 8 << 20

var modelSegment = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._:-]*$`)

// Header is one name/value pair in file order. JSON objects in Go maps lose
// their order, and both the display and the search text depend on it.
type Header struct {
	Name, Value string
	raw         json.RawMessage
}

type ObserveRecord struct {
	ID, Timestamp, Endpoint, Method string
	Model                           string
	HasModel                        bool
	RequestHeaders                  []Header
	RequestBody                     string
	HasRequestBody                  bool
	ResponseStatus                  int64
	ResponseHeaders                 []Header
	ResponseBody, ResponseBodyRaw   string
	TokensPrompt, TokensCompletion  int64
	TokensPerSecond, TTFTSeconds    *float64
	DurationSeconds                 float64
}

type observeEntry struct {
	Path   string
	Record ObserveRecord
}

func validModelName(name string) bool {
	segments := strings.Split(name, "/")
	if len(segments) > 2 {
		return false
	}
	for _, s := range segments {
		if !modelSegment.MatchString(s) {
			return false
		}
	}
	return true
}

// isWithin matches model_store.is_within: candidate resolves (following
// symlinks) strictly inside base.
func isWithin(base, candidate string) bool {
	root, err := resolvePath(base)
	if err != nil {
		return false
	}
	target, err := resolvePath(candidate)
	if err != nil {
		return false
	}
	rel, err := filepath.Rel(root, target)
	return err == nil && rel != "." && rel != ".." && !strings.HasPrefix(rel, "../")
}

const maxSymlinkHops = 40

// Path.resolve() is not strict: a missing tail is kept as written, while
// symlinks (including dangling ones) are still followed and cycles or
// permission errors fail closed.
func resolvePath(p string) (string, error) {
	return resolvePathWithLimit(p, 0)
}

func resolvePathWithLimit(p string, hops int) (string, error) {
	if hops > maxSymlinkHops {
		return "", errors.New("too many levels of symbolic links")
	}
	p, err := filepath.Abs(p)
	if err != nil {
		return "", err
	}
	if resolved, err := filepath.EvalSymlinks(p); err == nil {
		return resolved, nil
	} else {
		info, lerr := os.Lstat(p)
		if lerr == nil && info.Mode()&os.ModeSymlink != 0 {
			target, rerr := os.Readlink(p)
			if rerr != nil {
				return "", rerr
			}
			if !filepath.IsAbs(target) {
				parent, perr := resolvePathWithLimit(filepath.Dir(p), hops)
				if perr != nil {
					return "", perr
				}
				target = filepath.Join(parent, target)
			}
			return resolvePathWithLimit(target, hops+1)
		}
		if !errors.Is(lerr, os.ErrNotExist) {
			return "", err
		}
		dir, base := filepath.Split(p)
		dir = filepath.Clean(dir)
		if dir == p {
			return "", err
		}
		parent, perr := resolvePathWithLimit(dir, hops)
		if perr != nil {
			return "", perr
		}
		return filepath.Join(parent, base), nil
	}
}

// Path.match("*.json") on a name: any name ending in ".json", ".json" included.
func jsonName(name string) bool { return strings.HasSuffix(name, ".json") }

func isDir(path string) bool {
	info, err := os.Stat(path)
	return err == nil && info.IsDir()
}

func readDirNames(ctx context.Context, dir string) ([]string, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	f, err := os.Open(dir)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	return f.Readdirnames(-1)
}

func recordDirs(ctx context.Context, root, model string) ([]string, error) {
	if model != "" {
		// A filter is a lookup key, never a path.
		if !validModelName(model) {
			return nil, nil
		}
		dir := filepath.Join(root, filepath.FromSlash(model))
		if !isWithin(root, dir) {
			return nil, nil
		}
		return []string{dir}, nil
	}
	names, err := readDirNames(ctx, root)
	if err != nil {
		return nil, err
	}
	var dirs []string
	for _, name := range names {
		d := filepath.Join(root, name)
		if !isDir(d) || !isWithin(root, d) {
			continue
		}
		entries, err := readDirNames(ctx, d)
		if err != nil {
			return nil, err
		}
		hasRecords := false
		for _, e := range entries {
			if jsonName(e) {
				hasRecords = true
				break
			}
		}
		if hasRecords {
			dirs = append(dirs, d)
			continue
		}
		// A namespace (org/), so the model directories are one level down.
		for _, e := range entries {
			sub := filepath.Join(d, e)
			if isDir(sub) && isWithin(root, sub) {
				dirs = append(dirs, sub)
			}
		}
	}
	return dirs, nil
}

// recordPaths lists record files newest first. Names start with the record
// id's YYYYMMDD-HHMMSS prefix, so a name sort is a time sort.
func recordPaths(ctx context.Context, root, model string) ([]string, error) {
	if _, err := os.Stat(root); err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil, ctx.Err()
		}
		return nil, err
	}
	dirs, err := recordDirs(ctx, root, model)
	if err != nil {
		return nil, err
	}
	var paths []string
	for _, d := range dirs {
		if _, err := os.Stat(d); err != nil {
			continue
		}
		names, err := readDirNames(ctx, d)
		if err != nil {
			return nil, err
		}
		for _, name := range names {
			if !jsonName(name) {
				continue
			}
			p := filepath.Join(d, name)
			// The directory is already contained; only a symlinked file can escape.
			if info, err := os.Lstat(p); err == nil && info.Mode()&os.ModeSymlink != 0 && !isWithin(root, p) {
				continue
			}
			paths = append(paths, p)
		}
	}
	sort.SliceStable(paths, func(i, j int) bool {
		a, b := filepath.Base(paths[i]), filepath.Base(paths[j])
		if a != b {
			return a > b
		}
		return paths[i] < paths[j]
	})
	return paths, ctx.Err()
}

func listRecordsPage(ctx context.Context, root, model string, offset, limit int) ([]observeEntry, int, error) {
	if offset < 0 {
		offset = 0
	}
	if limit < 0 {
		limit = 0
	}
	paths, err := recordPaths(ctx, root, model)
	if err != nil {
		return nil, 0, err
	}
	var page []observeEntry
	end := min(len(paths), offset+limit)
	for i := offset; i < end; i++ {
		if err := ctx.Err(); err != nil {
			return nil, 0, err
		}
		if r, err := loadRecord(paths[i]); err == nil {
			page = append(page, observeEntry{paths[i], r})
		}
	}
	return page, len(paths), nil
}

func searchRecordsPage(ctx context.Context, root, query, model string, offset, limit int) ([]observeEntry, int, error) {
	if offset < 0 {
		offset = 0
	}
	if limit < 0 {
		limit = 0
	}
	paths, err := recordPaths(ctx, root, model)
	if err != nil {
		return nil, 0, err
	}
	var page []observeEntry
	matched := 0
	for _, p := range paths {
		if err := ctx.Err(); err != nil {
			return nil, 0, err
		}
		r, err := loadRecord(p)
		if err != nil || !recordMatches(r, query) {
			continue
		}
		if matched >= offset && matched < offset+limit {
			page = append(page, observeEntry{p, r})
		}
		matched++
	}
	return page, matched, nil
}

func loadRecord(path string) (ObserveRecord, error) {
	info, err := os.Stat(path)
	if err != nil {
		return ObserveRecord{}, err
	}
	if !info.Mode().IsRegular() || info.Size() > maxObserveRecordBytes {
		return ObserveRecord{}, errors.New("not a record file")
	}
	f, err := os.Open(path)
	if err != nil {
		return ObserveRecord{}, err
	}
	defer f.Close()
	if info, err = f.Stat(); err != nil || !info.Mode().IsRegular() || info.Size() > maxObserveRecordBytes {
		return ObserveRecord{}, errors.New("not a record file")
	}
	data, err := io.ReadAll(io.LimitReader(f, maxObserveRecordBytes+1))
	if err != nil {
		return ObserveRecord{}, err
	}
	if len(data) > maxObserveRecordBytes {
		return ObserveRecord{}, errors.New("not a record file")
	}
	return parseRecord(data)
}

// parseRecord follows observe._record_from_dict: id, timestamp, endpoint and
// method are required; the rest have defaults. A field of the wrong kind
// rejects the record, as Python's int()/float()/dict() would.
func parseRecord(data []byte) (ObserveRecord, error) {
	if !utf8.Valid(data) {
		return ObserveRecord{}, errors.New("record is not UTF-8")
	}
	var fields map[string]json.RawMessage
	if err := json.Unmarshal(data, &fields); err != nil || fields == nil {
		return ObserveRecord{}, errors.New("record is not a JSON object")
	}
	var r ObserveRecord
	var err error
	required := func(name string) string {
		raw, ok := fields[name]
		if !ok {
			if err == nil {
				err = fmt.Errorf("missing %s", name)
			}
			return ""
		}
		return pyStr(raw)
	}
	r.ID = required("id")
	r.Timestamp = required("timestamp")
	r.Endpoint = required("endpoint")
	r.Method = required("method")
	if err != nil {
		return ObserveRecord{}, err
	}
	if raw, ok := fields["model"]; ok && truthy(raw) {
		r.Model, r.HasModel = pyStr(raw), true
	}
	if raw, ok := fields["request_body"]; ok && !isNull(raw) {
		r.RequestBody, r.HasRequestBody = pyStr(raw), true
	}
	if r.RequestHeaders, err = parseHeaders(fields["request_headers"]); err != nil {
		return ObserveRecord{}, err
	}
	if r.ResponseHeaders, err = parseHeaders(fields["response_headers"]); err != nil {
		return ObserveRecord{}, err
	}
	if r.ResponseStatus, err = pyInt(fields["response_status"]); err != nil {
		return ObserveRecord{}, err
	}
	if r.TokensPrompt, err = pyInt(fields["tokens_prompt"]); err != nil {
		return ObserveRecord{}, err
	}
	if r.TokensCompletion, err = pyInt(fields["tokens_completion"]); err != nil {
		return ObserveRecord{}, err
	}
	if raw, ok := fields["response_body"]; ok {
		r.ResponseBody = pyStr(raw)
	}
	if raw, ok := fields["response_body_raw"]; ok {
		r.ResponseBodyRaw = pyStr(raw)
	}
	if r.TokensPerSecond, err = optionalFloat(fields["tokens_per_second"]); err != nil {
		return ObserveRecord{}, err
	}
	if r.TTFTSeconds, err = optionalFloat(fields["ttft_seconds"]); err != nil {
		return ObserveRecord{}, err
	}
	if raw, ok := fields["duration_seconds"]; ok {
		f, err := pyFloat(raw)
		if err != nil {
			return ObserveRecord{}, err
		}
		r.DurationSeconds = f
	}
	return r, nil
}

func isNull(raw json.RawMessage) bool { return string(bytes.TrimSpace(raw)) == "null" }

// truthy reports Python truthiness for a decoded JSON value.
func truthy(raw json.RawMessage) bool {
	switch s := string(bytes.TrimSpace(raw)); s {
	case "null", "false", `""`, "[]", "{}":
		return false
	default:
		if n, err := strconv.ParseFloat(s, 64); err == nil {
			return n != 0
		}
		var v any
		if json.Unmarshal(raw, &v) == nil {
			switch t := v.(type) {
			case []any:
				return len(t) > 0
			case map[string]any:
				return len(t) > 0
			}
		}
		return true
	}
}

// pyStr is str(value) for the strings drove writes; other values keep their JSON text.
func pyStr(raw json.RawMessage) string {
	var s string
	if json.Unmarshal(raw, &s) == nil {
		return s
	}
	return string(bytes.TrimSpace(raw))
}

// pyInt mirrors int(data.get(name, 0)) for JSON numbers, bools and numeric strings.
func pyInt(raw json.RawMessage) (int64, error) {
	if raw == nil {
		return 0, nil
	}
	text := strings.TrimSpace(string(raw))
	switch text {
	case "true":
		return 1, nil
	case "false":
		return 0, nil
	}
	var s string
	if json.Unmarshal(raw, &s) == nil {
		n, err := strconv.ParseInt(strings.TrimSpace(strings.ReplaceAll(s, "_", "")), 10, 64)
		if err != nil {
			return 0, errors.New("invalid integer")
		}
		return n, nil
	}
	if n, err := strconv.ParseInt(text, 10, 64); err == nil {
		return n, nil
	}
	f, err := strconv.ParseFloat(text, 64)
	if err != nil || math.IsInf(f, 0) || math.IsNaN(f) || math.Abs(f) >= 1<<63 {
		return 0, errors.New("invalid integer")
	}
	return int64(f), nil
}

func pyFloat(raw json.RawMessage) (float64, error) {
	text := strings.TrimSpace(string(raw))
	switch text {
	case "true":
		return 1, nil
	case "false":
		return 0, nil
	}
	var s string
	if json.Unmarshal(raw, &s) == nil {
		text = strings.TrimSpace(s)
	}
	f, err := strconv.ParseFloat(text, 64)
	if err != nil || math.IsNaN(f) || math.IsInf(f, 0) {
		return 0, errors.New("invalid number")
	}
	return f, nil
}

func optionalFloat(raw json.RawMessage) (*float64, error) {
	if raw == nil || isNull(raw) {
		return nil, nil
	}
	f, err := pyFloat(raw)
	if err != nil {
		return nil, err
	}
	return &f, nil
}

// parseHeaders mirrors dict(data.get(name) or {}) while keeping file order.
func parseHeaders(raw json.RawMessage) ([]Header, error) {
	if raw == nil || !truthy(raw) {
		return nil, nil
	}
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	if tok, err := dec.Token(); err != nil || tok != json.Delim('{') {
		return nil, errors.New("headers are not an object")
	}
	var headers []Header
	index := map[string]int{}
	for dec.More() {
		tok, err := dec.Token()
		if err != nil {
			return nil, err
		}
		name, _ := tok.(string)
		var value json.RawMessage
		if err := dec.Decode(&value); err != nil {
			return nil, err
		}
		h := Header{Name: name, Value: pyStr(value), raw: value}
		// A repeated key keeps its first position and its last value.
		if i, ok := index[name]; ok {
			headers[i] = h
			continue
		}
		index[name] = len(headers)
		headers = append(headers, h)
	}
	return headers, nil
}

// pyJSONHeaders reproduces json.dumps(headers, ensure_ascii=False).
func pyJSONHeaders(headers []Header) string {
	var b strings.Builder
	b.WriteByte('{')
	for i, h := range headers {
		if i > 0 {
			b.WriteString(", ")
		}
		b.WriteString(pyJSONString(h.Name))
		b.WriteString(": ")
		var s string
		if json.Unmarshal(h.raw, &s) == nil {
			b.WriteString(pyJSONString(s))
		} else {
			b.WriteString(strings.TrimSpace(string(h.raw)))
		}
	}
	b.WriteByte('}')
	return b.String()
}

func pyJSONString(s string) string {
	var b strings.Builder
	b.WriteByte('"')
	for _, r := range s {
		switch r {
		case '"':
			b.WriteString(`\"`)
		case '\\':
			b.WriteString(`\\`)
		case '\n':
			b.WriteString(`\n`)
		case '\r':
			b.WriteString(`\r`)
		case '\t':
			b.WriteString(`\t`)
		case '\b':
			b.WriteString(`\b`)
		case '\f':
			b.WriteString(`\f`)
		default:
			if r < 0x20 {
				fmt.Fprintf(&b, `\u%04x`, r)
			} else {
				b.WriteRune(r)
			}
		}
	}
	b.WriteByte('"')
	return b.String()
}

// pyFloatRepr is Python's repr(float): shortest round-trip digits, fixed
// notation for exponents -4..15 with a trailing ".0", otherwise "1e-05".
func pyFloatRepr(f float64) string {
	switch {
	case math.IsNaN(f):
		return "nan"
	case math.IsInf(f, 1):
		return "inf"
	case math.IsInf(f, -1):
		return "-inf"
	}
	e := strconv.FormatFloat(f, 'e', -1, 64)
	sign := ""
	if strings.HasPrefix(e, "-") {
		sign, e = "-", e[1:]
	}
	mantissa, expText, _ := strings.Cut(e, "e")
	exp, _ := strconv.Atoi(expText)
	digits := strings.Replace(mantissa, ".", "", 1)
	if exp < -4 || exp >= 16 {
		m := digits[:1]
		if len(digits) > 1 {
			m += "." + digits[1:]
		}
		expSign := "+"
		if exp < 0 {
			expSign, exp = "-", -exp
		}
		return fmt.Sprintf("%s%se%s%02d", sign, m, expSign, exp)
	}
	var whole, frac string
	if exp < 0 {
		whole, frac = "0", strings.Repeat("0", -exp-1)+digits
	} else if exp+1 >= len(digits) {
		whole, frac = digits+strings.Repeat("0", exp+1-len(digits)), "0"
	} else {
		whole, frac = digits[:exp+1], digits[exp+1:]
	}
	return sign + whole + "." + frac
}

// recordMatches is observe.record_matches: a case-insensitive substring of any field.
func recordMatches(r ObserveRecord, query string) bool {
	if query == "" {
		return true
	}
	q := pyLower(query)
	parts := []string{
		r.ID, r.Timestamp, r.Model, r.Endpoint, r.Method,
		strconv.FormatInt(r.ResponseStatus, 10),
		r.RequestBody, r.ResponseBody, r.ResponseBodyRaw,
		pyJSONHeaders(r.RequestHeaders), pyJSONHeaders(r.ResponseHeaders),
		strconv.FormatInt(r.TokensPrompt, 10), strconv.FormatInt(r.TokensCompletion, 10),
		optionalRepr(r.TokensPerSecond), optionalRepr(r.TTFTSeconds),
		pyFloatRepr(r.DurationSeconds),
	}
	for _, p := range parts {
		if strings.Contains(pyLower(p), q) {
			return true
		}
	}
	return false
}

func optionalRepr(f *float64) string {
	if f == nil {
		return ""
	}
	return pyFloatRepr(*f)
}

// pyLower is close to str.lower(): Go lowercases rune by rune, Python also
// expands a few characters (İ -> i̇). Those differ only in rare scripts.
func pyLower(s string) string { return strings.ToLower(s) }
