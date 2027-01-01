package main

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func writeRecord(t *testing.T, dir, model, id string, extra map[string]any) string {
	t.Helper()
	data := map[string]any{
		"id": id, "timestamp": "2026-04-08T12:00:00", "model": model,
		"endpoint": "v1/chat/completions", "method": "POST",
		"request_headers": map[string]any{}, "request_body": "{}",
		"response_status": 200, "response_headers": map[string]any{},
		"response_body": "{}", "response_body_raw": "",
		"tokens_prompt": 0, "tokens_completion": 0,
		"tokens_per_second": nil, "ttft_seconds": nil, "duration_seconds": 0.5,
	}
	for k, v := range extra {
		data[k] = v
	}
	raw, err := json.Marshal(data)
	if err != nil {
		t.Fatal(err)
	}
	target := filepath.Join(dir, filepath.FromSlash(model))
	if model == "" {
		target = filepath.Join(dir, "_unknown")
	}
	if err := os.MkdirAll(target, 0o700); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(target, id+".json")
	if err := os.WriteFile(path, raw, 0o600); err != nil {
		t.Fatal(err)
	}
	return path
}

func pageIDs(entries []observeEntry) []string {
	var ids []string
	for _, e := range entries {
		ids = append(ids, e.Record.ID)
	}
	return ids
}

func TestRecordsNewestFirstAcrossFlatAndNamespacedModels(t *testing.T) {
	dir := t.TempDir()
	writeRecord(t, dir, "org", "20260101-000001-aaaa", nil)
	writeRecord(t, dir, "org/repo:Q4_K_M", "20260101-000003-bbbb", nil)
	writeRecord(t, dir, "org/other", "20260101-000002-cccc", nil)
	page, total, err := listRecordsPage(context.Background(), dir, "", "", 0, 100)
	if err != nil {
		t.Fatal(err)
	}
	got := strings.Join(pageIDs(page), ",")
	if total != 3 || got != "20260101-000003-bbbb,20260101-000002-cccc,20260101-000001-aaaa" {
		t.Fatalf("total=%d ids=%s", total, got)
	}
	for _, model := range []string{"org", "org/other"} {
		page, total, err = listRecordsPage(context.Background(), dir, model, "", 0, 100)
		if err != nil || total != 1 || len(page) != 1 || page[0].Record.Model != model {
			t.Fatalf("model filter %q: %d %v %v", model, total, pageIDs(page), err)
		}
	}
}

func TestUnfilteredRecordsSkipUnreadableChildDirectories(t *testing.T) {
	if os.Geteuid() == 0 {
		t.Skip("root can read directories with mode 000")
	}
	dir := t.TempDir()
	writeRecord(t, dir, "org", "flat", nil)
	writeRecord(t, dir, "org/public", "nested", nil)
	private := filepath.Join(dir, "org", "private")
	if err := os.Mkdir(private, 0o000); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.Chmod(private, 0o700) })

	page, total, err := listRecordsPage(t.Context(), dir, "", "", 0, 100)
	if err != nil || total != 2 || strings.Join(pageIDs(page), ",") != "nested,flat" {
		t.Fatalf("total=%d ids=%v err=%v", total, pageIDs(page), err)
	}
	if _, err := recordPaths(t.Context(), dir, "org/private"); !errors.Is(err, os.ErrPermission) {
		t.Fatalf("explicit filter: got %v, want permission error", err)
	}
	if _, err := recordPaths(t.Context(), private, ""); !errors.Is(err, os.ErrPermission) {
		t.Fatalf("root: got %v, want permission error", err)
	}
}

func TestModelFilterIsNeverAPath(t *testing.T) {
	dir := t.TempDir()
	writeRecord(t, dir, "flat", "20260101-000001-aaaa", nil)
	for _, model := range []string{"../x", "/etc", "a//b", "./flat", "flat/", "a/b/c"} {
		_, total, err := listRecordsPage(context.Background(), dir, model, "", 0, 100)
		if err != nil || total != 0 {
			t.Fatalf("%q: total=%d err=%v", model, total, err)
		}
	}
}

func TestMissingDirectoryIsEmptyAndPagesCountUnreadableRecords(t *testing.T) {
	page, total, err := listRecordsPage(context.Background(), filepath.Join(t.TempDir(), "missing"), "", "", 0, 100)
	if err != nil || total != 0 || page != nil {
		t.Fatalf("missing: %v %d %v", page, total, err)
	}
	dir := t.TempDir()
	writeRecord(t, dir, "m", "20260101-000002-good", nil)
	bad := filepath.Join(dir, "m", "20260101-000003-bad.json")
	os.WriteFile(bad, []byte("{not json"), 0o600)
	missingKey := writeRecord(t, dir, "m", "20260101-000001-nokey", nil)
	os.WriteFile(missingKey, []byte(`{"id":"x","timestamp":"t","endpoint":"e"}`), 0o600)
	page, total, _ = listRecordsPage(context.Background(), dir, "", "", 0, 100)
	if total != 3 || len(page) != 1 || page[0].Record.ID != "20260101-000002-good" {
		t.Fatalf("total=%d ids=%v", total, pageIDs(page))
	}
	page, total, _ = listRecordsPage(context.Background(), dir, "", "", 1, 1)
	if total != 3 || len(page) != 1 {
		t.Fatalf("window: total=%d ids=%v", total, pageIDs(page))
	}
}

func TestSymlinkedRecordOutsideRootIsIgnored(t *testing.T) {
	dir, outside := t.TempDir(), t.TempDir()
	writeRecord(t, dir, "m", "20260101-000001-in", nil)
	escaped := writeRecord(t, outside, "m", "20260101-000002-out", nil)
	if err := os.Symlink(escaped, filepath.Join(dir, "m", "20260101-000002-out.json")); err != nil {
		t.Skip(err)
	}
	if err := os.Symlink(filepath.Join(outside, "m"), filepath.Join(dir, "linked")); err != nil {
		t.Skip(err)
	}
	page, total, _ := listRecordsPage(context.Background(), dir, "", "", 0, 100)
	if total != 1 || page[0].Record.ID != "20260101-000001-in" {
		t.Fatalf("total=%d ids=%v", total, pageIDs(page))
	}
}

func TestDanglingLoopingAndUnreadableOutsideSymlinksAreIgnored(t *testing.T) {
	dir, outside := t.TempDir(), t.TempDir()
	writeRecord(t, dir, "m", "20260101-000001-in", nil)
	danglingAbs := filepath.Join(dir, "m", "20260101-000002-dangling-abs.json")
	if err := os.Symlink(filepath.Join(outside, "missing.json"), danglingAbs); err != nil {
		t.Skip(err)
	}
	relTarget, err := filepath.Rel(filepath.Join(dir, "m"), filepath.Join(outside, "missing-rel.json"))
	if err != nil {
		t.Fatal(err)
	}
	danglingRel := filepath.Join(dir, "m", "20260101-000003-dangling-rel.json")
	if err := os.Symlink(relTarget, danglingRel); err != nil {
		t.Fatal(err)
	}
	loopA := filepath.Join(dir, "m", "20260101-000004-loop-a.json")
	loopB := filepath.Join(dir, "m", "20260101-000005-loop-b.json")
	if err := os.Symlink(loopB, loopA); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(loopA, loopB); err != nil {
		t.Fatal(err)
	}
	for _, p := range []string{danglingAbs, danglingRel, loopA, loopB} {
		if isWithin(dir, p) {
			t.Fatalf("isWithin(%q, %q) = true, want false", dir, p)
		}
	}
	// Symlink into an unreadable directory outside root must also fail closed.
	if os.Geteuid() != 0 {
		secretDir := filepath.Join(outside, "secret")
		if err := os.MkdirAll(secretDir, 0o700); err != nil {
			t.Fatal(err)
		}
		secretFile := filepath.Join(secretDir, "20260101-000006-secret.json")
		if err := os.WriteFile(secretFile, []byte(`{}`), 0o600); err != nil {
			t.Fatal(err)
		}
		if err := os.Chmod(secretDir, 0o000); err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = os.Chmod(secretDir, 0o700) })
		unreadable := filepath.Join(dir, "m", "20260101-000006-secret.json")
		if err := os.Symlink(secretFile, unreadable); err != nil {
			t.Fatal(err)
		}
		if isWithin(dir, unreadable) {
			t.Fatalf("isWithin(%q, unreadable) = true, want false", dir)
		}
	}
	page, total, err := listRecordsPage(context.Background(), dir, "", "", 0, 100)
	if err != nil || total != 1 || len(page) != 1 || page[0].Record.ID != "20260101-000001-in" {
		t.Fatalf("total=%d ids=%v err=%v", total, pageIDs(page), err)
	}
}

func TestNegativeOffsetAndLimitDoNotPanic(t *testing.T) {
	dir := t.TempDir()
	writeRecord(t, dir, "m", "20260101-000001-in", nil)
	page, total, err := listRecordsPage(context.Background(), dir, "", "", -5, -1)
	if err != nil || total != 1 || len(page) != 0 {
		t.Fatalf("list: total=%d len=%d err=%v", total, len(page), err)
	}
	page, total, err = listRecordsPage(context.Background(), dir, "", "in", -5, -1)
	if err != nil || total != 1 || len(page) != 0 {
		t.Fatalf("search: total=%d len=%d err=%v", total, len(page), err)
	}
}

func TestSearchMatchesAnyFieldCaseInsensitively(t *testing.T) {
	dir := t.TempDir()
	writeRecord(t, dir, "m", "20260101-000001-a", map[string]any{"response_body": "Hello WORLD"})
	writeRecord(t, dir, "m", "20260101-000002-b", map[string]any{"request_headers": map[string]any{"X-Trace": "abc"}})
	writeRecord(t, dir, "m", "20260101-000003-c", map[string]any{"tokens_per_second": 12.5, "response_status": 404})
	cases := map[string][]string{
		"world":            {"20260101-000001-a"},
		`"x-trace": "abc"`: {"20260101-000002-b"},
		"12.5":             {"20260101-000003-c"},
		"404":              {"20260101-000003-c"},
		"0.5":              {"20260101-000003-c", "20260101-000002-b", "20260101-000001-a"},
		"nothing-here":     nil,
	}
	for q, want := range cases {
		page, total, err := listRecordsPage(context.Background(), dir, "", q, 0, 100)
		if err != nil || total != len(want) || strings.Join(pageIDs(page), ",") != strings.Join(want, ",") {
			t.Errorf("%q: total=%d ids=%v err=%v", q, total, pageIDs(page), err)
		}
	}
	page, total, _ := listRecordsPage(context.Background(), dir, "", "0.5", 1, 1)
	if total != 3 || strings.Join(pageIDs(page), ",") != "20260101-000002-b" {
		t.Fatalf("search window: %d %v", total, pageIDs(page))
	}
}

func TestCancelledScanReturnsError(t *testing.T) {
	dir := t.TempDir()
	writeRecord(t, dir, "m", "20260101-000001-a", nil)
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, _, err := listRecordsPage(ctx, dir, "", "", 0, 100); err == nil {
		t.Fatal("cancelled scan succeeded")
	}
}

func TestParseRecordFollowsPythonDefaults(t *testing.T) {
	r, err := parseRecord([]byte(`{"id":"x","timestamp":"t","endpoint":"e","method":"GET","model":"",
		"response_status":"201","tokens_prompt":3.9,"request_body":null,
		"response_headers":{"b":"2","a":"1","b":"3"},"duration_seconds":"1.25"}`))
	if err != nil {
		t.Fatal(err)
	}
	if r.HasModel || r.HasRequestBody || r.ResponseStatus != 201 || r.TokensPrompt != 3 || r.DurationSeconds != 1.25 {
		t.Fatalf("%+v", r)
	}
	if got := pyJSONHeaders(r.ResponseHeaders); got != `{"b": "3", "a": "1"}` {
		t.Fatalf("headers %s", got)
	}
	for _, bad := range []string{
		`[]`, `{"id":"x","timestamp":"t","endpoint":"e"}`,
		`{"id":"x","timestamp":"t","endpoint":"e","method":"m","response_status":"2.5"}`,
		`{"id":"x","timestamp":"t","endpoint":"e","method":"m","request_headers":[1]}`,
		`{"id":"x","timestamp":"t","endpoint":"e","method":"m","ttft_seconds":"soon"}`,
		`{"id":"x","timestamp":"t","endpoint":"e","method":"m"} GARBAGE`,
		`{"id":"x","timestamp":"t","endpoint":"e","method":"m","duration_seconds":"NaN"}`,
		`{"id":"x","timestamp":"t","endpoint":"e","method":"m","tokens_per_second":"Infinity"}`,
		`{"id":"x","timestamp":"t","endpoint":"e","method":"m","ttft_seconds":"-inf"}`,
	} {
		if _, err := parseRecord([]byte(bad)); err == nil {
			t.Errorf("accepted %s", bad)
		}
	}
}

func TestPythonReprOfFloats(t *testing.T) {
	cases := map[float64]string{
		0: "0.0", 0.5: "0.5", 12.5: "12.5", 100000: "100000.0", 1e15: "1000000000000000.0",
		1e16: "1e+16", 1.5e16: "1.5e+16", 0.0001: "0.0001", 0.00001: "1e-05", -2.25: "-2.25",
		123.456: "123.456",
	}
	a, b := 0.1, 0.2
	cases[a+b] = "0.30000000000000004"
	for f, want := range cases {
		if got := pyFloatRepr(f); got != want {
			t.Errorf("%v: got %s want %s", f, got, want)
		}
	}
}

func TestPythonJSONStringEscapes(t *testing.T) {
	if got := pyJSONString("a\"b\\c\n\x1bé"); got != `"a\"b\\c\n\u001bé"` {
		t.Fatalf("%s", got)
	}
}
