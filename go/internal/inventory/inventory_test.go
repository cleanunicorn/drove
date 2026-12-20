package inventory

import (
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"testing"
)

func put(t *testing.T, root, name, content string) string {
	t.Helper()
	path := filepath.Join(root, name)
	if err := os.MkdirAll(filepath.Dir(path), 0755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(content), 0644); err != nil {
		t.Fatal(err)
	}
	return path
}

func check(t *testing.T, root string, want Snapshot) {
	t.Helper()
	got, err := Scan(root)
	if err != nil || !reflect.DeepEqual(got, want) {
		t.Fatalf("Scan = %#v, %v; want %#v", got, err, want)
	}
}

func TestLayouts(t *testing.T) {
	root := t.TempDir()
	check(t, filepath.Join(root, "missing"), Snapshot{[]Entry{}, []string{}})
	check(t, root, Snapshot{[]Entry{}, []string{}})
	for _, path := range []string{
		"bad name.gguf", ".hidden.gguf", "flat.gguf", "mmproj.gguf",
		"org/model:Q4/模型.gguf", "org/model:Q4/.cache/a.gguf", "org/-flag/x.gguf",
		"raw/pytorch.bin", "voice/a.onnx", "voice/b.gguf", "voice/c.mlx", "voice/m.TTS",
		"voice/mmproj.gguf", "voice/archive/old.tts",
	} {
		put(t, root, path, "abcd")
	}
	check(t, root, Snapshot{
		[]Entry{{"flat", "flat.gguf", 4}, {"org/model:Q4", "org/model:Q4/模型.gguf", 8}, {"voice", "voice/m.TTS", 24}},
		[]string{},
	})
}

func TestSidecarPreference(t *testing.T) {
	root := t.TempDir()
	put(t, root, "m/a.gguf", "a")
	put(t, root, "m/z.gguf", "b")
	for _, tt := range []struct{ sidecar, primary string }{
		{`repo_id = "x"
files = ["mmproj.gguf", "sub/z.gguf"]`, "m/z.gguf"},
		{`repo_id = "x"
files = ["old.gguf", "z.gguf"]`, "m/a.gguf"},
		{`repo_id = "x"
files = ["z.gguf", 42]`, "m/a.gguf"},
		{`repo_id = 1
files = ["z.gguf"]`, "m/a.gguf"},
		{`bad syntax`, "m/a.gguf"},
	} {
		content := "[download]\n" + tt.sidecar
		put(t, root, "m/z.toml", content)
		check(t, root, Snapshot{[]Entry{{"m", tt.primary, int64(len(content) + 2)}}, []string{}})
	}
}

func TestAliasCannotHideIncompleteDownload(t *testing.T) {
	root := t.TempDir()
	first := put(t, root, "m/s-00001-of-00002.gguf", "a")
	if err := os.Symlink(first, filepath.Join(root, "flat.gguf")); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink("m", filepath.Join(root, "alias")); err != nil {
		t.Fatal(err)
	}
	incomplete := Snapshot{[]Entry{}, []string{"alias", "flat", "m"}}
	check(t, root, incomplete)
	put(t, root, "m/s-00002-of-00002.gguf", "b")
	for _, files := range []string{
		`{}`, `{"s-00001-of-00002.gguf":null}`, `{"s-00001-of-00002.gguf":2}`,
		`{"s-00001-of-00002.gguf":1, "../flat.gguf":0}`,
	} {
		put(t, root, "m/"+manifest, fmt.Sprintf(`{"version":1,"state":"complete","files":%s}`, files))
		check(t, root, incomplete)
	}
	record := `{"version":1,"state":"complete","files":{"s-00001-of-00002.gguf":1,"s-00002-of-00002.gguf":1}}`
	put(t, root, "m/"+manifest, record)
	size := int64(len(record) + 2)
	check(t, root, Snapshot{
		[]Entry{{"alias", "alias/s-00001-of-00002.gguf", size}, {"flat", "flat.gguf", 1}, {"m", "m/s-00001-of-00002.gguf", size}},
		[]string{},
	})
}

func TestLinkContainment(t *testing.T) {
	root := t.TempDir()
	outside := t.TempDir()
	put(t, root, "flat.gguf", "a")
	put(t, root, "m/safe.gguf", "b")
	put(t, root, "m/ignored.gguf", "c")
	for name, target := range map[string]string{
		"flat.toml":       filepath.Join(outside, "missing.toml"),
		"m/ignored.toml":  put(t, outside, "unsafe.toml", "ignore"),
		"m/external.gguf": put(t, outside, "weights.gguf", "ignore"),
		"m/safe.toml":     "../absent/local.toml",
	} {
		if err := os.Symlink(target, filepath.Join(root, name)); err != nil {
			t.Fatal(err)
		}
	}
	check(t, root, Snapshot{[]Entry{{"m", "m/safe.gguf", 2}}, []string{}})
}

func TestOversizedMetadataFailsEntireScan(t *testing.T) {
	root := t.TempDir()
	put(t, root, "a.gguf", "a")
	put(t, root, "z/model.gguf", "b")
	path := put(t, root, "z/model.toml", "")
	if err := os.Truncate(path, 8<<20+1); err != nil {
		t.Fatal(err)
	}
	if got, err := Scan(root); err == nil || len(got.Entries) != 0 {
		t.Fatalf("expected failure without partial results, got %#v, %v", got, err)
	}
}

func TestUnsupportedInputFailsEntireScan(t *testing.T) {
	for name, prepare := range map[string]func(string){
		"version": func(root string) {
			put(t, root, "z/"+manifest, `{"version":true,"state":"complete","files":{}}`)
		},
		"numbering": func(root string) {
			put(t, root, "z/s-00001-of-0000２.gguf", "x")
		},
		"loop": func(root string) {
			put(t, root, "z.gguf", "a")
			if err := os.Symlink("z.toml", filepath.Join(root, "z.toml")); err != nil {
				t.Fatal(err)
			}
		},
	} {
		t.Run(name, func(t *testing.T) {
			root := t.TempDir()
			put(t, root, "a.gguf", "a")
			prepare(root)
			if got, err := Scan(root); err == nil || len(got.Entries) != 0 {
				t.Fatalf("expected failure without partial results, got %#v, %v", got, err)
			}
		})
	}
}
