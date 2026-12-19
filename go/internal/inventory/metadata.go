package inventory

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"unicode/utf8"

	"github.com/pelletier/go-toml/v2"
)

const manifest = ".drove-download.json"

// An unusually large metadata file is outside the helper's contract. Fail
// the whole scan rather than guessing a primary or returning a partial result.
func (s *scanner) metadata(path string) ([]byte, error) {
	const limit = 8 << 20
	f, err := s.root.Open(path)
	if err != nil {
		return nil, nil
	}
	defer f.Close()
	data, err := io.ReadAll(io.LimitReader(f, limit+1))
	if len(data) > limit {
		return nil, errors.New("inventory metadata exceeds size limit")
	}
	if err != nil || !utf8.Valid(data) {
		return nil, nil
	}
	return data, nil
}

// An escaping sidecar disqualifies the primary, even when the target is missing.
// A missing or unreadable local sidecar merely gives no preference.
func (s *scanner) sidecar(primary string) (string, bool, error) {
	path := strings.TrimSuffix(primary, filepath.Ext(primary)) + ".toml"
	info, err := s.root.Lstat(path)
	if err != nil {
		return "", errors.Is(err, fs.ErrNotExist), nil
	}
	if info.Mode()&os.ModeSymlink != 0 {
		real, ok := s.resolve(path)
		if !ok {
			inside, err := s.localDanglingLink(path)
			return "", inside, err
		}
		path = real
		info, err = s.root.Stat(real)
	}
	if err != nil || !info.Mode().IsRegular() {
		return "", true, nil
	}
	return path, true, nil
}

// A dangling sidecar can still be safe, even if a parent is missing.
// Match Path.resolve(strict=False) by resolving existing links before ".."
// components. Do not accept an unresolved chain or a looping link.
func (s *scanner) localDanglingLink(path string) (bool, error) {
	target, err := s.root.Readlink(path)
	if err != nil {
		return false, err
	}
	base := filepath.Join(s.root.Name(), filepath.Dir(path))
	if filepath.IsAbs(target) {
		base = "/"
	}
	for part := range strings.SplitSeq(target, "/") {
		base = filepath.Join(base, part)
		info, err := os.Lstat(base)
		if errors.Is(err, fs.ErrNotExist) {
			continue
		}
		if err != nil {
			return false, err
		}
		if info.Mode()&os.ModeSymlink != 0 {
			base, err = filepath.EvalSymlinks(base)
			if err != nil {
				return false, err
			}
		}
	}
	rel, err := filepath.Rel(s.root.Name(), base)
	return rel != "." && filepath.IsLocal(rel), err
}

func (s *scanner) preferred(sidecar, name string) (bool, error) {
	if sidecar == "" {
		return false, nil
	}
	data, err := s.metadata(sidecar)
	if err != nil || data == nil {
		return false, err
	}
	// Maps preserve case-sensitive keys, as in Python's tomllib.
	var doc map[string]any
	if toml.Unmarshal(data, &doc) != nil {
		return false, nil
	}
	dl, _ := doc["download"].(map[string]any)
	if _, ok := dl["repo_id"].(string); !ok {
		return false, nil
	}
	if q, exists := dl["quant"]; exists {
		if _, ok := q.(string); !ok {
			return false, nil
		}
	}
	files, _ := dl["files"].([]any)
	var first string
	for _, file := range files {
		value, ok := file.(string)
		if !ok {
			return false, nil
		}
		base := filepath.Base(filepath.Clean(value))
		if first == "" && !projector(base) {
			first = base
		}
	}
	return first == name, nil
}

type download struct {
	complete bool
	files    map[string]*int64
}

// Mirror download_state.read_state. A missing record means legacy weights.
// Malformed, unreadable and symlinked records always count as incomplete.
func (s *scanner) record(dir string) (*download, error) {
	path := filepath.Join(dir, manifest)
	info, err := s.root.Lstat(path)
	if errors.Is(err, fs.ErrNotExist) {
		return nil, nil
	}
	if err != nil || !info.Mode().IsRegular() {
		return &download{}, nil
	}
	data, err := s.metadata(path)
	if err != nil {
		return nil, err
	}
	var fields map[string]json.RawMessage
	var state string
	var files map[string]*int64 // distinguish JSON null from zero (unknown size)
	if json.Unmarshal(data, &fields) != nil {
		return &download{}, nil
	}
	if v := string(fields["version"]); v != "1" {
		// In Python, True and 1.0 compare equal to 1. Let Python handle
		// these noncanonical encodings rather than silently disagreeing.
		if number, _ := strconv.ParseFloat(v, 64); number == 1 || v == "true" {
			return nil, errors.New("noncanonical download record version")
		}
		return &download{}, nil
	}
	if json.Unmarshal(fields["state"], &state) != nil || state != "complete" ||
		json.Unmarshal(fields["files"], &files) != nil || files == nil {
		return &download{}, nil
	}
	for rel, size := range files {
		if rel == "" || filepath.IsAbs(rel) || strings.Contains(rel, "\\") ||
			strings.Contains("/"+rel+"/", "/../") || size == nil || *size < 0 {
			return &download{}, nil
		}
	}
	return &download{complete: true, files: files}, nil
}

// Each ancestor's record must vouch for the primary and all companion files.
// Generated TTS and MLX markers are the only unlisted primaries allowed.
func (s *scanner) complete(primary string, aliased bool) (bool, error) {
	for dir := filepath.Dir(primary); dir != "."; dir = filepath.Dir(dir) {
		root := dir
		if aliased {
			// Compare manifest targets with the physical directory, even
			// when the primary is reached via a relative directory alias.
			var ok bool
			if root, ok = s.resolve(dir); !ok {
				return false, nil
			}
		}
		rec, err := s.record(root)
		if err != nil {
			return false, err
		}
		if rec == nil {
			continue
		}
		ext := suffix(filepath.Base(primary))
		marker := filepath.Dir(primary) == dir && (ext == ".tts" || ext == ".mlx")
		if !rec.complete || (!marker && rec.files[strings.TrimPrefix(primary, dir+"/")] == nil) {
			return false, nil
		}
		for file, size := range rec.files {
			target, ok := s.resolve(filepath.Join(root, file))
			if !ok || !strings.HasPrefix(target, root+"/") {
				return false, nil
			}
			info, err := s.root.Stat(target)
			if err != nil || !info.Mode().IsRegular() || (*size != 0 && *size != info.Size()) {
				return false, nil
			}
		}
	}
	return s.allShards(primary)
}

var split = regexp.MustCompile(`(?i)^(.+)-(\p{Nd}{5})-of-(\p{Nd}{5})\.gguf$`)

func (s *scanner) allShards(primary string) (bool, error) {
	m := split.FindStringSubmatch(filepath.Base(primary))
	if m == nil {
		return true, nil
	}
	index, errIndex := strconv.Atoi(m[2])
	count, errCount := strconv.Atoi(m[3])
	if errIndex != nil || errCount != nil {
		return false, errors.New("non-ASCII shard numbering")
	}
	if index != 1 {
		return false, nil
	}
	for i := 2; i <= count; i++ {
		name := fmt.Sprintf("%s-%05d-of-%s%s", m[1], i, m[3], filepath.Ext(primary))
		path, ok := s.resolve(filepath.Join(filepath.Dir(primary), name))
		if !ok {
			return false, nil
		}
		info, err := s.root.Stat(path)
		if err != nil || !info.Mode().IsRegular() {
			return false, nil
		}
	}
	return true, nil
}
