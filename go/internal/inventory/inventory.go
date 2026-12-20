// Package inventory implements the read-only models list scan in drove.model_store.
package inventory

import (
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"unicode/utf8"
)

// Snapshot preserves the ordering of ModelStore.inventory, including hidden downloads.
type Snapshot struct {
	Entries    []Entry  `json:"entries"`
	Incomplete []string `json:"incomplete"`
}

type Entry struct {
	Name       string `json:"name"`
	Primary    string `json:"primary"` // Relative to the store, retaining the spelling of aliases.
	TotalBytes int64  `json:"total_bytes"`
}

var segment = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._:-]*$`)

type scanner struct {
	root *os.Root
	Snapshot
}

// Scan returns a complete inventory or an error. A missing store is empty.
func Scan(root string) (Snapshot, error) {
	s := scanner{Snapshot: Snapshot{Entries: []Entry{}, Incomplete: []string{}}}
	base, err := filepath.EvalSymlinks(root)
	if errors.Is(err, fs.ErrNotExist) {
		return s.Snapshot, nil
	}
	if err != nil {
		return Snapshot{}, err
	}
	s.root, err = os.OpenRoot(base)
	if err != nil {
		return Snapshot{}, err
	}
	defer s.root.Close()

	children, err := fs.ReadDir(s.root.FS(), ".")
	if err != nil {
		return Snapshot{}, err
	}
	for _, child := range children {
		name := child.Name()
		if !segment.MatchString(name) {
			continue
		}
		real, info, err := s.target(name, child)
		if err != nil {
			return Snapshot{}, err
		}
		if info == nil {
			continue
		}
		if info.IsDir() {
			err = s.directory(name, real)
		} else if info.Mode().IsRegular() && suffix(name) == ".gguf" && !projector(name) {
			// A legacy flat file's sidecar affects containment but not preference or size.
			_, ok, sidecarErr := s.sidecar(name)
			if sidecarErr != nil {
				return Snapshot{}, sidecarErr
			}
			if ok {
				err = s.add(Entry{strings.TrimSuffix(name, filepath.Ext(name)), name, info.Size()}, real)
			}
		}
		if err != nil {
			return Snapshot{}, err
		}
	}
	return s.Snapshot, nil
}

// Go's os.Root forbids absolute symlinks, even to files inside the store.
// Resolve links to a store-relative path, then use Root for all file reads.
func (s *scanner) resolve(path string) (string, bool) {
	target, err := filepath.EvalSymlinks(filepath.Join(s.root.Name(), path))
	if err != nil {
		return "", false
	}
	rel, err := filepath.Rel(s.root.Name(), target)
	return rel, err == nil && rel != "." && filepath.IsLocal(rel)
}

// A dangling link or a link outside the store has no target in the inventory.
func (s *scanner) target(path string, d fs.DirEntry) (string, fs.FileInfo, error) {
	if d.Type()&fs.ModeSymlink == 0 {
		info, err := d.Info()
		return path, info, err
	}
	real, ok := s.resolve(path)
	if !ok {
		return "", nil, nil
	}
	info, err := s.root.Stat(real)
	return real, info, err
}

func suffix(name string) string {
	ext := filepath.Ext(name)
	if ext == name {
		return ""
	}
	return strings.ToLower(ext)
}

func projector(name string) bool {
	return strings.Contains(strings.ToLower(name), "mmproj")
}

// A top-level directory is a model when it has a record or direct weights
// (even raw weights). Otherwise it is a namespace, exactly one level deep.
func (s *scanner) directory(name, dir string) error {
	children, err := fs.ReadDir(s.root.FS(), dir)
	if err != nil {
		return err
	}
	for _, d := range children {
		if d.Name() == manifest {
			return s.model(name, dir)
		}
		switch suffix(d.Name()) {
		case ".gguf", ".onnx", ".safetensors", ".bin", ".pt", ".tts", ".mlx":
			// Like ModelStore._has_model_files, classify by file type alone.
			// A link to external weights still makes this a model directory,
			// but the link is excluded from selection and size in model().
			if d.Type().IsRegular() {
				return s.model(name, dir)
			}
			if d.Type()&fs.ModeSymlink != 0 {
				info, err := os.Stat(filepath.Join(s.root.Name(), dir, d.Name()))
				if err == nil && info.Mode().IsRegular() {
					return s.model(name, dir)
				}
			}
		}
	}
	for _, d := range children {
		if !segment.MatchString(d.Name()) {
			continue
		}
		real, info, err := s.target(filepath.Join(dir, d.Name()), d)
		if err != nil {
			return err
		}
		if info != nil && info.IsDir() {
			if err := s.model(filepath.Join(name, d.Name()), real); err != nil {
				return err
			}
		}
	}
	return nil
}

// WalkDir visits paths in component-wise lexical order, like sorted(Path.rglob).
// Hidden files and companions count towards disk use but never become primary.
func (s *scanner) model(name, dir string) error {
	entry := Entry{Name: name}
	var primary string
	best := 0
	err := fs.WalkDir(s.root.FS(), dir, func(path string, d fs.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return err
		}
		real, info, err := s.target(path, d)
		if err != nil || info == nil || !info.Mode().IsRegular() {
			return err
		}
		entry.TotalBytes += info.Size()
		rel := strings.TrimPrefix(path, dir+"/")
		if strings.HasPrefix(rel, ".") || strings.Contains(rel, "/.") {
			return nil
		}
		rank, err := s.rank(path, filepath.Dir(path) == dir)
		if err != nil {
			return err
		}
		if rank > best {
			best = rank
			entry.Primary, primary = filepath.Join(name, rel), real
		}
		return nil
	})
	if err != nil {
		return err
	}
	if primary == "" {
		// An interrupted download can have a record before the first weight arrives.
		record, err := s.record(dir)
		if record != nil && !record.complete {
			s.Incomplete = append(s.Incomplete, name)
		}
		return err
	}
	return s.add(entry, primary)
}

// Equal ranks keep the lexically first match. A GGUF named by its own
// download sidecar outranks other GGUF candidates.
func (s *scanner) rank(path string, topLevel bool) (int, error) {
	name := filepath.Base(path)
	ext := suffix(name)
	var rank int
	switch ext {
	case ".tts", ".mlx":
		if !topLevel {
			return 0, nil
		}
		rank = 4
		if ext == ".tts" {
			rank = 5
		}
	case ".gguf":
		if projector(name) {
			return 0, nil
		}
		rank = 2
	case ".onnx":
		rank = 1
	default:
		return 0, nil
	}
	sidecar, ok, err := s.sidecar(path)
	if !ok || err != nil {
		return 0, err
	}
	if ext == ".gguf" {
		preferred, err := s.preferred(sidecar, name)
		if err != nil {
			return 0, err
		}
		if preferred {
			rank++
		}
	}
	return rank, nil
}

func (s *scanner) add(entry Entry, real string) error {
	if !utf8.ValidString(entry.Primary) {
		return errors.New("primary path cannot be represented in JSON")
	}
	// Check both spellings so aliases cannot bypass a target's incomplete
	// download record or hide a missing shard by using a simpler filename.
	complete, err := s.complete(entry.Primary, real != entry.Primary)
	if complete && real != entry.Primary {
		complete, err = s.complete(real, false)
	}
	if err != nil {
		return err
	}
	if complete {
		s.Entries = append(s.Entries, entry)
	} else {
		s.Incomplete = append(s.Incomplete, entry.Name)
	}
	return nil
}
