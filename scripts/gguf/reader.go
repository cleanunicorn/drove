// Standalone Go baseline for the GGUF metadata benchmark (Linux and macOS).
package main

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"os"
	"strings"
	"syscall"
)

type header struct {
	Protocol      int               `json:"protocol"`
	TensorCount   uint64            `json:"tensor_count"`
	TensorOffset  int               `json:"tensor_offset"`
	Strings       map[string]string `json:"strings"`
	Integers      map[string]uint64 `json:"integers"`
	SlidingWindow bool              `json:"sliding_window"`
}

// Keep the first failure sticky, including when a length prefix is truncated.
type cursor struct {
	rest []byte
	bad  bool
}

func (c *cursor) take(n uint64) []byte {
	if c.bad || n > uint64(len(c.rest)) {
		c.bad = true
		return nil
	}
	b := c.rest[:n]
	c.rest = c.rest[n:]
	return b
}

func (c *cursor) number(size uint64) uint64 {
	b := c.take(size)
	switch len(b) {
	case 1:
		return uint64(b[0])
	case 2:
		return uint64(binary.LittleEndian.Uint16(b))
	case 4:
		return uint64(binary.LittleEndian.Uint32(b))
	case 8:
		return binary.LittleEndian.Uint64(b)
	}
	return 0
}

func width(kind uint64) uint64 {
	switch kind {
	case 0, 1, 7:
		return 1
	case 2, 3:
		return 2
	case 4, 5, 6:
		return 4
	case 10, 11, 12:
		return 8
	}
	return 0
}

func (c *cursor) skipArray() bool {
	kind, count := c.number(4), c.number(8)
	if kind == 8 {
		for range count {
			c.take(c.number(8))
			if c.bad {
				return false
			}
		}
	} else {
		size := width(kind)
		if size == 0 || count > uint64(len(c.rest))/size {
			return false
		}
		c.take(count * size)
	}
	return !c.bad
}

func scan(data []byte) *header {
	c := cursor{rest: data}
	if string(c.take(4)) != "GGUF" || c.number(4) < 2 {
		return nil
	}
	h := &header{
		Protocol: 1, TensorCount: c.number(8),
		Strings: map[string]string{}, Integers: map[string]uint64{},
	}
	count := c.number(8)
	sawWindow := false
	for range count {
		key := string(c.take(c.number(8)))
		kind := c.number(4)
		window := !sawWindow && strings.HasSuffix(key, ".attention.sliding_window")
		sawWindow = sawWindow || window
		switch kind {
		case 8:
			b := c.take(c.number(8))
			switch key {
			case "general.architecture", "general.name", "tokenizer.chat_template":
				h.Strings[key] = string(b)
			}
		case 9:
			if !c.skipArray() {
				return nil
			}
		case 6, 7, 12:
			c.take(width(kind))
		default:
			size := width(kind)
			if size == 0 {
				return nil
			}
			raw := c.number(size)
			if window {
				h.SlidingWindow = raw != 0
			}
			if raw != 0 && (kind%2 == 0 || raw>>(size*8-1) == 0) {
				h.Integers[key] = raw
			}
		}
		if c.bad {
			return nil
		}
	}
	if c.bad {
		return nil
	}
	h.TensorOffset = len(data) - len(c.rest)
	return h
}

func read(path string) (*header, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	info, err := f.Stat()
	if err != nil || info.Size() == 0 {
		return nil, err
	}
	data, err := syscall.Mmap(int(f.Fd()), 0, int(info.Size()), syscall.PROT_READ, syscall.MAP_PRIVATE)
	if err != nil {
		return nil, err
	}
	defer syscall.Munmap(data)
	return scan(data), nil
}

func main() {
	if len(os.Args) != 2 {
		fmt.Fprintln(os.Stderr, "usage: gguf-go FILE")
		os.Exit(2)
	}
	h, err := read(os.Args[1])
	if err == nil {
		err = json.NewEncoder(os.Stdout).Encode(h)
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
