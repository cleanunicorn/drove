package status

import (
	"context"
	"fmt"
	"io"
	"math/rand/v2"
	"strconv"
	"strings"
	"time"
	"unicode/utf8"
)

type logoStyle struct {
	art          string
	color        string
	blockVariant bool
}

type logoEffect struct {
	x, y   int
	glyphs string
}

type logoPose struct {
	ms     int
	x, y   int
	blink  bool
	tuck   int
	tilt   int
	effect []logoEffect
	tint   string
	reveal int
}

var logoStyleOrder = []string{
	"block", "classic", "outline", "pixel", "stampede",
	"crest", "wire", "shade", "ranch", "terminal", "mini",
}

var logoStyles = map[string]logoStyle{
	"block": {
		art: `       ▄████▄
   ▄████ ▄████▄
  ███▄▄▄█████
 ▄█▀██████████▄
███████████ ▀█
 ▀▀▀███▀ ▀█
     ▀`,
		color: "#ff8054",
	},
	"classic": {
		art: `         .+#####+.
     .+#####/ #####>
    +##\___/ #####.
   /#o#############>
 .##############\
  '----####/ \##|
        \#/`,
		color: "#ff8054",
	},
	"outline": {
		art: `          ______
      ___/   /  ` + "`" + `-.
    .'  \___/   .__>
   / o             \
 .'             /\_/
 \____    /\   /
      \__/  \_/`,
		color: "#e7a65a",
	},
	"pixel": {
		art: `      ███████
  █████▀  █████
  ███▄▄  ██████
███o█████████
█████████████
    ████  ██`,
		color:        "#59c8ff",
		blockVariant: true,
	},
	"stampede": {
		art: `        ▄████▄
    ▄████ ▄█████▄▄▄
  ▄███▄▄▄███████████▄
▄█o███████████████ ██
▀▀▀███▀ ▀████████  ▀
  ▄█▀ ▄█▀   ▀█▄ ▀█▄
 ▀▀  ▀▀       ▀  ▀▀`,
		color:        "#fc6565",
		blockVariant: true,
	},
	"crest": {
		art: `▄     ▄████▄     ▄
██▄▄██████████▄▄██
 ▀▀████████████▀▀
    █o██████o█
    ▀██▀▀▀▀██▀
     ▄█▄██▄█▄
      ▀████▀`,
		color:        "#f2bc48",
		blockVariant: true,
	},
	"wire": {
		art: `         /\____
     ___/  \   /\
    /\  \__/\ /__\
   /o \ /  \ /\  /
  /____X____X__\/
  \___/ \  / \ /
         \/   V`,
		color: "#40cdb6",
	},
	"shade": {
		art: `       ▄████▄
   ▄████ ▄████▄
  ███▄▄▄███████
 ▄█o█████████▀
██████████████▄
 ▀▀▀████▀██▀ ▀
     ▀█▀`,
		color:        "#af95ff",
		blockVariant: true,
	},
	"ranch": {
		art: `         ___
     ___/###\______
  \_/  \__/ #######\
   / o    #########|
  (___,  /#########\'
       \/ | |   | |
          |_|   |_|`,
		color: "#cf996e",
	},
	"terminal": {
		art: `         .-------.
     .---+   /    +>
    /  \____/ >>>>
   / o      >>>>>>>>
  <______ >>>>>>
        \_>  \_>`,
		color: "#70d787",
	},
	"mini": {
		art: `     _/^^\_
   /o \_/ >>
  <___  /\>
      \/`,
		color: "#f287b7",
	},
}

var blockWordmark = []string{
	"    ██",
	" ▄▄▄██ ██▄██  ▄▄▄▄  ██  ██  ▄▄▄▄",
	"██  ██ ██    ██  ██ ██  ██ ██▄▄██",
	"██  ██ ██    ██  ██ ▀█▄▄█▀ ██",
	" ▀▀▀▀▀ ▀▀     ▀▀▀▀    ▀▀    ▀▀▀▀▀",
}

var asciiWordmark = []string{
	`     _`,
	`    | | _ __  ___ __   _____`,
	` / _` + "`" + ` || '__|/ _ \\ \ / / _ \`,
	`| (_| || |  | (_) |\ V /  __/`,
	` \__,_||_|   \___/  \_/ \___|`,
}

var revealPoses = []logoPose{
	{ms: 45, reveal: 1, tint: "#ffd166"},
	{ms: 45, reveal: 2, tint: "#ffd166"},
	{ms: 45, reveal: 3, tint: "#ffd166"},
	{ms: 45, reveal: 4, tint: "#ffd166"},
	{ms: 45, reveal: 5, tint: "#ffd166"},
	{ms: 45, reveal: 5, blink: true, tint: "#ffd166"},
}

var logoAnimationOrder = []string{"reveal", "hop", "nod", "shake", "charge", "snort", "sparkle"}

var logoAnimations = map[string][]logoPose{
	"reveal": revealPoses,
	"hop": {
		{ms: 60, y: 1, tuck: 1, reveal: 5},
		{ms: 70, x: 1, y: 2, tuck: 2, tilt: 1, reveal: 5},
		{ms: 40, reveal: 5},
		{ms: 40, x: -1, y: -1, blink: true, reveal: 5},
		{ms: 80, x: -1, y: -2, blink: true, reveal: 5},
		{ms: 50, y: -1, reveal: 5},
		{ms: 50, y: 1, tuck: 1, reveal: 5},
		{ms: 100, reveal: 5},
		{ms: 70, blink: true, reveal: 5},
	},
	"nod": {
		{ms: 50, tilt: 1, reveal: 5},
		{ms: 80, tilt: 2, blink: true, reveal: 5},
		{ms: 40, tilt: 1, reveal: 5},
		{ms: 50, reveal: 5},
		{ms: 50, tilt: 1, reveal: 5},
		{ms: 90, tilt: 2, blink: true, reveal: 5},
		{ms: 40, tilt: 1, reveal: 5},
	},
	"shake": {
		{ms: 60, x: -1, reveal: 5},
		{ms: 40, reveal: 5},
		{ms: 60, x: 1, blink: true, reveal: 5},
		{ms: 40, blink: true, reveal: 5},
		{ms: 60, x: -1, reveal: 5},
		{ms: 40, reveal: 5},
		{ms: 50, x: 1, reveal: 5},
	},
	"charge": {
		{ms: 60, x: 1, y: -1, reveal: 5},
		{ms: 70, x: 2, reveal: 5},
		{ms: 100, x: 2, y: 1, tilt: 1, tuck: 1, reveal: 5},
		{ms: 50, x: 1, tilt: 2, reveal: 5},
		{ms: 60, x: 0, y: -1, tilt: 2, reveal: 5},
		{ms: 50, x: -1, tilt: 2, reveal: 5},
		{ms: 60, x: -1, y: 1, tilt: 1, tuck: 1, reveal: 5},
		{ms: 50, x: 0, tilt: 1, reveal: 5},
		{ms: 60, x: -1, y: -1, tilt: 2, reveal: 5},
		{ms: 90, x: -1, tilt: 2, reveal: 5},
		{ms: 60, x: -1, tilt: 1, blink: true, reveal: 5},
		{ms: 50, y: -1, reveal: 5},
	},
	"snort": {
		{ms: 60, x: 1, y: -1, reveal: 5},
		{ms: 80, x: 2, y: -1, reveal: 5},
		{ms: 60, x: 2, blink: true, effect: []logoEffect{{2, 5, "▄"}}, tint: "#c3f4ff", reveal: 5},
		{ms: 70, x: 2, blink: true, effect: []logoEffect{{1, 5, "▄▀"}, {0, 6, "▄██"}}, tint: "#91e4ff", reveal: 5},
		{ms: 80, x: 2, effect: []logoEffect{{0, 5, "▄"}, {0, 6, "██▄"}, {1, 7, "▀"}}, tint: "#67c9f5", reveal: 5},
		{ms: 70, x: 1, effect: []logoEffect{{0, 6, "▀▄"}, {0, 7, "▄ ▀"}}, tint: "#52a4d4", reveal: 5},
		{ms: 60, effect: []logoEffect{{0, 7, "▀"}}, tint: "#467eaa", reveal: 5},
	},
	"sparkle": {
		{ms: 50, effect: []logoEffect{{15, 1, "▀"}}, tint: "#ffd166", reveal: 5},
		{ms: 90, effect: []logoEffect{{15, 0, "▄"}, {14, 1, "▀█▀"}}, tint: "#ffd166", reveal: 5},
		{ms: 70, blink: true, effect: []logoEffect{{15, 0, "▀"}, {14, 1, "▄  ▄"}, {16, 2, "▀"}}, tint: "#ffd166", reveal: 5},
		{ms: 50, effect: []logoEffect{{3, 1, "▀"}}, tint: "#ffd166", reveal: 5},
		{ms: 90, effect: []logoEffect{{3, 0, "▄"}, {2, 1, "▀█▀"}}, tint: "#ffd166", reveal: 5},
		{ms: 70, effect: []logoEffect{{3, 0, "▀"}, {1, 1, "▀   ▀"}, {3, 2, "▀"}}, tint: "#ffd166", reveal: 5},
	},
}

// ChooseLogoStyle matches Python's `drove.logo.choose_style`.
func ChooseLogoStyle(getenv func(string) string) string {
	name := strings.ToLower(strings.TrimSpace(getenv("DROVE_LOGO")))
	if name == "" {
		name = "block"
	}
	if name == "off" {
		return ""
	}
	if name == "random" {
		return logoStyleOrder[rand.IntN(len(logoStyleOrder))]
	}
	if _, ok := logoStyles[name]; ok {
		return name
	}
	return "block"
}

func chooseLogoAnimation(styleName string, getenv func(string) string) []logoPose {
	mode := strings.ToLower(strings.TrimSpace(getenv("DROVE_LOGO_ANIMATION")))
	if mode == "" {
		mode = "random"
	}
	if mode == "0" || mode == "off" || mode == "false" {
		return nil
	}
	if styleName != "block" {
		return revealPoses
	}
	if poses, ok := logoAnimations[mode]; ok {
		return poses
	}
	return logoAnimations[logoAnimationOrder[rand.IntN(len(logoAnimationOrder))]]
}

func blockRows(rows []string, p logoPose) []string {
	glyphs := []rune(" ▀▄█")
	var grid [8][18]int
	for i, row := range rows {
		if p.blink {
			row = strings.ReplaceAll(row, "▄█▀█", "▄███")
		}
		runes := []rune(row)
		limit := min(len(runes), 3*p.reveal)
		for x := 0; x < limit; x++ {
			ch := runes[x]
			bits := -1
			for idx, g := range glyphs {
				if g == ch {
					bits = idx
					break
				}
			}
			if bits <= 0 {
				continue
			}
			for half := 0; half < 2; half++ {
				if bits&(1<<half) == 0 {
					continue
				}
				y := 2*i + half
				dy := min(p.tilt, max(0, (7-x)/2))
				dy -= min(p.tuck, max(0, (y-8)/2))
				py := 2 + y + p.y + dy
				px := 1 + x + p.x
				if py >= 0 && py < 16 && px >= 0 && px < 18 {
					grid[py/2][px] |= 1 << (py % 2)
				}
			}
		}
	}
	out := make([]string, len(grid))
	for i, line := range grid {
		var b strings.Builder
		for _, cell := range line {
			b.WriteRune(glyphs[cell])
		}
		out[i] = strings.TrimRight(b.String(), " ")
	}
	return out
}

func ansiHexFG(hex string, bold bool) string {
	s := strings.TrimPrefix(hex, "#")
	if len(s) != 6 {
		if bold {
			return ansiBold
		}
		return ""
	}
	r, err1 := strconv.ParseUint(s[0:2], 16, 8)
	g, err2 := strconv.ParseUint(s[2:4], 16, 8)
	b, err3 := strconv.ParseUint(s[4:6], 16, 8)
	if err1 != nil || err2 != nil || err3 != nil {
		return ""
	}
	if bold {
		return fmt.Sprintf("\x1b[1;38;2;%d;%d;%dm", r, g, b)
	}
	return fmt.Sprintf("\x1b[38;2;%d;%d;%dm", r, g, b)
}

func renderLogoFrame(styleName string, width int, p logoPose, color bool) (string, int) {
	spec, ok := logoStyles[styleName]
	if !ok {
		return "", 0
	}
	rows := strings.Split(strings.Trim(spec.art, "\n"), "\n")
	size := 0
	for _, r := range rows {
		if n := utf8.RuneCountInString(r); n > size {
			size = n
		}
	}

	var words []string
	if styleName == "block" {
		rows = blockRows(rows, p)
		size = 18
		words = blockWordmark
	} else {
		cut := size * p.reveal / 5
		trimmed := make([]string, len(rows))
		for i, r := range rows {
			runes := []rune(r)
			if len(runes) > cut {
				runes = runes[:cut]
			}
			line := string(runes)
			if spec.blockVariant {
				eye := "▀"
				if p.blink {
					eye = "█"
				}
				line = strings.ReplaceAll(line, "o", eye)
			} else if p.blink {
				line = strings.ReplaceAll(line, "o", "-")
			}
			trimmed[i] = line
		}
		rows = trimmed
		if spec.blockVariant {
			words = blockWordmark
		} else {
			words = asciiWordmark
		}
	}

	if size > width {
		return "", 0
	}
	maxWord := 0
	for _, w := range words {
		if n := utf8.RuneCountInString(w); n > maxWord {
			maxWord = n
		}
	}
	if size+3+maxWord > width {
		words = nil
	}

	height := max(len(rows), len(words))
	if height == 0 {
		return "", 0
	}

	tint := p.tint
	if tint == "" {
		tint = "#ffd166"
	}

	baseCode := ansiHexFG(spec.color, true)
	shadeCode := ansiHexFG("#7454cf", true)
	tintCode := ansiHexFG(tint, false)

	var out strings.Builder
	for i := 0; i < height; i++ {
		if i > 0 {
			out.WriteByte('\n')
		}
		row := ""
		if i < len(rows) {
			row = rows[i]
		}
		cells := []rune(row)
		codes := make([]string, len(cells))
		for k := range codes {
			codes[k] = baseCode
		}
		if styleName == "shade" {
			split := max(0, 15-2*i)
			for k := split; k < len(codes); k++ {
				codes[k] = shadeCode
			}
		}
		for _, eff := range p.effect {
			if eff.y != i {
				continue
			}
			eg := []rune(eff.glyphs)
			need := eff.x + len(eg)
			for len(cells) < need {
				cells = append(cells, ' ')
				codes = append(codes, baseCode)
			}
			for k, ch := range eg {
				cells[eff.x+k] = ch
				codes[eff.x+k] = tintCode
			}
		}

		if !color {
			out.WriteString(string(cells))
		} else {
			active := ""
			for k, ch := range cells {
				if codes[k] != active {
					if active != "" {
						out.WriteString(ansiReset)
					}
					active = codes[k]
					out.WriteString(active)
				}
				out.WriteRune(ch)
			}
			if active != "" {
				out.WriteString(ansiReset)
			}
		}

		blockAdj := 0
		if styleName == "block" {
			blockAdj = 1
		}
		j := i - (height-len(words)+blockAdj)/2
		if j >= 0 && j < len(words) {
			pad := max(0, size+3-len(cells))
			if pad > 0 {
				out.WriteString(strings.Repeat(" ", pad))
			}
			out.WriteString(style(words[j], ansiBold, color))
		}
	}
	return out.String(), height
}

// RenderBanner prints the Drove logo (with optional first-frame animation) when
// it fits cleanly above the status report. Matches Python's `render_banner`.
func RenderBanner(
	ctx context.Context,
	w io.Writer,
	styleName string,
	termWidth, termHeight int,
	reserve int,
	animate bool,
	color bool,
	getenv func(string) string,
) bool {
	if styleName == "" || termWidth <= 0 || termHeight < 20 {
		return false
	}
	final, height := renderLogoFrame(styleName, termWidth, logoPose{reveal: 5}, color)
	if final == "" || (reserve > 0 && height+reserve >= termHeight) {
		return false
	}
	if animate && termHeight > height {
		poses := chooseLogoAnimation(styleName, getenv)
		for _, pose := range poses {
			frame, _ := renderLogoFrame(styleName, termWidth, pose, color)
			fmt.Fprintf(w, "\x1b[H%s\x1b[J", frame)
			timer := time.NewTimer(time.Duration(pose.ms) * time.Millisecond)
			select {
			case <-ctx.Done():
				timer.Stop()
				return false
			case <-timer.C:
			}
		}
		if len(poses) > 0 {
			io.WriteString(w, "\x1b[H\x1b[J")
		}
	}
	fmt.Fprintln(w, final)
	return true
}
