"""Terminal artwork shared by terminal commands and the chat welcome screen."""

import os
import random
from dataclasses import dataclass

from rich.text import Text

# Lowercase o marks the eyes to blink during the reveal.
STYLES = {
    "block": (
        """
       ▄████▄
   ▄████ ▄████▄
  ███▄▄▄█████
 ▄█▀██████████▄
███████████ ▀█
 ▀▀▀███▀ ▀█
     ▀
""",
        "#ff8054",
    ),
    "classic": (
        r"""
         .+#####+.
     .+#####/ #####>
    +##\___/ #####.
   /#o#############>
 .##############\
  '----####/ \##|
        \#/
""",
        "#ff8054",
    ),
    "outline": (
        r"""
          ______
      ___/   /  `-.
    .'  \___/   .__>
   / o             \
 .'             /\_/
 \____    /\   /
      \__/  \_/
""",
        "#e7a65a",
    ),
    "pixel": (
        """
      ███████
  █████▀  █████
  ███▄▄  ██████
███o█████████
█████████████
    ████  ██
""",
        "#59c8ff",
    ),
    "stampede": (
        """
        ▄████▄
    ▄████ ▄█████▄▄▄
  ▄███▄▄▄███████████▄
▄█o███████████████ ██
▀▀▀███▀ ▀████████  ▀
  ▄█▀ ▄█▀   ▀█▄ ▀█▄
 ▀▀  ▀▀       ▀  ▀▀
""",
        "#fc6565",
    ),
    "crest": (
        """
▄     ▄████▄     ▄
██▄▄██████████▄▄██
 ▀▀████████████▀▀
    █o██████o█
    ▀██▀▀▀▀██▀
     ▄█▄██▄█▄
      ▀████▀
""",
        "#f2bc48",
    ),
    "wire": (
        r"""
         /\____
     ___/  \   /\
    /\  \__/\ /__\
   /o \ /  \ /\  /
  /____X____X__\/
  \___/ \  / \ /
         \/   V
""",
        "#40cdb6",
    ),
    "shade": (
        """
       ▄████▄
   ▄████ ▄████▄
  ███▄▄▄███████
 ▄█o█████████▀
██████████████▄
 ▀▀▀████▀██▀ ▀
     ▀█▀
""",
        "#af95ff",
    ),
    "ranch": (
        r"""
         ___
     ___/###\______
  \_/  \__/ #######\
   / o    #########|
  (___,  /#########\'
       \/ | |   | |
          |_|   |_|
""",
        "#cf996e",
    ),
    "terminal": (
        r"""
         .-------.
     .---+   /    +>
    /  \____/ >>>>
   / o      >>>>>>>>
  <______ >>>>>>
        \_>  \_>
""",
        "#70d787",
    ),
    "mini": (
        r"""
     _/^^\_
   /o \_/ >>
  <___  /\>
      \/
""",
        "#f287b7",
    ),
}

_BLOCK_VARIANTS = {"pixel", "stampede", "crest", "shade"}

_BLOCK_WORDMARK = """
    ██
 ▄▄▄██ ██▄██  ▄▄▄▄  ██  ██  ▄▄▄▄
██  ██ ██    ██  ██ ██  ██ ██▄▄██
██  ██ ██    ██  ██ ▀█▄▄█▀ ██
 ▀▀▀▀▀ ▀▀     ▀▀▀▀    ▀▀    ▀▀▀▀▀
""".strip("\n").splitlines()

_WORDMARK = r"""
     _
    | | _ __  ___ __   _____
 / _` || '__|/ _ \\ \ / / _ \
| (_| || |  | (_) |\ V /  __/
 \__,_||_|   \___/  \_/ \___|
""".strip("\n").splitlines()


@dataclass(frozen=True)
class Pose:
    """One timed pose, with offsets measured in half-cell pixels."""

    ms: int = 0
    x: int = 0
    y: int = 0
    blink: bool = False
    tuck: int = 0
    tilt: int = 0
    effect: tuple[tuple[int, int, str], ...] = ()  # column, row, block glyphs
    tint: str = "#ffd166"
    reveal: int = 5


# The final resting pose is shared by all sequences.
_REVEAL = tuple(Pose(45, reveal=i) for i in range(1, 6)) + (Pose(45, blink=True),)
ANIMATIONS = {
    "reveal": _REVEAL,
    "hop": (
        Pose(60, y=1, tuck=1),
        Pose(70, 1, 2, tuck=2, tilt=1),
        Pose(40),
        Pose(40, -1, -1, blink=True),
        Pose(80, -1, -2, blink=True),
        Pose(50, y=-1),
        Pose(50, y=1, tuck=1),
        Pose(100),
        Pose(70, blink=True),
    ),
    "nod": (
        Pose(50, tilt=1),
        Pose(80, tilt=2, blink=True),
        Pose(40, tilt=1),
        Pose(50),
        Pose(50, tilt=1),
        Pose(90, tilt=2, blink=True),
        Pose(40, tilt=1),
    ),
    "shake": (
        Pose(60, -1),
        Pose(40),
        Pose(60, 1, blink=True),
        Pose(40, blink=True),
        Pose(60, -1),
        Pose(40),
        Pose(50, 1),
    ),
    "charge": (
        # Wind up, lower the horns, then drive forward in two strides.
        Pose(60, 1, -1),
        Pose(70, 2),
        Pose(100, 2, 1, tilt=1, tuck=1),
        Pose(50, 1, tilt=2),
        Pose(60, 0, -1, tilt=2),
        Pose(50, -1, tilt=2),
        Pose(60, -1, 1, tilt=1, tuck=1),
        Pose(50, 0, tilt=1),
        Pose(60, -1, -1, tilt=2),
        Pose(90, -1, tilt=2),
        Pose(60, -1, tilt=1, blink=True),
        Pose(50, y=-1),
    ),
    "snort": (
        Pose(60, 1, -1),
        Pose(80, 2, -1),
        Pose(60, 2, blink=True, effect=((2, 5, "▄"),), tint="#c3f4ff"),
        Pose(70, 2, blink=True, effect=((1, 5, "▄▀"), (0, 6, "▄██")), tint="#91e4ff"),
        Pose(80, 2, effect=((0, 5, "▄"), (0, 6, "██▄"), (1, 7, "▀")), tint="#67c9f5"),
        Pose(70, 1, effect=((0, 6, "▀▄"), (0, 7, "▄ ▀")), tint="#52a4d4"),
        Pose(60, effect=((0, 7, "▀"),), tint="#467eaa"),
    ),
    "sparkle": (
        Pose(50, effect=((15, 1, "▀"),)),
        Pose(90, effect=((15, 0, "▄"), (14, 1, "▀█▀"))),
        Pose(70, blink=True, effect=((15, 0, "▀"), (14, 1, "▄  ▄"), (16, 2, "▀"))),
        Pose(50, effect=((3, 1, "▀"),)),
        Pose(90, effect=((3, 0, "▄"), (2, 1, "▀█▀"))),
        Pose(70, effect=((3, 0, "▀"), (1, 1, "▀   ▀"), (3, 2, "▀"))),
    ),
}


def choose_style() -> str | None:
    name = os.getenv("DROVE_LOGO", "block").lower()
    if name == "off":
        return None
    if name == "random":
        return random.choice(tuple(STYLES))
    return name if name in STYLES else "block"


def animation(name: str) -> tuple[Pose, ...]:
    """Choose once per invocation so resizing never restarts the motion."""
    mode = os.getenv("DROVE_LOGO_ANIMATION", "random").lower()
    if mode in ("0", "off", "false"):
        return ()
    if name != "block":
        return _REVEAL
    if mode in ANIMATIONS:
        return ANIMATIONS[mode]
    return random.choice(tuple(ANIMATIONS.values()))


def _block_rows(rows: list[str], pose: Pose) -> list[str]:
    # Two vertical pixels per cell. Reserve one row above the head for the jump.
    glyphs = " ▀▄█"
    grid = [[0] * 18 for _ in range(8)]
    for i, row in enumerate(rows):
        if pose.blink:
            row = row.replace("▄█▀█", "▄███")
        for x, char in enumerate(row[: 3 * pose.reveal]):
            for half in (0, 1):
                if not glyphs.index(char) & (1 << half):
                    continue
                y = 2 * i + half
                # Lower the muzzle for a nod and tuck the beard on landing.
                dy = min(pose.tilt, max(0, (7 - x) // 2))
                dy -= min(pose.tuck, max(0, (y - 8) // 2))
                py = 2 + y + pose.y + dy
                grid[py // 2][1 + x + pose.x] |= 1 << (py % 2)
    return ["".join(glyphs[cell] for cell in row).rstrip() for row in grid]


def logo_frame(name: str, width: int, pose: Pose = Pose()) -> Text:
    """Render a pose without moving the lettering or wrapping the artwork."""
    art, color = STYLES[name]
    rows = art.strip("\n").splitlines()
    size = max(map(len, rows))
    if name == "block":
        rows = _block_rows(rows, pose)
        size = 18
        words = _BLOCK_WORDMARK
    else:
        rows = [row[: size * pose.reveal // 5] for row in rows]
        if name in _BLOCK_VARIANTS:
            rows = [row.replace("o", "█" if pose.blink else "▀") for row in rows]
            words = _BLOCK_WORDMARK
        else:
            if pose.blink:
                rows = [row.replace("o", "-") for row in rows]
            words = _WORDMARK
    if size > width:
        return Text()
    if size + 3 + max(map(len, words)) > width:
        words = []
    height = max(len(rows), len(words))
    result = Text(no_wrap=True)
    for i in range(height):
        if i:
            result.append("\n")
        row = rows[i] if i < len(rows) else ""
        # Effects occupy empty cells, so their tint never replaces the bison.
        line = Text(row, style=f"bold {color}")
        if name == "shade":
            line.stylize("#7454cf", max(0, 15 - 2 * i))
        for x, y, glyphs in pose.effect:
            if y == i:
                line.pad_right(max(0, x + len(glyphs) - len(line)))
                line.plain = line.plain[:x] + glyphs + line.plain[x + len(glyphs) :]
                line.stylize(pose.tint, x, x + len(glyphs))
        result.append_text(line)
        j = i - (height - len(words) + int(name == "block")) // 2
        if 0 <= j < len(words):
            result.append(" " * (size + 3 - len(line)) + words[j], style="bold")
    return result
