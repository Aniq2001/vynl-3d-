"""Command scripts: typed commands, menu commands and selections as plain text, one a line, to be played back.

::

    # anything after a # at the start of a line is a remark
    set: new height = 6
    rectangle ; 0,0 ; @10,8
    pick new building 1
    height ; 9.5
    menu: View > Ground and grid = off

A command is written as on the command line, its values after semicolons (a plain "rectangle 0,0 @10,8" works too). The
word *enter* stands for Enter pressed on an empty line. *new building 1* is the first building this script made.

A script is only ever read as data by :func:`parse_script`; the window carries the lines out (ui/script_parts.py). Lines
that would touch files or the internet are marked (:attr:`Line.outside`) and refused unless the user allows them. No Qt.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

MAX_LINES = 5000
MAX_TEXT = 2_000_000
ENTER = "enter"

# typed commands that open, save or fetch something: refused unless allowed
OUTSIDE = {"open", "save", "saveas", "export", "import", "new", "locate", "toggleterrain", "maptex", "maproofs",
           "importimg", "placeimg", "tiffstudio", "photoshop", "facade", "ornament",
           "ifc", "fbx", "webpage", "sectioncut", "svgin", "sheetprint", "scanadd", "scans",
           "ifcin", "usdz", "materialsave", "materialload", "bigpicture", "linedrawing", "matchphoto",
           "planwalls", "dxffaces", "exportselection", "skpgroups", "skpout", "versions", "livefile", "savecomponent",
           "reloadcomponent"}
OUTSIDE_MENUS = ("file", "map", "3d warehouse")
NEVER = {"script", "recordscript", "playscript", "mykeys", "escanim", "escalatoranim"}
NEVER_MENUS = ("community", "help", "tools > command scripts", "extensions > developer", "extensions > install extension",
               "extensions > extension manager", "file > quit")
# commands that are nothing without something to change: when the design is as it was, the line did not work
MUST_CHANGE = {"move", "copy", "rotate", "tilt", "scale", "mirror", "array", "offset", "erase", "explode", "union",
               "subtract", "intersect", "trim", "split", "shell", "block", "around", "stretch", "group", "component",
               "dormer", "cupola", "multitier"}


class ScriptError(ValueError):
    """A script cannot be read or played; *line* is the number of the line it is about (0: the whole file)."""

    def __init__(self, text: str, line: int = 0):
        super().__init__(text)
        self.line = line

    def told(self) -> str:
        return f"Line {self.line}: {self}" if self.line else str(self)


@dataclass
class Line:
    number: int
    kind: str  # "command", "menu", "pick" or "set"
    text: str  # as written
    name: str = ""  # the command's first word, the menu path, the setting's name
    values: list = field(default_factory=list)
    rest: str = ""  # a command's values as they were written without semicolons
    state: bool | None = None  # menu: on / off
    picks: list = field(default_factory=list)  # ("building" | "model", number, made by this script?)
    everything: bool = False  # pick all
    outside: bool = False  # touches files or the internet


# ------------------------------------------------------------------ reading
def _split(text: str, number: int) -> list[str]:
    """The parts between semicolons; a part in "double quotes" may hold semicolons ("" in it is one ")."""
    parts, buf, i, quoted, was = [], [], 0, False, False
    while i < len(text):
        c = text[i]
        if quoted:
            if c == '"' and text[i + 1:i + 2] == '"':
                buf.append('"')
                i += 1
            elif c == '"':
                quoted = False
            else:
                buf.append(c)
        elif c == '"' and not "".join(buf).strip():
            buf, quoted, was = [], True, True
        elif c == ";":
            parts.append("".join(buf) if was else "".join(buf).strip())
            buf, was = [], False
        elif not (was and c.isspace()):
            buf.append(c)
        i += 1
    if quoted:
        raise ScriptError('A " is opened and never closed.', number)
    parts.append("".join(buf) if was else "".join(buf).strip())
    return parts


def _state(text: str, number: int) -> bool:
    low = text.strip().lower()
    if low in ("on", "yes", "1"):
        return True
    if low in ("off", "no", "0"):
        return False
    raise ScriptError(f"After the = there must be on or off, not “{text.strip()}”.", number)


def menu_key(path) -> str:
    """A menu path the way it is compared: lower case, without dots, marks and remarks in brackets."""
    from .own_keys import command_id

    return command_id([p for p in str(path).split(">") if p.strip()])


def _pick(body: str, line: Line) -> None:
    words = body.lower().replace(",", " ").split()
    if words == ["all"]:
        line.everything = True
        return
    if words == ["none"]:
        return
    kind, new = None, False
    for w in words:
        if w == "new":
            kind, new = None, True
        elif w in ("building", "buildings", "model", "models"):
            if kind is not None:
                new = False
            kind = w.rstrip("s")
        elif w.isdigit() and kind is not None and len(w) < 10:
            line.picks.append((kind, int(w), new))
        else:
            raise ScriptError("Write what to pick like: pick building 2 3 model 1 (or pick all, pick none, "
                              "pick new building 1).", line.number)
    if not line.picks:
        raise ScriptError("This line picks nothing. For that, write: pick none", line.number)


def parse_script(text: str) -> list[Line]:
    """The lines to carry out. Raises ScriptError naming the first line that makes no sense."""
    if len(text) > MAX_TEXT:
        raise ScriptError("That file is too long to be a command script.")
    if "\0" in text:
        raise ScriptError("That is not a text file.")
    out = []
    for number, raw in enumerate(text.lstrip("﻿").splitlines(), 1):
        row = raw.strip()
        if not row or row.startswith("#"):
            continue
        if len(out) >= MAX_LINES:
            raise ScriptError(f"A script can have at most {MAX_LINES} commands.", number)
        low = row.lower()
        if low.startswith("menu:"):
            body = row[5:].strip()
            m = re.match(r"(.*\S)\s*=\s*(\S+)\s*\Z", body)
            line = Line(number, "menu", row, name=menu_key(m.group(1) if m else body),
                        state=_state(m.group(2), number) if m else None)
            if not line.name:
                raise ScriptError("Write the menu command's place, like: menu: View > Ground and grid = off", number)
            line.outside = line.name.split(" > ")[0] in OUTSIDE_MENUS
            if any(line.name == n or line.name.startswith(n + " >") for n in NEVER_MENUS):
                raise ScriptError("That menu command cannot be used in a script.", number)
        elif low.startswith("set:"):
            m = re.match(r"set:\s*(.*?)\s*=\s*(.+)\Z", row, re.I)
            if not m:
                raise ScriptError("Write a setting like: set: new height = 6", number)
            line = Line(number, "set", row, name=m.group(1).lower(), values=[m.group(2).strip()])
        elif low == "pick" or low.startswith("pick "):
            line = Line(number, "pick", row)
            _pick(row[4:], line)
        else:
            head, *values = _split(row, number)
            first, _sp, rest = head.partition(" ")
            line = Line(number, "command", row, name=first.lower(), rest=rest.strip(),
                        values=(rest.split() if rest.strip() else []) + values)
            if not re.fullmatch(r"[a-z0-9?][\w.-]*", line.name):
                raise ScriptError(f"“{first}” is not a command.", number)
            if values and rest.strip():
                raise ScriptError("Put a ; between the command and its first value too.", number)
            if line.name in NEVER:
                raise ScriptError(f"{first.upper()} cannot be used in a script.", number)
            line.outside = line.name in OUTSIDE
        out.append(line)
    return out


# ------------------------------------------------------------------ writing
def number_text(v) -> str:
    text = f"{float(v):.4f}".rstrip("0").rstrip(".")
    return "0" if text in ("-0", "") else text


def point_text(p, last=None, ground: float = 0.0) -> str:
    """A point as it is typed: "x,y" (with z off the ground "x,y,z"), or "@dx,dy" from the *last* one."""
    p = [float(c) for c in p]
    if last is None:
        z = p[2] if len(p) > 2 else ground
        return ",".join(number_text(c) for c in (p[:2] if abs(z - ground) < 1e-4 else [*p[:2], z]))
    z0 = float(last[2]) if len(last) > 2 else ground
    d = [p[0] - float(last[0]), p[1] - float(last[1]), (p[2] if len(p) > 2 else z0) - z0]
    return "@" + ",".join(number_text(c) for c in (d[:2] if abs(d[2]) < 1e-4 else d))


def value_text(text: str) -> str:
    text = " ".join(str(text).split("\n"))
    if not text.strip():
        return ENTER
    if ";" in text or text.startswith('"') or text != text.strip() or text.lower() == ENTER:
        return '"' + text.replace('"', '""') + '"'
    return text


def command_line(name: str, values=()) -> str:
    return " ; ".join([name, *(value_text(v) for v in values)])


def menu_line(path, state: bool | None = None) -> str:
    from .own_keys import plain_name

    return "menu: " + " > ".join(plain_name(p) for p in path) + ("" if state is None else f" = {'on' if state else 'off'}")


def shape_line(points) -> str:
    """The Rectangle or Polygon command that draws an outline again."""
    pts = [tuple(float(c) for c in p[:2]) for p in points]
    if len(pts) > 1 and math.dist(pts[0], pts[-1]) < 1e-9:
        pts = pts[:-1]
    xs, ys = {round(p[0], 6) for p in pts}, {round(p[1], 6) for p in pts}
    if len(pts) == 4 and len(xs) == len(ys) == 2 and all(
            (abs(a[0] - b[0]) < 1e-6) != (abs(a[1] - b[1]) < 1e-6) for a, b in zip(pts, pts[1:] + pts[:1])):
        a, c = min(pts), max(pts)
        return command_line("rectangle", [point_text(a), point_text(c, a)])
    # every corner from the one before as it was written, so that rounding never adds up along a long outline
    out, at = [point_text(pts[0])], [float(c) for c in point_text(pts[0]).split(",")[:2]]
    for p in pts[1:]:
        step = point_text(p, at)
        out.append(step)
        dx, dy = (float(c) for c in step[1:].split(",")[:2])
        at = [at[0] + dx, at[1] + dy]
    return command_line("polygon", out)


def pick_line(buildings, models, made=()) -> str:
    """The line that selects these; *made*: ("building" | "model", id) of what the script made, in order."""
    made = list(made)
    nth = {}
    for kind in ("building", "model"):
        nth.update({m: i + 1 for i, m in enumerate([m for m in made if m[0] == kind])})
    words = []
    for kind, ids in (("building", sorted(buildings)), ("model", sorted(models))):
        old = [i for i in ids if (kind, i) not in nth]
        new = sorted(nth[(kind, i)] for i in ids if (kind, i) in nth)
        if old:
            words += [kind, *map(str, old)]
        if new:
            words += ["new", kind, *map(str, new)]
    return "pick " + (" ".join(words) or "none")


HEADER = ("# PostTerra SketchMapper command script",
          "# One command a line; a line that starts with # is a remark. Play it from Tools > Command scripts.")


def script_text(lines) -> str:
    return "\n".join([*HEADER, "", *lines]) + "\n"


def read_script_file(path) -> str:
    """A script file's text."""
    from pathlib import Path

    path = Path(path)
    try:
        if path.stat().st_size > MAX_TEXT:
            raise ScriptError("That file is too long to be a command script.")
        data = path.read_bytes()
    except OSError as e:
        raise ScriptError(f"Could not read {path.name}: {e.strerror or e}.") from e
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16", "replace")
    if b"\0" in data:
        raise ScriptError("That is not a text file.")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1252", "replace")
