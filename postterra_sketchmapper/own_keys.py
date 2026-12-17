"""Your own shortcut keys: which key runs which menu command, for this user.

* :func:`clean_keys`: a key written any way ("ctrl + shift+a", "Delete") as the app writes it ("Ctrl+Shift+A", "Del").
* :class:`KeyBook`: the commands with the keys they come with and the user's changes on top; only the changes are kept,
  so a new version's new keys still arrive. One key never ends up on two commands: then it would work for neither.
* :func:`read_shortcut_file`: the (command, key) pairs in a preferences file exported by SketchUp, or in a list written
  by this app; :func:`match_commands` finds our commands for them by name.

Files are only ever read as data. No Qt here.
"""
from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

KIND = "postterra-sketchmapper-keys"
MAX_FILE = 8 * 1024 * 1024
MAX_PAIRS = 5000
MODS = ("Ctrl", "Alt", "Shift", "Meta")
_MOD_NAMES = {"ctrl": "Ctrl", "control": "Ctrl", "ctl": "Ctrl", "strg": "Ctrl", "cmd": "Ctrl", "command": "Ctrl",
              "shift": "Shift", "alt": "Alt", "option": "Alt", "opt": "Alt", "meta": "Meta", "win": "Meta"}
_KEY_NAMES = {"del": "Del", "delete": "Del", "ins": "Ins", "insert": "Ins", "home": "Home", "end": "End",
              "pgup": "PgUp", "pageup": "PgUp", "page up": "PgUp", "prior": "PgUp", "pgdown": "PgDown",
              "pgdn": "PgDown", "pagedown": "PgDown", "page down": "PgDown", "next": "PgDown",
              "backspace": "Backspace", "back": "Backspace", "space": "Space", "spacebar": "Space", "tab": "Tab",
              "esc": "Esc", "escape": "Esc", "return": "Return", "enter": "Enter", "left": "Left", "right": "Right",
              "up": "Up", "down": "Down", "left arrow": "Left", "right arrow": "Right", "up arrow": "Up",
              "down arrow": "Down", "plus": "+", "minus": "-", "comma": ",", "period": ".", "slash": "/"}
_FIXED = {"Esc": "stops what you are doing", "Return": "finishes a shape", "Enter": "finishes a shape",
          "Tab": "moves between boxes", "Left": "locks a direction", "Right": "locks a direction",
          "Up": "locks a direction", "Down": "locks a direction", "Space": "goes back to the Select tool"}
_TYPED = set("0123456789@-.,<+/*=")  # these start a typed value on the command line


class KeysError(ValueError):
    """A key or a file cannot be used; the text says why."""


# ------------------------------------------------------------------ one key
def clean_keys(text) -> str:
    """The key as the app writes it; "" for none. Raises KeysError when it is no key."""
    text = " ".join(str(text or "").split())
    if not text:
        return ""
    if text.endswith("+") and (len(text) == 1 or text[:-1].rstrip().endswith("+") or text[-2] == " "):
        parts = [p for p in text[:-1].rstrip().rstrip("+").split("+")] + ["+"]
    else:
        parts = text.split("+")
    parts = [p.strip() for p in parts if p.strip()]
    mods, keys = set(), []
    for p in parts:
        if p.lower() in _MOD_NAMES:
            mods.add(_MOD_NAMES[p.lower()])
        else:
            keys.append(p)
    if len(keys) != 1:
        raise KeysError(f"“{text}” is not a key: write one key, with Ctrl, Alt or Shift before it if you like.")
    k = keys[0]
    low = k.lower()
    if low in _KEY_NAMES:
        k = _KEY_NAMES[low]
    elif re.fullmatch(r"f([1-9]|[12]\d|3[0-5])", low):
        k = k.upper()
    elif len(k) == 1 and k.isprintable():
        k = k.upper()
    else:
        raise KeysError(f"“{text}” is not a key this app knows.")
    return "+".join([m for m in MODS if m in mods] + [k])


def is_keys(text) -> bool:
    try:
        return bool(clean_keys(text)) and len(str(text)) <= 40
    except KeysError:
        return False


def why_not(key: str) -> str:
    """Why a (clean) key cannot be given to a command; "" when it can."""
    *mods, last = [m for m in key.split("+") if m] if not key.endswith("+") else [*key[:-1].strip("+").split("+"), "+"]
    mods = [m for m in mods if m]
    if last in _FIXED and not set(mods) - {"Shift"}:
        return f"{key} {_FIXED[last]}, so it cannot be given to a command."
    if last in _TYPED and not set(mods) - {"Shift"}:
        return f"{key} starts a typed value (a size or a place), so it cannot be given to a command. Add Ctrl or Alt."
    return ""


# ------------------------------------------------------------------ the commands
def plain_name(text: str) -> str:
    """A menu text without its & marks, the dots at its end and a remark in brackets."""
    text = str(text).replace("&&", "\0").replace("&", "").replace("\0", "&")
    text = re.sub(r"\s*\([^()]*\)\s*$", "", text.strip())
    return re.sub(r"\s*(…|\.\.\.)\s*$", "", text).strip()


def command_id(path) -> str:
    return " > ".join(plain_name(p).lower() for p in path)


@dataclass
class Command:
    """One menu command: its id, its name, the menu it is in, and the keys it comes with."""

    id: str
    name: str
    where: str
    default: list = field(default_factory=list)


class KeyBook:
    def __init__(self, commands, saved: str = ""):
        self.commands: dict[str, Command] = {}
        for c in commands:
            key, n = c.id, 2
            while c.id in self.commands:
                c.id = f"{key} #{n}"
                n += 1
            self.commands[c.id] = c
        self.own: dict[str, list[str]] = {}  # what the user changed; also for commands this version doesn't have
        self.load(saved)

    # ---- keeping
    def text(self) -> str:
        return json.dumps(self.own, ensure_ascii=False)

    def load(self, text: str) -> None:
        try:
            raw = json.loads(text or "{}")
        except ValueError:
            raw = {}
        self.own = {}
        for cid, keys in raw.items() if isinstance(raw, dict) else ():
            good = []
            for k in keys if isinstance(keys, list) else ():
                try:
                    k = clean_keys(k)
                except KeysError:
                    continue
                if k and k not in good and not why_not(k):
                    good.append(k)
            if isinstance(keys, list) and (good or not keys):
                self.own[str(cid)] = good

    # ---- asking
    def keys(self, cid: str) -> list[str]:
        """The keys that run a command now. A key the user gave to a command is that command's only: another one that
        comes with the same key (say after an update) goes without it."""
        if cid in self.own:
            return list(self.own[cid])
        given = {k for i, ks in self.own.items() if i in self.commands for k in ks}
        return [k for k in self.commands[cid].default if k not in given]

    def taken(self, key: str, but: str = "") -> list[str]:
        return [c for c in self.commands if c != but and key in self.keys(c)]

    def clashes(self) -> dict[str, list[str]]:
        """Keys that are on more than one command, so work for none of them."""
        at: dict[str, list[str]] = {}
        for c in self.commands:
            for k in self.keys(c):
                at.setdefault(k, []).append(c)
        return {k: v for k, v in at.items() if len(v) > 1}

    def changed(self, cid: str) -> bool:
        return self.keys(cid) != self.commands[cid].default

    # ---- changing
    def _put(self, cid: str, keys: list[str]) -> None:
        if keys == self.commands[cid].default:
            self.own.pop(cid, None)
        else:
            self.own[cid] = keys

    def give(self, cid: str, key: str, take: bool = False) -> list[str]:
        """Run *cid* with *key* from now on. A key in use: KeysError, or with *take* the other commands lose it (their
        ids are returned)."""
        if cid not in self.commands:
            raise KeysError("That command is not in the menus.")
        key = clean_keys(key)
        if not key:
            raise KeysError("Press a key first.")
        no = why_not(key)
        if no:
            raise KeysError(no)
        losers = self.taken(key, cid)
        if losers and not take:
            names = " and ".join(f"“{self.commands[c].name}”" for c in losers)
            raise KeysError(f"{key} already runs {names}.")
        for c in losers:
            self._put(c, [k for k in self.keys(c) if k != key])
        self._put(cid, [key])
        return losers

    def clear(self, cid: str) -> None:
        self._put(cid, [])

    def reset(self, cid: str) -> list[str]:
        """Back to the keys the command came with; returns the ones another command has been given meanwhile."""
        self.own.pop(cid, None)
        return [k for k in self.commands[cid].default if k not in self.keys(cid)]

    def reset_all(self) -> None:
        self.own = {}

    # ---- our own files
    def export_text(self) -> str:
        rows = [{"command": c.id, "keys": self.keys(c.id)} for c in self.commands.values()
                if self.keys(c.id) or c.default]
        return json.dumps({"kind": KIND, "version": 1, "shortcuts": rows}, ensure_ascii=False, indent=1) + "\n"


# ------------------------------------------------------------------ files
_CMD_FIELDS = ("command", "path", "menu", "name", "title", "action", "label", "description", "id")
_KEY_FIELDS = ("shortcut", "keys", "accelerator", "keystroke", "hotkey", "key", "binding", "value")


def _text(data: bytes) -> str:
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16", "replace")
    if data[:400].count(b"\0") > 40:
        return data.decode("utf-16-le", "replace")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1252", "replace")


def _record(d: dict):
    """(command, [keys]) of one entry written with named fields, or None."""
    low = {str(k).lower(): v for k, v in d.items()}
    name = next((low[f] for f in _CMD_FIELDS if isinstance(low.get(f), str) and low[f].strip()), None)
    raw = next((low[f] for f in _KEY_FIELDS if f in low and low[f] not in (None, "", [])), None)
    if name is None or raw is None:
        return None
    if isinstance(raw, int) and not isinstance(raw, bool):
        raw = chr(raw) if 32 < raw < 127 else ""
    keys = [raw] if isinstance(raw, str) else [k for k in raw if isinstance(k, str)] if isinstance(raw, list) else []
    mods = low.get("modifiers") or low.get("modifier") or []
    mods = re.split(r"[+, ]+", mods) if isinstance(mods, str) else [m for m in mods if isinstance(m, str)] \
        if isinstance(mods, list) else []
    mods += [m for m in ("ctrl", "control", "shift", "alt") if low.get(m) in (True, 1, "1", "true")]
    front = "".join(f"{m}+" for m in mods if m.lower() in _MOD_NAMES)
    keys = [front + k for k in keys if is_keys(front + k)]
    return (name, keys) if keys else None


def _pair(a, b):
    """(command, keys) from two texts, one of them the key."""
    a, b = str(a).strip(), str(b).strip()
    if is_keys(b) and len(a) > 1 and not ("+" in a and is_keys(a)):
        return a, [b]
    if is_keys(a) and len(b) > 1:
        return b, [a]
    return None


def _walk(node, out, depth=0):
    if depth > 40 or len(out) >= MAX_PAIRS:
        return
    if isinstance(node, dict):
        rec = _record(node)
        if rec:
            out.append(rec)
            return
        for k, v in node.items():
            if isinstance(v, str):
                pair = _pair(k, v) if "\t" not in v else None
                if pair:
                    out.append(pair)
                else:
                    _walk(v, out, depth + 1)
            elif isinstance(v, list) and v and all(isinstance(x, str) and is_keys(x) for x in v) and len(str(k)) > 1:
                out.append((str(k), list(v)))
            else:
                _walk(v, out, depth + 1)
    elif isinstance(node, list):
        if len(node) == 2 and all(isinstance(x, str) for x in node) and "\t" not in "".join(node):
            pair = _pair(*node)
            if pair:
                out.append(pair)
                return
        for v in node:
            _walk(v, out, depth + 1)
    elif isinstance(node, str) and len(node) < 2_000_000:
        for line in node.splitlines():
            bits = [b.strip().strip('"') for b in re.split(r"\t+|\s*=\s*|\s*;\s*|\s{3,}", line.strip(), maxsplit=1)]
            if len(bits) == 2 and all(bits) and len(line) < 400:
                pair = _pair(*bits)
                if pair:
                    out.append(pair)
            if len(out) >= MAX_PAIRS:
                return


def read_shortcut_file(data: bytes) -> list[tuple[str, list[str]]]:
    """The (command, its keys) in a file: one of ours, or SketchUp's exported preferences (JSON, XML or plain lines
    like "Ctrl+A<tab>Edit/Select All"). Keys come out as the app writes them."""
    if len(data) > MAX_FILE:
        raise KeysError("That file is too big to be a list of shortcut keys.")
    text = _text(bytes(data)).strip()
    if not text:
        raise KeysError("That file is empty.")
    found: list = []
    if text[0] in "{[":
        try:
            node = json.loads(text)
        except (ValueError, RecursionError):
            node = None
        if node is not None:
            _walk(node, found)
    elif text[0] == "<":
        if "<!DOCTYPE" in text or "<!ENTITY" in text:
            raise KeysError("That file is not a list of shortcut keys.")
        try:
            for el in ET.fromstring(text.encode("utf-8")).iter():
                rec = _record(dict(el.attrib))
                if rec is None and el.text and el.attrib:
                    rec = next((p for p in (_pair(v, el.text) for v in el.attrib.values()) if p), None)
                if rec:
                    found.append(rec)
        except (ET.ParseError, ValueError):
            pass
    if not found:
        _walk(text, found)
    out, seen = [], set()
    for name, keys in found:
        keys = list(dict.fromkeys(clean_keys(k) for k in keys))
        if (name, tuple(keys)) not in seen:
            seen.add((name, tuple(keys)))
            out.append((name, keys))
    if not out:
        raise KeysError("No shortcut keys were found in that file. In SketchUp: Window > Preferences > Shortcuts > "
                        "Export, then pick the file it wrote.")
    return out


# their command's name -> ours, where a command goes by another name (or the same name means something else)
_ALIASES = {
    "tape measure": "measure", "paint bucket": "paint", "erase": "eraser", "dimensions": "dimension",
    "polygon": "equal-sided polygon", "shapes/polygon": "equal-sided polygon", "lines/line": "line",
    "lines/freehand": "freehand", "section plane": "section", "follow me": "your own shape and path",
    "axes": "axes", "new": "new model", "open": "open project", "save": "save project", "import": "import 3d model",
    "3d model": "export 3d model", "unhide/last": "unhide last", "unhide/all": "unhide all", "last": "unhide last",
    "play": "play / pause walkthrough", "xray": "x-ray", "x-ray": "x-ray", "hidden geometry": "hidden objects",
    "shaded with textures": "shaded with textures", "top view": "top", "front view": "front", "left view": "left",
    "right view": "right", "back view": "back", "bottom view": "bottom", "isometric": "iso", "group": "make group",
    "component": "make component", "close group/component": "close group / component",
    "push/pull": "push/pull", "perspective": "perspective", "entity info": "entity info", "text": "text",
    "deselect all": "select none", "lasso select": "lasso", "2d polygon": "equal-sided polygon",
}
_ELSEWHERE = ("window", "default tray", "panel tray", "extensions")  # taken only when nothing nearer fits


def _tails(path: str):
    bits = [plain_name(b).lower() for b in re.split(r"\s*(?:/|\\|>|›|→)\s*", path) if b.strip()]
    return ["/".join(bits[i:]) for i in range(len(bits))]


def match_commands(pairs, commands):
    """*pairs* from :func:`read_shortcut_file` against our *commands*: ([(their name, key list, our id)],
    [(their name, key list, why)])."""
    commands = list(commands)
    by_id = {c.id: c for c in commands}
    by_name: dict[str, list[Command]] = {}
    for c in commands:
        by_name.setdefault(re.sub(r"\s*/\s*", "/", plain_name(c.name).lower()), []).append(c)
    good, bad, used = [], [], {}
    for name, keys in pairs:
        cid = name if name in by_id else None
        tails = _tails(name)
        if cid is None:
            words = set(re.findall(r"\w+", name.lower()))
            for tail in tails:
                want = re.sub(r"\s*/\s*", "/", _ALIASES.get(tail, tail))
                want = want if want in by_name else re.sub(r"\s+tool$", "", want)
                if want in by_name:
                    def far(c):
                        here = c.where.lower()
                        return (any(p in here for p in _ELSEWHERE) and not any(p in name.lower() for p in _ELSEWHERE),
                                -len(words & set(re.findall(r"\w+", here))))

                    cid = min(by_name[want], key=far).id
                    break
        fit = [k for k in keys if not why_not(k) or (cid is not None and k in by_id[cid].default)]
        if cid is None:
            bad.append((name, keys, "no command with that name here"))
        elif not fit:
            bad.append((name, keys, "this app needs that key itself"))
        elif cid in used and used[cid] != name:
            bad.append((name, keys, f"the same command here as “{used[cid]}”"))
        else:
            used[cid] = name
            good.append((name, fit, cid))
    return good, bad


def take_in(book: KeyBook, good) -> list[tuple[str, str]]:
    """Give the matched keys to their commands; a key others had is taken from them. Returns (command name, key) for
    what others lost. When a file has one key twice, the first command keeps it."""
    lost, given = [], set()
    for _name, keys, cid in good:
        keys = [k for k in keys if k not in given]
        if not keys:
            continue
        for k in keys:
            for c in book.taken(k, cid):
                book._put(c, [x for x in book.keys(c) if x != k])
                lost.append((c, k))
            given.add(k)
        book._put(cid, keys)
    return [(book.commands[c].name, k) for c, k in lost if not book.keys(c)]
