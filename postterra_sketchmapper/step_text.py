"""Reads the text of a STEP file (ISO 10303-21, what .ifc files are): its records and their arguments. No Qt, our own
code. Files come from strangers: sizes and depth are bounded, and nothing in them is ever run."""
from __future__ import annotations

import re
import zipfile
from pathlib import Path

import numpy as np

MAX_BYTES = 600_000_000
MAX_DEPTH = 40  # brackets inside brackets


class Ref(int):
    """#12: another record."""

    __slots__ = ()


class Enum(str):
    """.ELEMENT.: one of a list of words."""

    __slots__ = ()


class Typed:
    """IFCLABEL('x'): a value that says what it is."""

    __slots__ = ("name", "value")

    def __init__(self, name, value):
        self.name, self.value = name, value


_TOKEN = re.compile(r"\s*(?:(#\d+)|('(?:[^']|'')*')|(\.\w+\.)|([-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?)|([A-Za-z_]\w*)"
                    r"|([(),$*])|(\"[0-9A-Fa-f]*\"))")
_NUMBER = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
_CODED = re.compile(r"\\X2\\((?:[0-9A-Fa-f]{4})*)\\X0\\|\\X4\\((?:[0-9A-Fa-f]{8})*)\\X0\\|\\X\\([0-9A-Fa-f]{2})|"
                    r"\\S\\(.)|\\P[A-I]\\|(\\\\)")


def plain_text(s: str) -> str:
    """A STEP string's text, with its coded letters put right."""
    if "\\" not in s:
        return s

    def letters(m):
        if m[1] is not None:
            return bytes.fromhex(m[1]).decode("utf-16-be", "replace")
        if m[2] is not None:
            return bytes.fromhex(m[2]).decode("utf-32-be", "replace")
        if m[3] is not None:
            return bytes.fromhex(m[3]).decode("latin-1")
        if m[4] is not None:
            return chr((ord(m[4]) + 128) % 256)
        return "\\" if m[5] else ""

    return _CODED.sub(letters, s)


def parse_arguments(s: str) -> list:
    """The arguments "(a,b,(c,d))" as nested lists: Ref, str, Enum, int, float, Typed, None for $ and *."""
    out: list = []
    stack = [out]
    typed: list = []  # (depth, name) of open IFCLABEL( ... brackets
    name, at, end = None, 0, len(s)
    while at < end:
        m = _TOKEN.match(s, at)
        if m is None:
            if s[at:].strip():
                raise ValueError("unreadable record")
            break
        at = m.end()
        ref, text, enum, number, word, mark, _bits = m.groups()
        if mark == "(":
            new: list = []
            if name is not None:
                typed.append((len(stack), name))
                name = None
            stack.append(new)
            if len(stack) > MAX_DEPTH:
                raise ValueError("brackets too deep")
        elif mark == ")":
            if len(stack) == 1:
                raise ValueError("a bracket too many")
            done = stack.pop()
            if typed and typed[-1][0] == len(stack):
                stack[-1].append(Typed(typed.pop()[1], done[0] if len(done) == 1 else done))
            else:
                stack[-1].append(done)
        elif mark == ",":
            pass
        elif mark is not None:
            stack[-1].append(None)
        elif ref is not None:
            stack[-1].append(Ref(ref[1:]))
        elif text is not None:
            stack[-1].append(plain_text(text[1:-1].replace("''", "'")))
        elif enum is not None:
            stack[-1].append(Enum(enum[1:-1].upper()))
        elif number is not None:
            stack[-1].append(float(number) if any(c in number for c in ".eE") else int(number))
        elif word is not None:
            name = word.upper()
        else:
            stack[-1].append(None)
    if len(stack) != 1:
        raise ValueError("a bracket is missing")
    return out[0] if len(out) == 1 and isinstance(out[0], list) else out


def read_bytes(path) -> bytes:
    """The file's bytes; an .ifczip (a zip with one .ifc in it) is unpacked. ValueError in plain words."""
    path = Path(path)
    big = f"{path.name} is too big to read (more than {MAX_BYTES // 1_000_000:,} MB)."
    if path.stat().st_size > MAX_BYTES:
        raise ValueError(big)
    with open(path, "rb") as f:
        head = f.read(4)
    if head != b"PK\x03\x04":
        return path.read_bytes()
    try:
        with zipfile.ZipFile(path) as z:
            info = next((i for i in z.infolist() if i.filename.lower().endswith(".ifc")), None)
            if info is None:
                raise ValueError(f"There is no .ifc file in {path.name}.")
            if info.file_size > MAX_BYTES:
                raise ValueError(big)
            return z.read(info)
    except (zipfile.BadZipFile, NotImplementedError, RuntimeError, OSError) as e:
        raise ValueError(f"{path.name} is damaged: the .ifc in it could not be unpacked.") from e


class StepFile:
    """The records of a STEP file: ``kind(i)`` and ``args(i)`` of record #i, ``of(name)`` the records of a kind."""

    def __init__(self, data: bytes, name: str = "The file"):
        if b"ISO-10303-21" not in data[:4096]:
            raise ValueError(f"{name} is not an IFC file in text form (it should start with ISO-10303-21).")
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = data.decode("latin-1")
        at = text.find("DATA;")
        self.header = text[:at if at >= 0 else 4096][:20_000]
        if at < 0:
            raise ValueError(f"{name} has no data in it.")
        m = re.search(r"FILE_SCHEMA\s*\(\s*\(\s*'([^']*)'", self.header, re.I)
        self.schema = m[1].upper() if m else ""
        self._text = text
        self._where: dict[int, tuple] = {}  # record -> (start of its "(", end)
        self._kind: dict[int, str] = {}
        self._of: dict[str, list] = {}
        self._args: dict[int, list] = {}
        self.broken = 0  # records that could not be read
        self._scan(at + 5)
        if not self._where:
            raise ValueError(f"{name} has no data in it.")

    _HEAD = re.compile(r"\s*(?:/\*.*?\*/\s*)*#(\d+)\s*=\s*(\w*)\s*(?=\()", re.S)

    def _scan(self, at: int):
        text, find, count = self._text, self._text.find, self._text.count
        n = len(text)
        names: dict[str, str] = {}
        while at < n:
            end = find(";", at)
            if end < 0:
                break
            quotes = count("'", at, end)
            while quotes % 2:  # the ; is inside a text
                q = find("'", end)
                end = find(";", q + 1) if q >= 0 else -1
                if end < 0:
                    self.broken += 1
                    return
                quotes = 1 + quotes + count("'", q + 1, end)
            m = self._HEAD.match(text, at, end)
            if m is not None:
                i, kind = int(m[1]), m[2].upper()
                kind = names.setdefault(kind, kind)
                self._where[i] = (m.end(), end)
                self._kind[i] = kind
                self._of.setdefault(kind, []).append(i)
            elif text.startswith("ENDSEC", at + len(text[at:at + 64]) - len(text[at:at + 64].lstrip())):
                break
            elif text[at:end].strip():
                self.broken += 1
            at = end + 1

    def __contains__(self, i) -> bool:
        return i in self._where

    def kind(self, i) -> str:
        return self._kind.get(i, "")

    def of(self, *names) -> list:
        return [i for n in names for i in self._of.get(n, ())]

    def kinds(self) -> list:
        return list(self._of)

    def raw(self, i) -> str:
        a, b = self._where[i]
        return self._text[a:b]

    def args(self, i) -> list:
        """The arguments of record #i ([] when it is missing or can't be read)."""
        got = self._args.get(i)
        if got is None:
            if i not in self._where:
                return []
            try:
                got = parse_arguments(self.raw(i))
            except ValueError:
                self.broken += 1
                got = []
            if len(self._args) > 2_000_000:
                self._args.clear()
            self._args[i] = got
        return got

    def get(self, i, k, default=None):
        """Argument *k* of record #i, or *default*."""
        a = self.args(i) if isinstance(i, Ref) else []
        return a[k] if k < len(a) and a[k] is not None else default

    def refs(self, i, k: int) -> list:
        """The records argument *k* of record #i lists ([] when it is something else)."""
        a = self.get(i, k)
        return [x for x in a if isinstance(x, Ref)] if isinstance(a, list) else []

    def argument(self, i, k: int) -> str:
        """The text of argument *k* of record #i, "" when it isn't there."""
        if i not in self._where:
            return ""
        raw = self.raw(i)
        depth = seen = 0
        start = 1 if k == 0 else None
        for m in re.finditer(r"[(),]|'(?:[^']|'')*'", raw):
            c = m[0]
            if c == "(":
                depth += 1
            elif c == ")":
                depth -= 1
                if depth == 0:
                    return raw[start:m.start()].strip() if start is not None else ""
            elif c == "," and depth == 1:
                seen += 1
                if seen == k:
                    start = m.end()
                elif seen == k + 1:
                    return raw[start:m.start()].strip()
        return ""

    def numbers(self, i, k: int, width: int) -> np.ndarray:
        """All the numbers of argument *k* of record #i as rows of *width* (lists of points or of triangles: read
        straight from the text, as these can be millions of numbers long)."""
        found = np.array(_NUMBER.findall(self.argument(i, k)), float)
        return found[:len(found) // width * width].reshape(-1, width)
