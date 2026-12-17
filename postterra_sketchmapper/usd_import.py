"""Reads USD scenes written as text (.usda, and .usdz with a .usda in it). Our own reader, no USD package, no Qt.

Meshes, boxes, balls, cylinders and cones at their place, the colour or the picture of their material, and parts that
refer to another part of the same file. The unit and which way is up are in the file. The binary kind (USDC) is
refused in plain words; references to other files, instancers and curves are counted and left out."""
from __future__ import annotations

import re
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath

import numpy as np

from . import polygon_mesh as pm
from .other_models import Gather, NotReadable, colour_of, decode_picture, picture_beside, split_corners

MAX_BYTES = 800_000_000
MAX_DEPTH = 100
MAX_PRIMS = 500_000
BINARY = ("it is a binary USD file (USDC), which can't be read here: in the program it comes from, save it as text "
          "(.usda), or as glTF (.glb) or FBX")


class Asset(str):
    """@texture.png@: the name of a file."""


class PathTo(str):
    """</World/Wall>: a place in the scene."""


class Prim:
    __slots__ = ("name", "kind", "how", "attrs", "meta", "kids", "parent")

    def __init__(self, name, kind, how, parent):
        self.name, self.kind, self.how, self.parent = name, kind, how, parent
        self.attrs, self.meta, self.kids = {}, {}, []

    def get(self, name, default=None):
        v = self.attrs.get(name)
        return default if v is None else v

    def child(self, name):
        return next((k for k in self.kids if k.name == name), None)


# =========================================================================== the text
_SPACE = re.compile(r"(?:[\s;]+|#[^\n]*|/\*.*?\*/)*", re.S)
_VALUE = re.compile(r'(?P<s>"""(?:[^\\]|\\.)*?"""|\'\'\'(?:[^\\]|\\.)*?\'\'\'|"(?:[^"\\\n]|\\.)*"|\'(?:[^\'\\\n]|\\.)*\')'
                    r'|(?P<a>@@@.*?@@@|@[^@\n]*@)|(?P<p><[^>\n]*>)|(?P<n>[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)'
                    r'|(?P<w>[-+]?[A-Za-z_][\w:]*)', re.S)
_NAME = re.compile(r"[A-Za-z_][\w:.\[\]]*")
_PLAIN_LIST = re.compile(r"[\s\d.,()eE+\-\[]*\]")  # a list of numbers (and of groups of numbers)
_BLANK = str.maketrans("(),[]", "     ")


class _Text:
    def __init__(self, text: str):
        self.t, self.at, self.prims = text, 0, 0
        self.root = Prim("", "", "def", None)

    def bad(self, why="its text can't be read"):
        line = self.t.count("\n", 0, self.at) + 1
        return NotReadable(f"it is damaged: {why} (line {line:,})")

    def skip(self) -> str:
        self.at = _SPACE.match(self.t, self.at).end()
        return self.t[self.at:self.at + 1]

    def word(self) -> str:
        self.skip()
        m = _NAME.match(self.t, self.at)
        if m is None:
            raise self.bad()
        self.at = m.end()
        return m[0]

    def take(self, c: str) -> None:
        if self.skip() != c:
            raise self.bad(f'a "{c}" is missing')
        self.at += 1

    def value(self, level: int = 0):
        """A value: number, text, (group), [list], {dictionary}, @file@, </path>; None for the word None."""
        c = self.skip()
        if level > MAX_DEPTH:
            raise self.bad("brackets too deep")
        if c == "[":
            m = _PLAIN_LIST.match(self.t, self.at)
            if m is not None and self.t.count("[", self.at, m.end()) == 1:
                body = self.t[self.at:m.end()]
                a, b = body.find("("), body.find(")")
                width = body.count(",", a, b) + 1 if 0 <= a < b and body.find("(", a + 1, b) < 0 else 1
                try:
                    v = np.array(body.translate(_BLANK).split(), float)
                except ValueError as e:
                    raise self.bad("a list of numbers is wrong") from e
                self.at = m.end()
                if width > 1 and len(v) % width == 0 and "((" not in body.replace(" ", ""):
                    return v.reshape(-1, width)
                return v
        if c in "([":
            close, out = {"(": ")", "[": "]"}[c], []
            self.at += 1
            while self.skip() != close:
                if not self.t[self.at:self.at + 1]:
                    raise self.bad("it is cut short")
                out.append(self.value(level + 1))
                if self.skip() == ",":
                    self.at += 1
            self.at += 1
            return out
        if c == "{":
            return self.dictionary(level)
        m = _VALUE.match(self.t, self.at)
        if m is None:
            raise self.bad() if c else self.bad("it is cut short")
        self.at = m.end()
        kind, s = m.lastgroup, m[0]
        if kind == "s":
            s = s[3:-3] if s[:3] in ('"""', "'''") else s[1:-1]
            return re.sub(r"\\(.)", lambda k: {"n": "\n", "t": "\t"}.get(k[1], k[1]), s, flags=re.S)
        if kind == "a":
            got = Asset(s[3:-3] if s.startswith("@@@") else s[1:-1])
            if self.skip() == "<":  # @file@</path>: both, the file says enough
                self.value(level + 1)
            return got
        if kind == "p":
            return PathTo(s[1:-1])
        if kind == "n":
            return float(s) if any(x in s for x in ".eE") else int(s)
        return None if s == "None" else {"true": True, "false": False, "inf": np.inf, "-inf": -np.inf}.get(s, s)

    def dictionary(self, level: int) -> dict:
        """{ type name = value ... } or { 0: value, ... } (values at times)."""
        self.take("{")
        out = {}
        while self.skip() != "}":
            if not self.t[self.at:self.at + 1]:
                raise self.bad("it is cut short")
            m = re.compile(r"""([-+]?[\d.]+(?:[eE][-+]?\d+)?)\s*:""").match(self.t, self.at)
            if m is not None:
                self.at = m.end()
                out[float(m[1])] = self.value(level + 1)
            else:
                key = ""
                while self.skip() != "=":
                    if self.t[self.at] in "\"'":
                        key = self.value(level + 1)
                    else:
                        key = self.word()
                self.at += 1
                out[key] = self.value(level + 1)
            if self.skip() == ",":
                self.at += 1
        self.at += 1
        return out

    def metadata(self) -> dict:
        """( key = value ... ) after a name."""
        self.take("(")
        out = {}
        while self.skip() != ")":
            c = self.t[self.at:self.at + 1]
            if not c:
                raise self.bad("it is cut short")
            if c in "\"'":
                self.value()  # a note
                continue
            key = self.word()
            if key in ("prepend", "append", "add", "delete", "reorder"):
                key = self.word()
            if self.skip() == "=":
                self.at += 1
                out[key] = self.value()
        self.at += 1
        return out

    def file(self) -> Prim:
        if not self.t.startswith("#usda"):
            raise NotReadable("it is not a USD file in text form (.usda)")
        self.at = self.t.find("\n")
        if self.at < 0:
            raise NotReadable("it has nothing in it")
        if self.skip() == "(":
            self.root.meta = self.metadata()
        stack = [self.root]
        while True:
            c = self.skip()
            if not c:
                if len(stack) > 1:
                    raise self.bad("it is cut short")
                return self.root
            if c == "}":
                if len(stack) == 1:
                    raise self.bad()
                stack.pop()
                self.at += 1
                continue
            word = self.word()
            if word in ("def", "over", "class"):
                stack.append(self._prim(word, stack[-1]))
                if len(stack) > MAX_DEPTH:
                    raise self.bad("too many things inside each other")
            elif word == "variantSet":  # choices: the first one that is written counts as the scene
                self.value()
                self.take("=")
                self.take("{")
                first = True
                while self.skip() != "}":
                    self.value()
                    if self.skip() == "(":
                        self.metadata()
                    self._variant(stack[-1], first)
                    first = False
                self.at += 1
            elif len(stack) > 1 or word in ("reorder",):
                self._attribute(word, stack[-1])
            else:
                raise self.bad()

    def _prim(self, how: str, parent: Prim) -> Prim:
        self.prims += 1
        if self.prims > MAX_PRIMS:
            raise NotReadable("it has too many things in it")
        kind = self.word() if self.skip() not in "\"'" else ""
        name = self.value()
        p = Prim(str(name), kind, how, parent)
        if self.skip() == "(":
            p.meta = self.metadata()
        self.take("{")
        parent.kids.append(p)
        return p

    def _variant(self, prim: Prim, keep: bool) -> None:
        """{ ... } of one choice: its things join the part when *keep*, else they are read and forgotten."""
        self.take("{")
        own = Prim("", "", "def", prim)
        stack = [own]
        while True:
            c = self.skip()
            if not c:
                raise self.bad("it is cut short")
            if c == "}":
                self.at += 1
                stack.pop()
                if not stack:
                    break
                continue
            word = self.word()
            if word in ("def", "over", "class"):
                stack.append(self._prim(word, stack[-1]))
                if len(stack) > MAX_DEPTH:
                    raise self.bad("too many things inside each other")
            elif word == "variantSet":
                raise self.bad("choices inside choices")
            else:
                self._attribute(word, stack[-1])
        if keep:
            for k in own.kids:
                k.parent = prim
            prim.kids += own.kids
            for k, v in own.attrs.items():
                prim.attrs.setdefault(k, v)

    def _attribute(self, word: str, prim: Prim) -> None:
        while word in ("custom", "uniform", "varying", "prepend", "append", "add", "delete", "reorder", "config"):
            word = self.word()
        if word in ("nameChildren", "properties", "rel", "variants"):
            name = self.word() if word == "rel" else word
        else:
            while self.t[self.at:self.at + 1] == "[":  # float3[] points (and the rare "float3 [] points")
                self.at = self.t.index("]", self.at) + 1
            name = self.word()
        v, given = None, False
        if self.skip() == "=":
            self.at += 1
            v, given = self.value(), True
        if self.skip() == "(":
            meta = self.metadata()
            for k in ("interpolation",):
                if k in meta:
                    prim.attrs[f"{name}:{k}"] = meta[k]
        if name.endswith(".timeSamples") and isinstance(v, dict):  # it moves: where it starts
            name = name[:-len(".timeSamples")]
            good = [x for x in v.values() if x is not None]
            v = good[0] if good else None
            if v is not None:
                prim.attrs.setdefault(name, v)
        elif given:
            prim.attrs[name] = v


# =========================================================================== transforms and shapes
def _turn(axis: str, degrees: float) -> np.ndarray:
    from .fbx_import import _turn as turn

    v = [0.0, 0.0, 0.0]
    v["XYZ".index(axis)] = degrees
    return turn(v)


def _matrix(prim: Prim) -> tuple:
    """(4x4 of the part in its parent, does it start afresh)."""
    order = prim.get("xformOpOrder", [])
    m, fresh = np.eye(4), False
    for op in order if isinstance(order, list) else []:
        op = str(op)
        if op == "!resetXformStack!":
            m, fresh = np.eye(4), True
            continue
        back = op.startswith("!invert!")
        op = op.removeprefix("!invert!")
        v = prim.get(op)
        kind = op.split(":")[1] if ":" in op else ""
        if v is None:
            continue
        k = np.eye(4)
        a = np.asarray(v, float).reshape(-1) if not isinstance(v, (str, dict)) else np.zeros(0)
        if kind == "translate" and len(a) == 3:
            k[:3, 3] = a
        elif kind == "scale" and len(a) in (1, 3):
            k[0, 0], k[1, 1], k[2, 2] = a if len(a) == 3 else np.repeat(a, 3)
        elif kind == "transform" and len(a) == 16:
            k = a.reshape(4, 4).T  # written with the move in the last row
        elif kind == "orient" and len(a) == 4 and np.linalg.norm(a) > 1e-12:
            w, x, y, z = a / np.linalg.norm(a)
            k[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                         [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                         [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
        elif kind.startswith("rotate"):
            for n, axis in enumerate(kind[6:]):
                if axis in "XYZ" and n < len(a):
                    k = _turn(axis, a["XYZ".index(axis)] if len(a) == 3 else a[0]) @ k
        m = m @ (np.linalg.inv(k) if back else k)
    return m, fresh


def _round_shape(prim: Prim) -> tuple:
    """(V, F) of a Cube, Sphere, Cylinder, Cone or Capsule (drawn as a cylinder)."""
    import shapely

    from .ifc_shapes import _circle, prism

    def num(name, default):
        v = prim.get(name, default)
        return float(v) if isinstance(v, (int, float)) and np.isfinite(v) and v > 0 else default

    if prim.kind == "Cube":
        s = num("size", 2.0)
        V, F = prism([shapely.box(-s / 2, -s / 2, s / 2, s / 2)], s)
        return V - (0, 0, s / 2), F
    r, n = num("radius", 1.0 if prim.kind != "Capsule" else 0.5), 24
    if prim.kind == "Sphere":
        t = np.pi * np.arange(13) / 12
        V = np.vstack([np.column_stack([_circle(r * np.sin(a), None, n), np.full(n, -r * np.cos(a))]) for a in t])
        a = np.arange(n)
        b = np.roll(a, -1)
        return V, np.vstack([x + j * n for j in range(12) for x in (
            np.column_stack([a, b, b + n]), np.column_stack([a, b + n, a + n]))])
    h = num("height", 2.0 if prim.kind != "Capsule" else 1.0)
    V, F = prism([shapely.Polygon(_circle(r, None, n))], h)
    V = V - (0, 0, h / 2)
    if prim.kind == "Cone":
        V[V[:, 2] > 0, :2] = 0.0
    axis = str(prim.get("axis", "Z"))
    return V @ {"X": np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0.0]]), "Y": np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0.0]])
                }.get(axis, np.eye(3)), F


class _Scene:
    def __init__(self, root: Prim, pictures):
        self.root, self.pictures = root, pictures  # pictures(name) -> an image or None
        self.left, self.looks, self._images, self.out = Counter(), {}, {}, Gather()
        meta = root.meta
        unit = meta.get("metersPerUnit", 0.01)
        unit = float(unit) if isinstance(unit, (int, float)) and 1e-9 < unit < 1e9 else 0.01
        self.axes = np.diag([unit, unit, unit, 1.0])
        if str(meta.get("upAxis", "Y")).upper() != "Z":
            self.axes = np.array([[1.0, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]]) @ self.axes

    def find(self, path):
        at = self.root
        for name in str(path).split(".")[0].strip("/").split("/"):
            at = at.child(name) if at is not None else None
        return at

    def look(self, path) -> tuple:
        """(image or None, colour or None) of a material."""
        if path not in self.looks:
            self.looks[path] = self._look(self.find(path))
        return self.looks[path]

    def _follow(self, prim: Prim, name: str):
        """The shader an input is connected to."""
        to = prim.get(name + ".connect")
        to = to[0] if isinstance(to, list) and to else to
        return self.find(to) if isinstance(to, str) else None

    def _look(self, mat) -> tuple:
        if mat is None:
            return None, None
        shader = self._follow(mat, "outputs:surface") or next(
            (k for k in mat.kids if "PreviewSurface" in str(k.get("info:id", ""))), None)
        for _ in range(4):  # a shader in a group of shaders
            if shader is None or shader.kind == "Shader":
                break
            shader = self._follow(shader, "outputs:surface")
        if shader is None:
            return None, None
        colour = colour_of(shader.get("inputs:diffuseColor", ())) if not isinstance(
            shader.get("inputs:diffuseColor"), (str, int, float)) else None
        tex = self._follow(shader, "inputs:diffuseColor")
        for _ in range(4):
            if tex is None or tex.get("inputs:file") is not None:
                break
            tex = self._follow(tex, "inputs:in") or self._follow(tex, "inputs:diffuseColor")
        file = tex.get("inputs:file") if tex is not None else None
        if not isinstance(file, str) or not file:
            return None, colour
        if file not in self._images:
            self._images[file] = self.pictures(file)
            if self._images[file] is None:
                self.left["picture that was not found"] += 1
        return self._images[file], colour

    # ------------------------------------------------------------------ the parts
    def walk(self) -> Gather:
        count = 0
        stack = [(k, self.axes, None, 0) for k in reversed(self.root.kids)]
        while stack:
            p, m, bound, deep = stack.pop()
            count += 1
            if count > 2 * MAX_PRIMS:
                raise NotReadable("it has too many things in it")
            if p.how == "class" or p.kind in ("Material", "Shader", "NodeGraph"):
                continue
            if p.get("visibility") == "invisible":
                self.left["hidden thing"] += 1
                continue
            if p.get("purpose") in ("guide", "proxy"):
                continue
            own, fresh = _matrix(p)
            m = (self.axes if fresh else m) @ own
            to = p.get("material:binding", p.get("material:binding:preview"))
            to = to[0] if isinstance(to, list) and to else to
            bound = to if isinstance(to, str) else bound
            if p.kind == "Mesh":
                self._mesh(p, m, bound)
            elif p.kind in ("Cube", "Sphere", "Cylinder", "Cone", "Capsule"):
                V, F = _round_shape(p)
                self._put(p, V, F, m, None, *self._one_look(p, bound))
            elif p.kind == "PointInstancer":
                self.left["instancer"] += 1
                continue
            elif p.kind in ("BasisCurves", "NurbsCurves", "NurbsPatch", "Points", "TetMesh", "HermiteCurves"):
                self.left["curve or cloud of points"] += 1
            kids = list(p.kids)
            for key in ("references", "payload", "inherits", "specializes"):
                for to in (lambda v: v if isinstance(v, list) else [v])(p.meta.get(key)):
                    if isinstance(to, Asset):
                        self.left["reference to another file"] += 1
                    elif isinstance(to, PathTo):
                        other = self.find(to)
                        if other is None or other is p or deep > 20:
                            continue
                        if not p.kind and other.kind == "Mesh":  # this very part is that mesh
                            again = Prim(p.name, "Mesh", "def", p)
                            again.attrs = {**other.attrs, **{k: v for k, v in p.attrs.items()
                                                             if not k.startswith("xformOp")}}
                            again.attrs.pop("xformOpOrder", None)
                            again.kids = other.kids
                            stack.append((again, m, bound, deep + 1))
                        else:
                            kids += other.kids
                            deep += 1
            stack += [(k, m, bound, deep + 1 if k.parent is not p else deep) for k in reversed(kids)
                      if k.kind != "GeomSubset"]
        return self.out

    def _one_look(self, p: Prim, bound) -> tuple:
        image, colour = self.look(bound) if bound else (None, None)
        if image is None and colour is None:
            c = p.get("primvars:displayColor")
            c = np.asarray(c, float).reshape(-1, 3)[:1] if isinstance(c, (np.ndarray, list)) and np.size(c) >= 3 \
                and np.size(c) % 3 == 0 else None
            colour = colour_of(c[0]) if c is not None and len(c) else None
        return image, colour

    def _put(self, p, V, F, m, uv, image, colour) -> None:
        """Triangles *F* with a picture place for each of their corners (*uv* (n, 3, 2) or None)."""
        W = np.asarray(V, float) @ m[:3, :3].T + m[:3, 3]
        f = F
        t = None
        if image is not None and uv is not None:
            corner, t, at = split_corners(F.ravel(), uv.reshape(-1, 2))
            W, f = W[corner], at.reshape(-1, 3)
        self.out.add(W, f[:, ::-1] if np.linalg.det(m[:3, :3]) < 0 else f, t, image if t is not None else None, colour,
                     p.name)

    def _mesh(self, p: Prim, m, bound) -> None:
        V, corners, counts = p.get("points"), p.get("faceVertexIndices"), p.get("faceVertexCounts")
        if not all(isinstance(a, np.ndarray) and a.size for a in (V, corners, counts)) or V.ndim != 2 or V.shape[1] != 3:
            self.left["damaged or empty mesh"] += 1
            return
        corners, counts = corners.astype(np.int64).ravel(), counts.astype(np.int64).ravel()
        if counts.min() < 0 or counts.sum() != len(corners) or corners.min() < 0 or corners.max() >= len(V):
            self.left["damaged or empty mesh"] += 1
            return
        T, own = pm.cut_many(V, corners, counts)
        uv = self._uv(p, corners, T, own)
        F = corners[T]
        if p.get("orientation") == "leftHanded":
            F, uv = F[:, ::-1], uv[:, ::-1] if uv is not None else None
        rest = np.ones(len(F), bool)
        for s in p.kids:
            faces = s.get("indices") if s.kind == "GeomSubset" else None
            to = s.get("material:binding") if faces is not None else None
            if not isinstance(faces, np.ndarray) or not isinstance(to, str) or str(s.get("elementType", "face")) != "face":
                continue
            which = np.isin(own, faces.astype(np.int64).ravel()) & rest
            rest &= ~which
            self._put(p, V, F[which], m, uv[which] if uv is not None else None, *self._one_look(p, to))
        if rest.any():
            self._put(p, V, F[rest], m, uv[rest] if uv is not None else None, *self._one_look(p, bound))

    @staticmethod
    def _uv(p: Prim, corners, T, own):
        """The picture place of each triangle corner, (n, 3, 2); None when there is none."""
        name = next((n for n in ("primvars:st", "primvars:UVMap", "primvars:st0", "primvars:map1", "primvars:st_0")
                     if n in p.attrs), None)
        st = p.get(name) if name else None
        if not isinstance(st, np.ndarray) or st.ndim != 2 or st.shape[1] != 2:
            return None
        k = p.get(name + ":indices")
        if isinstance(k, np.ndarray) and k.size:
            k = k.astype(np.int64).ravel()
            if k.min() < 0 or k.max() >= len(st):
                return None
            st = st[k]
        how = str(p.attrs.get(name + ":interpolation", ""))
        if how == "faceVarying" or not how and len(st) == len(corners):
            at = T
        elif how in ("vertex", "varying") or not how and len(st) == int(corners.max()) + 1:
            at = corners[T]
        elif how == "uniform":
            at = np.repeat(own[:, None], 3, axis=1)
        else:
            return None
        return st[at] if not at.size or at.max() < len(st) else None


# =========================================================================== files
def read_usd(path):
    """The file as a loaders.MeshModel in metres, Z up. NotReadable, in plain words, when it can't be read."""
    path = Path(path)
    if path.stat().st_size > MAX_BYTES:
        raise NotReadable("it is too big")
    with open(path, "rb") as f:
        head = f.read(8)
    if head.startswith(b"PXR-USDC"):
        raise NotReadable(BINARY)
    if not head.startswith(b"PK\x03\x04"):
        return _read(path.read_bytes(), path, lambda name: picture_beside(path.parent, name))
    try:
        with zipfile.ZipFile(path) as z:
            rows = {i.filename: i for i in z.infolist() if not i.is_dir()}
            first = next((n for n in rows if n.lower().endswith((".usda", ".usd", ".usdc"))), None)
            if first is None:
                raise NotReadable("there is no USD scene in it")

            def bytes_of(name):
                if rows[name].file_size > MAX_BYTES:
                    raise NotReadable("it is too big")
                return z.read(rows[name])

            data = bytes_of(first)
            if data.startswith(b"PXR-USDC"):
                raise NotReadable(BINARY)
            folder = PurePosixPath(first).parent

            def picture(name):
                clean = str(name).replace("\\", "/").removeprefix("./")
                stem = PurePosixPath(clean).name.lower()
                for n in (str(folder / clean), clean, *(r for r in rows if PurePosixPath(r).name.lower() == stem)):
                    if n in rows and stem:
                        return decode_picture(bytes_of(n))
                return None

            return _read(data, path, picture)
    except (zipfile.BadZipFile, NotImplementedError, OSError, zipfile.LargeZipFile) as e:
        raise NotReadable("it is damaged: it could not be unpacked") from e


def _read(data: bytes, path: Path, pictures):
    root = _Text(data.decode("utf-8-sig", "replace")).file()
    scene = _Scene(root, pictures)
    return scene.walk().model(path, scene.left)
