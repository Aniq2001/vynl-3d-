"""Reads FBX files (.fbx: binary 7.x and text 7.x), our own reader (no SDK, no Qt).

Meshes at their place (the whole chain of parents, pivots and offsets), their materials' colours, and pictures inside
the file or beside it. The unit and the axes the file says are turned into metres with Z up. Bones, animation,
cameras and lights are not for a building model; NURBS and other curved surfaces are counted and left out.
"""
from __future__ import annotations

import re
import struct
import zlib
from collections import Counter
from pathlib import Path

import numpy as np

from . import polygon_mesh as pm
from .other_models import Gather, NotReadable, colour_of, decode_picture, picture_beside, split_corners

MAGIC = b"Kaydara FBX Binary"
MAX_BYTES = 2_000_000_000
MAX_UNPACKED = 3_000_000_000  # all arrays together
MAX_DEPTH = 60
MAX_RECORDS = 4_000_000


class Rec:
    """One record: its name, its values and the records in it."""

    __slots__ = ("name", "props", "kids")

    def __init__(self, name, props=None):
        self.name, self.props, self.kids = name, props if props is not None else [], []

    def first(self, name):
        return next((k for k in self.kids if k.name == name), None)

    def all(self, name) -> list:
        return [k for k in self.kids if k.name == name]

    def value(self, name, default=None):
        """The first value of the record *name* in this one."""
        k = self.first(name)
        return k.props[0] if k is not None and k.props else default

    def numbers(self, name, kind=float) -> np.ndarray:
        """The list of numbers of the record *name* in this one (empty when there is none)."""
        k = self.first(name)
        if k is None or not k.props:
            return np.zeros(0, kind)
        a = k.props[0] if isinstance(k.props[0], np.ndarray) else \
            np.array([p for p in k.props if isinstance(p, (int, float))], float)
        return a.astype(kind)


# =========================================================================== binary
_ARRAYS = {b"f": "<f4", b"d": "<f8", b"l": "<i8", b"i": "<i4", b"b": "u1", b"c": "u1"}
_SINGLE = {b"Y": ("<h", 2), b"C": ("<?", 1), b"I": ("<i", 4), b"F": ("<f", 4), b"D": ("<d", 8), b"L": ("<q", 8)}


class _Binary:
    def __init__(self, data: bytes):
        self.data, self.unpacked, self.count = data, 0, 0
        self.version = struct.unpack_from("<I", data, 23)[0]
        if self.version < 7000:
            raise NotReadable(f"it is an old FBX ({self.version / 1000:.1f}): save it again as FBX 2011 or newer")
        self.wide = self.version >= 7500
        self.root = Rec("")
        self._records()

    def _records(self):
        data, size = self.data, len(self.data)
        head, hs = ("<QQQB", 25) if self.wide else ("<IIIB", 13)
        stack, at = [(self.root, size)], 27
        while stack:
            parent, stop = stack[-1]
            if at + hs > min(stop, size):
                stack.pop()
                at = stop if stack else at
                continue
            end, many, plen, nlen = struct.unpack_from(head, data, at)
            if end == 0:  # the end of a list
                at += hs
                if len(stack) == 1:
                    return
                stack.pop()
                at = max(at, stop)
                continue
            p = at + hs + nlen
            if end <= at or end > min(stop, size) or p + plen > end:
                raise NotReadable("it is damaged or cut short")
            self.count += 1
            if self.count > MAX_RECORDS or len(stack) > MAX_DEPTH:
                raise NotReadable("it has too much in it")
            rec = Rec(data[at + hs:p].decode("latin-1"))
            parent.kids.append(rec)
            for _ in range(min(many, 5_000_000)):
                v, p = self._prop(p, end)
                rec.props.append(v)
            if p < end:
                stack.append((rec, end))
                at = p
            else:
                at = end

    def _prop(self, p: int, end: int) -> tuple:
        data, t = self.data, self.data[p:p + 1]
        p += 1
        if t in _SINGLE:
            f, n = _SINGLE[t]
            if p + n > end:
                raise NotReadable("it is damaged or cut short")
            return struct.unpack_from(f, data, p)[0], p + n
        if t in (b"S", b"R"):
            n = struct.unpack_from("<I", data, p)[0]
            p += 4
            if p + n > end:
                raise NotReadable("it is damaged or cut short")
            raw = data[p:p + n]
            return (raw.decode("utf-8", "replace") if t == b"S" else raw), p + n
        if t in _ARRAYS:
            count, packed, n = struct.unpack_from("<III", data, p)
            p += 12
            kind = np.dtype(_ARRAYS[t])
            want = count * kind.itemsize
            self.unpacked += want
            if p + n > end or self.unpacked > MAX_UNPACKED:
                raise NotReadable("it is damaged or too big")
            raw = data[p:p + n]
            if packed:
                try:
                    raw = zlib.decompressobj().decompress(raw, want + 1) if want else b""
                except zlib.error as e:
                    raise NotReadable("it is damaged") from e
            if len(raw) < want:
                raise NotReadable("it is damaged or cut short")
            return np.frombuffer(raw[:want], kind), p + n
        raise NotReadable("it is damaged")


# =========================================================================== text
_WORD = re.compile(r'\s*(?:;[^\n]*\n\s*)*(?:([A-Za-z_][\w|]*)\s*:|"([^"]*)"|([-+]?[\d.][\d.eE+-]*)|([{},])|(\*)(\d+)'
                   r'|([A-Za-z_]\w*))')


def _parse_text(text: str) -> Rec:
    root = Rec("")
    stack, rec, at, count = [root], None, 0, 0
    n = len(text)
    while at < n:
        m = _WORD.match(text, at)
        if m is None:
            if not re.sub(r";[^\n]*", "", text[at:at + 2000]).strip():
                break
            raise NotReadable("it is damaged: its text can't be read")
        at = m.end()
        name, string, number, mark, star, _many, word = m.groups()
        if name is not None:
            rec = Rec(name)
            stack[-1].kids.append(rec)
            count += 1
            if count > MAX_RECORDS:
                raise NotReadable("it has too much in it")
        elif star is not None:  # *24 { a: 1,2,3 }
            a, b = text.find("{", at), text.find("}", at)
            if rec is None or a < 0 or b < a:
                raise NotReadable("it is damaged or cut short")
            body = text[a + 1:b]
            body = body[body.index(":") + 1:] if ":" in body else body
            try:
                rec.props.append(np.array(body.replace(",", " ").split(), float))
            except ValueError as e:
                raise NotReadable("it is damaged") from e
            at = b + 1
        elif mark == "{":
            if rec is None or len(stack) > MAX_DEPTH:
                raise NotReadable("it is damaged")
            stack.append(rec)
            rec = None
        elif mark == "}":
            if len(stack) == 1:
                raise NotReadable("it is damaged")
            rec = None
            stack.pop()
        elif mark == ",":
            pass
        elif rec is not None:
            if string is not None:
                rec.props.append(string.replace("&quot;", '"'))
            elif number is not None:
                try:
                    rec.props.append(int(number) if number.lstrip("+-").isdigit() else float(number))
                except ValueError:
                    rec.props.append(0.0)
            else:
                rec.props.append(word)
    return root


# =========================================================================== the scene
_ORDERS = {0: "xyz", 1: "xzy", 2: "yzx", 3: "yxz", 4: "zxy", 5: "zyx"}


def _turn(v, order: int = 0) -> np.ndarray:
    """4x4 of turns in degrees round x, y, z; *order*: the one that is done first comes first."""
    m = np.eye(4)
    for axis in _ORDERS.get(int(order), "xyz"):
        k = "xyz".index(axis)
        a = np.radians(float(v[k]))
        c, s = np.cos(a), np.sin(a)
        i, j = (k + 1) % 3, (k + 2) % 3
        r = np.eye(4)
        r[i, i], r[i, j], r[j, i], r[j, j] = c, -s, s, c
        m = r @ m
    return m


def _shift(v) -> np.ndarray:
    m = np.eye(4)
    m[:3, 3] = v
    return m


def _scale(v) -> np.ndarray:
    return np.diag([*map(float, v), 1.0])


def properties(rec: Rec) -> dict:
    """The Properties70 list: {name: values}."""
    out = {}
    p = rec.first("Properties70") if rec is not None else None
    for row in p.kids if p is not None else ():
        if row.name == "P" and len(row.props) >= 4 and isinstance(row.props[0], str):
            out[row.props[0]] = row.props[4:]
    return out


def _vec(props: dict, name: str, default=(0.0, 0.0, 0.0)) -> np.ndarray:
    v = [float(x) for x in props.get(name, ()) if isinstance(x, (int, float))][:3]
    return np.array(v if len(v) == 3 and np.all(np.isfinite(v)) else default, float)


def _num(props: dict, name: str, default):
    v = props.get(name)
    return v[0] if v and isinstance(v[0], (int, float)) else default


def _local(props: dict) -> np.ndarray:
    """An object's own transform: moves, turns, sizes, with their pivots."""
    active = bool(_num(props, "RotationActive", 0))
    pre = _turn(_vec(props, "PreRotation")) if active else np.eye(4)
    post = _turn(_vec(props, "PostRotation")) if active else np.eye(4)
    turn = _turn(_vec(props, "Lcl Rotation"), _num(props, "RotationOrder", 0) if active else 0)
    rp, sp = _vec(props, "RotationPivot"), _vec(props, "ScalingPivot")
    return (_shift(_vec(props, "Lcl Translation")) @ _shift(_vec(props, "RotationOffset")) @ _shift(rp) @ pre @ turn
            @ np.linalg.inv(post) @ _shift(-rp) @ _shift(_vec(props, "ScalingOffset")) @ _shift(sp)
            @ _scale(_vec(props, "Lcl Scaling", (1, 1, 1))) @ _shift(-sp))


def _plain_name(s) -> str:
    """An object's name without its class ("Wall\\0\\1Model" in binary files, "Model::Wall" in text ones)."""
    s = str(s)
    return s.split("\x00\x01")[0] if "\x00\x01" in s else s.split("::")[-1]


class _Scene:
    def __init__(self, root: Rec, path: Path):
        self.path, self.left = path, Counter()
        self.objects, self.kids, self.parent = {}, {}, {}
        objects = root.first("Objects")
        for r in objects.kids if objects is not None else ():
            if r.props and isinstance(r.props[0], (int, np.integer)):
                self.objects[int(r.props[0])] = r
        links = root.first("Connections")
        for c in links.kids if links is not None else ():
            if c.name in ("C", "Connect") and len(c.props) >= 3 and all(isinstance(x, (int, float)) for x in c.props[1:3]):
                child, parent = int(c.props[1]), int(c.props[2])
                self.kids.setdefault(parent, []).append((child, str(c.props[3]) if len(c.props) > 3 else ""))
                if c.props[0] == "OO" and child in self.objects and self.objects[child].name == "Model":
                    self.parent.setdefault(child, parent)
        self._world, self._looks, self._pictures, self._shapes, self._props = {}, {}, {}, {}, {}
        g = properties(root.first("GlobalSettings"))
        unit = float(_num(g, "UnitScaleFactor", 1.0))
        unit = unit / 100.0 if np.isfinite(unit) and 1e-6 < unit < 1e8 else 0.01  # it counts in centimetres

        def axis(name, default):
            k, sign = _num(g, name, default), _num(g, name + "Sign", 1)
            v = np.zeros(3)
            v[int(k) if k in (0, 1, 2) else default] = -1.0 if sign < 0 else 1.0
            return v

        up, right = axis("UpAxis", 1), axis("CoordAxis", 0)
        if abs(up @ right) > 0.5:
            up, right = np.array([0.0, 1, 0]), np.array([1.0, 0, 0])
        self.axes = np.eye(4)
        self.axes[:3, :3] = np.array([right, np.cross(up, right), up]) * unit

    def of(self, parent: int, name: str) -> list:
        return [(c, self.objects[c], how) for c, how in self.kids.get(parent, ())
                if c in self.objects and self.objects[c].name == name]

    def props(self, i: int) -> dict:
        if i not in self._props:
            self._props[i] = properties(self.objects[i])
        return self._props[i]

    def world(self, i: int) -> np.ndarray:
        chain = []
        while i in self.objects and i not in self._world and i not in chain and len(chain) < 500:
            chain.append(i)
            i = self.parent.get(i, 0)
        m = self._world.get(i, self.axes)
        for k in reversed(chain):
            m = m @ _local(self.props(k))
            self._world[k] = m
        return m

    def hidden(self, i: int) -> bool:
        seen = set()
        while i in self.objects and i not in seen:
            seen.add(i)
            if _num(self.props(i), "Visibility", 1) == 0:
                return True
            i = self.parent.get(i, 0)
        return False

    # ------------------------------------------------------------------ materials
    def look(self, i: int) -> tuple:
        """(picture or None, colour or None, how the picture is stretched) of a material."""
        got = self._looks.get(i)
        if got is None:
            p = properties(self.objects[i])
            colour = None
            for name in ("DiffuseColor", "Diffuse", "Maya|baseColor", "3dsMax|Parameters|base_color"):
                if len(p.get(name, ())) >= 3:
                    f = float(_num(p, "DiffuseFactor", 1.0)) if name == "DiffuseColor" else 1.0
                    colour = colour_of(_vec(p, name, (0.8, 0.8, 0.8)) * (f if 0 < f <= 1 else 1.0))
                    break
            image, tile = None, None
            rows = sorted(self.of(i, "Texture") + [(c2, o2, how) for c, _o, how in self.of(i, "LayeredTexture")
                                                   for c2, o2, _h in self.of(c, "Texture")],
                          key=lambda r: r[2] != "DiffuseColor")
            for c, _tex, how in rows:
                w = how.lower().replace("_", "")
                if w and not ("diffuse" in w or "basecolor" in w or "color map" in w):
                    continue
                image, tile = self.picture(c)
                if image is not None:
                    break
            got = self._looks[i] = (image, colour, tile)
        return got

    def picture(self, i: int) -> tuple:
        if i in self._pictures:
            return self._pictures[i]
        tex, data, names = self.objects[i], None, []
        for _c, v, _how in self.of(i, "Video"):
            d = v.value("Content")
            if isinstance(d, str) and d:  # text files hold it in base64
                import base64

                try:
                    d = base64.b64decode(d)
                except ValueError:
                    d = None
            data = data or (bytes(d) if isinstance(d, (bytes, np.ndarray)) and len(d) else None)
            names += [v.value("RelativeFilename"), v.value("Filename")]
        names += [tex.value("RelativeFilename"), tex.value("FileName")]
        image = decode_picture(data) if data else None
        if image is None:
            for n in names:
                if isinstance(n, str) and n:
                    image = picture_beside(self.path.parent, n, (self.path.stem + ".fbm",))
                    if image is not None:
                        break
        if image is None:
            self.left["picture that was not found"] += 1
        p = properties(tex)
        size, move = _vec(p, "Scaling", (1, 1, 1))[:2], _vec(p, "Translation")[:2]
        s2, m2 = tex.numbers("ModelUVScaling"), tex.numbers("ModelUVTranslation")
        if "Scaling" not in p and len(s2) == 2:
            size = s2
        if "Translation" not in p and len(m2) == 2:
            move = m2
        plain = np.allclose(size, 1) and np.allclose(move, 0) or np.any(size == 0) or not np.all(np.isfinite([*size, *move]))
        got = self._pictures[i] = (image, None if plain else (np.asarray(size, float), np.asarray(move, float)))
        return got

    # ------------------------------------------------------------------ meshes
    def shape(self, i: int):
        """(V, triangles' vertex numbers, uv of each triangle corner or None, material number of each triangle)."""
        if i in self._shapes:
            return self._shapes[i]
        g = self.objects[i]
        V = g.numbers("Vertices")
        V = V[:len(V) // 3 * 3].reshape(-1, 3)
        corners = g.numbers("PolygonVertexIndex", np.int64)
        got = None
        if len(V) and len(corners):
            ends = np.flatnonzero(corners < 0)
            corners = np.where(corners < 0, ~corners, corners)[:ends[-1] + 1 if len(ends) else 0]
            if len(corners) and corners.max() < len(V):
                counts = np.diff(np.r_[-1, ends])
                T, own = pm.cut_many(V, corners, counts)
                uv = self._layer(g.first("LayerElementUV"), "UV", "UVIndex", 2, corners, counts, T, own)
                mats = self._materials(g.first("LayerElementMaterial"), own)
                got = (V, corners[T], uv, mats)
            else:
                self.left["damaged mesh"] += 1
        self._shapes[i] = got
        return got

    @staticmethod
    def _layer(layer, values: str, index: str, width: int, corners, counts, T, own):
        """A value for each corner of each triangle, (n, 3, width); None when the file has none."""
        if layer is None:
            return None
        v = layer.numbers(values)
        v = v[:len(v) // width * width].reshape(-1, width)
        how, ref = str(layer.value("MappingInformationType", "")), str(layer.value("ReferenceInformationType", ""))
        if how == "ByPolygonVertex":
            at = T
        elif how in ("ByVertice", "ByVertex"):
            at = corners[T]
        elif how == "ByPolygon":
            at = np.repeat(own[:, None], 3, axis=1)
        elif how == "AllSame":
            at = np.zeros_like(T)
        else:
            return None
        if ref in ("IndexToDirect", "Index"):
            k = layer.numbers(index, np.int64)
            if len(k):
                if at.size and at.max() >= len(k):
                    return None
                at = k[at]
        if not len(v) or at.size and (at.max() >= len(v)):
            return None
        return np.where((at >= 0)[..., None], v[np.maximum(at, 0)], 0.0)

    @staticmethod
    def _materials(layer, own) -> np.ndarray:
        none = np.zeros(len(own), np.int64)
        if layer is None:
            return none
        k = layer.numbers("Materials", np.int64)
        if not len(k):
            return none
        if str(layer.value("MappingInformationType", "")) == "ByPolygon" and len(own) and own.max() < len(k):
            return k[own]
        return none + k[0]

    def gather(self) -> Gather:
        out = Gather()
        for i, o in self.objects.items():
            if o.name == "Geometry" and len(o.props) > 2 and str(o.props[2]).startswith(("Nurbs", "Patch", "Boundary",
                                                                                       "TrimNurbs")):
                self.left["curved (NURBS) surface"] += 1
            if o.name != "Model":
                continue
            shapes = self.of(i, "Geometry")
            if not shapes:
                continue
            if self.hidden(i):
                self.left["hidden thing"] += 1
                continue
            p = self.props(i)
            m = self.world(i) @ _shift(_vec(p, "GeometricTranslation")) @ _turn(_vec(p, "GeometricRotation")) \
                @ _scale(_vec(p, "GeometricScaling", (1, 1, 1)))
            looks = [self.look(c) for c, _o, _h in self.of(i, "Material")]
            name = _plain_name(o.props[1]) if len(o.props) > 1 else ""
            flip = np.linalg.det(m[:3, :3]) < 0
            for c, g, _h in shapes:
                got = self.shape(c) if g.first("PolygonVertexIndex") is not None else None
                if got is None:
                    continue
                V, F, uv, mats = got
                W = V @ m[:3, :3].T + m[:3, 3]
                for k in np.unique(mats).tolist():
                    which = mats == k
                    image, colour, tile = looks[k] if 0 <= k < len(looks) else (None, None, None)
                    f = F[which]
                    if image is not None and uv is not None:
                        corner, t, at = split_corners(f.ravel(), uv[which].reshape(-1, 2))
                        t = t * tile[0] + tile[1] if tile is not None else t
                        f = at.reshape(-1, 3)
                        out.add(W[corner], f[:, ::-1] if flip else f, t, image, colour, name)
                    else:
                        out.add(W, f[:, ::-1] if flip else f, None, None, colour, name)
        return out


def read_fbx(path):
    """The file as a loaders.MeshModel in metres, Z up. NotReadable, in plain words, when it can't be read."""
    path = Path(path)
    if path.stat().st_size > MAX_BYTES:
        raise NotReadable("it is too big (more than 2 GB)")
    data = path.read_bytes()
    try:
        if data.startswith(MAGIC):
            if len(data) < 40:
                raise NotReadable("it is cut short")
            root = _Binary(data).root
        else:
            text = data.decode("utf-8-sig", "replace")
            if "FBX" not in text[:2000] and "Objects:" not in text:
                raise NotReadable("it is not an FBX file")
            root = _parse_text(text)
            head = root.first("FBXHeaderExtension")
            version = head.value("FBXVersion", 0) if head is not None else 0
            if isinstance(version, (int, float)) and 0 < version < 7000:
                raise NotReadable(f"it is an old FBX ({version / 1000:.1f}): save it again as FBX 2011 or newer")
        scene = _Scene(root, path)
        out = scene.gather()
    except struct.error as e:
        raise NotReadable("it is damaged or cut short") from e
    return out.model(path, scene.left)
