"""FBX files (.fbx, binary, version 7.4), written here (no SDK, no Qt).

One mesh for each building, placed model, room wall and sticker, under its own name, standing at its own place (the
middle of its base), with normals, picture coordinates, colours and the pictures themselves inside the file. The file
says that one unit is a metre (UnitScaleFactor 100, FBX counts in centimetres) and that Z points up; programs that
work Y up turn it themselves.
"""
from __future__ import annotations

import io
import struct
import zlib
from datetime import datetime
from pathlib import Path

import numpy as np

from . import export_nodes as en

VERSION = 7400
_HEAD = b"Kaydara FBX Binary  \x00\x1a\x00"
# fixed bytes every binary FBX ends with; they go with the creation time and the file id below
_TIME = b"1970-01-01 10:00:00:000"
_FILE_ID = bytes.fromhex("28b32aebb624ccc2bfc8b02aa92bfcf1")
_FOOT_ID = bytes.fromhex("fabcab09d0c8d466b176fb831cf7267e")
_FOOT_END = bytes.fromhex("f85a8c6adef5d97eece90ce3758f290b")
_SEP = b"\x00\x01"  # between an object's name and its class


# =========================================================================== records
def _prop(v) -> bytes:
    """One property. Plain Python values: bool C, int L (or I, see I32), float D, str / bytes S; arrays by dtype."""
    if isinstance(v, I32):
        return b"I" + struct.pack("<i", v)
    if isinstance(v, (bool, np.bool_)):
        return b"C" + (b"\x01" if v else b"\x00")
    if isinstance(v, (int, np.integer)):
        return b"L" + struct.pack("<q", int(v))
    if isinstance(v, (float, np.floating)):
        return b"D" + struct.pack("<d", float(v))
    if isinstance(v, str):
        v = v.encode("utf-8")
        return b"S" + struct.pack("<I", len(v)) + v
    if isinstance(v, Raw):
        return b"R" + struct.pack("<I", len(v)) + bytes(v)
    if isinstance(v, bytes):
        return b"S" + struct.pack("<I", len(v)) + v
    a = np.ascontiguousarray(v)
    code, kind = {"f": (b"d", "<f8"), "i": (b"i", "<i4"), "u": (b"i", "<i4")}[a.dtype.kind]
    raw = a.astype(kind).tobytes()
    packed = zlib.compress(raw, 6) if len(raw) > 128 else None
    body, coded = (packed, 1) if packed is not None and len(packed) < len(raw) else (raw, 0)
    return code + struct.pack("<III", a.size, coded, len(body)) + body


class I32(int):
    """A 32-bit whole number (the plain ones are written with 64 bits)."""


class Raw(bytes):
    """Bytes that are data, not text."""


class Rec:
    """One record: a name, its properties and the records inside it."""

    def __init__(self, name: str, *props, kids=()):
        self.name, self.props, self.kids = name.encode("ascii"), [_prop(p) for p in props], list(kids)

    def add(self, name: str, *props, kids=()) -> "Rec":
        r = Rec(name, *props, kids=kids)
        self.kids.append(r)
        return r

    def write(self, out) -> None:
        start = out.tell()
        size = sum(map(len, self.props))
        out.write(b"\x00" * 12 + bytes([len(self.name)]) + self.name)
        for p in self.props:
            out.write(p)
        for k in self.kids:
            k.write(out)
        if self.kids or not self.props:
            out.write(b"\x00" * 13)  # the end of the list inside
        end = out.tell()
        if end > 0xFFFFFFFF:
            raise ValueError("The design is too big for an FBX file (more than 4 GB).")
        out.seek(start)
        out.write(struct.pack("<III", end, len(self.props), size))
        out.seek(end)


def _properties(rec: Rec, rows) -> Rec:
    """The Properties70 list: (name, type, label, flags, values...)."""
    p = rec.add("Properties70")
    for row in rows:
        p.add("P", *row)
    return p


# =========================================================================== the scene
def _named(name: str, cls: str) -> bytes:
    """An object's name as the file keeps it. The two bytes of the separator can't be in a name."""
    clean = "".join(ch if ord(ch) >= 32 else " " for ch in str(name)).strip() or "Object"
    return clean.encode("utf-8", "replace") + _SEP + cls.encode("ascii")


class _Scene:
    def __init__(self):
        self.next_id = 1_000_000
        self.objects: dict = {"Geometry": [], "Model": [], "Material": [], "Texture": [], "Video": []}
        self.links: list = []
        self._materials: dict = {}
        self._pictures: dict = {}

    def new_id(self) -> int:
        self.next_id += 1
        return self.next_id

    def link(self, child: int, parent: int, prop: str | None = None) -> None:
        self.links.append(Rec("C", "OO", child, parent) if prop is None else Rec("C", "OP", child, parent, prop))

    # ---------------------------------------------------------------- pictures and materials
    def picture(self, img, name: str) -> int:
        """The Texture of *img*, with the picture itself (PNG) inside the file."""
        from PIL import Image

        if id(img) in self._pictures:
            return self._pictures[id(img)][0]
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, format="PNG")
        n = len(self._pictures) + 1
        file = f"picture_{n}.png"
        video, texture = self.new_id(), self.new_id()
        v = Rec("Video", video, _named(f"{name} picture", "Video"), "Clip")
        v.add("Type", "Clip")
        _properties(v, [("Path", "KString", "XRefUrl", "", file)])
        v.add("UseMipMap", I32(0))
        v.add("Filename", file)
        v.add("RelativeFilename", file)
        v.add("Content", Raw(buf.getvalue()))
        self.objects["Video"].append(v)
        t = Rec("Texture", texture, _named(f"{name} texture", "Texture"), "")
        t.add("Type", "TextureVideoClip")
        t.add("Version", I32(202))
        t.add("TextureName", _named(f"{name} texture", "Texture"))
        _properties(t, [("CurrentTextureBlendMode", "enum", "", "", I32(0)), ("UVSet", "KString", "", "", "UVMap"),
                        ("WrapModeU", "enum", "", "", I32(0)), ("WrapModeV", "enum", "", "", I32(0)),
                        ("UseMaterial", "bool", "", "", I32(1))])
        t.add("Media", _named(f"{name} picture", "Video"))
        t.add("FileName", file)
        t.add("RelativeFilename", file)
        t.add("ModelUVTranslation", 0.0, 0.0)
        t.add("ModelUVScaling", 1.0, 1.0)
        t.add("Texture_Alpha_Source", "Alpha_Black" if en.see_through(img) else "None")
        t.add("Cropping", I32(0), I32(0), I32(0), I32(0))
        self.objects["Texture"].append(t)
        self.link(video, texture)
        self._pictures[id(img)] = (texture, img)  # the picture is kept, so its id stays its own
        return texture

    def material(self, piece) -> int:
        img = piece.image
        key = (id(img) if img is not None else None, piece.color, round(piece.opacity, 4))
        if key in self._materials:
            return self._materials[key]
        mid = self._materials[key] = self.new_id()
        r, g, b = (c / 255.0 for c in piece.color)
        see = float(piece.opacity)
        m = Rec("Material", mid, _named(piece.name, "Material"), "")
        m.add("Version", I32(102))
        m.add("ShadingModel", "lambert")
        m.add("MultiLayer", I32(0))
        _properties(m, [
            ("EmissiveColor", "Color", "", "A", 0.0, 0.0, 0.0), ("EmissiveFactor", "Number", "", "A", 0.0),
            ("AmbientColor", "Color", "", "A", 0.0, 0.0, 0.0), ("AmbientFactor", "Number", "", "A", 0.0),
            ("DiffuseColor", "Color", "", "A", r, g, b), ("DiffuseFactor", "Number", "", "A", 1.0),
            ("TransparentColor", "Color", "", "A", 1.0, 1.0, 1.0),
            ("TransparencyFactor", "Number", "", "A", 1.0 - see), ("Opacity", "double", "Number", "", see)])
        self.objects["Material"].append(m)
        if img is not None:
            tex = self.picture(img, piece.name)
            self.link(tex, mid, "DiffuseColor")
            if en.see_through(img):
                self.link(tex, mid, "TransparentColor")
        return mid

    # ---------------------------------------------------------------- meshes
    def node(self, node, name: str) -> bool:
        V, F, UV, M, slots, at = [], [], [], [], [], 0
        textured = any(p.uv is not None for p in node.pieces)
        for p in node.pieces:
            mid = self.material(p)
            if mid not in slots:
                slots.append(mid)
            V.append(p.vertices)
            F.append(p.faces + at)
            UV.append(p.uv if p.uv is not None else np.zeros((len(p.vertices), 2)))
            M.append(np.full(len(p.faces), slots.index(mid), np.int32))
            at += len(p.vertices)
        if not F:
            return False
        V, F, UV, M = np.vstack(V), np.vstack(F), np.vstack(UV), np.concatenate(M)
        normals = en.corner_normals(V, F)
        lo, hi = V.min(axis=0), V.max(axis=0)
        base = np.round([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]], 6)
        # corners at one place are one point (the pictures' coordinates are kept for each corner of each face)
        points, inv = np.unique(np.round(V - base, 7), axis=0, return_inverse=True)
        faces = np.asarray(inv).reshape(-1)[F].astype(np.int32)
        faces[:, 2] = ~faces[:, 2]  # the last corner of a face is written as -(number + 1)

        geo, mod = self.new_id(), self.new_id()
        g = Rec("Geometry", geo, _named(name, "Geometry"), "Mesh")
        g.add("Properties70")
        g.add("GeometryVersion", I32(124))
        g.add("Vertices", points.ravel())
        g.add("PolygonVertexIndex", faces.ravel())
        e = g.add("LayerElementNormal", I32(0))
        e.add("Version", I32(101))
        e.add("Name", "")
        e.add("MappingInformationType", "ByPolygonVertex")
        e.add("ReferenceInformationType", "Direct")
        e.add("Normals", normals.ravel())
        layers = ["LayerElementNormal"]
        if textured:
            uv, at_uv = np.unique(np.round(UV[F.ravel()], 7), axis=0, return_inverse=True)
            e = g.add("LayerElementUV", I32(0))
            e.add("Version", I32(101))
            e.add("Name", "UVMap")
            e.add("MappingInformationType", "ByPolygonVertex")
            e.add("ReferenceInformationType", "IndexToDirect")
            e.add("UV", uv.ravel())
            e.add("UVIndex", np.asarray(at_uv).reshape(-1).astype(np.int32))
            layers.append("LayerElementUV")
        e = g.add("LayerElementMaterial", I32(0))
        e.add("Version", I32(101))
        e.add("Name", "")
        one = len(slots) == 1
        e.add("MappingInformationType", "AllSame" if one else "ByPolygon")
        e.add("ReferenceInformationType", "IndexToDirect")
        e.add("Materials", np.zeros(1, np.int32) if one else M)
        layers.append("LayerElementMaterial")
        layer = g.add("Layer", I32(0))
        layer.add("Version", I32(100))
        for what in layers:
            le = layer.add("LayerElement")
            le.add("Type", what)
            le.add("TypedIndex", I32(0))
        self.objects["Geometry"].append(g)

        m = Rec("Model", mod, _named(name, "Model"), "Mesh")
        m.add("Version", I32(232))
        _properties(m, [("RotationActive", "bool", "", "", I32(1)), ("InheritType", "enum", "", "", I32(1)),
                        ("ScalingMax", "Vector3D", "Vector", "", 0.0, 0.0, 0.0),
                        ("DefaultAttributeIndex", "int", "Integer", "", I32(0)),
                        ("Lcl Translation", "Lcl Translation", "", "A", *map(float, base)),
                        ("Lcl Rotation", "Lcl Rotation", "", "A", 0.0, 0.0, 0.0),
                        ("Lcl Scaling", "Lcl Scaling", "", "A", 1.0, 1.0, 1.0)])
        m.add("Shading", True)
        m.add("Culling", "CullingOff")  # seen from both sides, as here
        self.objects["Model"].append(m)
        self.link(mod, 0)
        self.link(geo, mod)
        for mid in slots:
            self.link(mid, mod)
        return True


def _unique(name: str, taken: set) -> str:
    name = " ".join(str(name).split()) or "Object"
    out, n = name, 2
    while out.lower() in taken:
        out = f"{name} ({n})"
        n += 1
    taken.add(out.lower())
    return out


def _top(scene: _Scene) -> list:
    """Everything round the objects: header, units and axes, what kinds of object there are."""
    now = datetime.now()
    creator = "PostTerra SketchMapper"
    head = Rec("FBXHeaderExtension")
    head.add("FBXHeaderVersion", I32(1003))
    head.add("FBXVersion", I32(VERSION))
    head.add("EncryptionType", I32(0))
    stamp = head.add("CreationTimeStamp")
    for name, v in (("Version", 1000), ("Year", now.year), ("Month", now.month), ("Day", now.day), ("Hour", now.hour),
                    ("Minute", now.minute), ("Second", now.second), ("Millisecond", 0)):
        stamp.add(name, I32(v))
    head.add("Creator", creator)

    settings = Rec("GlobalSettings")
    settings.add("Version", I32(1000))
    _properties(settings, [(n, "int", "Integer", "", I32(v)) for n, v in (
        ("UpAxis", 2), ("UpAxisSign", 1), ("FrontAxis", 1), ("FrontAxisSign", -1), ("CoordAxis", 0),
        ("CoordAxisSign", 1), ("OriginalUpAxis", 2), ("OriginalUpAxisSign", 1))]
        + [("UnitScaleFactor", "double", "Number", "", 100.0),
           ("OriginalUnitScaleFactor", "double", "Number", "", 100.0)])

    doc = Rec("Documents")
    doc.add("Count", I32(1))
    d = doc.add("Document", 999_999, "Scene", "Scene")
    d.add("Properties70")
    d.add("RootNode", 0)

    kinds = {k: v for k, v in scene.objects.items() if v}
    defs = Rec("Definitions")
    defs.add("Version", I32(100))
    defs.add("Count", I32(1 + sum(map(len, kinds.values()))))
    defs.add("ObjectType", "GlobalSettings").add("Count", I32(1))
    for kind, rows in kinds.items():
        defs.add("ObjectType", kind).add("Count", I32(len(rows)))
    return [head, Rec("FileId", Raw(_FILE_ID)), Rec("CreationTime", _TIME), Rec("Creator", creator), settings, doc,
            Rec("References"), defs, Rec("Objects", kids=[o for rows in kinds.values() for o in rows]),
            Rec("Connections", kids=scene.links), Rec("Takes", kids=[Rec("Current", "")])]


def export_fbx(project, path) -> int:
    """Write the design as a binary FBX file. Returns how many meshes are in it."""
    nodes = en.scene_nodes(project)
    if not nodes:
        raise ValueError("There is nothing to export yet: draw a building or place a model first.")
    scene, taken = _Scene(), set()
    done = sum(scene.node(n, _unique(n.name, taken)) for n in nodes)
    out = io.BytesIO()
    out.write(_HEAD + struct.pack("<I", VERSION))
    for rec in _top(scene):
        rec.write(out)
    out.write(b"\x00" * 13)
    out.write(_FOOT_ID + b"\x00" * 4)
    out.write(b"\x00" * (16 - out.tell() % 16))
    out.write(struct.pack("<I", VERSION) + b"\x00" * 120 + _FOOT_END)
    en.write_whole(Path(path), out.getvalue())
    return done
