"""Reads 3DS files (.3ds, the old 3D Studio format many model libraries use). Our own reader, no Qt.

Meshes with their materials' colours and the pictures beside the file. The format keeps no unit (the import panel's
Units choice counts) and its Z points up."""
from __future__ import annotations

import struct
from collections import Counter
from pathlib import Path

import numpy as np

from .other_models import Gather, NotReadable, colour_of, picture_beside

MAX_BYTES = 1_000_000_000


def _chunks(data, at: int, end: int):
    """(kind, where its content starts, where it ends) of the chunks from *at* to *end*."""
    while at + 6 <= end:
        kind, size = struct.unpack_from("<HI", data, at)
        if size < 6 or at + size > end:
            return  # damaged from here on: what came before is kept
        yield kind, at + 6, at + size
        at += size


def _text(data, at: int, end: int) -> tuple:
    stop = data.find(b"\0", at, min(end, at + 1000))
    stop = end if stop < 0 else stop
    return data[at:stop].decode("latin-1"), stop + 1


class _Material:
    def __init__(self, data, at, end):
        self.name, self.colour, self.file = "", None, ""
        self.size, self.move = [1.0, 1.0], [0.0, 0.0]
        for kind, a, b in _chunks(data, at, end):
            if kind == 0xA000:
                self.name = _text(data, a, b)[0]
            elif kind == 0xA020:
                for k, c, d in _chunks(data, a, b):
                    if k in (0x0010, 0x0013) and d - c >= 12:
                        self.colour = colour_of(struct.unpack_from("<3f", data, c))
                    elif k in (0x0011, 0x0012) and d - c >= 3 and self.colour is None:
                        self.colour = tuple(data[c:c + 3])
            elif kind == 0xA200:
                for k, c, d in _chunks(data, a, b):
                    if k == 0xA300:
                        self.file = _text(data, c, d)[0]
                    elif k in (0xA354, 0xA356, 0xA358, 0xA35A) and d - c >= 4:
                        v = struct.unpack_from("<f", data, c)[0]
                        if np.isfinite(v):
                            (self.size if k < 0xA358 else self.move)[0 if k in (0xA356, 0xA358) else 1] = float(v)


def _mesh(data, at, end) -> tuple:
    """(V, F, uv, [(material name, faces)])"""
    V = F = uv = None
    groups = []
    for kind, a, b in _chunks(data, at, end):
        if kind in (0x4110, 0x4120, 0x4140) and b - a >= 2:
            n = struct.unpack_from("<H", data, a)[0]
            width, form = {0x4110: (12, "<f4"), 0x4120: (8, "<u2"), 0x4140: (8, "<f4")}[kind]
            n = min(n, (b - a - 2) // width)
            across = width // int(form[-1])
            rows = np.frombuffer(data, form, n * across, a + 2).reshape(n, across)
            if kind == 0x4110:
                V = rows.astype(float)
            elif kind == 0x4140:
                uv = rows.astype(float)
            else:
                F = rows[:, :3].astype(np.int64)
                for k, c, d in _chunks(data, a + 2 + n * width, b):
                    if k == 0x4130:
                        name, p = _text(data, c, d)
                        if p + 2 <= d:
                            m = min(struct.unpack_from("<H", data, p)[0], (d - p - 2) // 2)
                            groups.append((name, np.frombuffer(data, "<u2", m, p + 2).astype(np.int64)))
    return V, F, uv, groups


def read_3ds(path):
    """The file as a loaders.MeshModel, Z up, in the file's own unit. NotReadable, in plain words, when it can't be."""
    path = Path(path)
    if path.stat().st_size > MAX_BYTES:
        raise NotReadable("it is too big")
    data = path.read_bytes()
    if len(data) < 6 or data[:2] != b"\x4d\x4d":
        raise NotReadable("it is not a 3DS file")
    materials, meshes, left = {}, [], Counter()
    size = min(len(data), max(6, struct.unpack_from("<I", data, 2)[0]))
    for kind, a, b in _chunks(data[:size], 6, size):
        if kind != 0x3D3D:
            continue
        for k, c, d in _chunks(data, a, b):
            if k == 0xAFFF:
                m = _Material(data, c, d)
                materials[m.name] = m
            elif k == 0x4000:
                name, p = _text(data, c, d)
                meshes += [(name, e, f) for k2, e, f in _chunks(data, p, d) if k2 == 0x4100]
    out, pictures = Gather(), {}
    for name, a, b in meshes:
        V, F, uv, groups = _mesh(data, a, b)
        if V is None or F is None:
            continue
        rest = np.ones(len(F), bool)
        for stem, faces in groups:
            faces = faces[faces < len(F)]
            rest[faces] = False
            m = materials.get(stem)
            image = None
            if m is not None and m.file and uv is not None and len(uv) == len(V):
                if m.file not in pictures:
                    pictures[m.file] = picture_beside(path.parent, m.file)
                    if pictures[m.file] is None:
                        left["picture that was not found"] += 1
                image = pictures[m.file]
            t = uv * m.size + m.move if image is not None else None
            out.add(V, F[faces], t, image, m.colour if m is not None else None, name)
        out.add(V, F[rest], None, None, None, name)
    return out.model(path, left, "3DS files don't say their unit: choose it under Units if the size is wrong")
