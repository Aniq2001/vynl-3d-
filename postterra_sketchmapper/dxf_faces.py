"""The design as a 3D AutoCAD drawing with its faces (no Qt): the outline export (export.export_dxf_3d) has edges only.

Every visible building, roof, model, room wall and sticker becomes polyface meshes (or single 3D faces), one for each
colour, on a layer named after its tag and in the tag's colour. The lines that only cut a flat face into triangles are
marked hidden. Free lines go along. Metres, Z up, in real-world coordinates when the design has them. A surface with a
picture gets the picture's average colour: a DXF file holds no pictures."""
from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np

from . import export_nodes as en
from . import group_tags

KINDS = {"polyface": "Polyface meshes", "3dface": "3D faces"}
MAX_FACES = 30_000  # in one polyface mesh: AutoCAD counts its corners with 15 bits
MAX_ALL = 1_000_000
FLAT_DEG = 0.5


def layer_name(tag: str) -> str:
    """A tag's name as AutoCAD takes it."""
    return re.sub(r'[<>/\\":;?*|=`,\x00-\x1f]', "_", str(tag)).strip()[:250] or "0"


def _hidden_edges(V, F) -> np.ndarray:
    """(M, 3) bool: edge k (corner k to k + 1) of a triangle has a triangle in the same plane on its other side."""
    out = np.zeros((len(F), 3), bool)
    if len(F) < 2:
        return out
    t = V[F]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-300)[:, None]
    a = F.ravel()
    b = np.roll(F, -1, axis=1).ravel()
    size = int(F.max()) + 1
    key = np.minimum(a, b) * size + np.maximum(a, b)
    order = np.argsort(key, kind="stable")
    _u, start, count = np.unique(key[order], return_index=True, return_counts=True)
    s = start[count == 2]
    i, j = order[s], order[s + 1]
    flat = np.einsum("ij,ij->i", n[i // 3], n[j // 3]) > np.cos(np.radians(FLAT_DEG))
    for e in (i[flat], j[flat]):
        out[e // 3, e % 3] = True
    return out


def _colour(piece) -> tuple:
    if piece.image is None:
        return tuple(piece.color)
    img = piece.image[:: max(1, piece.image.shape[0] // 128), :: max(1, piece.image.shape[1] // 128)].astype(float)
    w = img[..., 3:4] / 255.0 if img.shape[2] == 4 else np.ones((*img.shape[:2], 1))
    mean = (img[..., :3] * w).sum(axis=(0, 1)) / max(float(w.sum()), 1e-9)
    return tuple(int(round(c * t / 255.0)) for c, t in zip(mean, piece.color))


def _tag_of(prj, node) -> str:
    if node.key[0] in ("building", "model"):
        return group_tags.tag_of(prj, node.key[0], node.item.id) or "0"
    return {"room": "Rooms", "sticker": "Stickers", "scan": "Scan"}[node.key[0]]


def export_faces(prj, path, kind: str = "polyface") -> dict:
    """Write the drawing; returns {"things", "faces", "lines"}."""
    import ezdxf
    from ezdxf import colors

    from . import lines3d

    if kind not in KINDS:
        raise ValueError(f"The kind is one of {', '.join(KINDS)}.")
    nodes = en.scene_nodes(prj)
    hidden = prj.hidden_items()[1]
    lines = [m for m in lines3d.line_models(prj) if m.id not in hidden]
    if not nodes and not lines:
        raise ValueError("There is nothing to export yet: draw a building or place a model first.")
    total = sum(len(p.faces) for n in nodes for p in n.pieces)
    if total > MAX_ALL:
        raise ValueError(f"The design has {total:,} triangles; a DXF drawing can have up to {MAX_ALL:,}. Hide the "
                         "heavy models, or export a 3D model (GLB, OBJ) instead.")
    doc = ezdxf.new("R2010")
    doc.units = ezdxf.units.M
    space = doc.modelspace()
    off = np.asarray(prj.offset, float)[:3]
    tags = {lay.name: lay for lay in prj.layers}
    done: dict = {}

    def layer(tag: str) -> tuple:
        """(the drawing's layer, its colour)."""
        if tag not in done:
            name = layer_name(tag)
            rgb = tuple(tags[tag].color) if tag in tags else (150, 150, 150)
            taken = {n.lower() for n, _c in done.values()}
            base, k = name, 2
            while name.lower() in taken:
                name, k = f"{base} {k}", k + 1
            if name == "0":
                rgb = None  # layer 0 stays as every drawing has it
            elif not doc.layers.has_entry(name):
                doc.layers.add(name, true_color=colors.rgb2int(rgb))
            done[tag] = (name, rgb)
        return done[tag]

    def look(tag, rgb, opacity=1.0) -> dict:
        name, own = layer(tag)
        out = {"layer": name}
        if own != tuple(rgb):
            out["true_color"] = colors.rgb2int(tuple(int(c) for c in rgb))
        if opacity < 0.995:
            out["transparency"] = colors.float2transparency(1.0 - opacity)
        return out

    n_faces = 0
    for node in nodes:
        tag = _tag_of(prj, node)
        same: dict = {}
        for p in node.pieces:
            same.setdefault((_colour(p), round(p.opacity, 2)), []).append(p)
        for (rgb, opacity), pieces in same.items():
            V, F = en.welded(*en.Node(node.key, "", pieces).mesh())
            attribs = look(tag, rgb, opacity)
            hide = _hidden_edges(V, F)
            n_faces += len(F)
            V = V + off
            for at in range(0, len(F), MAX_FACES if kind == "polyface" else max(len(F), 1)):
                part, dark = F[at:at + MAX_FACES] if kind == "polyface" else F, hide[at:at + MAX_FACES]
                if kind == "polyface":
                    for v, f, d in _chunks(V, part, dark):
                        _polyface(space, v, f, d, attribs)
                else:
                    for tri, d in zip(V[part].tolist(), hide.tolist()):
                        # edge 3 has no length (the last corner is there twice), edge 4 runs back to the first
                        flags = d[0] * 1 + d[1] * 2 + d[2] * 8
                        space.add_3dface(tri, {**attribs, "invisible_edges": flags} if flags else attribs)
    n_lines = 0
    for m in lines:
        rgb = next((tuple(p.color) for p in m.parts if p.color is not None), (40, 40, 40))
        attribs = look(group_tags.tag_of(prj, "model", m.id), rgb)
        for pts, closed in lines3d.runs_of(m):
            pts = (np.asarray(pts, float) + off).tolist()
            n_lines += 1
            if len(pts) == 2:
                space.add_line(*pts, attribs)
            else:
                space.add_polyline3d(pts, close=bool(closed), dxfattribs=attribs)
    path = Path(path)
    part = path.with_name(path.name + ".part")
    try:
        doc.saveas(part)
        os.replace(part, path)
    finally:
        part.unlink(missing_ok=True)
    return {"things": len(nodes), "faces": n_faces, "lines": n_lines}


def _chunks(V, F, hide):
    """Pieces of the mesh with their own corners, no more of them than a polyface mesh can have."""
    used, inv = np.unique(F.ravel(), return_inverse=True)
    if len(used) <= MAX_FACES or len(F) < 2:
        yield V[used], np.asarray(inv).reshape(-1, 3), hide
        return
    half = len(F) // 2
    yield from _chunks(V, F[:half], hide[:half])
    yield from _chunks(V, F[half:], hide[half:])


def _polyface(space, V, F, hide, attribs) -> None:
    """A POLYFACE written corner by corner: ezdxf's own append_faces can't mark hidden edges."""
    pf = space.add_polyface(attribs)
    inner = {k: v for k, v in attribs.items() if k != "transparency"}
    rows = [pf._new_compound_entity("VERTEX", {**inner, "location": v, "flags": 64 + 128}) for v in V.tolist()]
    signs = np.where(hide, -1, 1) * (F + 1)
    rows += [pf._new_compound_entity("VERTEX", {**inner, "location": (0, 0, 0), "flags": 128, "vtx0": a, "vtx1": b,
                                                "vtx2": c}) for a, b, c in signs.tolist()]
    pf.vertices.extend(rows)
    pf.update_count(len(V), len(F))
