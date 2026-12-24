# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Marco Sumari Tellez and IngeTrazo contributors.
# Changed for PostTerra SketchMapper, 2026-12-18: IngeTrazo's core/live_cut.py ported to SketchMapper's buildings and
# models: the base and the pieces are kept as meshes in project.panel_data["live"] (saved, undone with the rest).
"""Live booleans: pieces that keep adding to, cutting or trimming a building or a model, and the result follows them.

Union, Subtract and Intersect throw their inputs away, so the result can never change afterwards. A live boolean
keeps them, in ``panel_data["live"]["b3" | "m7"]`` (the target's key):

* the **target** shows the result, and its record keeps its own shape untouched (``"base"``);
* each **piece** keeps its shape and what it does: union, subtract or intersect, in the order they were added. A piece
  is not a thing of the design (nothing exports it, nothing picks it); the Live tools show it as a ghost. *Opened* for
  editing it is a model again (``"open"``: its id) that Move, Rotate, Scale and Push/Pull change, and the result follows;
  closed, it goes back into the record.

Nothing is stored as a *change*: :func:`sync` looks at where things stand after every change, undo and redo and works
out again what no longer matches:

* the target moved or turned (the same shape elsewhere) -> its base and pieces go along;
* its shape is not the result we made -> it was changed: that is the new base;
* an open piece changed -> the result is made again;
* a piece that stops being closed, or a result that would leave nothing -> the last good result stays and ``"error"``
  says why, until it is put right;
* the target is gone -> its pieces come back as ordinary models.
"""
from __future__ import annotations

import copy

import numpy as np

from . import csg, panel_data
from . import solid_ops as so

KEY = "live"
OPS = ("union", "subtract", "intersect")
NAMES = {"union": "Union", "subtract": "Subtract", "intersect": "Intersect"}
ERRORS = {
    "not a solid": "That is not a solid — a group or component closed all round, with nothing nested inside",
    "no overlap": "The two solids do not overlap",
    "empty": "The operation leaves nothing",
    "cutter in a cut": "A live piece cannot act, or be acted on, in turn",
    "apart": "The result falls apart: a building stays one piece",
}
SOURCE = "live piece"  # an opened piece's model
TOL = 1e-5


# ---------------------------------------------------------------------------------------------- reading
def records(prj) -> dict:
    return panel_data.get(prj, KEY) or {}


def key_of(kind: str, iid) -> str:
    return f"{str(kind)[:1]}{int(iid)}"


def record_of(prj, kind: str, iid) -> dict | None:
    return records(prj).get(key_of(kind, iid))


def open_piece_of(prj, mid) -> tuple | None:
    """(target key, piece index) of the opened piece that model *mid* is, or None."""
    for key, rec in records(prj).items():
        for i, p in enumerate(rec["pieces"]):
            if p.get("open") == int(mid):
                return key, i
    return None


def clean_store(raw) -> dict:
    """The live records of a file: only well-formed ones."""
    out = {}
    if not isinstance(raw, dict):
        return out
    for key, rec in raw.items():
        try:
            if not (isinstance(key, str) and key[:1] in "bm" and key[1:].isdigit()):
                continue
            _mesh(rec["base"])
            pieces = [p for p in rec.get("pieces", []) if p.get("op") in OPS and len(_mesh(p)[1])]
            if pieces:
                out[key] = {**rec, "pieces": pieces}
        except (KeyError, TypeError, ValueError, IndexError):
            continue
    return out


# ---------------------------------------------------------------------------------------------- meshes as plain values
def _doc(mesh, palette, name: str = "") -> dict:
    V, F, UV, T = mesh
    d = {"v": np.round(np.asarray(V, float), 6).tolist(), "f": np.asarray(F, np.int64).tolist(),
         "t": np.asarray(T, np.int64).tolist(),
         "pal": [[[int(c) for c in colour[:3]], str(nm)] for colour, _image, nm in palette]}
    if UV is not None:
        d["uv"] = np.round(np.asarray(UV, float), 6).tolist()
    if name:
        d["name"] = name
    return d


def _mesh(d) -> tuple:
    V = np.asarray(d["v"], float).reshape(-1, 3)
    F = np.asarray(d["f"], np.int64).reshape(-1, 3)
    T = np.asarray(d["t"], np.int64).reshape(-1)
    UV = np.asarray(d["uv"], float).reshape(-1, 2) if d.get("uv") is not None else None
    if len(T) != len(F) or (len(F) and F.max() >= len(V)):
        raise ValueError("a damaged live mesh")
    return V, F, UV, T


def _pal(d) -> list:
    return [(tuple(c), None, nm) for c, nm in d.get("pal", [])] or [((200, 200, 200), None, "part0")]


def _moved(mesh, M) -> tuple:
    V, F, UV, T = mesh
    return V @ M[:3, :3].T + M[:3, 3], F, UV, T


def _current(prj, key) -> tuple | None:
    """(mesh, palette) of the target as it is now, or None when it is gone."""
    kind, iid = key[0], int(key[1:])
    if kind == "b":
        b = prj.building(iid)
        return None if b is None else (so.mesh_of_building(b), so._building_palette(prj))
    m = prj.model(iid)
    return None if m is None else (so.mesh_of_model(m), so._model_palette(m))


def _rigid(A, B):
    """The 4x4 move-and-turn taking points A onto B (same order), or None when there is none."""
    if A.shape != B.shape or not len(A):
        return None
    ca, cb = A.mean(axis=0), B.mean(axis=0)
    U, _S, Vt = np.linalg.svd((A - ca).T @ (B - cb))
    d = np.sign(np.linalg.det(Vt.T @ U.T)) or 1.0
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    t = cb - R @ ca
    reach = max(1.0, float(np.ptp(A, axis=0).max()))
    if np.abs(A @ R.T + t - B).max() > 1e-5 * reach:
        return None
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = R, t
    return M


# ---------------------------------------------------------------------------------------------- the result
def compute(rec, opened: dict | None = None) -> tuple:
    """The base with every piece applied in turn, as (mesh, palette) in world coordinates. *opened*: {piece index:
    (mesh, palette)} of pieces opened as models. ValueError (a key of ERRORS, or the engine's words) when it can't."""
    mesh, palette = _mesh(rec["base"]), _pal(rec["base"])
    look = [palette[0]]  # a hole's sides are the target's material showing, not the piece's
    for i, p in enumerate(rec["pieces"]):
        pm, pp = (opened or {}).get(i) or (_mesh(p), _pal(p))
        if not len(pm[1]) or not so._closed(pm[0], pm[1]):
            raise ValueError("not a solid")
        if p["op"] != "union":
            pp = look * max(1, len(pp))
        try:
            mesh, palette = so._joined(mesh, palette, pm, pp, p["op"])
        except csg.TooBig as e:
            raise ValueError(str(e)) from None
    if so._empty(mesh):
        raise ValueError("empty")
    return mesh, palette


def _put(prj, key, mesh, palette) -> None:
    """The target shows *mesh* (no undo step of its own). ValueError when a building can't take it."""
    kind, iid = key[0], int(key[1:])
    if kind == "b":
        if len(so._split_mesh(mesh)) > 1:
            raise ValueError("apart")
        try:
            so.solid_from_mesh(mesh[0], mesh[1])
        except so.FaceError:
            raise ValueError("not a solid") from None
        b = prj.building(iid)
        item = so._Item("b", iid, b.name or f"Building #{iid}", {iid}, set(), mesh, palette, b.layer, b.name)
    else:
        m = prj.model(iid)
        item = so._Item("m", iid, m.name, set(), {iid}, mesh, palette, m.layer, m.name)
    so._place(prj, mesh, palette, item, kind == "b")


def _remake(prj, key, rec, opened=None) -> dict:
    """*rec* with the result made again and shown (the last good one stays, with "error", when it can't)."""
    rec = dict(rec)
    try:
        mesh, palette = compute(rec, opened)
        _put(prj, key, mesh, palette)
    except ValueError as e:
        rec["error"] = str(e)
        return rec
    rec.pop("error", None)
    rec["res"] = np.round(_current(prj, key)[0][0], 6).tolist()
    return rec


def _opened(prj, rec) -> dict:
    out = {}
    for i, p in enumerate(rec["pieces"]):
        m = prj.model(p["open"]) if p.get("open") is not None else None
        if m is not None:
            out[i] = (so.mesh_of_model(m), so._model_palette(m))
    return out


def _store(prj, recs) -> None:
    panel_data.put(prj, checkpoint=False, **{KEY: recs or None})


# ---------------------------------------------------------------------------------------------- making one
def make(prj, piece, target, op: str) -> dict:
    """*piece* ("b"/"m", id) starts acting on *target* as *op* and leaves the design (kept in the target's record): one
    undo step. ValueError with a key of ERRORS (or the engine's words) when it can't."""
    if op not in OPS:
        raise ValueError(op)
    pk, tk = key_of(*piece), key_of(*target)
    recs = records(prj)
    if pk in recs or (piece[0] == "m" and open_piece_of(prj, piece[1])) or (
            target[0] == "m" and open_piece_of(prj, target[1])):
        raise ValueError("cutter in a cut")
    try:
        P, T = so._resolve(prj, piece), so._resolve(prj, target)
    except ValueError:
        raise ValueError("not a solid") from None
    so._check_free(prj, [P, T])
    rec = copy.deepcopy(recs[tk]) if tk in recs else {"base": _doc(T.mesh, T.palette), "pieces": []}
    rec["pieces"].append({**_doc(P.mesh, P.palette, P.name or "Piece"), "op": op})
    if op != "union":
        try:
            both, _p = so._joined(T.mesh, T.palette, P.mesh, P.palette, "intersect")
        except csg.TooBig as e:
            raise ValueError(str(e)) from None
        if so._empty(both):
            raise ValueError("no overlap")
    mesh, palette = compute(rec, _opened(prj, rec))  # refused before anything changes
    if T.kind == "b" and len(so._split_mesh(mesh)) > 1:
        raise ValueError("apart")
    with so._OneStep(prj):
        if piece[0] == "b":
            prj.remove_items([piece[1]], [], doors=False)
        else:
            prj.remove_models([piece[1]])
        rec = _remake(prj, tk, rec, _opened(prj, rec))
        _store(prj, {**records(prj), tk: rec})
    return rec


# ---------------------------------------------------------------------------------------------- keeping up
_seen: dict = {}  # key -> (the record object, its result as an array): no list-to-array work when nothing changed


def sync(prj) -> bool:
    """Bring every live boolean up to date (no undo step of its own: it belongs to the change that made it needed).
    True when anything changed."""
    recs = records(prj)
    if not recs:
        return False
    out, changed = {}, False
    for key, rec in recs.items():
        cur = _current(prj, key)
        if cur is None:  # the target is gone: its pieces show again
            _release(prj, rec)
            changed = True
            continue
        new = rec
        V = cur[0][0]
        seen = _seen.get(key)
        res = seen[1] if seen is not None and seen[0] is rec else np.asarray(rec.get("res", []), float).reshape(-1, 3)
        dirty = bool(rec.get("dirty"))
        if res.shape != V.shape or np.abs(res - V).max(initial=0.0) > TOL:
            M = _rigid(res, V)
            new = copy.deepcopy(rec)
            if M is not None:  # moved or turned: the base and the closed pieces go along
                new["base"] = _doc(_moved(_mesh(rec["base"]), M), _pal(rec["base"]))
                for p in new["pieces"]:
                    if p.get("open") is None:
                        p.update(_doc(_moved(_mesh(p), M), _pal(p)))
                new["res"] = np.round(V, 6).tolist()
                dirty = dirty or any(p.get("open") is not None for p in new["pieces"])
            else:  # changed: that is the new base
                new["base"] = _doc(cur[0], cur[1])
                dirty = True
        opened = _opened(prj, new)
        for i, (pm, pp) in opened.items():
            p = new["pieces"][i]
            was = _mesh(p)[0]
            if was.shape != pm[0].shape or np.abs(was - pm[0]).max(initial=0.0) > TOL:
                new = copy.deepcopy(new) if new is rec else new
                new["pieces"][i].update(_doc(pm, pp))
                dirty = True
        gone = [i for i, p in enumerate(new["pieces"]) if p.get("open") is not None and i not in opened]
        if gone:  # an opened piece was erased: the result is made again without it
            new = copy.deepcopy(new) if new is rec else new
            new["pieces"] = [p for i, p in enumerate(new["pieces"]) if i not in gone]
            dirty = True
        if dirty:
            new = dict(new)
            new.pop("dirty", None)
            if not new["pieces"]:
                _put_base(prj, key, new)
                changed = True
                continue
            new = _remake(prj, key, new, _opened(prj, new))
        if new is not rec:
            changed = True
        out[key] = new
        _seen[key] = (new, np.asarray(new.get("res", []), float).reshape(-1, 3))
    if changed:
        _store(prj, out)
    return changed


def _put_base(prj, key, rec) -> None:
    try:
        _put(prj, key, _mesh(rec["base"]), _pal(rec["base"]))
    except ValueError:
        pass


def _release(prj, rec, only=None) -> list:
    """The pieces of *rec* (or those at the indexes *only*) back in the design as ordinary models; their ids."""
    from .loaders import MeshPart  # noqa: F401 - (so._model_parts makes them)

    ids = []
    for i, p in enumerate(rec["pieces"]):
        if only is not None and i not in only:
            continue
        if p.get("open") is not None and prj.model(p["open"]) is not None:
            ids.append(p["open"])
            continue
        m = prj._add_geo_model(p.get("name") or "Piece", so._model_parts(_mesh(p), _pal(p)), "live piece")
        ids.append(m.id)
    return ids


def removed(prj, bids, mids) -> None:
    """Buildings and models went (panel_data.removed, inside their undo step): a target's pieces come back as models,
    an opened piece that was erased leaves its live boolean."""
    recs = records(prj)
    if not recs:
        return
    gone = {key_of("b", i) for i in bids} | {key_of("m", i) for i in mids}
    mids = {int(i) for i in mids}
    out, changed = {}, False
    for key, rec in recs.items():
        if key in gone:
            _release(prj, rec)
            changed = True
            continue
        if any(p.get("open") in mids for p in rec["pieces"]):
            rec = {**rec, "pieces": [p for p in rec["pieces"] if p.get("open") not in mids], "dirty": True}
            changed = True
        out[key] = rec
    if changed:
        _store(prj, out)


# ---------------------------------------------------------------------------------------------- the right-click menu
def _with_step(prj, fn):
    with so._OneStep(prj):
        return fn()


def apply(prj, key) -> bool:
    """Apply Live Boolean: the result stays as plain geometry and its pieces leave (one undo step)."""
    recs = records(prj)
    if key not in recs:
        return False

    def go():
        rec = recs[key]
        opened = [p["open"] for p in rec["pieces"] if p.get("open") is not None]
        _store(prj, {k: v for k, v in recs.items() if k != key})
        if opened:
            prj.remove_models(opened)
        return True
    return _with_step(prj, go)


def remove(prj, key) -> bool:
    """Remove Live Boolean: the target is whole again and its pieces come back as ordinary models (one undo step)."""
    recs = records(prj)
    if key not in recs:
        return False

    def go():
        rec = recs[key]
        _store(prj, {k: v for k, v in recs.items() if k != key})
        _put_base(prj, key, rec)
        _release(prj, rec)
        return True
    return _with_step(prj, go)


def take_out(prj, key, i) -> int | None:
    """Take Out of the Live Boolean: piece *i* comes back as an ordinary model and the result is made again without it
    (one undo step). The new model's id."""
    recs = records(prj)
    if key not in recs or not 0 <= i < len(recs[key]["pieces"]):
        return None

    def go():
        rec = copy.deepcopy(recs[key])
        mid = _release(prj, rec, only={i})[0]
        rec["pieces"] = [p for k, p in enumerate(rec["pieces"]) if k != i]
        if not rec["pieces"]:
            _put_base(prj, key, rec)
            _store(prj, {k: v for k, v in records(prj).items() if k != key})
        else:
            rec = _remake(prj, key, rec, _opened(prj, rec))
            _store(prj, {**records(prj), key: rec})
        return mid
    return _with_step(prj, go)


def set_op(prj, key, i, op) -> bool:
    """Live Operation: piece *i* does *op* now; the result follows (one undo step)."""
    recs = records(prj)
    if key not in recs or op not in OPS or not 0 <= i < len(recs[key]["pieces"]):
        return False
    if recs[key]["pieces"][i]["op"] == op:
        return False

    def go():
        rec = copy.deepcopy(recs[key])
        rec["pieces"][i]["op"] = op
        _store(prj, {**records(prj), key: _remake(prj, key, rec, _opened(prj, rec))})
        return True
    return _with_step(prj, go)


def open_piece(prj, key, i) -> int | None:
    """Edit Piece: piece *i* becomes a model for the ordinary tools (one undo step); its id."""
    recs = records(prj)
    if key not in recs or not 0 <= i < len(recs[key]["pieces"]):
        return None
    p = recs[key]["pieces"][i]
    if p.get("open") is not None and prj.model(p["open"]) is not None:
        return p["open"]

    def go():
        rec = copy.deepcopy(recs[key])
        m = prj._add_geo_model(p.get("name") or "Piece", so._model_parts(_mesh(p), _pal(p)), SOURCE)
        rec["pieces"][i]["open"] = m.id
        _store(prj, {**records(prj), key: rec})
        return m.id
    return _with_step(prj, go)


def close_pieces(prj, keep=()) -> bool:
    """The opened pieces (but those models in *keep*) go back into their records, hidden again; no undo step of its
    own (an undo opens them again as they were). True when any closed."""
    recs = records(prj)
    keep = {int(i) for i in keep}
    out, close, changed = {}, [], False
    for key, rec in recs.items():
        if not any(p.get("open") is not None and p["open"] not in keep for p in rec["pieces"]):
            out[key] = rec
            continue
        rec = copy.deepcopy(rec)
        for p in rec["pieces"]:
            mid = p.get("open")
            if mid is None or mid in keep:
                continue
            m = prj.model(mid)
            if m is not None:
                p.update(_doc(so.mesh_of_model(m), so._model_palette(m)))
                close.append(mid)
            p.pop("open", None)
        out[key] = _remake(prj, key, rec, _opened(prj, rec))
        changed = True
    if changed:
        _store(prj, out)  # first: the models below are no longer pieces when they go
        if close:
            had, old = "checkpoint" in vars(prj), vars(prj).get("checkpoint")
            prj.checkpoint = lambda: None
            try:
                prj.remove_models(close)
            finally:
                if had:
                    prj.checkpoint = old
                else:
                    del prj.checkpoint
    return changed


# ---------------------------------------------------------------------------------------------- which piece is where
def pieces_shown(prj) -> list:
    """[(target key, piece index, mesh)] of the pieces that are not opened (the ghosts)."""
    out = []
    for key, rec in records(prj).items():
        for i, p in enumerate(rec["pieces"]):
            if p.get("open") is None:
                out.append((key, i, _mesh(p)))
    return out


def ray_hits(mesh, o, d) -> float | None:
    """How far along the ray (o, unit d) it first meets the triangles of *mesh*, or None (Moller-Trumbore)."""
    V, F = mesh[0], mesh[1]
    if not len(F):
        return None
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    e1, e2 = b - a, c - a
    p = np.cross(d, e2)
    det = (e1 * p).sum(axis=1)
    ok = np.abs(det) > 1e-12
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    s = o - a
    u = (s * p).sum(axis=1) * inv
    q = np.cross(s, e1)
    v = (q * d).sum(axis=1) * inv
    t = (q * e2).sum(axis=1) * inv
    hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-9)
    return float(t[hit].min()) if hit.any() else None


def on_surface(mesh, point, tol: float = 1e-3) -> bool:
    """Whether *point* lies on one of the triangles of *mesh* (within *tol*): a hole's side a piece made."""
    V, F = mesh[0], mesh[1]
    if not len(F):
        return False
    pt = np.asarray(point, float)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    n = np.cross(b - a, c - a)
    ln = np.linalg.norm(n, axis=1)
    good = ln > 1e-12
    n = n[good] / ln[good, None]
    a, b, c = a[good], b[good], c[good]
    dist = ((pt - a) * n).sum(axis=1)
    near = np.abs(dist) <= tol
    if not near.any():
        return False
    p = pt - dist[:, None] * n
    for x, y, z, q, nn in zip(a[near], b[near], c[near], p[near], n[near]):
        if all(np.dot(np.cross(e1 - e0, q - e0), nn) >= -tol * np.linalg.norm(e1 - e0)
               for e0, e1 in ((x, y), (y, z), (z, x))):
            return True
    return False
