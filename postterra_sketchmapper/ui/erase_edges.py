"""The Eraser takes what its edge, line or label is clicked on (a part of the main window).

A click in the middle of a face deletes nothing: it says how to delete the whole thing. A click right on a line of a
building or its roof takes that line, never the block: two blocks that meet flush there become one, any other line is
hidden (line_erase.py). Of an exploded building (loose_faces.py) an edge goes with the faces it bounds (face_pick.without).
A side of a drawn flat face opens the face, its other sides stay. Only a model or a closed group goes as a whole, as a
component does in SketchUp. A line drawn on a face goes as before (sketchtools._coplanar_edge_at).

A drag sweeps: guides, labels, dimensions, stickers and lines go as the mouse crosses them; models and groups whose edge
it crosses light up, and go when the button is let go (Esc puts all back). With Ctrl it softens the edges it crosses,
with Shift it hides them, with Alt it shows them again. A sweep is one undo step."""
from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import Qt

from .. import line_erase
from ..lines3d import is_lines, runs_of, segments
from ..solid import mark_key
from .facetools import drawn_edges, solid_edge_lines
from .more_drawing import _addr
from .sketchup_extras import project_to_display

ERASE_PX = 6.0  # this near an edge (screen pixels) is on it
HOW_TO_DELETE = ("Nothing erased: click right on an edge, a line or a label. To delete the whole thing, select it and "
                 "press Delete")
LINE_GONE = {"joined": "Line erased: the two blocks are one now", "hidden": "Line erased: the block stays",
             "shared": "Line erased: the two faces are one now", "open": "Line erased: the other lines stay",
             "gone": "Line erased"}
SWEEPS = {"soft": "softened", "hidden": "hidden", "hard": "shown again"}


def _edge_through(s, q, way, tol: float = 0.05):
    """The edge of solid *s* that runs along *way* through point *q* (within *tol* metres), else None."""
    q, way = np.asarray(q, float), np.asarray(way, float)
    n = float(np.linalg.norm(way))
    best = None
    for e in s._edge_faces():
        A, B = s.vertices[e[0]], s.vertices[e[1]]
        d = B - A
        size = float(np.linalg.norm(d))
        if size < 1e-9 or (n > 1e-9 and abs(float(d @ way)) / (size * n) < 0.999):
            continue
        t = min(max(float((q - A) @ d) / size ** 2, 0.0), 1.0)
        gap = float(np.linalg.norm(A + t * d - q))
        if gap <= tol and (best is None or gap < best[0]):
            best = (gap, e)
    return None if best is None else best[1]


def _segments(lines) -> tuple:
    """(starts, ends) of the pieces of some polylines."""
    a = [np.asarray(p, float)[:-1] for p in lines if len(p) > 1]
    b = [np.asarray(p, float)[1:] for p in lines if len(p) > 1]
    return (np.vstack(a), np.vstack(b)) if a else (np.zeros((0, 3)), np.zeros((0, 3)))


def mesh_segments(mesh) -> tuple:
    """(starts, ends) of the line cells of a PolyData."""
    lines, rows, i = np.asarray(mesh.lines), [], 0
    if len(lines) and len(lines) % 3 == 0 and np.all(lines[::3] == 2):  # two points each, as feature edges are
        k = lines.reshape(-1, 3)[:, 1:]
    else:
        while i < len(lines):
            n = int(lines[i])
            ids = lines[i + 1:i + 1 + n]
            rows += list(zip(ids[:-1], ids[1:]))
            i += n + 1
        k = np.array(rows, int).reshape(-1, 2)
    P = np.asarray(mesh.points, float)
    return P[k[:, 0]], P[k[:, 1]]


class EraseEdges:
    # ------------------------------------------------------------------ is the mouse on an edge of it?
    def _er_px(self) -> float:
        try:
            return ERASE_PX * float(self.plotter.interactor.devicePixelRatioF() or 1.0)
        except AttributeError:
            return ERASE_PX

    def _er_near(self, x, y, A, B, hit, px=None):
        """The number of the piece A[i]-B[i] under the mouse that is on the face *hit* (so not one behind it)."""
        if not len(A):
            return None
        px = self._er_px() if px is None else px
        ren = self._renderer_at(x, y)
        a, fa = project_to_display(ren, A)
        b, fb = project_to_display(ren, B)
        d, m = b - a, np.array([x, y], float)
        t = np.clip(((m - a) * d).sum(axis=1) / np.maximum((d ** 2).sum(axis=1), 1e-12), 0.0, 1.0)
        far = np.where(fa & fb, np.linalg.norm(a + d * t[:, None] - m, axis=1), np.inf)
        order = np.flatnonzero(far <= px)
        if not len(order):
            return None
        pos, n = np.asarray(hit["pos"], float)[:3], np.asarray(hit["normal"], float)[:3]
        o, ray = self._display_ray(x, y)
        o2, ray2 = self._display_ray(x + 1.0, y)
        depth = float((pos - o) @ ray)
        per_px = float(np.linalg.norm((o2 + ray2 * depth) - (o + ray * depth)))
        tol = max(2.0 * per_px, 0.005)
        for i in order[np.argsort(far[order])]:
            q = self._er_at(A[i], B[i], o, ray)
            if abs(float((q - pos) @ n)) <= tol:
                return int(i)
        return None

    @staticmethod
    def _er_at(a, b, o, ray) -> np.ndarray:
        """The point of the piece a-b nearest the mouse's ray."""
        from ..modeling import line_ray_param

        size = float(np.linalg.norm(b - a))
        if size < 1e-9:
            return np.asarray(a, float)
        u = (b - a) / size
        return a + u * float(np.clip(line_ray_param(a, u, o, ray), 0.0, size))

    def _er_key(self, hit):
        """What a hit is: ("model", id), ("roof", building id), ("building", id) or None (a scan, the ground photo)."""
        if hit is None or self._is_ground_model_hit(hit):
            return None
        if hit.get("mid") is not None:
            return "model", int(hit["mid"])
        if hit.get("bid") is None:
            return None
        b = self.project.building(hit["bid"])
        return ("roof" if hit.get("roof") and b is not None and b.roof is not None else "building"), int(hit["bid"])

    def _er_lines(self, key) -> tuple:
        """(starts, ends) of the edges drawn on a thing."""
        kind, iid = key
        if kind == "model":
            rows = self._model_edges(lambda m: m.id == iid)
            got = [mesh_segments(p) for _m, p in rows]
            return (np.vstack([g[0] for g in got]), np.vstack([g[1] for g in got])) if got else _segments([])
        s = self.project.view_solid(iid)
        return _segments(solid_edge_lines(s, float(getattr(self, "soften_angle", 20.0))))

    def _er_on_edge(self, x, y, hit, outline=True):
        """The thing whose edge is under the mouse, as _er_key gives it, or None: an edge of the face that is hit, or
        (*outline*) where the thing ends in the view, the nearer one of the two sides."""
        if self._in_plan(x, y):
            return self._er_plan_edge(x, y)
        key = self._er_key(hit)
        if key is not None and key[0] == "model" and is_lines(self.project.model(key[1])):
            return key  # a 3D line: the mouse is on it
        if key is not None and self._er_near(x, y, *self._er_lines(key), hit) is not None:
            return key
        if not outline:
            return None
        o, ray = self._display_ray(x, y)
        seen = []
        for k in range(8):
            t, r = math.pi * k / 4, self._er_px()
            h = self._model_hit(x + r * math.cos(t), y + r * math.sin(t))
            other = self._er_key(h)
            if other is not None and other != key:
                seen.append((float((np.asarray(h["pos"], float) - o) @ ray), other))
            elif other is None and key is not None:
                return key  # the sky or the ground next to it
        if not seen:
            return None
        depth, other = min(seen)
        if key is None:
            return other
        here = float((np.asarray(hit["pos"], float) - o) @ ray)
        return key if here <= depth else other

    # ------------------------------------------------------------------ one edge of an exploded building
    def _er_apart(self, key) -> bool:
        b = self.project.building(key[1]) if key is not None and key[0] == "building" else None
        return b is not None and b.exploded and self._loose(b.id)

    def _er_loose_edge(self, x, y, hit, outline=True):
        """(building, end, end) of the edge under the mouse on an exploded building, or None: an edge of the face that
        is hit, or (*outline*) one where a nearer face of it ends in the view."""
        from ..project import _solid_of

        if not any(b.exploded for b in self.project.buildings) or self._in_plan(x, y):
            return None

        def on(h):
            key = self._er_key(h)
            if not self._er_apart(key):
                return None
            s = _solid_of(self.project.building(key[1]))
            pairs = np.array(drawn_edges(s, float(getattr(self, "soften_angle", 20.0))), int).reshape(-1, 2)
            A, B = s.vertices[pairs[:, 0]], s.vertices[pairs[:, 1]]
            i = self._er_near(x, y, A, B, h)
            return None if i is None else (key[1], tuple(A[i].tolist()), tuple(B[i].tolist()))

        got = on(hit)
        if got is not None or not outline:
            return got
        o, ray = self._display_ray(x, y)
        here = math.inf if self._er_key(hit) is None else float((np.asarray(hit["pos"], float) - o) @ ray)
        best = None
        for k in range(8):
            t, r = math.pi * k / 4, self._er_px()
            h = self._model_hit(x + r * math.cos(t), y + r * math.sin(t))
            got = on(h)
            if got is not None:
                depth = float((np.asarray(h["pos"], float) - o) @ ray)
                if depth < here + 0.01 and (best is None or depth < best[0]):
                    best = depth, got
        return None if best is None else best[1]

    def _er_choose(self, rows) -> bool:
        """The edges *rows* lit up (the faces and edges that are chosen, ui/face_select.py)."""
        from .. import face_pick as fp

        edges = set()
        for bid, a, b in rows:
            part = ("b", bid, "walls")
            s = self._fs_solid(part)
            e = None if s is None else fp.find_edge(s, a, b)
            if e is not None:
                edges.add((part, e))
        self._fs_set((), edges, say=False)
        return bool(edges)

    def _er_delete_edges(self, rows) -> bool:
        """Erase edges of exploded buildings (one undo step)."""
        if not self._er_choose(rows):
            return False
        try:
            self._fs_delete()
        except ValueError as e:
            self._fs_clear()
            self.plotter.render()
            self.statusBar().showMessage(str(e))
            return False
        return True

    def _er_plan_edge(self, x, y):
        from ..walls import nearest_wall

        found = self._md_line_at(x, y) if self._md_ready() else None
        if found is not None:
            obj = next(o for a, o in zip(self.model_actors, self.model_objs) if _addr(a) == _addr(found[0]))
            return "model", int(obj.model_id)
        p = self._ground_point(x, y)
        if p is None:
            return None
        ren = self._renderer_at(x, y)
        mpp = 2 * ren.GetActiveCamera().GetParallelScale() / max(ren.GetSize()[1], 1)
        hit = nearest_wall(self.project.buildings, np.asarray(p[:2], float), self._er_px() * mpp,
                           skip=self._hidden_now()[0])
        return None if hit is None else ("building", int(hit[0]))

    # ------------------------------------------------------------------ one line of a block or a flat face
    def _er_segment(self, key, x, y, hit):
        """(start, end, the place under the mouse) of the line of the thing *key* at the mouse, or None."""
        A, B = self._er_lines(key)
        if not len(A):
            return None
        o, ray = self._display_ray(x, y)
        tries = [] if self._er_key(hit) is None else [(hit, None)]
        r = self._er_px()
        for k in range(8):  # just beside it: the faces round the mouse
            t = math.pi * k / 4
            h = self._model_hit(x + r * math.cos(t), y + r * math.sin(t))
            if self._er_key(h) is not None and self._er_key(h)[1] == key[1]:
                tries.append((h, 2 * r))
        for h, px in tries:
            i = self._er_near(x, y, A, B, h, px)
            if i is not None:
                return A[i], B[i], self._er_at(A[i], B[i], o, ray)
        return None

    def _er_piece(self, mid, x, y):
        """As _er_segment, for a 3D line: its piece nearest the mouse on the screen."""
        A, B = segments(runs_of(self.project.model(mid)))
        ren = self._renderer_at(x, y)
        (a, fa), (b, fb) = project_to_display(ren, A), project_to_display(ren, B)
        d, p = b - a, np.array([x, y], float)
        t = np.clip(((p - a) * d).sum(axis=1) / np.maximum((d ** 2).sum(axis=1), 1e-12), 0.0, 1.0)
        far = np.where(fa & fb, np.linalg.norm(a + d * t[:, None] - p, axis=1), np.inf)
        if not len(far) or not np.isfinite(far.min()):
            return None
        i = int(np.argmin(far))
        return A[i], B[i], self._er_at(A[i], B[i], *self._display_ray(x, y))

    def _er_is_line_thing(self, key) -> bool:
        """Do this thing's lines go one by one: a building, a drawn flat face or a 3D line not shut in a group?"""
        if key[0] == "model":
            m = self.project.model(key[1])
            return m is not None and (is_lines(m) or line_erase.is_drawn_face(m)) and (
                not self.project.groups or self._group_target("model", key[1]) is None)
        return self._loose(key[1])

    def _er_take_line(self, key, x, y, hit) -> bool:
        """The line of *key* under the mouse goes, the rest of the thing stays. One undo step."""
        prj = self.project
        line = key[0] == "model" and is_lines(prj.model(key[1]))
        if self._in_plan(x, y) and not line:
            self.statusBar().showMessage("Nothing erased: erase lines in the 3D view. To delete the whole thing, select "
                                         "it and press Delete")
            return False
        locked = prj.locked_items()
        if key[1] in locked[1 if key[0] == "model" else 0]:
            self.statusBar().showMessage("That is on a locked layer: unlock it to erase it")
            return False
        found = self._er_piece(key[1], x, y) if line else self._er_segment(key, x, y, hit)
        if found is None:
            self.statusBar().showMessage(HOW_TO_DELETE)
            return False
        a, b, q = found
        chosen = (set(self._selected_building_ids()), set(self.selected_models))
        try:
            if line:
                what = "open" if line_erase.erase_piece(prj, key[1], q) else "gone"
            elif key[0] == "model":
                got = line_erase.erase_side(prj, key[1], q, self._hidden_now()[1] | set(self.outside_context()[1]))
                what = "shared" if got["what"] == "joined" else got["what"]
            else:
                off = set(self._hidden_now()[0]) | set(locked[0])
                others = [i.id for i in prj.buildings if i.id not in off and self._loose(i.id)]
                what = line_erase.erase_line(prj, key[1], a, b, q, others, hide=False)
                if what == "crease":  # SketchUp: the edge goes with the two faces that meet on it (owner's video 18 Dec)
                    return self._er_open_block(key[1], a, b, q)
        except ValueError as e:
            self.statusBar().showMessage(str(e))
            return False
        if not what:
            self.statusBar().showMessage(HOW_TO_DELETE)
            return False
        self._items_after_change([i for i in chosen[0] if prj.building(i) is not None],
                                 {i for i in chosen[1] if prj.model(i) is not None}, "Erased a line")
        self.statusBar().showMessage(LINE_GONE[what] + " (Ctrl+Z to undo)" + (
            " · to take its faces away too, Explode the block first (Ctrl+Shift+G)"
            if what == "hidden" and key[0] == "building" else ""))
        return True

    def _er_take_face(self, bid, hit) -> bool:
        """The Eraser on a face of a block: that face goes, its edges stay (the owner, 18 December: "erase the faces
        only"). The block is taken apart into loose faces first (Explode); both are one undo step."""
        from ..project import _solid_of
        from ..solid_ops import _OneStep

        prj = self.project
        b0 = prj.building(bid)
        if b0 is None or bid in prj.locked_items()[0]:
            self.statusBar().showMessage("That is on a locked layer: unlock it to erase it")
            return False
        if not self._loose(bid):
            self.statusBar().showMessage(HOW_TO_DELETE)
            return False
        steps = len(prj._undo)
        try:
            with _OneStep(prj):
                if not b0.exploded:
                    prj.explode_buildings([bid])
                s = _solid_of(prj.building(bid))
                f = s.face_at(np.asarray(hit["pos"], float)[:3], np.asarray(hit["normal"], float)[:3], tol=0.1)
                if f is None:
                    raise ValueError(HOW_TO_DELETE)
                self._fs_set({(("b", bid, "walls"), f)}, set(), say=False)
                self._fs_delete()
        except ValueError as err:
            while len(prj._undo) > steps:  # nothing changed
                prj.undo()
            self._fs_clear()
            self._after_model_change()
            self.statusBar().showMessage(str(err))
            return False
        return True

    def _er_open_block(self, bid, a, b, q) -> bool:
        """SketchUp's Eraser on an edge of a block: the edge goes and the two faces that meet on it go with it, so
        the block stands open (the owner's video of 18 December). The block is taken apart into loose faces first
        (Explode); both are one undo step."""
        from .. import face_pick as fp
        from ..project import _solid_of
        from ..solid_ops import _OneStep

        prj = self.project
        steps = len(prj._undo)
        try:
            with _OneStep(prj):
                if not prj.building(bid).exploded:
                    prj.explode_buildings([bid])
                s = _solid_of(prj.building(bid))
                e = fp.find_edge(s, a, b, tol=1e-3) or _edge_through(s, q, np.asarray(b, float) - np.asarray(a, float))
                if e is None:
                    raise ValueError(HOW_TO_DELETE)
                self._er_choose([(bid, tuple(s.vertices[e[0]].tolist()), tuple(s.vertices[e[1]].tolist()))])
                self._fs_delete()
        except ValueError as err:
            while len(prj._undo) > steps:  # nothing changed
                prj.undo()
            self._fs_clear()
            self._after_model_change()
            self.statusBar().showMessage(str(err))
            return False
        return True

    # ------------------------------------------------------------------ a click
    def _er_click(self, x, y, hit) -> bool:
        """sketchtools._erase_at, once labels, stickers and lines on faces are ruled out."""
        edge = self._er_loose_edge(x, y, hit)
        if edge is not None:
            return self._er_delete_edges([edge])
        key = self._er_on_edge(x, y, hit)
        if (key is None or self._er_apart(key)) and hit is not None and hit.get("bid") is not None \
                and hit.get("mid") is None and not self._in_plan(x, y):
            return self._er_take_face(int(hit["bid"]), hit)  # the owner, 18 December: the face clicked, only that
        if key is None or self._er_apart(key):
            self._hint(HOW_TO_DELETE if hit is not None and self._er_key(hit) is not None else
                       "Click an edge, a line, a sticker or a label to erase it")
            if hit is not None:
                self.statusBar().showMessage(HOW_TO_DELETE)
            return False
        if self._er_is_line_thing(key):
            return self._er_take_line(key, x, y, hit)
        return self._er_delete({key}, [])

    def _er_things(self, keys) -> tuple:
        """(buildings, models, roofs) that go with the things in *keys*: all of a closed group."""
        bids, mids, roofs = set(), set(), set()
        for kind, iid in keys:
            if kind == "model":
                b, m = self._hit_items(None, iid)
            else:
                b, m = self._hit_items(iid, None)
                if kind == "roof" and len(b) + len(m) == 1:
                    roofs.add(iid)
                    continue
            bids |= set(b)
            mids |= set(m)
        return bids, mids, roofs - bids

    def _er_delete(self, keys, stickers) -> bool:
        """Delete the things in one undo step; a roof alone leaves its walls."""
        from ..solid_ops import _OneStep

        prj = self.project
        bids, mids, roofs = self._er_things(keys)
        locked_b, locked_m = prj.locked_items()
        held = len(bids & set(locked_b)) + len(mids & set(locked_m)) + len(roofs & set(locked_b))
        bids, mids, roofs = bids - set(locked_b), mids - set(locked_m), roofs - set(locked_b)
        stickers = [st for st in stickers if any(st is s for s in prj.stickers)]
        if not (bids or mids or roofs or stickers):
            self.statusBar().showMessage("That is on a locked layer: unlock it to erase it" if held else HOW_TO_DELETE)
            return False
        with _OneStep(prj):
            for bid in sorted(roofs):
                prj.delete_roof(bid)
            for st in stickers:
                key = id(st)
                if key in self.sticker_actors:
                    self.plotter.remove_actor(self.sticker_actors.pop(key), render=False)
                prj.remove_sticker(st)
            if bids or mids:
                prj.remove_items(sorted(bids), sorted(mids), holes=True)
        self.selected_roof = None
        self.hidden_models &= {m.id for m in prj.models}
        self.placed_list.setCurrentRow(-1)
        self._refresh_placed_list()
        n = len(bids) + len(mids) + len(stickers)
        words = ([f"{n} thing{'s' if n > 1 else ''}"] if n else []) + (
            [f"{len(roofs)} roof{'s' if len(roofs) > 1 else ''} (the walls stay)"] if roofs else [])
        self._items_after_change([], [], "Erased " + " and ".join(words))
        self.statusBar().showMessage("Erased " + " and ".join(words) + " (Ctrl+Z to undo)")
        return True

    # ------------------------------------------------------------------ a sweep
    def _er_sweep_start(self, d, ctrl, shift, alt):
        """sketchtools._begin_eraser_drag: which keys are held, and where the undo list stood."""
        undo = self.project._undo
        d["sweep"] = ("hard" if alt or (ctrl and shift) else "soft" if ctrl else "hidden" if shift else None)
        d["mark"] = undo[-1] if undo else None
        d.update(things=set(), stickers=[], lines=set(), over=None, edges=set())

    def _er_sweep_at(self, d, x, y):
        """One place along the sweep."""
        hit = self._model_hit(x, y)
        if d["sweep"] is not None:
            return self._er_sweep_mark(d, x, y, hit)
        while self._ext_erase_at(x, y):
            d["erased"] += 1
        i = self._annotation_at(x, y)
        if i is not None:
            self.project.remove_annotation(i)
            self.render_annotations()
            d["erased"] += 1
        st = self._sticker_at(x, y)
        if st is not None:
            if not getattr(st, "backdrop", False) and not any(s is st for s in d["stickers"]):
                d["stickers"].append(st)  # (a picture over a whole wall stays: click it to erase it)
            d["over"] = (None, 0.0)
            return
        key = self._er_key(hit)
        edge = self._er_loose_edge(x, y, hit, outline=False)
        if edge is not None and edge not in d["edges"]:
            d["edges"].add(edge)
            self._er_choose(d["edges"])
            self._er_lit(d)
        found = set()
        on = self._er_on_edge(x, y, hit, outline=False)
        if on is not None and not self._er_apart(on) and self._coplanar_edge_at(x, y, hit=hit) is None:
            if not self._er_is_line_thing(on):
                found.add(on)
            elif self._er_take_line(on, x, y, hit):
                d["erased"] += 1
                d["erased_line"] = True
                d["over"] = None
                return
        o, ray = self._display_ray(x, y)
        here = float((np.asarray(hit["pos"], float) - o) @ ray) if key is not None else math.inf
        was = d["over"]
        if was is not None and was[0] != key:  # from one thing to the next: over the outline of the nearer one
            if abs(was[1] - here) > 0.01 * min(was[1], here):
                found.add(was[0] if was[1] < here else key)
                found = {k for k in found if k is not None and not self._er_is_line_thing(k)}
        d["over"] = (key, here)
        found = {k for k in found if k is not None and not self._er_apart(k)}
        if not found <= d["things"]:
            d["things"] |= found
            self._er_lit(d)

    def _er_lit(self, d):
        """What will go lights up."""
        bids, mids, roofs = self._er_things(d["things"])
        if bids or mids or roofs:
            self._set_selection(bids | roofs, mids)
        self.plotter.render()
        self.statusBar().showMessage("Let go to erase what is lit up · Esc keeps it")

    def _er_sweep_mark(self, d, x, y, hit):
        """A sweep with Ctrl, Shift or Alt: the edge of a building under the mouse is softened, hidden or shown."""
        from ..project import _solid_of

        key = self._er_key(hit)
        if key is None or key[0] != "building" or not self._loose(key[1]):
            return
        bid = key[1]
        s = _solid_of(self.project.building(bid))
        pairs = np.array(list(s.edges()), int).reshape(-1, 2)
        i = self._er_near(x, y, s.vertices[pairs[:, 0]], s.vertices[pairs[:, 1]], hit)
        if i is None:
            return
        a, b = s.vertices[pairs[i][0]].copy(), s.vertices[pairs[i][1]].copy()
        line = (bid, mark_key(a, b))
        if line in d["lines"]:
            return
        d["lines"].add(line)
        if (s.marks or {}).get(line[1]) == d["sweep"]:
            return
        try:
            self.project.mark_edge(bid, a, b, d["sweep"], checkpoint=not d["erased"])
        except ValueError as e:
            self.statusBar().showMessage(str(e))
            return
        d["erased"] += 1
        self._after_model_change()

    def _er_sweep_end(self, d) -> bool:
        """The button is let go: what was lit up goes, all in one undo step. True when it said what it did."""
        prj = self.project
        said = bool(d["edges"]) and self._er_delete_edges(d["edges"])
        if d["things"] or d["stickers"]:
            said = self._er_delete(d["things"], d["stickers"]) or said
        undo = prj._undo
        at = next((i + 1 for i, u in enumerate(undo) if u is d["mark"]), 0 if d["mark"] is None else None)
        if at is not None and len(undo) > at + 1:
            del undo[at + 1:]  # many small steps: one
        if d["sweep"] is not None and d["erased"]:
            n = d["erased"]
            self.statusBar().showMessage(f"{n} edge{'s' if n > 1 else ''} {SWEEPS[d['sweep']]} (Ctrl+Z to undo)")
            said = True
        return said

    def _er_keys_now(self) -> tuple:
        """(Ctrl, Shift, Alt) held at the press."""
        from PySide6 import QtWidgets

        try:
            ctrl = bool(self.plotter.iren.interactor.GetControlKey())
        except AttributeError:
            ctrl = False
        ctrl = ctrl or bool(QtWidgets.QApplication.keyboardModifiers() & Qt.ControlModifier)
        return ctrl, bool(self._shift_held()), bool(self._su_alt_held())

    def _er_drag_dropped(self, d) -> bool:
        """gui._cancel_active_drag (Esc, or another tool): a sweep under way is put back as it was."""
        if not isinstance(d, dict) or d.get("kind") != "eraser" or "mark" not in d:
            return False
        if hasattr(self, "_ig_er_clear"):
            self._ig_er_clear()  # the red marks of a sweep (ui/inge_eraser.py): nothing of them is erased
            d.pop("ig_path", None)
        d["things"], d["stickers"], d["edges"] = set(), [], set()
        self._fs_clear()
        before = self.project._undo[-1] if self.project._undo else None
        self._set_selection(set(), set())
        self._er_sweep_end(d)  # its small steps are one now
        if before is not d["mark"]:
            self.project.undo()
            self.project._redo.pop()
            self._after_model_change()
            self.render_guides()
            self.render_annotations()
            self.render_dimensions()
        self.statusBar().showMessage("Nothing erased")
        return True
