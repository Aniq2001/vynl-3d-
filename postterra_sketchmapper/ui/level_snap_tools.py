"""Level snap in the window (a MainWindow mixin): SketchUp's inference along a drag line for Push/Pull and Move.

While a face, an edge or items are dragged along a line, the point the cursor is on (a corner, an edge's middle, an
edge across the drag, a face parallel to the dragged one) gives the drag its level, with the pinpoint dot and tag and
a dotted line from it; with nothing pointed at, a parallel face nearby pulls the dragged face flush within a few
pixels (the magnet). OSNAP off turns both off. The geometry is level_snap.py; each drag calls ``_level_t`` where it
used to call ``snap(line_ray_param(...))``.

What can be snapped to is worked out once per drag and direction (``_level_session``): Move and edge drags change
the project while the mouse moves, and the moving geometry must not snap to itself.
"""
from __future__ import annotations

import numpy as np

from ..level_snap import (
    MAGNET_PX,
    NEAR_REACH_M,
    POINT_KINDS_2D,
    FlushFace,
    LevelTarget,
    accept_face_hit,
    box_faces,
    crossing_scene,
    flush_slide,
    is_parallel,
    level_along,
    magnet_level,
    near_faces,
    ray_hits_polygon,
    solid_faces,
)
from ..modeling import line_ray_param

LINE_NAME = "level_snap_line"
DASH_M = 0.12  # the dotted line's dashes (and gaps), metres


def _unit(v) -> np.ndarray:
    v = np.asarray(v, float).ravel()[:3]
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else v


class LevelSnapTools:
    # ------------------------------------------------------------------ the drag's distance
    def _level_t(self, d, o, ray, snap, *, direction=None, pos=None, magnet: bool = True) -> float:
        """The drag's distance along *direction* (default ``d["dir"]``) from *pos* (default ``d["pos"]``): the level
        of what the cursor points at, else the magnet's, else ``snap(raw)``. Sets ``d["_lvl_kind"]`` ("point",
        "magnet" or None) and ``d["_lvl_note"]`` (the status note or None)."""
        direction = np.asarray(d["dir"] if direction is None else direction, float)
        pos = np.asarray(d["pos"] if pos is None else pos, float)
        o, ray = np.asarray(o, float), np.asarray(ray, float)
        key = tuple(np.round(np.concatenate([o, ray, direction, pos]), 9)) + (bool(magnet),)
        memo = d.get("_lvl_memo")
        if memo is not None and memo[0] == key:  # SketchTools and FaceTools ask for the same mouse move
            d["_lvl_kind"], d["_lvl_note"] = memo[2], memo[3]
            return memo[1]
        raw = float(line_ray_param(pos, direction, o, ray))
        t, kind, note = self._level_resolve(d, o, ray, raw, snap, direction, pos, magnet)
        d["_lvl_memo"] = (key, t, kind, note)
        d["_lvl_kind"], d["_lvl_note"] = kind, note
        return t

    def _level_resolve(self, d, o, ray, raw, snap, direction, pos, magnet):
        if not getattr(self, "osnap_on", True):
            self._level_hide()
            return snap(raw), None, None
        target = self._level_find(d, o, ray, raw, direction, pos)
        if target is not None:
            sess = self._level_session(d, direction)
            t = level_along(pos, direction, target.point) - sess["point_offset"]
            self._level_show(target, pos + direction * (t + sess["point_offset"]))
            return t, "point", f"level with {target.label} ({target.owner})"
        self._level_hide()
        if magnet:
            m = self._level_magnet(d, raw, direction=direction, pos=pos)
            if m is not None:
                return m[0], "magnet", self._flush_note(m[1])
        return snap(raw), None, None

    @staticmethod
    def _flush_note(face: FlushFace) -> str:
        return f"flush with {face.owner}" + (f" · {face.name}" if face.name else "")

    def _level_magnet(self, d, t: float, *, direction=None, pos=None):
        """(t, face) when a parallel face near the dragged one is within the magnet's pull of *t*, else None."""
        if not getattr(self, "osnap_on", True):
            return None
        direction = np.asarray(d["dir"] if direction is None else direction, float)
        pos = np.asarray(d["pos"] if pos is None else pos, float)
        sess = self._level_session(d, direction)
        if not sess["faces"]:
            return None
        tol = MAGNET_PX * self._metres_per_px(pos, direction)
        return magnet_level(sess["faces"], pos, direction, t, tol, offsets=sess["offsets"])

    def _metres_per_px(self, pos, direction) -> float:
        """How far along *direction* (in its own units) one screen pixel is at *pos* (0 when it cannot be seen)."""
        try:
            pos = np.asarray(pos, float)
            a = np.asarray(self._label_display(pos)[:2], float)
            b = np.asarray(self._label_display(pos + np.asarray(direction, float))[:2], float)
        except Exception:
            return 0.0
        px = float(np.linalg.norm(b - a))
        return 1.0 / px if px > 1e-9 and np.isfinite(px) else 0.0

    # ------------------------------------------------------------------ what can be snapped to (once per drag)
    def _level_session(self, d, direction) -> dict:
        key = tuple(np.round(_unit(direction), 6))
        cache = d.setdefault("_lvl", {})
        if key not in cache:
            cache[key] = self._level_build(d, _unit(direction))
        return cache[key]

    def _level_hidden(self):
        if hasattr(self, "_hidden_now"):
            hb, hm = self._hidden_now()
        else:
            hb, hm = set(getattr(self, "hidden_ids", ())), set(getattr(self, "hidden_models", ()))
        return {int(i) for i in hb}, {int(i) for i in hm}

    def _level_build(self, d, direction) -> dict:
        from ..pinpoint3d import extract_scene_snap_3d

        prj = self.project
        hb, hm = self._level_hidden()
        sess = {"scene": None, "faces": [], "moving": [], "offsets": (0.0,), "point_offset": 0.0,
                "skip_actors": (set(), set())}
        kind = d.get("kind")
        if kind == "move":  # items moved along an axis: they and what goes with them are left out
            bids, mids = self._level_moving_ids(d)
            sess["skip_actors"] = (bids, mids)
            scene = extract_scene_snap_3d(prj, hidden_bids=hb | bids, hidden_mids=hm | mids)
            sess["scene"] = crossing_scene(scene, direction)
            moving = [f for f in self._level_moving_faces(d) if is_parallel(f.normal, direction)]
            if moving:
                sess["moving"] = moving
                sess["offsets"] = tuple(level_along(d["pos"], direction, f.point) for f in moving)
                sess["faces"] = near_faces(self._level_scene_faces(hb | bids, hm | mids), moving, direction)
            return sess
        scene = extract_scene_snap_3d(prj, hidden_bids=hb, hidden_mids=hm)
        if kind == "edge":  # an edge or a point raised: the rest of its building counts, the moved points do not
            sess["scene"] = crossing_scene(scene, direction, drop_points=[d["a"], d["b"]])
            return sess
        sess["scene"] = crossing_scene(scene, direction)
        if d.get("roofedge"):
            return self._level_roof_side(d, direction, sess, hb, hm)
        if kind in ("face", "wall", "roof"):  # a face pushed or pulled (a box's wall, a box's height)
            bid = int(d["ids"][0])
            normal = d.get("normal")
            if normal is None:
                normal = d["dir"] if kind == "wall" else (0.0, 0.0, 1.0)
            try:
                s0 = prj.view_solid(bid, base=d.get("base"))
                f = s0.face_at(d["pos"], normal, tol=0.1)
            except Exception:
                s0, f = None, None
            if s0 is not None and f is not None:
                own = solid_faces(s0, self._level_owner(("b", bid)), key_prefix=("b", bid))
                sess["moving"] = [ff for ff in own if ff.key[-1] == f]
                others = [ff for ff in own if ff.key[-1] != f]
                sess["faces"] = near_faces(others + self._level_scene_faces({bid} | hb, hm), sess["moving"],
                                           direction)
                # the dragged face never snaps to itself: its own corners (and the edges from them) are left out
                sess["scene"] = crossing_scene(scene, direction, drop_points=s0.loop_points(f, 0))
        return sess

    def _level_roof_side(self, d, direction, sess, hb, hm) -> dict:
        """A flat roof's side pulled out (facetools roof edge): the drag measures how far the side goes, so a point
        pointed at is measured from the side, and the magnet pulls the side (with the top of the walls under it)."""
        from ..project import _solid_of

        prj = self.project
        bid = int(d["ids"][0])
        b0 = (d.get("base") or {}).get("buildings", {}).get(bid) if d.get("base") else prj.building(bid)
        if b0 is None:
            return sess
        try:
            s = _solid_of(b0)
            f = s.face_at(d["pos"], (0.0, 0.0, 1.0), tol=0.1)
            found = None if f is None else s.roof_edge(f, d["pos"], float(d.get("soft") or 20.0))
        except Exception:
            found = None
        if found is None:
            return sess
        pa, pb = s.vertices[found[0]], s.vertices[found[1]]
        off = level_along(d["pos"], direction, pa)
        sess["point_offset"], sess["offsets"] = off, (off,)
        drop = np.array([0.0, 0.0, 0.3])  # the top of the walls under the side moves with it
        ring = np.array([pa, pb, pb - drop, pa - drop], float)
        sess["moving"] = [FlushFace(pa, np.asarray(direction, float), ring, self._level_owner(("b", bid)))]
        sess["faces"] = near_faces(self._level_scene_faces({bid} | hb, hm), sess["moving"], direction)
        return sess

    @staticmethod
    def _level_moving_ids(d) -> tuple[set, set]:
        base = d.get("base") or {}
        bids = {int(i) for i in d.get("ids") or ()} | {int(i) for i in base.get("buildings", {})}
        mids = {int(i) for i in d.get("mids") or ()} | {int(i) for i in base.get("models", {})}
        return bids, mids

    def _level_moving_faces(self, d) -> list:
        """The moving items' faces where they were when the drag began (worked out once a drag: the items move)."""
        if "_lvl_moving" in d:
            return d["_lvl_moving"]
        from ..project import _solid_of

        prj = self.project
        bids, mids = self._level_moving_ids(d)
        base = d.get("base") or {}
        out = []
        for bid in sorted(bids):
            b = base.get("buildings", {}).get(bid) or prj.building(bid)
            if b is None:
                continue
            try:
                s = prj.view_solid(bid, base=base) if bid in base.get("buildings", {}) else _solid_of(b)
            except Exception:
                s = _solid_of(b)
            out += solid_faces(s, self._level_owner(("b", bid)), key_prefix=("b", bid))
        for mid in sorted(mids):
            m = prj.model(mid)
            if m is None:
                continue
            try:
                if mid in base.get("models", {}):  # its bounds where it was (the drag may have moved it already)
                    saved = m.matrix
                    m.matrix = np.array(base["models"][mid], float)
                    try:
                        lo, hi = m.bounds()
                    finally:
                        m.matrix = saved
                else:
                    lo, hi = m.bounds()
            except Exception:
                continue
            out += box_faces(lo, hi, self._level_owner(("m", mid)), key_prefix=("m", mid))
        d["_lvl_moving"] = out
        return out

    def _level_scene_faces(self, skip_bids, skip_mids) -> list:
        """The faces of every visible building (walls and roof) and model (its box) but those skipped."""
        from ..pinpoint3d import _is_flat_ground_model

        prj = self.project
        out = []
        for b in prj.buildings:
            if int(b.id) in skip_bids:
                continue
            try:
                s = prj.view_solid(b.id)
            except Exception:
                continue
            out += solid_faces(s, self._level_owner(("b", int(b.id))), key_prefix=("b", int(b.id)))
        for m in getattr(prj, "models", ()):
            if int(m.id) in skip_mids or _is_flat_ground_model(m):
                continue
            try:
                lo, hi = m.bounds()
            except Exception:
                continue
            out += box_faces(lo, hi, self._level_owner(("m", int(m.id))), key_prefix=("m", int(m.id)))
        return out

    def _level_owner(self, key) -> str:
        if not key:
            return ""
        what, i = key[0], int(key[1])
        if what == "b":
            b = self.project.building(i)
            return (getattr(b, "name", None) or f"Building #{i}") if b is not None else f"Building #{i}"
        if what == "m":
            m = self.project.model(i) if hasattr(self.project, "model") else None
            return (getattr(m, "name", None) or f"Model #{i}") if m is not None else f"Model #{i}"
        return "Guide" if what == "g" else ""

    # ------------------------------------------------------------------ a building slid sideways (horizontal Move)
    def _level_slide(self, d, dx: float, dy: float, infer_res) -> tuple[float, float]:
        """The horizontal move (dx, dy) nudged so a wall of the moving items is flush with a parallel wall of another
        building nearby. A point inference (end, middle, crossing, centre) wins; a direction inference is kept and
        the distance along it set (when it is within 60 degrees of the wall's normal)."""
        d["_lvl_note"] = d["_lvl_kind"] = None
        if not getattr(self, "osnap_on", True):
            return dx, dy
        kind = getattr(infer_res, "kind", None)
        if kind in POINT_KINDS_2D:
            return dx, dy
        line_dir = None
        if infer_res is not None and kind not in ("near", "on_edge") and infer_res.line_dir is not None:
            line_dir = infer_res.line_dir
        moving, walls, boxes = self._level_slide_data(d)
        if not moving or not walls:
            return dx, dy
        lo, hi = d["_lvl_slide_box"]
        pad = NEAR_REACH_M + 1.0
        near = ((boxes[:, 0] <= hi[0] + dx + pad) & (boxes[:, 2] >= lo[0] + dx - pad)
                & (boxes[:, 1] <= hi[1] + dy + pad) & (boxes[:, 3] >= lo[1] + dy - pad))
        cands = [w for w, k in zip(walls, near) if k]
        if not cands:
            return dx, dy
        pos = np.asarray(d["pos"], float)
        res = flush_slide((dx, dy), line_dir, moving, cands, lambda n: MAGNET_PX * self._metres_per_px(pos, n))
        if res is None:
            return dx, dy
        (nx, ny), wall = res
        d["_lvl_kind"], d["_lvl_note"] = "magnet", self._flush_note(wall)
        return float(nx), float(ny)

    def _level_slide_data(self, d):
        """(moving walls, other buildings' walls, their 2D boxes): worked out once a drag."""
        if "_lvl_slide" in d:
            return d["_lvl_slide"]
        hb, _hm = self._level_hidden()
        bids, _mids = self._level_moving_ids(d)
        vertical = lambda f: abs(float(f.normal[2])) < 0.1
        moving = [f for f in self._level_moving_faces(d) if vertical(f)]
        all_mids = {int(m.id) for m in getattr(self.project, "models", ())}
        walls = [f for f in self._level_scene_faces(hb | bids, all_mids) if vertical(f)]
        boxes = np.array([[*f.outline[:, :2].min(0), *f.outline[:, :2].max(0)] for f in walls], float).reshape(-1, 4)
        pts = np.vstack([f.outline[:, :2] for f in moving]) if moving else np.zeros((1, 2))
        d["_lvl_slide_box"] = (pts.min(0), pts.max(0))
        d["_lvl_slide"] = (moving, walls, boxes)
        return d["_lvl_slide"]

    # ------------------------------------------------------------------ what the cursor points at
    def _level_find(self, d, o, ray, t_raw: float, direction, pos):
        """The target under the cursor (``d["_xy"]``): a pinpoint point or edge of the frozen scene, else a face
        parallel to the dragged one (not the dragged face itself, nor the moving items); None when nothing is."""
        from ..pinpoint3d import find_pinpoint_3d

        xy = d.get("_xy")
        if xy is None or (hasattr(self, "_in_plan") and self._in_plan(*xy)):
            return None
        x, y = xy
        sess = self._level_session(d, direction)
        actors, owners = self._level_pick_actors(d, sess)
        picked = None
        if actors and hasattr(self, "_pick"):
            try:
                picked = self._pick(x, y, actors)
            except Exception:
                picked = None
        try:
            ren = self._renderer_at(x, y) if hasattr(self, "_renderer_at") else self.plotter.renderer
            projector = self._pp_make_projector(ren) if hasattr(self, "_pp_make_projector") else None
        except Exception:
            ren, projector = None, None
        dpr = 1.0
        try:
            w_log = int(self.plotter.interactor.width())
            w_phys = int(ren.GetRenderWindow().GetSize()[0])
            dpr = max(1.0, w_phys / w_log) if w_log > 0 and w_phys > 0 else 1.0
        except Exception:
            pass
        px_tol = 11.0 * dpr
        res = find_pinpoint_3d(o, ray, sess["scene"], world_to_screen=projector, cursor_xy=(float(x), float(y)),
                               hit_point=None if picked is None else picked[2], px_tol=px_tol, allow_face=False)
        if res is not None and self._level_behind_moving(res.point, o, ray, d, sess, direction, t_raw):
            res = None  # hidden behind the dragged face (or the moving items) where they are now
        if res is not None and res.kind != "on_face" and self._level_near_cursor(res.point, x, y, px_tol + 1.0, ren):
            return LevelTarget(np.asarray(res.point, float), res.kind, res.label, self._level_owner(res.owner_key))
        if picked is not None and not self._level_near_cursor(picked[2], x, y, 3.0, ren):
            picked = None  # not under the cursor after all (the view the drag measures in says otherwise)
        if picked is not None:
            actor, cell, p, n = picked
            t_now = float(d.get("t", 0.0) or 0.0)  # the dragged face is drawn where the last move put it
            if accept_face_hit(p, n, pos, direction, t_now):
                return LevelTarget(np.asarray(p, float), "on_face", "On Face", owners(actor, cell))
        return None

    @staticmethod
    def _level_behind_moving(p, o, ray, d, sess, direction, t_raw: float = 0.0) -> bool:
        """Is *p* behind the dragged face / moving items, seen along the ray: where they are drawn now, or where the
        mouse is taking them (*t_raw* along the drag)?"""
        moving = sess.get("moving") or []
        if not moving:
            return False
        u = np.asarray(direction, float)
        if d.get("kind") == "move":
            last = np.zeros(3)
            last[: len(d.get("last") or ())] = d.get("last") or ()
            shifts = (last, u * float(t_raw))
        else:
            shifts = (u * float(d.get("t", 0.0) or 0.0), u * float(t_raw))
        r = _unit(ray)
        depth = float(np.dot(np.asarray(p, float) - np.asarray(o, float), r))
        for shift in shifts:
            for f in moving:
                s = ray_hits_polygon(o, r, np.asarray(f.outline, float) + shift)
                if s is not None and s < depth - 1e-3:
                    return True
        return False

    def _level_near_cursor(self, p, x, y, tol_px: float, ren=None) -> bool:
        """Is world point *p* within *tol_px* of the cursor, on the screen the drag is measured on?"""
        try:
            main = getattr(self.plotter, "renderer", None)
            if ren is None or ren is main:
                sx, sy = self._label_display(p)[:2]
            else:
                ren.SetWorldPoint(*np.asarray(p, float)[:3], 1.0)
                ren.WorldToDisplay()
                sx, sy = ren.GetDisplayPoint()[:2]
        except Exception:
            return False
        return bool(np.hypot(float(sx) - float(x), float(sy) - float(y)) <= tol_px)

    def _level_pick_actors(self, d, sess):
        """The actors a face can be picked on during this drag, and owner(actor, cell) -> its name."""
        skip_b, skip_m = sess["skip_actors"]
        by_addr, actors = {}, []
        for a, obj in zip(getattr(self, "model_actors", ()) or (), getattr(self, "model_objs", ()) or ()):
            if a is None:
                continue
            mid = getattr(obj, "model_id", None)
            if mid is not None and int(mid) in skip_m:
                continue
            ids = getattr(obj, "building_ids", None)
            if ids is not None and skip_b and len(ids) and all(int(i) in skip_b for i in np.unique(ids)):
                continue
            actors.append(a)
            by_addr[id(a)] = obj
        live = getattr(self, "_live", None)
        live_bid = None
        if live is not None:
            live_bid = live.get("bid")
            for name in live.get("names", ()):
                a = self.plotter.actors.get(name)
                if a is not None:
                    actors.append(a)

        def owner(actor, cell):
            obj = by_addr.get(id(actor))
            if obj is None:
                return self._level_owner(("b", live_bid)) if live_bid is not None else ""
            mid = getattr(obj, "model_id", None)
            if mid is not None:
                return self._level_owner(("m", int(mid)))
            ids = getattr(obj, "building_ids", None)
            if ids is not None and 0 <= cell < len(ids):
                return self._level_owner(("b", int(ids[cell])))
            return ""

        return actors, owner

    # ------------------------------------------------------------------ the dot, tag and dotted line
    def _level_show(self, target: LevelTarget, foot) -> None:
        import pyvista as pv

        from ..pinpoint3d import PINPOINT_COLORS, PinpointHit

        color = PINPOINT_COLORS.get(target.kind, "#d946ef")
        if hasattr(self, "_pp_show_hit"):
            try:
                self._pp_show_hit(PinpointHit(np.asarray(target.point, float), target.kind, target.label, color, 0.0))
            except Exception:
                pass
        a, b = np.asarray(target.point, float), np.asarray(foot, float)
        length = float(np.linalg.norm(b - a))
        if length < 1e-6:
            self._level_hide_line()
            return
        n = max(1, int(length / (2 * DASH_M)))
        u = (b - a) / length
        step = length / n
        pts = []
        for i in range(n):
            s = a + u * (i * step)
            pts += [s, s + u * (step / 2)]
        self.plotter.add_mesh(pv.line_segments_from_points(np.array(pts)), color=color, line_width=2,
                              name=LINE_NAME, pickable=False, reset_camera=False, lighting=False, render=False)

    def _level_hide_line(self) -> None:
        if LINE_NAME in self.plotter.actors:
            self.plotter.remove_actor(LINE_NAME, render=False)

    def _level_hide(self) -> None:
        self._level_hide_line()
        if hasattr(self, "_pp_clear"):
            self._pp_clear()

    def _level_end(self) -> None:
        """gui._end_drag: the dotted line and the dot go."""
        self._level_hide()
