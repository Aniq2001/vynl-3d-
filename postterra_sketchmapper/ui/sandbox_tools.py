"""SketchUp's Sandbox tools (☰ Tools > Sandbox), a mixin used by SketchUpTools (ui/sketchup_tools.py).

* **From Scratch**: click two corners on the ground: a level grid of triangles (type the grid spacing first, 1 m to
  start; a typed ``40,30`` after the first corner gives the size).
* **From Contours**: select contour shapes (outlines at their heights, e.g. from a DXF) and choose it: a terrain
  through them.
* **Smoove**: press on a terrain and drag up or down: a smooth hill or hollow (type the radius first, 5 m to start;
  after a Smoove a typed height makes it exact, ``r8`` always sets the radius).
* **Stamp**: click a building (or model) standing on a terrain: the ground under it becomes a level pad at its foot,
  sloping smoothly to the old ground within the offset (type it first, 2 m to start).
* **Drape**: the selected buildings and models sit down (or come up) onto the terrain under them.
* **Add Detail** and **Flip Edge**: the terrain's own triangles (ui/terrain_tools.py).
"""
from __future__ import annotations

import math

import numpy as np

from .. import sandbox as sb
from .terrain_tools import EDIT_HINTS, EDIT_INSTRUCTOR, EDIT_LABELS, TerrainEditTools

TERRAIN_SOURCE = "sandbox:terrain"
TERRAIN_COLOUR = (150, 160, 120)
SANDBOX_LABELS = {"sbscratch": "From Scratch", "smoove": "Smoove", "stamp": "Stamp", **EDIT_LABELS}
SANDBOX_HINTS = {
    "sbscratch": "From Scratch: click two corners on the ground for a terrain grid · type the grid spacing first "
                 "(now {spacing:g} m)",
    "smoove": "Smoove: press on a terrain and drag up or down for a hill or a hollow · type the radius first (now "
              "{radius:g} m)",
    "stamp": "Stamp: click a building standing on a terrain: a level pad under it, sloping to the ground within "
             "{offset:g} m · type the offset first",
    **EDIT_HINTS,
}
SANDBOX_INSTRUCTOR = {
    "sbscratch": ("A terrain grid to shape (SketchUp's Sandbox From Scratch).",
                  ["Type the grid spacing if you want another (1 m to start).", "Click one corner on the ground.",
                   "Click the opposite corner, or type the size like 40,30."],
                  ["Then Smoove it into hills, Stamp buildings into it"]),
    "smoove": ("Hills and hollows in a terrain (SketchUp's Smoove).",
               ["Type the radius if you want another (5 m to start).",
                "Press on the terrain and drag up for a hill, down for a hollow.",
                "Type a height to make it exact."], ["r8: radius 8 m at any time"]),
    "stamp": ("Sink a building into a terrain (SketchUp's Stamp).",
              ["Type the offset if you want another (2 m to start).",
               "Click a building or model standing on the terrain."], ["Drape (☰ Tools > Sandbox) sits things on it"]),
    **EDIT_INSTRUCTOR,
}


def is_terrain(m) -> bool:
    src = str(getattr(m, "source", ""))
    return src.startswith("sandbox:") or src == "auto:terrain"


class SandboxTools(TerrainEditTools):
    def _init_sandbox(self):
        self.sb_spacing, self.sb_radius, self.sb_offset = 1.0, 5.0, 2.0
        self._sb_drag = None
        self._sb_last = None

    def _sandbox_menu(self, parent):
        from PySide6 import QtWidgets

        m = QtWidgets.QMenu("Sandbox", parent)
        m.setToolTipsVisible(True)
        m.addAction(self.tool_actions["sbscratch"])
        m.addAction("From Contours", lambda: self.terrain_from_contours()).setToolTip(
            "A terrain through the selected contour shapes, each at its height")
        m.addSeparator()
        m.addAction(self.tool_actions["smoove"])
        m.addAction(self.tool_actions["stamp"])
        m.addAction("Drape (sit on the terrain)", lambda: self.drape_selection()).setToolTip(
            "The selected buildings and models go down (or up) onto the terrain under them")
        m.addSeparator()
        m.addAction(self.tool_actions["adddetail"])
        m.addAction(self.tool_actions["flipedge"])
        return m

    def _sandbox_hint(self, mode):
        self._hint(SANDBOX_HINTS[mode].format(spacing=self.sb_spacing, radius=self.sb_radius, offset=self.sb_offset))

    # ------------------------------------------------------------------ terrains in the model
    def terrains(self) -> list:
        hidden = getattr(self, "hidden_models", set())
        return [m for m in self.project.models if is_terrain(m) and m.id not in hidden]

    @staticmethod
    def _model_mesh(m):
        V, F, base = [], [], 0
        for _name, v, f, *_rest in m.world_parts():
            V.append(np.asarray(v, float))
            F.append(np.asarray(f, np.int64) + base)
            base += len(v)
        if not V:
            return np.zeros((0, 3)), np.zeros((0, 3), np.int64)
        return np.vstack(V), np.vstack(F)

    @staticmethod
    def _to_local(m, V):
        inv = np.linalg.inv(np.asarray(m.matrix, float))
        return np.asarray(V, float) @ inv[:3, :3].T + inv[:3, 3]

    def _set_model_vertices(self, m, parts_world):
        """New world positions for each part's vertices (same triangles, colours and pictures)."""
        from dataclasses import replace

        m.parts = [replace(p, vertices=self._to_local(m, v)) for p, v in zip(m.parts, parts_world)]
        m._bounds_cache = None

    def _set_model_mesh(self, m, V, F):
        """A new mesh for a terrain (Stamp changes its triangles): one part, its colour kept."""
        from ..loaders import MeshPart

        colour = next((p.color for p in m.parts if p.color is not None), TERRAIN_COLOUR)
        m.parts = [MeshPart(vertices=self._to_local(m, V), faces=np.asarray(F, np.int64), color=colour,
                            name="terrain")]
        m._bounds_cache = None

    def _add_terrain(self, V, F, name="Terrain"):
        from ..loaders import MeshPart
        from ..project import Layer

        prj = self.project
        prj.checkpoint()
        if all(lay.name != "Ground" for lay in prj.layers):
            prj.layers.append(Layer("Ground", TERRAIN_COLOUR))
        m = prj._add_geo_model(name, [MeshPart(vertices=V, faces=F, color=TERRAIN_COLOUR, name="terrain")],
                               TERRAIN_SOURCE)
        m.layer = "Ground"
        self._after_model_change()
        self._set_selection(set(), {m.id})
        self.plotter.render()
        return m

    # ------------------------------------------------------------------ From Scratch
    def terrain_from_scratch(self, a, b, z=None, spacing=None):
        """A level terrain grid over the box with corners *a* and *b* (one undo step)."""
        z = float(self.project.ground_z() if z is None else z)
        V, F = sb.grid_terrain(a[0], a[1], b[0], b[1], z, self.sb_spacing if spacing is None else spacing)
        if not len(F):
            return None
        m = self._add_terrain(V, F)
        w, d = abs(b[0] - a[0]), abs(b[1] - a[1])
        self.statusBar().showMessage(f"Terrain {w:.1f} × {d:.1f} m ({len(F):,} triangles) · Smoove makes hills, "
                                     "Stamp sinks buildings into it")
        return m

    def _sbscratch_click(self, x, y) -> bool:
        st = self._su_state
        p = self._plan_point(x, y, None if st is None else st["a"])
        if p is None:
            return False
        if st is None or st.get("mode") != "sbscratch":
            self._su_state = {"mode": "sbscratch", "a": p}
            self._hint("From Scratch: click the opposite corner, or type the size like 40,30 · Esc cancels")
            return True
        a = st["a"]
        self._su_state = None
        self._cancel_drawing()
        if abs(p[0] - a[0]) < 0.5 or abs(p[1] - a[1]) < 0.5:
            self._hint("From Scratch: the terrain needs two corners at least 0.5 m apart each way")
            return False
        return self.terrain_from_scratch(a, p, z=a[2]) is not None

    def _sbscratch_preview(self, x, y):
        a = self._su_state["a"]
        p = self._plan_point(x, y, a)
        if p is None:
            return
        z = a[2] + 0.05
        r = np.array([[a[0], a[1]], [p[0], a[1]], [p[0], p[1]], [a[0], p[1]], [a[0], a[1]]])
        s = sb.grid_spacing(p[0] - a[0], p[1] - a[1], self.sb_spacing)
        self._show_preview([np.column_stack([r, np.full(5, z)])], [[*(r[0] + r[2]) / 2, z]],
                           [f"{abs(p[0] - a[0]):.1f} × {abs(p[1] - a[1]):.1f} m · grid {s:.2g} m"])

    def _sbscratch_typed(self, text) -> bool:
        from .sketchup_tools import _numbers

        nums = _numbers(text)
        if not nums or any(v <= 0 for v in nums):
            return False
        st = self._su_state
        if st is None:
            self.sb_spacing = nums[0]
            self._sandbox_hint("sbscratch")
            self.statusBar().showMessage(f"Grid spacing {self.sb_spacing:g} m")
            return True
        a = st["a"]
        w, d = nums[0], nums[1] if len(nums) > 1 else nums[0]
        self._su_state = None
        self._cancel_drawing()
        return self.terrain_from_scratch(a, (a[0] + w, a[1] + d), z=a[2]) is not None

    # ------------------------------------------------------------------ From Contours
    def terrain_from_contours(self, bids=None):
        """A terrain through the selected shapes' outlines, each at its foot's height (one undo step)."""
        if bids is None:
            bids, _mids = self._selection()
        lines = []
        for bid in bids:
            b = self.project.building(bid)
            if b is None:
                continue
            for ring in [b.polygon.exterior, *b.polygon.interiors]:
                lines.append((np.asarray(ring.coords)[:, :2], float(b.base_z)))
        if len(lines) < 2:
            self._hint("From Contours: select two or more contour shapes (outlines at their heights) first")
            return None
        V, F = sb.contour_terrain(lines, step=max(self.sb_spacing, 0.25))
        if not len(F):
            self._hint("From Contours: those shapes give no surface")
            return None
        m = self._add_terrain(V, F, "Terrain from contours")
        self.statusBar().showMessage(f"Terrain through {len(lines)} contour lines ({len(F):,} triangles)")
        return m

    # ------------------------------------------------------------------ Smoove
    def smoove_at(self, mid, centre, height, radius=None, base=None) -> bool:
        """Raise (or lower) terrain *mid* round plan point *centre*; *base*: the parts' world vertices to start from
        (a drag or a typed height redoes the same Smoove)."""
        m = self.project.model(mid)
        if m is None:
            return False
        r = self.sb_radius if radius is None else float(radius)
        if base is None:
            base = [np.asarray(v, float) for _n, v, *_r in m.world_parts()]
        self._set_model_vertices(m, [sb.smoove(v, centre, r, height) for v in base])
        return True

    def _metres_per_pixel(self, point) -> float:
        ren = self.main_view.renderer
        cam = ren.GetActiveCamera()
        h = max(ren.GetSize()[1], 1)
        if cam.GetParallelProjection():
            return 2.0 * cam.GetParallelScale() / h
        d = float(np.linalg.norm(np.array(cam.GetPosition()) - np.asarray(point, float)))
        return 2.0 * d * math.tan(math.radians(cam.GetViewAngle()) / 2.0) / h

    def _smoove_press(self, x, y) -> bool:
        hit = self._model_hit(x, y)
        m = None if hit is None or hit.get("mid") is None else self.project.model(hit["mid"])
        if m is None or not is_terrain(m):
            self._hint("Smoove works on a terrain: make one with ☰ Tools > Sandbox > From Scratch")
            return False
        self.project.checkpoint()
        base = [np.asarray(v, float) for _n, v, *_r in m.world_parts()]
        centre = np.asarray(hit["pos"], float)[:2]
        step = self._snap_step()
        if step:  # snapping on: the middle of the hill on the grid
            centre = np.round(centre / step) * step
        self._sb_drag = {"mid": m.id, "centre": centre, "y0": y, "base": base,
                         "mpp": self._metres_per_pixel(hit["pos"]), "h": 0.0}
        return True

    def _smoove_move(self, x, y):
        d = self._sb_drag
        h = (y - d["y0"]) * d["mpp"]
        if self._snap_step():
            h = round(h / 0.1) * 0.1
        if abs(h - d["h"]) < 1e-9:
            return
        d["h"] = h
        self.smoove_at(d["mid"], d["centre"], h, base=d["base"])
        self.render_model()
        self.plotter.render()
        self.statusBar().showMessage(f"Smoove {h:+.2f} m, radius {self.sb_radius:g} m · type a height to make it exact")

    def _smoove_release(self):
        d, self._sb_drag = self._sb_drag, None
        if d is None:
            return
        if abs(d["h"]) < 1e-9:  # a click: nothing changed
            self.project._undo.pop() if self.project._undo else None
            self._hint("Smoove: press and drag up or down (a click does nothing)")
            return
        self._sb_last = dict(d, undo=len(self.project._undo))
        self._after_model_change()

    def _smoove_typed(self, text) -> bool:
        from .. import cad
        from ..cad import CadInputError

        t = text.strip().lower()
        radius = t.startswith("r") or t.endswith("r")
        last = self._sb_last
        fresh = last is not None and self.project.model(last["mid"]) is not None \
            and len(self.project._undo) == last["undo"]
        try:
            v = cad.parse_length(t.strip("r ").strip())
        except CadInputError:
            return False
        if radius or not fresh:
            if v <= 0:
                return False
            self.sb_radius = v
            self._sandbox_hint("smoove")
            self.statusBar().showMessage(f"Smoove radius {v:g} m")
            return True
        self.smoove_at(last["mid"], last["centre"], v, base=last["base"])
        last["h"] = v
        self._after_model_change()
        self.statusBar().showMessage(f"Smoove {v:+.2f} m")
        return True

    # ------------------------------------------------------------------ Stamp and Drape
    def _footprint_of(self, bid=None, mid=None):
        """(footprint polygon, foot height) of a building or a model."""
        from shapely.geometry import MultiPoint

        if bid is not None:
            b = self.project.building(bid)
            return (None, None) if b is None else (b.polygon, float(b.base_z))
        m = self.project.model(mid)
        if m is None:
            return None, None
        V, _F = self._model_mesh(m)
        if len(V) < 3:
            return None, None
        return MultiPoint(V[:, :2]).convex_hull, float(V[:, 2].min())

    def stamp_under(self, bid=None, mid=None, offset=None) -> int:
        """Stamp: every terrain under the building (or model) gets a level pad at its foot (one undo step). Returns
        how many terrains changed."""
        poly, z = self._footprint_of(bid, mid)
        if poly is None or poly.area < 1e-6:
            return 0
        off = self.sb_offset if offset is None else float(offset)
        hits = []
        for t in self.terrains():
            if t.id == mid:
                continue
            V, F = self._model_mesh(t)
            if not len(F):
                continue
            x0, y0, x1, y1 = poly.bounds
            lo, hi = V.min(0), V.max(0)
            if x1 < lo[0] or x0 > hi[0] or y1 < lo[1] or y0 > hi[1]:
                continue
            hits.append((t, V, F))
        if not hits:
            self._hint("Stamp: that is not standing on a terrain")
            return 0
        self.project.checkpoint()
        for t, V, F in hits:
            V2, F2 = sb.stamp(V, F, poly, z, off, step=max(min(self.sb_spacing, 1.0), 0.25))
            self._set_model_mesh(t, V2, F2)
        self._after_model_change()
        self.statusBar().showMessage(f"Stamped: a level pad at {z:.2f} m, sloping to the ground within {off:g} m")
        return len(hits)

    def _stamp_click(self, x, y) -> bool:
        hit = self._model_hit(x, y)
        if hit is None or (hit.get("bid") is None and hit.get("mid") is None):
            self._hint("Stamp: click a building or model standing on a terrain")
            return False
        if hit.get("mid") is not None and is_terrain(self.project.model(hit["mid"])):
            self._hint("Stamp: click the building, not the terrain")
            return False
        return self.stamp_under(hit.get("bid") if hit.get("mid") is None else None, hit.get("mid")) > 0

    def _stamp_typed(self, text) -> bool:
        from .. import cad
        from ..cad import CadInputError

        try:
            v = cad.parse_length(text)
        except CadInputError:
            return False
        if v < 0:
            return False
        self.sb_offset = v
        self._sandbox_hint("stamp")
        self.statusBar().showMessage(f"Stamp offset {v:g} m")
        return True

    def drape_selection(self, bids=None, mids=None) -> int:
        """Drape: the selected buildings and models sit on the terrain under them (one undo step)."""
        if bids is None and mids is None:
            bids, mids = self._selection()
        along = self.project._with_attached(bids or (), ())  # a window goes with its building
        bids, chosen, mids = list(bids or []), mids, [i for i in (mids or []) if i not in along
                                        and not is_terrain(self.project.model(i))]
        moves = []
        for bid in bids:
            moves.append(([bid], self.project.its_own(bid, chosen), *self._footprint_of(bid=bid)))
        for mid in mids:
            moves.append(([], [mid], *self._footprint_of(mid=mid)))
        prj = self.project
        todo = []
        for b, m, poly, z in moves:
            if poly is None:
                continue
            under = [sb.lowest_under(*self._model_mesh(t), poly) for t in self.terrains()]
            under = [u for u in under if np.isfinite(u)]
            if under and abs(min(under) - z) > 1e-6:
                todo.append((b, m, min(under) - z))
        if not todo:
            self._hint("Drape: select buildings or models over a terrain (they are on it already, or none is)")
            return 0
        prj.checkpoint()
        prj.move_each([(b, m, 0.0, 0.0, dz) for b, m, dz in todo])
        self._after_model_change()
        self.statusBar().showMessage(f"{len(todo)} thing(s) sat on the terrain")
        return len(todo)
