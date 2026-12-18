"""The Fillet tool (a part of the main window): round, or bevel, edges of a building in 3D (the sums: fillet_edges.py).

Click an edge of a building, move the mouse away from it: the rounded strip follows, its radius is how far the mouse
is from the edge; click again to keep it. Or type the radius and Enter at any time: with an edge picked it rounds that
one, with edges chosen (Select Faces and Edges) it rounds them, before any click the next edge clicked is rounded by
it at once. 12s makes the round of 12 flat pieces (1s: a flat chamfer). A click on one of the chosen edges picks them
all. Upright corners, eaves, inside corners; edges meeting at a corner are mitred. Each rounding is one undo step."""
from __future__ import annotations

import math

import numpy as np
import pyvista as pv

from .. import cad
from .. import fillet_edges as fe
from .section_box_part import add_tool
from .sketchup_extras import project_to_display

MODE = "fillet"
LABEL = "Fillet"
ICON = "fillet"
HINT = ("Fillet: click an edge of a building, move away to set the radius, click again · type the radius · "
        "12s: pieces of the round (1s: a flat chamfer) · Esc: another edge")
STEPS = ("Round, or bevel, the edges of a building.",
         ["Click an edge of a building (or choose edges first with Select Faces and Edges).",
          "Move the mouse away from the edge: the round follows. Click to keep it."],
         ["Type a radius, then Enter: exactly that radius",
          "12s: the round in 12 pieces · 1s: a flat chamfer",
          "Upright corners, eaves and inside corners; edges that meet at a corner are mitred",
          "Esc: let the edge go and pick another"])
ORANGE = "#F37021"
BAD = "#e5484d"
EDGE_PX = 8.0  # this near an edge (screen pixels) is on it


class FilletPart:
    _fl_pick = None  # {"edges": {bid: [(a, b)]}, "radius", "made": {bid: Solid}, "error", "keys"}
    _fl_over = None  # (bid, a, b) of the edge under the mouse, before one is picked
    _fl_typed = None  # a radius typed before any edge: the next edge clicked is rounded by it at once
    _fl_segments = fe.SEGMENTS

    def _install_fillet(self) -> tuple:
        act = self._fl_tool = add_tool(self, MODE, LABEL, HINT, STEPS, ICON)
        tools = self._menu_named("Tools")
        acts = tools.actions()
        at = next((i for i, a in enumerate(acts) if a.text().replace("&", "").startswith(("Round Corner", "Offset"))),
                  None)
        tools.insertAction(acts[at + 1] if at is not None and at + 1 < len(acts) else None, act)

        def run(text=""):
            self._tool_chosen(MODE)
            if self.click_mode != MODE:
                return False
            if str(text).strip():
                self._su_draw_typed(text)
            return True

        return [("filletedges", "roundedges filletedge", "Round the edges of a building: click an edge, move away, "
                 "click (FILLETEDGES 0.5 rounds the chosen edges; 12s: pieces of the round).", LABEL)], {
            "filletedges": run}

    # ------------------------------------------------------------------ which edges
    def _fl_key(self, bid):
        b = self.project.building(bid)
        if b is None:
            return None
        return (id(b.solid),) if b.solid is not None else (b.polygon.wkb, b.base_z, b.roof_z)

    def _fl_solid(self, bid):
        from ..project import _solid_of

        b = self.project.building(bid)
        return None if b is None else _solid_of(b)

    def _fl_chosen(self) -> dict:
        """The edges chosen with Select Faces and Edges, on buildings' walls: {bid: [(a, b)]}."""
        out = {}
        for part, (i, j) in sorted(getattr(self, "_fs_edges", None) or ()):
            kind, bid, what = part
            if kind != "b" or what != "walls":
                continue
            try:
                s = self._fs_solid(part)
            except ValueError:
                continue
            if s is not None and max(i, j) < len(s.vertices):
                out.setdefault(int(bid), []).append((s.vertices[i].copy(), s.vertices[j].copy()))
        return out

    def _fl_edge_at(self, x, y):
        """(bid, a, b) of the building edge under the mouse; a string saying why not; or None."""
        tries = [(x, y)] + [(x + EDGE_PX * math.cos(t), y + EDGE_PX * math.sin(t))
                            for t in np.arange(8) * math.pi / 4]  # just beside it: the edge of the outline
        ren = self._renderer_at(x, y)
        m = np.array([x, y], float)
        near = EDGE_PX * float(self.plotter.interactor.devicePixelRatioF() or 1.0)
        why = None
        for hx, hy in tries:
            hit = self._model_hit(hx, hy)
            if hit is None or hit.get("mid") is not None or hit.get("bid") is None:
                continue
            bid = int(hit["bid"])
            b = self.project.building(bid)
            if b is None:
                continue
            if hit.get("roof") and b.roof is not None:
                why = "Fillet rounds a building's walls: its roof piece is a shape of its own"
                continue
            if not self._loose(bid):
                why = "Open the group first (double-click it): then its edges can be rounded"
                continue
            s = self._fl_solid(bid)
            f = s.face_at(hit["pos"], hit["normal"], tol=0.1)
            if f is None:
                continue
            edges = sorted({(min(a, b), max(a, b)) for loop in s.faces[f] for a, b in zip(loop, loop[1:] + loop[:1])})
            P = s.vertices[np.array(edges).reshape(-1)]
            xy, front = project_to_display(ren, P)
            A, B, ok = xy[0::2], xy[1::2], front[0::2] & front[1::2]
            d = B - A
            t = np.clip(np.einsum("ij,ij->i", m - A, d) / np.maximum(np.einsum("ij,ij->i", d, d), 1e-12), 0, 1)
            far = np.where(ok, np.linalg.norm(A + t[:, None] * d - m, axis=1), np.inf)
            k = int(np.argmin(far))
            if far[k] <= near:
                i, j = edges[k]
                return bid, s.vertices[i].copy(), s.vertices[j].copy()
        return why

    # ------------------------------------------------------------------ the round
    def _fl_radius(self, x, y):
        pick = self._fl_pick
        bid = next(iter(pick["edges"]))
        a, b = pick["edges"][bid][0]
        r = fe.radius_at(a, b, *self._display_ray(x, y))
        if r is None:
            return None
        step = self._snap_step()
        if step and r > step / 2:
            r = round(r / step) * step
        return r if r > 1e-4 else None

    def _fl_try(self, r):
        """Work the round out for radius *r* (kept for the click), and show it."""
        pick = self._fl_pick
        pick["radius"], pick["made"], pick["error"] = r, {}, None
        lines = []
        for bid, edges in pick["edges"].items():
            s = self._fl_solid(bid)
            lines += fe.preview_lines(s, edges, r, self._fl_segments)
            if pick["error"] is None:
                try:
                    pick["made"][bid] = fe.fillet_solid(s, edges, r, self._fl_segments)
                except ValueError as e:
                    pick["error"] = str(e)
        pick["keys"] = {bid: self._fl_key(bid) for bid in pick["edges"]}
        self._fl_draw(lines, BAD if pick["error"] else ORANGE)
        pieces = "a flat chamfer" if self._fl_segments == 1 else f"{self._fl_segments} pieces"
        self.statusBar().showMessage(pick["error"] or f"Fillet: radius {r:.3f} m, {pieces} · click to keep it · "
                                                       "type a radius · 12s: pieces")

    def _fl_draw(self, lines, color, name="fillet_preview", width=3.0):
        self.plotter.remove_actor(name, render=False)
        if lines:
            pts, cells, n = [], [], 0
            for ln in lines:
                ln = np.asarray(ln, float)
                pts.append(ln)
                cells += [len(ln), *range(n, n + len(ln))]
                n += len(ln)
            self.plotter.add_mesh(pv.PolyData(np.vstack(pts), lines=np.array(cells)), color=color, line_width=width,
                                  name=name, pickable=False, render=False, reset_camera=False, lighting=False)
        self.plotter.render()

    def _fl_clear(self):
        self._fl_pick = self._fl_over = None
        for name in ("fillet_preview", "fillet_over"):
            self.plotter.remove_actor(name, render=False)

    def _fl_take(self, edges: dict):
        self._fl_pick = {"edges": edges, "radius": None, "made": {}, "error": None, "keys": {}}
        self._fl_over = None
        self.plotter.remove_actor("fillet_over", render=False)
        lines = [np.array([a, b]) for es in edges.values() for a, b in es]
        self._fl_draw(lines, ORANGE, "fillet_over", 5.0)
        n = sum(len(es) for es in edges.values())
        self._hint(f"Fillet: {'the edge' if n == 1 else f'{n} edges'} · move away from it to set the radius, click · "
                   "or type the radius")

    def fillet_edges(self, edges: dict, r: float, made=None) -> bool:
        """Round *edges* ({building id: [(a, b)]}) by radius *r* (one undo step)."""
        try:
            bids = fe.fillet_buildings(self.project, edges, r, self._fl_segments, made)
        except ValueError as e:
            self._hint(str(e))
            self.statusBar().showMessage(str(e))
            return False
        self._fl_clear()
        if hasattr(self, "_fs_clear"):
            self._fs_clear()
        self._after_model_change(select=bids)
        n = sum(len(es) for es in edges.values())
        what = "Chamfered" if self._fl_segments == 1 else "Rounded"
        msg = f"{what} {'the edge' if n == 1 else f'{n} edges'} by {r:g} m"
        self.cmd_bar.log(msg)
        self.statusBar().showMessage(msg + " (Ctrl+Z to undo)")
        self._hint(HINT)
        return True

    def _fl_keep(self, r=None) -> bool:
        """Round the picked edges: by *r*, or by the radius the mouse set."""
        pick = self._fl_pick
        if pick is None:
            return False
        if r is None:
            if pick["radius"] is None:
                self._hint("Move the mouse away from the edge to set the radius, or type it")
                return False
            r = pick["radius"]
        made = None
        if r == pick["radius"] and all(self._fl_key(b) == k for b, k in pick["keys"].items()):
            if pick["error"]:
                self._hint(pick["error"])
                self.statusBar().showMessage(pick["error"])
                return False
            made = pick["made"]
        return self.fillet_edges(pick["edges"], r, made)

    # ------------------------------------------------------------------ the window's hooks
    def _su_tools_mode_changed(self, mode):
        super()._su_tools_mode_changed(mode)
        self._fl_clear()
        self._fl_typed = None
        if mode == MODE:
            chosen = self._fl_chosen()
            if chosen:
                n = sum(len(es) for es in chosen.values())
                self._hint(f"Fillet: {n} chosen edge{'s' if n > 1 else ''} · type the radius, or click one of them "
                           "and move away")
        self.plotter.render()

    def _tool_busy(self) -> bool:
        return bool(super()._tool_busy() or self._fl_pick is not None)

    def _fl_click(self, x, y) -> bool:
        if self._fl_pick is not None:
            r = self._fl_radius(x, y)
            if r is not None and r != self._fl_pick["radius"]:
                self._fl_try(r)
            return self._fl_keep() or True
        got = self._fl_edge_at(x, y)
        if not isinstance(got, tuple):
            self._hint(got or "Click an edge of a building")
            return True
        bid, a, b = got
        chosen = self._fl_chosen()
        edges = {bid: [(a, b)]}

        def same(e):
            e = np.array(e)
            return min(np.abs(e - np.array([a, b])).max(), np.abs(e - np.array([b, a])).max()) < 1e-6

        if any(same(e) for e in chosen.get(bid, ())):
            edges = chosen  # a click on a chosen edge takes them all
        if self._fl_typed is not None:
            r, self._fl_typed = self._fl_typed, None
            return self.fillet_edges(edges, r) or True
        self._fl_take(edges)
        return True

    def _cad_click(self, x, y, ctrl=False) -> bool:
        if super()._cad_click(x, y, ctrl):
            return True
        return self.click_mode == MODE and self._fl_click(x, y)

    def _su_draw_move(self, x, y) -> bool:
        if self.click_mode != MODE:
            return super()._su_draw_move(x, y)
        if self._fl_pick is not None:
            r = self._fl_radius(x, y)
            if r is not None and r != self._fl_pick["radius"]:
                self._fl_try(r)
            return True
        got = self._fl_edge_at(x, y)
        over = got if isinstance(got, tuple) else None
        key = None if over is None else (over[0], tuple(np.round(over[1], 6)), tuple(np.round(over[2], 6)))
        old = self._fl_over
        if key != (None if old is None else (old[0], tuple(np.round(old[1], 6)), tuple(np.round(old[2], 6)))):
            self._fl_over = over
            self._fl_draw([] if over is None else [np.array([over[1], over[2]])], ORANGE, "fillet_over", 5.0)
        return True

    def _su_draw_typed(self, text) -> bool:
        if self.click_mode != MODE:
            return super()._su_draw_typed(text)
        k = fe.parse_segments(text)
        if k is not None:
            if not 1 <= k <= fe.MOST_SEGMENTS:
                self._hint(f"The round has 1 to {fe.MOST_SEGMENTS} pieces")
                return True
            self._fl_segments = k
            if self._fl_pick is not None and self._fl_pick["radius"] is not None:
                self._fl_try(self._fl_pick["radius"])
            else:
                self.statusBar().showMessage("Fillet: a flat chamfer" if k == 1 else f"Fillet: the round in {k} pieces")
            return True
        raw = str(text).strip()
        if not raw or not (raw[0].isdigit() or raw[0] in ".,"):
            return False  # a command
        try:
            r = cad.parse_length(raw)
        except cad.CadInputError as e:
            self._hint(str(e))
            return True
        if not (np.isfinite(r) and r > 0):
            self._hint("Type a radius bigger than 0")
            return True
        if self._fl_pick is not None:
            self._fl_keep(r)
            return True
        chosen = self._fl_chosen()
        if chosen:
            self.fillet_edges(chosen, r)
            return True
        self._fl_typed = r
        self._hint(f"Fillet: radius {r:g} m · now click the edge to round")
        return True

    def _ext_finish(self) -> bool:
        if super()._ext_finish():
            return True
        if self.click_mode != MODE:
            return False
        if self._fl_pick is not None and self._fl_pick["radius"] is not None:
            self._fl_keep()
            return True
        self.set_mode("select")
        return True
