"""SketchUp's Add Detail and Flip Edge (☰ Tools > Sandbox), a mixin used by SandboxTools (ui/sandbox_tools.py).

* **Add Detail**: click a terrain: the triangles within the radius are cut in four, so Smoove can shape that spot
  finer. The ground keeps its shape. The radius is Smoove's (type it); ``all`` cuts the whole terrain.
* **Flip Edge**: click near the edge between two triangles of a terrain: it joins the other two corners instead, so a
  ridge becomes a valley (or the other way round).

The triangles under the mouse show before the click. The geometry is in terrain_edit.py."""
from __future__ import annotations

import numpy as np

from .. import terrain_edit as te
from .back_edges import dash_lines

EDIT_LABELS = {"adddetail": "Add Detail", "flipedge": "Flip Edge"}
EDIT_HINTS = {
    "adddetail": "Add Detail: click a terrain to cut its triangles finer there · type the radius first (now "
                 "{radius:g} m) · all: the whole terrain",
    "flipedge": "Flip Edge: click near the edge between two triangles of a terrain to turn it",
}
EDIT_INSTRUCTOR = {
    "adddetail": ("Smaller triangles where a terrain needs them (SketchUp's Add Detail).",
                  ["Type the radius if you want another (5 m to start, the same as Smoove's).",
                   "Click the terrain: the triangles shown are cut in four. Click again for finer still."],
                  ["Type all to cut the whole terrain", "Then Smoove it (☰ Tools > Sandbox)"]),
    "flipedge": ("Turn the edge between two triangles of a terrain (SketchUp's Flip Edge).",
                 ["Move over the terrain: the edge shows, and dashed where it would go.", "Click to turn it."],
                 ["Use it where a ridge or a ditch runs across the triangles"]),
}
SHOWN = 3000  # edges of the preview at most
LIFT = 0.02  # m the preview floats over the ground
NOT_TERRAIN = "{tool} works on a terrain: make one with ☰ Tools > Sandbox > From Scratch"


class TerrainEditTools:
    # ------------------------------------------------------------------ the terrain under the mouse
    def _terrain_under(self, x, y):
        """(terrain, plan point) under the mouse, or None."""
        from .sandbox_tools import is_terrain

        hit = self._model_hit(x, y)
        m = None if hit is None or hit.get("mid") is None else self.project.model(hit["mid"])
        return None if m is None or not is_terrain(m) else (m, np.asarray(hit["pos"], float)[:2])

    def _terrain_mesh(self, m):
        """(V, F, weld(V)) of a terrain, kept while it stays as it is (asked for on every mouse move)."""
        kept = getattr(self, "_te_kept", None)
        place = np.asarray(m.matrix, float).tobytes()
        if (kept is not None and kept[0] is m and len(kept[1]) == len(m.parts)
                and all(a is b for a, b in zip(kept[1], m.parts)) and kept[2] == place):
            return kept[3]
        V, F = self._model_mesh(m)
        mesh = (V, F, te.weld(V) if len(V) else np.zeros(0, np.int64))
        self._te_kept = (m, list(m.parts), place, mesh)
        return mesh

    def _terrain_parts_set(self, m, F, source, parents=None):
        """The terrain's parts with triangles *F* (*source*: the old triangle each came from; *parents*: the pairs of
        old points the new ones lie between). Colours and pictures stay where they were."""
        from dataclasses import replace

        v0 = np.cumsum([0] + [len(p.vertices) for p in m.parts])
        f0 = np.cumsum([0] + [len(p.faces) for p in m.parts])
        parents = np.zeros((0, 2), np.int64) if parents is None else np.asarray(parents, np.int64)
        parts = []
        for i, p in enumerate(m.parts):
            new = np.nonzero((parents[:, 0] >= v0[i]) & (parents[:, 0] < v0[i + 1]))[0]
            number = np.full(v0[-1] + len(parents), -1, np.int64)
            number[v0[i]:v0[i + 1]] = np.arange(v0[i + 1] - v0[i])
            number[v0[-1] + new] = np.arange(len(new)) + v0[i + 1] - v0[i]
            pair = parents[new] - v0[i]
            V, uv = np.asarray(p.vertices, float), p.uv
            if len(new):
                V = np.vstack([V, V[pair].mean(axis=1)])
                if uv is not None:
                    uv = np.asarray(uv, float)
                    uv = np.vstack([uv, uv[pair].mean(axis=1)])
            here = (source >= f0[i]) & (source < f0[i + 1])
            parts.append(replace(p, vertices=V, faces=number[F[here]], uv=uv))
        m.parts = parts
        m._bounds_cache = None

    def _edit_hint(self, mode, why=None):
        self._hint(why or EDIT_HINTS[mode].format(radius=self.sb_radius))

    def _clear_edit_preview(self):
        if self.plotter.actors.get("preview") is not None:
            self._cancel_drawing()

    # ------------------------------------------------------------------ Add Detail
    def add_detail_at(self, mid, xy=None, radius=None) -> int:
        """Cut terrain *mid* finer within *radius* of plan point *xy* (None: all of it), one undo step. Returns how
        many triangles it has more."""
        m = self.project.model(mid)
        if m is None:
            return 0
        V, F, _ids = self._terrain_mesh(m)
        r = self.sb_radius if radius is None else float(radius)
        chosen = np.arange(len(F)) if xy is None else te.faces_near(V, F, xy, r)
        if not len(chosen):
            return 0
        if len(F) + 3 * len(chosen) <= te.MAX_FACES:
            parents, F2, source = te.add_detail(V, F, chosen)
        if len(F) + 3 * len(chosen) > te.MAX_FACES or len(F2) > te.MAX_FACES:
            self._hint(f"Add Detail: the terrain would get more than {te.MAX_FACES:,} triangles: use a smaller radius")
            return 0
        self.project.checkpoint()
        self._terrain_parts_set(m, F2, source, parents)
        self._after_model_change()
        more = len(F2) - len(F)
        self.statusBar().showMessage(f"Add Detail: {more:,} more triangles ({len(F2):,} now)"
                                     + (f" within {r:g} m" if xy is not None else ""))
        return more

    def _adddetail_click(self, x, y) -> bool:
        at = self._terrain_under(x, y)
        if at is None:
            self._hint(NOT_TERRAIN.format(tool="Add Detail"))
            return False
        done = self.add_detail_at(at[0].id, at[1]) > 0
        if done:
            self._adddetail_move(x, y)  # the finer triangles show straight away
        return done

    def _adddetail_move(self, x, y):
        at = self._terrain_under(x, y)
        if at is None:
            return self._clear_edit_preview()
        m, xy = at
        V, F, _ids = self._terrain_mesh(m)
        near = te.faces_near(V, F, xy, self.sb_radius)
        if not len(near):
            return self._clear_edit_preview()
        E = te.edges_of(F[near])[:SHOWN]
        P = V + (0.0, 0.0, LIFT)
        z = float(V[F[near]][:, :, 2].max()) + LIFT
        n = len(near)
        self._show_preview([P[e] for e in E], [[float(xy[0]), float(xy[1]), z]],
                           [f"{n:,} triangle{'s' if n != 1 else ''} · radius {self.sb_radius:g} m"])

    def _adddetail_typed(self, text) -> bool:
        from .. import cad
        from ..cad import CadInputError

        t = text.strip().lower()
        if t == "all":
            m = self._contour_terrain(ask=False)  # the selected terrain, else the only one
            if m is None:
                self._hint("Add Detail: select the terrain first, then type all")
                return True
            self.add_detail_at(m.id)
            return True
        try:
            v = cad.parse_length(t.strip("r ").strip())
        except CadInputError:
            return False
        if v <= 0:
            return False
        self.sb_radius = v
        self._edit_hint("adddetail")
        self.statusBar().showMessage(f"Add Detail radius {v:g} m")
        return True

    # ------------------------------------------------------------------ Flip Edge
    def _flipedge_at(self, x, y):
        """(terrain, (V, F, ids), the edge there) or None."""
        at = self._terrain_under(x, y)
        if at is None:
            return None
        V, F, ids = mesh = self._terrain_mesh(at[0])
        e = te.edge_at(V, F, at[1], ids)
        if e is not None and not e.why and self._part_of_face(at[0], e.faces[0]) != self._part_of_face(at[0],
                                                                                                         e.faces[1]):
            e.why = "That edge can't be turned: it lies between two pieces of the terrain"
        return None if e is None else (at[0], mesh, e)

    @staticmethod
    def _part_of_face(m, f) -> int:
        return int(np.searchsorted(np.cumsum([len(p.faces) for p in m.parts]), f, side="right"))

    def _flipedge_click(self, x, y) -> bool:
        at = self._flipedge_at(x, y)
        if at is None:
            self._hint(NOT_TERRAIN.format(tool="Flip Edge"))
            return False
        m, (_V, F, _ids), e = at
        if e.why:
            self._hint(e.why)
            return False
        self.project.checkpoint()
        self._terrain_parts_set(m, e.turned(F), np.arange(len(F)))
        self._after_model_change()
        self._flipedge_move(x, y)
        self.statusBar().showMessage("Edge turned (click it again to turn it back)")
        return True

    def _flipedge_move(self, x, y):
        at = self._flipedge_at(x, y)
        if at is None:
            return self._clear_edit_preview()
        _m, (V, _F, _ids), e = at
        up = np.array([0.0, 0.0, LIFT])
        a, b, c, d = (V[i] + up for i in (*e.ends, *e.across))
        lines = [np.array([a, b])]
        if e.why:
            label = "rim" if e.faces[1] is None else "can't be turned"
        else:
            S, E = dash_lines([c], [d], max(float(np.linalg.norm(d - c)) / 8.0, 1e-3))
            lines += [np.array([s, t]) for s, t in zip(S, E)]
            lines += [np.array(p) for p in ((a, c), (c, b), (b, d), (d, a))]
            label = "Click to turn this edge"
        self._show_preview(lines, [(a + b) / 2], [label])

    # ------------------------------------------------------------------ typed commands
    def _cmd_adddetail(self):
        self.set_mode("adddetail")
        self.cmd_bar.log("Add Detail: click a terrain to cut its triangles finer there (type the radius first)")

    def _cmd_flipedge(self):
        self.set_mode("flipedge")
        self.cmd_bar.log("Flip Edge: click near the edge between two triangles of a terrain to turn it")
