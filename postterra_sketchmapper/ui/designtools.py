"""Placing designs from the Designs panel (designs.py) with the mouse: the "design" tool mode.

A tile click starts it; the next click puts the design where it goes, with a cyan ghost under the mouse first:
stairs, escalators and pillars on the ground or a floor (at the panel's Turn), doors and windows pushed into the
clicked wall, roofs and wall designs on the clicked building. Ctrl+click keeps the tool for another; Esc cancels.
Every placement is one undo step."""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from .. import designs as ds


@lru_cache(maxsize=64)
def _model_box(key: str, values: tuple) -> tuple:
    """(lo, hi) corners of a model design's own box (for its ghost)."""
    parts = ds.build(key, dict(values))
    V = np.vstack([p.vertices for p in parts])
    return tuple(V.min(axis=0)), tuple(V.max(axis=0))


class DesignTools:
    # ------------------------------------------------------------------ starting
    def open_designs(self):
        """☰ Tools › Designs: the design library in the panel tray."""
        self.open_panel("designs")

    def start_design(self, key: str) -> bool:
        """A tile of the Designs panel was clicked: the next click on the model places it."""
        if self.is_presenting or key not in ds.BY_KEY:
            return False
        self.set_mode("design")
        self._design_key = key
        self._design_hint()
        return True

    def _design(self):
        key = getattr(self, "_design_key", None)
        return ds.design(key) if self.click_mode == "design" and key in ds.BY_KEY else None

    def _design_values(self) -> dict:
        panel = getattr(self, "designs_panel", None)
        d = self._design()
        if panel is None or d is None or panel.key != d.key:
            return d.values() if d is not None else {}
        return panel.values()

    def _design_turn(self) -> float:
        panel = getattr(self, "designs_panel", None)
        return panel.turn_deg() if panel is not None and self._design() is not None and panel.key == self._design_key \
            else 0.0

    def _design_hint(self):
        d = self._design()
        if d is None:
            return
        v = self._design_values()
        name = d.name.lower()
        if d.place == "ground":
            size = " × ".join(f"{v[p.key]:g} m" for p in d.params if p.unit == "m")
            turn = self._design_turn()
            text = f"Click the ground or a floor to place the {name} ({size}{f', turned {turn:g}°' if turn else ''})"
        elif d.place == "wall":
            text = (f"Click a wall to push in the {name} ({v['width']:g} × {v['height']:g} m, {v['depth']:g} m deep)"
                    + (": it stands on the floor" if d.category == "Doors" else ": centred where you click"))
        elif d.place == "roof":
            extra = f" ({v['pitch']:g}°)" if "pitch" in v else f" ({v['parapet']:g} m)"
            text = f"Click a building to give it a {name}{extra}"
        else:
            text = f"Click a building to cover its walls with {name.lower()}"
        self._hint(text + " · Ctrl+click places more · Esc cancels")

    def _design_settings_changed(self, *_):
        """Sizes or Turn changed in the panel while placing: the hint and the ghost follow at once."""
        if self._design() is not None:
            self._design_hint()
            if getattr(self, "_last_mouse", None) is not None:
                self._design_mouse_move(*self._last_mouse)

    # ------------------------------------------------------------------ where it would go
    def _design_ground_point(self, x, y):
        """A floor under the mouse (a flat roof, a floor of a building) or the ground."""
        hit = self._model_hit(x, y)
        if hit is not None and float(np.asarray(hit["normal"])[2]) > 0.7 and not self._in_plan(x, y):
            return np.asarray(hit["pos"], float)
        p = self._ground_point(x, y)
        if p is None:
            return None
        xy = self._cad_xy(p[:2], None, (x, y))[0]
        return np.array([xy[0], xy[1], p[2]])

    def _design_ghost(self, x, y):
        """(lines, label point, label) of the ghost for the design under the mouse, or None."""
        d = self._design()
        if d is None:
            return None
        v = self._design_values()
        if d.place == "ground":
            p = self._design_ground_point(x, y)
            if p is None:
                return None
            lo, hi = (np.asarray(c) for c in _model_box(d.key, tuple(sorted(v.items()))))
            a = math.radians(self._design_turn())
            rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
            ring = np.array([(lo[0], lo[1]), (hi[0], lo[1]), (hi[0], hi[1]), (lo[0], hi[1]), (lo[0], lo[1])])
            xy = ring @ rot.T + p[:2]
            z0, z1 = p[2] + 0.03, p[2] + hi[2]
            lines = [np.column_stack([xy, np.full(5, z0)]), np.column_stack([xy, np.full(5, z1)])]
            lines += [np.array([[*xy[k], z0], [*xy[k], z1]]) for k in range(4)]
            return lines, [*p[:2], z1], d.name
        if d.place == "wall":
            fd = self._face_under(x, y)
            if fd is None:
                return None
            try:
                corners, _axes, vals = ds.opening_place(self.project, d.key, fd["bid"], fd["pos"], fd["normal"], v)
            except ValueError:
                return None
            n = np.asarray(fd["normal"], float)
            loop = np.vstack([corners, corners[:1]]) + n * 0.03
            return [loop], loop[:-1].mean(axis=0), f"{d.name} · {vals['width']:g} × {vals['height']:g} m"
        hit = self._model_hit(x, y)
        b = None if hit is None or hit.get("bid") is None else self.project.building(hit["bid"])
        if b is None:
            return None
        z = b.roof_z if d.place == "roof" else b.base_z + 0.05
        lines = [np.column_stack([np.asarray(r.coords)[:, :2], np.full(len(r.coords), z + 0.05)])
                 for r in [b.polygon.exterior, *b.polygon.interiors]]
        c = b.polygon.representative_point()
        return lines, [c.x, c.y, b.top_z if b.top_z is not None else b.roof_z], d.name

    def _design_mouse_move(self, x, y):
        if self._design() is None:
            return
        self._last_mouse = (x, y)
        ghost = self._design_ghost(x, y)
        if ghost is None:
            for name in ("preview", "preview_label"):
                self.plotter.remove_actor(name, render=False)
            self.plotter.render()
            return
        lines, at, label = ghost
        self._show_preview(lines, [at], [label])

    # ------------------------------------------------------------------ placing
    def _design_click(self, x, y, ctrl=False) -> bool:
        d = self._design()
        if d is None:
            return False
        v = self._design_values()
        prj = self.project
        try:
            if d.place == "ground":
                p = self._design_ground_point(x, y)
                if p is None:
                    self._hint(f"Click the ground or a floor for the {d.name.lower()}")
                    return False
                return self.place_design(d.key, position=p, values=v, turn_deg=self._design_turn(), keep=ctrl)
            if d.place == "wall":
                fd = self._face_under(x, y)
                if fd is None:
                    self._hint(f"Click a wall of a building for the {d.name.lower()}")
                    return False
                return self.place_design(d.key, bid=fd["bid"], point=fd["pos"], normal=fd["normal"], values=v,
                                         keep=ctrl)
            hit = self._model_hit(x, y)
            if hit is None or hit.get("bid") is None or prj.building(hit["bid"]) is None:
                self._hint("Click a building" + (" for the roof" if d.place == "roof" else " for its walls"))
                return False
            return self.place_design(d.key, bid=hit["bid"], values=v, keep=ctrl)
        except ValueError as e:
            self._hint(str(e))
            return False

    def place_design(self, key, position=None, bid=None, point=None, normal=None, values=None, turn_deg=0.0,
                     keep=False) -> bool:
        """Put design *key* in the model (one undo step): at *position* (a model), on building *bid*'s wall at
        *point* facing *normal* (a door or window), or on building *bid* (a roof, a wall design). *keep*: stay in
        the tool for another; otherwise back to Select with the new thing selected. Raises ValueError when it
        can't go there."""
        d = ds.design(key)
        prj = self.project
        if bid is not None and int(bid) in prj.locked_items()[0]:
            raise ValueError(f"Building #{bid} is on a locked layer.")
        group = None
        if d.place == "ground":
            group, _model = ds.place_model(prj, key, position, values, turn_deg)
            done = f"{d.name} placed"
        elif d.place == "wall":
            b, group, _model = ds.place_in_wall(prj, key, bid, point, normal, values)
            v = d.values(values)
            done = f"{d.name} pushed {v['depth']:g} m into the wall of building #{b.id}"
        elif d.place == "roof":
            b = ds.apply_roof(prj, key, bid, values)
            done = f"Building #{b.id} has a {d.name.lower()} now"
        else:
            b = ds.apply_wall_design(prj, key, bid)
            done = f"Building #{b.id}'s walls are {d.name.lower()} now"
        if not keep:
            self.set_mode("select")
            self._design_key = None
        if group is not None:
            self._after_model_change()
            self.select_group(group.id)
        else:
            self._after_model_change(select=[int(bid)])
        self._hint(done + " · Ctrl+Z takes it back" + (" · click to place another" if keep else ""))
        return True
