"""Placing designs from the Designs panel (designs.py) with the mouse: the "design" tool mode.

A tile click starts it; the next click puts the design where it goes, with a cyan ghost under the mouse first:
ready buildings, stairs, lifts, pillars and outdoor things on the ground or a floor (at the panel's Turn), doors
and windows pushed into the clicked wall, balconies hung on it, roofs and wall designs on the clicked building.
Ctrl+click keeps the tool for another; Esc cancels. Every placement is one undo step. Models come with real
textures (timber, glass, metal ...) unless the panel's Real textures is off. A community design preset (the
"preset" mode of ui/communitytools.py) is placed the same way, with its own sizes, look and paint.

The panel's Scale makes the whole design bigger or smaller on top of its sizes (designs.scaled: a model's copy is
scaled, a door's, window's or ready building's sizes are multiplied); the ghost and the placed design follow it. A
small preview card beside the panel shows the design in 3D as it will go in (ui/design_preview.py).

The Paint Bucket paints the clicked part of a model (a door's leaf, its frame, a window's glass, a balcony's slab)
with the material's real picture; Shift+click paints that part on every copy of the same design
(_paint_part_click; design_materials.py)."""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from PySide6 import QtWidgets
from PySide6.QtCore import Qt

from .. import design_buildings as db
from .. import design_church as dc
from .. import design_gothic as dg
from .. import design_materials as dm
from .. import designs as ds
from .. import overlap
from ..escalator_anim import ESCALATOR_KEYS, set_anim_config


@lru_cache(maxsize=64)
def _model_box(key: str, values: tuple) -> tuple:
    """(lo, hi) corners of a model design's own box (for its ghost)."""
    parts = ds.build(key, dict(values))
    V = np.vstack([p.vertices for p in parts])
    return tuple(V.min(axis=0)), tuple(V.max(axis=0))


def _box_lines(lo, hi, axes) -> list:
    """The 12 edges of the box lo..hi (in a model's own axes) placed at *axes* (4x4)."""
    c = np.array([[x, y, z] for z in (lo[2], hi[2]) for y in (lo[1], hi[1]) for x in (lo[0], hi[0])], float)
    w = c @ axes[:3, :3].T + axes[:3, 3]
    edges = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]
    return [w[[a, b]] for a, b in edges]


def _size_text(d, v, scale: float = 1.0) -> str:
    """The design's metre sizes as drawn (a model at *scale*: each size that many times), and the scale."""
    text = " × ".join(f"{round(v[p.key] * scale, 3):g} m" for p in d.params if p.unit == "m")
    return text + (f" at {scale * 100:.0f} %" if abs(scale - 1.0) > 1e-9 else "")


class DesignTools:
    # ------------------------------------------------------------------ starting
    def open_designs(self):
        """☰ Tools › Designs: the design library in the panel tray."""
        self.open_panel("designs")

    def start_design(self, key: str) -> bool:
        """A tile of the Designs panel was clicked: the next click on the model places it."""
        if self.is_presenting or key not in ds.BY_KEY:
            return False
        panel = getattr(self, "designs_panel", None)
        if panel is not None and panel.key != key:  # started elsewhere (the 3D Warehouse): the panel shows its sizes
            panel.select(key)
        self.set_mode("design")
        self._design_key = key
        self._design_hint()
        self.open_design_preview()  # beside the Designs panel when it is the one open
        return True

    def _design(self):
        key = getattr(self, "_design_key", None)
        return ds.design(key) if self.click_mode in ("design", "preset") and key in ds.BY_KEY else None

    def _design_preset_state(self):
        """(key, values, textured, variant, notes) of the community design preset being placed, or None."""
        return getattr(self, "_preset_design", None) if self.click_mode == "preset" else None

    def _design_variant(self):
        st = self._design_preset_state()
        return st[3] if st is not None else None

    def _design_name(self, d, lower: bool = False) -> str:
        """What to call the design in hints: a preset's own name as its author wrote it, else the design's."""
        v = self._design_variant()
        if v is not None and v.name:
            return v.name
        return d.name.lower() if lower else d.name

    def _design_values(self) -> dict:
        """The sizes the design goes in at: the panel's, with its Scale for a door, window or ready building
        (designs.scaled). The panel may show another design by now (another kind, a search): what was set for this
        one still counts."""
        st = self._design_preset_state()
        if st is not None:
            return dict(st[1])
        panel = getattr(self, "designs_panel", None)
        d = self._design()
        if d is None:
            return {}
        if panel is None:
            return d.values()
        return ds.scaled(d.key, panel.values_for(d.key), panel.scale_for(d.key))[0]

    def _design_scale(self) -> float:
        """How many times its sizes a model design (stairs, a tree, a balcony) is drawn: the panel's Scale."""
        panel = getattr(self, "designs_panel", None)
        d = self._design()
        if panel is None or d is None or self._design_preset_state() is not None:
            return 1.0
        return ds.scaled(d.key, panel.values_for(d.key), panel.scale_for(d.key))[1]

    def _design_textured(self) -> bool:
        st = self._design_preset_state()
        if st is not None:
            return bool(st[2])
        panel = getattr(self, "designs_panel", None)
        return panel.real_textures() if panel is not None else True

    def _design_turn(self) -> float:
        if self._design_preset_state() is not None:
            return 0.0
        panel = getattr(self, "designs_panel", None)
        return panel.turn_for(self._design_key) if panel is not None and self._design() is not None else 0.0

    def _design_hint(self):
        d = self._design()
        if d is None:
            return
        v = self._design_values()
        name = self._design_name(d, lower=True)
        if d.place in ("ground", "site"):
            size = _size_text(d, v, self._design_scale())
            turn = self._design_turn()
            text = (f"Click the ground{' or a floor' if d.place == 'ground' else ''} to place the {name} "
                    f"({size}{f', turned {turn:g}°' if turn else ''})"
                    + (": the click is the middle of its front wall" if d.place == "site" else ""))
        elif d.place == "facade":
            text = f"Click a wall to hang the {name} on it ({_size_text(d, v, self._design_scale())})"
        elif d.place == "wall":
            text = (f"Click a wall to push in the {name} ({v['width']:g} × {v['height']:g} m, {v['depth']:g} m deep)"
                    + (": it stands on the floor" if ds.stands_on_floor(d) else ": centred where you click"))
        elif d.place == "roof":
            extra = f" ({v['pitch']:g}°)" if "pitch" in v else (f" ({v['height']:g} m)" if "height" in v
                                                                 else f" ({v['parapet']:g} m)")
            text = f"Click a building to give it a {name}{extra}"
        else:
            text = f"Click a building to cover its walls with {name.lower()}"
        self._hint(text + " · Ctrl+click places more · Esc cancels")

    # ------------------------------------------------------------------ the preview card beside the panel
    def _design_preview_card(self):
        """The preview card (ui/design_preview.py): made the first time a design is picked, then kept."""
        card = getattr(self, "_design_preview", None)
        if card is None:
            from .design_preview import DesignPreview

            card = self._design_preview = DesignPreview(self.plotter.interactor.parentWidget())
            card.closed.connect(self.close_design_preview)
            glass = getattr(self, "glass", None)
            if glass is not None:  # liquid glass, as the side cards
                glass.attach(card, card.RADIUS, blur_radius=26, style="liquid")
            dock = getattr(self, "tray_dock", None)
            if dock is not None:
                dock.placed.connect(self._place_design_preview)
                dock.visibilityChanged.connect(self._design_preview_panel_shown)
            act = getattr(self, "tray_actions", {}).get("designs")
            if act is not None:
                act.toggled.connect(self._design_preview_panel_shown)
            panel = getattr(self, "designs_panel", None)
            if panel is not None:
                panel.selected.connect(self._design_preview_follow)
                panel.community_opened.connect(self._design_preview_follow)
        return card

    def open_design_preview(self):
        """A design was picked: the preview card shows it beside the Designs panel."""
        if getattr(self, "designs_panel", None) is None or getattr(self, "tray_dock", None) is None:
            return
        self._design_preview_wanted = True
        self._design_preview_card()
        self._design_preview_follow()

    def close_design_preview(self):
        """The card's × (or the Designs panel closed): shut until a design is picked again."""
        self._design_preview_wanted = False
        card = getattr(self, "_design_preview", None)
        if card is not None and not card.isHidden():
            card.hide()

    def _design_preview_panel_shown(self, *_):
        """The Designs panel or the tray card was shown or closed: closing them closes the preview too; Present
        only hides it for a while."""
        if not self.is_presenting:
            act = self.tray_actions.get("designs")
            if (act is not None and not act.isChecked()) or not self.tray_dock.isVisibleTo(self):
                self._design_preview_wanted = False
        self._design_preview_follow()

    def _design_preview_rect(self):
        """Where the card goes: beside the tray card, at its top, on the 3D view's side of it; None when the view
        has no room for it between the cards."""
        from . import floatpanel as fp
        from .design_preview import CARD_H, CARD_W

        dock = self.tray_dock
        g = dock.geometry()
        view = self.plotter.interactor.geometry()
        other = [d.geometry() for d in self._panel_docks() if d.side != dock.side and d.isVisibleTo(self)]
        h = min(CARD_H, max(180, g.height()))
        if dock.side == "right":
            limit = max([view.left()] + [o.right() + 1 for o in other]) + fp.MARGIN
            right = g.left() - fp.GAP
            w = min(CARD_W, right - limit)
            x = right - w
        else:
            limit = min([view.right() + 1] + [o.left() for o in other]) - fp.MARGIN
            x = g.right() + 1 + fp.GAP
            w = min(CARD_W, limit - x)
        if w < 200:
            return None
        from PySide6.QtCore import QRect

        return QRect(x, g.top(), w, h)

    def _design_preview_shows(self) -> bool:
        from .designs_panel import COMMUNITY

        panel = getattr(self, "designs_panel", None)
        dock = getattr(self, "tray_dock", None)
        return bool(getattr(self, "_design_preview_wanted", False) and panel is not None and panel.key in ds.BY_KEY
                    and panel.kind != COMMUNITY and not self.is_presenting and dock is not None
                    and dock.isVisibleTo(self) and self.current_panel() == "designs")

    def _design_preview_follow(self, *_):
        """The card follows the design on show in the panel, its sizes, Scale and look; or it hides."""
        card = getattr(self, "_design_preview", None)
        if card is None:
            return
        rect = self._design_preview_rect() if self._design_preview_shows() else None
        if rect is None:
            if not card.isHidden():
                card.hide()
            return
        panel = self.designs_panel
        card.show_design(panel.key, panel.values(), panel.scale(), panel.real_textures())
        if card.isHidden():
            card.setGeometry(rect)
            card.show()
            card.raise_()
            card.draw()
            self.plotter.render()  # the glass reads what is behind the card

    def _place_design_preview(self, *_):
        """The tray card moved or changed size: the preview goes with it."""
        card = getattr(self, "_design_preview", None)
        if card is None:
            return
        if card.isHidden():  # put away for want of room: back once there is room again
            if self._design_preview_shows():
                self._design_preview_follow()
            return
        rect = self._design_preview_rect()
        if rect is None:
            card.hide()
        elif card.geometry() != rect:
            card.setGeometry(rect)
            card.raise_()

    def _design_settings_changed(self, *_):
        """Sizes, Turn or Scale changed in the panel: the preview card, and while placing the hint and the ghost,
        follow at once."""
        self._design_preview_follow()
        if self._design() is not None:
            self._design_hint()
            if getattr(self, "_last_mouse", None) is not None:
                self._design_mouse_move(*self._last_mouse)

    # ------------------------------------------------------------------ where it would go
    def _design_ground_point(self, x, y):
        """A floor under the mouse (a flat roof, a floor of a building) or the ground; for a cross, the ridge
        of the pitched roof under the mouse."""
        hit = self._model_hit(x, y)
        if hit is not None and not self._in_plan(x, y):
            top = dc.snap_to_ridge(self.project, getattr(self, "_design_key", None), hit)  # a cross on a ridge
            if top is not None:
                return top
        if hit is not None and float(np.asarray(hit["normal"])[2]) > 0.7 and not self._in_plan(x, y):
            middle = dg.snap_to_tower(self.project, getattr(self, "_design_key", None), hit)  # a spire on a tower
            return middle if middle is not None else np.asarray(hit["pos"], float)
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
        if d.place == "site":
            p = self._design_ground_point(x, y)
            if p is None:
                return None
            ring, height = db.size_of(d.key, v)
            a = db.pose(p, self._design_turn())
            xy = ring @ a[:2, :2].T + a[:2, 3]
            z0, z1 = p[2] + 0.03, p[2] + height
            lines = [np.column_stack([xy, np.full(len(xy), z0)]), np.column_stack([xy, np.full(len(xy), z1)])]
            lines += [np.array([[*xy[k], z0], [*xy[k], z1]]) for k in range(len(xy) - 1)]
            front = a[:3, 3] + a[:3, 1] * -1.5  # an arrow in front: this side faces you
            lines.append(np.array([front, p + (0.0, 0.0, 0.03)]))
            return lines, [*p[:2], z1], f"{d.name} · {_size_text(d, v)}"
        if d.place == "facade":
            fd = self._face_under(x, y)
            if fd is None:
                return None
            try:
                axes, vals = ds.facade_place(self.project, d.key, fd["bid"], fd["pos"], fd["normal"], v,
                                             scale=self._design_scale())
            except ValueError:
                return None
            lo, hi = _model_box(d.key, tuple(sorted(vals.items())))
            return _box_lines(lo, hi, axes), axes[:3, 3], d.name
        if d.place == "ground":
            p = self._design_ground_point(x, y)
            if p is None:
                return None
            s = self._design_scale()
            lo, hi = (np.asarray(c) * s for c in _model_box(d.key, tuple(sorted(v.items()))))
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
            if d.place in ("ground", "site"):
                p = self._design_ground_point(x, y)
                if p is None:
                    self._hint(f"Click the ground or a floor for the {d.name.lower()}")
                    return False
                return self.place_design(d.key, position=p, values=v, turn_deg=self._design_turn(), keep=ctrl,
                                         variant=self._design_variant(), scale=self._design_scale())
            if d.place == "wall" and hasattr(self, "_room_design_click"):  # into a room wall (ui/roomtool.py)
                done = self._room_design_click(d, v, x, y, ctrl)
                if done is not None:
                    return done
            if d.place in ("wall", "facade"):
                fd = self._face_under(x, y)
                if fd is None:
                    self._hint(f"Click a wall of a building for the {d.name.lower()}")
                    return False
                return self.place_design(d.key, bid=fd["bid"], point=fd["pos"], normal=fd["normal"], values=v,
                                         keep=ctrl, variant=self._design_variant(), scale=self._design_scale())
            hit = self._model_hit(x, y)
            if hit is None or hit.get("bid") is None or prj.building(hit["bid"]) is None:
                self._hint("Click a building" + (" for the roof" if d.place == "roof" else " for its walls"))
                return False
            return self.place_design(d.key, bid=hit["bid"], values=v, keep=ctrl)
        except ValueError as e:
            self._hint(str(e))
            return False

    def place_design(self, key, position=None, bid=None, point=None, normal=None, values=None, turn_deg=0.0,
                     keep=False, textured=None, variant=None, scale=1.0) -> bool:
        """Put design *key* in the model (one undo step): at *position* (a model, or a whole ready building), on
        building *bid*'s wall at *point* facing *normal* (a door or window pushed in, a balcony hung on it), or on
        building *bid* (a roof, a wall design). *keep*: stay in the tool for another; otherwise back to Select with
        the new thing selected. *textured*: real textures or plain colours (None: as the panel says). *variant*: a
        community preset's look (designs.DesignVariant: its paint, its own component). *scale*: a model (stairs,
        a tree, a balcony) is drawn that many times its sizes (*values* are the sizes as they go in for the
        others: designs.scaled). Raises ValueError when it can't go there."""
        d = ds.design(key)
        name = variant.name if variant is not None and variant.name else d.name
        prj = self.project
        tx = self._design_textured() if textured is None else bool(textured)
        if bid is not None and int(bid) in prj.locked_items()[0]:
            raise ValueError(f"Building #{bid} is on a locked layer.")
        group = None
        before_b = {b.id for b in prj.buildings}
        before_m = {m.id for m in prj.models}
        hidden = self._overlap_hidden() if hasattr(self, "_overlap_hidden") else None
        if d.place == "site":
            b, _groups, skipped = db.place_building(prj, key, position, values, turn_deg, textured=tx)
            new_b = [x.id for x in prj.buildings if x.id not in before_b]
            new_m = [x.id for x in prj.models if x.id not in before_m]
            ok, dz, ref = overlap.check_new_items(prj, new_b, new_m, allow_stack=True, hidden=hidden)
            if not ok:
                if prj.undo():
                    prj._redo.pop()
                raise ValueError(overlap.BLOCKED_MSG)
            bid = b.id
            prefix = f"{overlap.stacked_msg(ref)} · " if abs(dz) > 1e-6 and ref is not None else ""
            done = (f"{prefix}{d.name} built (building #{b.id}): click its faces to change it, ☰ Tools › Designs for more"
                    + (f" · {len(skipped)} openings didn't fit" if skipped else ""))
        elif d.place == "facade":
            group, _model = ds.place_on_wall(prj, key, bid, point, normal, values, textured=tx, variant=variant,
                                             scale=scale)
            done = f"{name} hung on the wall of building #{bid}" + (f" at {scale * 100:.0f} %" if scale != 1 else "")
        elif d.place == "ground":
            group, _model = ds.place_model(prj, key, position, values, turn_deg, textured=tx, variant=variant,
                                           scale=scale)
            new_b = [x.id for x in prj.buildings if x.id not in before_b]
            new_m = [x.id for x in prj.models if x.id not in before_m]
            ok, dz, ref = overlap.check_new_items(prj, new_b, new_m, allow_stack=True, hidden=hidden)
            if not ok:
                if prj.undo():
                    prj._redo.pop()
                raise ValueError(overlap.BLOCKED_MSG)
            if key in ESCALATOR_KEYS:
                panel = getattr(self, "designs_panel", None)
                if panel is not None and hasattr(panel, "escalator_anim_config"):
                    cfg = panel.escalator_anim_config()
                    set_anim_config(prj, group, cfg)
                    if cfg.enabled and hasattr(self, "sync_escalator_animations"):
                        self.sync_escalator_animations()
            prefix = f"{overlap.stacked_msg(ref)} · " if abs(dz) > 1e-6 and ref is not None else ""
            done = f"{prefix}{name} placed" + (f" at {scale * 100:.0f} %" if scale != 1 else "")
        elif d.place == "wall":
            b, group, _model = ds.place_in_wall(prj, key, bid, point, normal, values, textured=tx, variant=variant)
            v = d.values(values)
            done = f"{name} pushed {v['depth']:g} m into the wall of building #{b.id}"
        elif d.place == "roof":
            base = prj.item_pose([int(bid)], [], holes=False)
            b = ds.apply_roof(prj, key, bid, values)
            ok, _dz, ref = overlap.check_new_items(prj, [int(b.id)], [], allow_stack=False, hidden=hidden, base=base)
            if not ok:
                if prj.undo():
                    prj._redo.pop()
                raise ValueError(overlap.stopped_msg(ref))
            kept, lost = getattr(prj, "last_recut", (0, 0))
            done = (f"Building #{b.id} has a {d.name.lower()} now"
                    + (f" · {kept} cut(s) back in" if kept else "")
                    + (f" · {lost} cut(s) didn't fit the new roof" if lost else ""))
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

    # ------------------------------------------------------------------ the Paint Bucket on a model's part
    def _paint_part_click(self, hit) -> bool:
        """The Paint Bucket clicked a model: the clicked part (a door's leaf, its frame, a window's glass, a
        balcony's slab ...) takes the material, as its real picture: tiled at the material's size, or fitted to the
        part when it is a whole photo (a real door copied off a facade photo). Shift+click: that part on every copy
        of the same design, and on copies placed later. False for a model inside a group of several things (the
        group's own paint takes it)."""
        prj = self.project
        mid, part = hit.get("mid"), hit.get("part")
        m = prj.model(mid) if mid is not None else None
        if m is None or part is None or not 0 <= part < len(m.parts):
            return False
        if prj.groups:
            hb, hm = self._hit_items(hit.get("bid"), mid)
            if hb or set(hm) - {mid}:
                return False
        mat = self._current_material()
        if mat is None:
            self.error("Choose a material first (Materials panel, or Stickers step › Surface material).")
            return True
        name, img = mat
        every = bool(QtWidgets.QApplication.keyboardModifiers() & Qt.ShiftModifier)
        old = m.parts[part]
        source = str(m.source)
        d = ds.BY_KEY.get(source[len(ds.SOURCE):]) if source.startswith(ds.SOURCE) else None
        what = ds.part_word(d.name, old) if d is not None else ""  # "frame", "timber", "glass" ...
        if not what:
            role = dm.ROLE.get(tuple(old.color) if old.color is not None else None)
            what = dm.NAMES[role].lower() if role else f"part {part + 1}"
        thing = d.name.lower() if d is not None else m.name
        try:
            n = dm.paint_part(prj, mid, part, img, (self.t_w.value(), self.t_h.value()), fit=self._paint_fits(),
                              every_copy=every)
        except ValueError as e:
            self._hint(str(e))
            return True
        self.render_model()
        where = f" on all {n} copies" if every and n > 1 else ""
        more = "" if every else " · Shift+click paints every copy"
        self.statusBar().showMessage(f"Painted the {what} of the {thing} with {name}{where}{more} · Ctrl+Z to undo")
        return True
