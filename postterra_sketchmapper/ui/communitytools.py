"""The community in the main window: the Community kind of the Designs panel, placing a shared preset with the
mouse (the "preset" mode), the Share window, and preset files.

* Community kind: the list of published presets (community.py) with pictures; a click downloads the preset once,
  checks it, and starts placing it: a design preset like a built-in design (pushed into a wall, on the ground ...,
  with its own sizes and paint), a component preset where it glues (the ground, a floor, a wall). Ctrl+click places
  more; Esc cancels; each placing is one undo step. A material preset becomes the Paint Bucket's material.
* Share (right-click › Share to the community…, the Community kind's Share…, Materials › Share…, the Theme
  studio): the Share window, then the .ptpreset goes to the relay to be checked and published, or into a file.
* File › Import / Export preset file… (.ptpreset, no internet); ☰ Community › My shared presets."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from .. import community as cm
from .. import designs as ds
from .. import preset_use as pu
from .. import presets as pr
from . import store
from . import theme as th
from .designs_panel import COMMUNITY, design_image, design_pixmap, mesh_image
from .share_dialog import ShareDialog

PRESET_FILTER = f"SketchMapper preset (*{pr.SUFFIX})"
WALL, ROOF = (214, 208, 196), (176, 150, 132)
THUMB_TRIANGLES = 30000  # a component's picture draws at most this many (the biggest)


def _png(image: QtGui.QImage) -> bytes:
    buf = QtCore.QBuffer()
    buf.open(QtCore.QIODevice.WriteOnly)
    image.save(buf, "PNG")
    return bytes(buf.data())


def _png_of(pixmap: QtGui.QPixmap) -> bytes:
    return _png(pixmap.toImage())


def _selection_image(tris: list, cols: list, size: int) -> QtGui.QImage:
    """The tile picture of a selection's triangles (CommunityTools._selection_triangles); safe on any thread."""
    out = QtGui.QImage(size, size, QtGui.QImage.Format_RGB32)
    if not tris:
        out.fill(QtGui.QColor(*WALL))
        return out
    tris, cols = np.concatenate(tris), np.concatenate(cols)
    if len(tris) > THUMB_TRIANGLES:  # the biggest triangles say what it looks like
        area = np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1)
        keep = np.argsort(-area)[:THUMB_TRIANGLES]
        tris, cols = tris[keep], cols[keep]
    out.fill(QtGui.QColor(236, 240, 244))
    p = QtGui.QPainter(out)
    p.drawImage(0, 0, mesh_image(tris, cols, size, 1.0))
    p.end()
    return out


def _mean_colour(img, fallback) -> tuple:
    if img is None:
        return tuple(fallback)
    a = np.asarray(img)
    if a.ndim != 3 or not a.size:
        return tuple(fallback)
    return tuple(float(c) for c in a[..., :3].reshape(-1, 3).mean(axis=0))


def building_triangles(prj, b) -> tuple:
    """(triangles (N, 3, 3), colours (N, 3)) of building *b* for a shared picture: its walls and its roof piece
    (roofs.py), up-facing ones in the roof's colour."""
    from ..project import _solid_of

    pieces = [_solid_of(b)] + ([b.roof.solid] if getattr(b, "roof", None) is not None else [])
    t = np.concatenate([np.asarray(V, float)[np.asarray(F, int)] for V, F, _faces in (s.triangles() for s in pieces)])
    tex = prj.building_textures.get(b.id, {})
    wall = _mean_colour(next((x.image for k, x in tex.items() if "wall" in k), None), WALL)
    roof = _mean_colour(next((x.image for k, x in tex.items() if "roof" in k), None), ROOF)
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    up = n[:, 2] > 0.3 * (np.linalg.norm(n, axis=1) + 1e-12)
    c = np.tile(np.asarray(wall, float), (len(t), 1))
    c[up] = roof
    return t, c


def _setting_bool(value, default: bool = True) -> bool:
    if value is None or value == "":
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() not in ("0", "false", "no", "off")


def _format_mb(nbytes: int) -> str:
    if nbytes <= 0:
        return "0 MB"
    mb = nbytes / (1024 * 1024)
    return f"{mb:.1f} MB" if mb >= 0.1 else f"{max(1, nbytes // 1024)} KB"


class CommunityTools:
    # ------------------------------------------------------------------ the community and its list
    @property
    def community(self) -> cm.Community:
        """The community client (made the first time: its fetcher belongs to this window)."""
        c = getattr(self, "_community", None)
        if c is None:
            from .mappicker import NetworkFetcher

            relay = store.settings().value(cm.RELAY_KEY, "") or cm.RELAY_URL
            catalog = store.settings().value(cm.CATALOG_KEY, "") or ""
            stream_only = _setting_bool(store.settings().value(cm.STREAM_ONLY_KEY, True), True)
            folder = store.app_data_dir() / "community"
            fetcher = NetworkFetcher(self, cache_dir=folder / "web_cache", cache_mb=0 if stream_only else 50)
            c = self._community = cm.Community(
                fetcher, folder, str(relay), raw_base=str(catalog), stream_only=stream_only
            )
        return c

    def _wire_community(self, panel):
        """Connect the Designs panel's Community kind (the panel tray calls this)."""
        view = panel.community
        panel.community_opened.connect(lambda: self.refresh_community())
        view.refresh_clicked.connect(lambda: self.refresh_community(force=True))
        view.chosen.connect(self.start_preset)
        view.share_clicked.connect(self.share_selection)
        if hasattr(view, "online_setup_clicked"):
            view.online_setup_clicked.connect(self.open_community_online_setup)
        view.remove_clicked.connect(self._remove_community_download)
        view.report_clicked.connect(self.report_preset)

    def open_community_online_setup(self) -> QtWidgets.QDialog:
        """Open the Community Library connection window."""
        dlg = CommunityOnlineDialog(self, parent=self)
        dlg.exec()
        return dlg

    def _community_view(self):
        panel = getattr(self, "designs_panel", None)
        return panel.community if panel is not None else None

    def _community_views(self) -> list:
        """Every Community view open: the Designs panel's Community kind and the 3D Warehouse's Community page."""
        views = [self._community_view(), getattr(getattr(self, "_wh_window", None), "community_page", None)]
        return [v for v in views if v is not None]

    def refresh_community(self, force: bool = False):
        """Fetch the list of shared presets (at most once an hour, unless *force*) and show it."""
        self.community.refresh(self._community_listed, force=force)

    def _community_listed(self, entries, status):
        self._community_status = status
        views = self._community_views()
        if not views:
            return
        c = self.community
        entries = [e for e in entries if e.kind != "theme"]  # themes are in the Theme studio
        if status in ("offline", "unavailable"):
            entries = [e for e in entries if c.downloaded(e)]
        for view in views:
            view.show_entries(entries, status, downloaded={e.id for e in entries if c.downloaded(e)})
        for e in entries:
            c.thumb(e, lambda png, eid=e.id: self._community_thumb(eid, png))

    def _community_thumb(self, eid, png):
        if png is None:
            return
        pm = QtGui.QPixmap()
        if pm.loadFromData(png, "PNG"):
            for view in self._community_views():
                view.set_picture(eid, pm)

    def _remove_community_download(self, entry):
        self.community.remove_download(entry)
        if getattr(entry, "local", ""):
            self._community_listed(self.community.entries(), getattr(self, "_community_status", "cached"))
            self.statusBar().showMessage(f"Removed {entry.name} from Community on this PC")
            return
        for view in self._community_views():
            view.set_downloaded(entry.id, False)
        self.statusBar().showMessage(f"Removed the download of {entry.name}: a click fetches it again")

    # ------------------------------------------------------------------ placing a preset
    def start_preset(self, entry) -> None:
        """A Community tile was clicked: download the preset once (checked), then place it."""
        if not self.community.downloaded(entry):
            for view in self._community_views():
                view.set_note(entry.id, "Downloading…")
        self.community.download(entry, lambda preset, status: self._preset_got(entry, preset, status))

    def _preset_got(self, entry, preset, status):
        notes = {"newer": pr.NEWER, "bad": "Could not be checked", "offline": "No internet",
                 "unavailable": "Not available"}
        for view in self._community_views():
            view.set_note(entry.id, notes.get(status, ""))
            view.set_downloaded(entry.id, self.community.downloaded(entry))
        if status == "ok" and preset is not None:
            self.start_preset_placing(preset)
        elif status == "newer":
            self._hint(f"{entry.name}: {pr.NEWER}. Update SketchMapper to use it.")
        elif status == "offline":
            self._hint(f"{entry.name} could not be downloaded: no internet. Try again when you are online.")
        elif status == "unavailable":
            self._hint(f"{entry.name} could not be downloaded from the community server. Try Refresh later.")
        else:
            self._hint(f"{entry.name} changed on the way or breaks a rule, so it was not kept. Try Refresh.")

    def start_preset_placing(self, preset) -> bool:
        """Start placing *preset* (a presets.Preset) with the mouse; a material becomes the Paint Bucket's
        material and a theme is added to the own themes and used."""
        if self.is_presenting:
            return False
        if preset.kind == "material":
            name, img, tile = pu.material_of(preset)
            self._set_material(name, img, tile)
            self.set_mode("paint")
            self._hint(f"Painting with {name} ({tile[0]:g} × {tile[1]:g} m): click a wall or roof")
            return True
        if preset.kind == "theme":
            return self._use_theme_preset(preset)
        if preset.kind == "design":
            try:
                state = pu.design_variant(preset)
            except (KeyError, ValueError) as e:
                self.error(f"{preset.name} can't be placed: {e}")
                return False
            if ds.design(state[0]).place not in ("ground", "wall", "facade"):
                self.error(f"{preset.name} can't be placed: it is not a model design.")
                return False
            self.set_mode("preset")
            self._preset, self._preset_design, self._design_key = preset, state, state[0]
            self._design_hint()
            if state[4]:
                self.statusBar().showMessage(" · ".join(state[4]))
            return True
        self.set_mode("preset")
        self._preset, self._preset_design, self._design_key = preset, None, None
        where = "a wall" if self._preset_glue() == "vertical" else "the ground or a floor"
        self._hint(f"Click {where} to place {preset.name} · Ctrl+click places more · Esc cancels")
        return True

    def _preset_glue(self) -> str:
        p = getattr(self, "_preset", None)
        return str(p.meta.get("component", {}).get("glue", "none")) if p is not None else "none"

    def _preset_where(self, x, y):
        """(point, normal) where the component preset under the mouse would go, or (None, None)."""
        if self._preset_glue() in ("vertical", "sloped"):
            fd = self._face_under(x, y)
            return (None, None) if fd is None else (np.asarray(fd["pos"], float), np.asarray(fd["normal"], float))
        p = self._design_ground_point(x, y)
        return (None, None) if p is None else (np.asarray(p, float), np.array([0.0, 0.0, 1.0]))

    def _preset_ghost(self, x, y):
        p = getattr(self, "_preset", None)
        point, _normal = self._preset_where(x, y)
        if p is None or point is None:
            return None
        sx, sy, sz = (list(p.meta.get("component", {}).get("size", [1.0, 1.0, 1.0])) + [1.0, 1.0, 1.0])[:3]
        ring = np.array([(0.0, 0.0), (sx, 0.0), (sx, sy), (0.0, sy), (0.0, 0.0)]) + point[:2]
        z0, z1 = point[2] + 0.03, point[2] + max(sz, 0.1)
        lines = [np.column_stack([ring, np.full(5, z0)]), np.column_stack([ring, np.full(5, z1)])]
        lines += [np.array([[*ring[k], z0], [*ring[k], z1]]) for k in range(4)]
        return lines, [*ring[2], z1], p.name

    def _preset_mouse_move(self, x, y):
        if self.click_mode != "preset" or getattr(self, "_preset", None) is None:
            return
        if self._preset.kind == "design":
            return self._design_mouse_move(x, y)
        ghost = self._preset_ghost(x, y)
        if ghost is None:
            for name in ("preview", "preview_label"):
                self.plotter.remove_actor(name, render=False)
            self.plotter.render()
            return
        lines, at, label = ghost
        self._show_preview(lines, [at], [label])

    def _preset_click(self, x, y, ctrl=False) -> bool:
        p = getattr(self, "_preset", None)
        if self.click_mode != "preset" or p is None:
            return False
        if p.kind == "design":
            return self._design_click(x, y, ctrl)
        point, normal = self._preset_where(x, y)
        if point is None:
            self._hint(f"Click {'a wall' if self._preset_glue() == 'vertical' else 'the ground or a floor'} "
                       f"for {p.name}")
            return False
        try:
            return self.place_preset(p, point=point, normal=normal, keep=ctrl)
        except ValueError as e:
            self._hint(str(e))
            return False

    def place_preset(self, preset, position=None, bid=None, point=None, normal=None, keep: bool = False) -> bool:
        """Put *preset* in the model (one undo step): a design preset as the design's own placing does (at
        *position*, or in building *bid*'s wall at *point* facing *normal*), a component preset at *position* /
        *point* on a face with *normal*, as its Glue to says. *keep*: stay in the tool for another. Raises
        ValueError when it can't go there."""
        if preset.kind == "design":
            key, values, textured, variant, _notes = pu.design_variant(preset)
            return self.place_design(key, position=position, bid=bid, point=point, normal=normal, values=values,
                                     textured=textured, variant=variant, keep=keep)
        if preset.kind != "component":
            raise ValueError(f"{preset.name} is a {preset.kind}, not something to place.")
        prj = self.project
        at = np.asarray(position if position is not None else point, float)
        n = np.asarray(normal if normal is not None else (0.0, 0.0, 1.0), float)
        before, undo, redo = prj._state(), len(prj._undo), list(prj._redo)
        try:
            name = pu.add_definitions(prj, preset)
            matrix, axis = prj.glue_matrix(name, at, n)
            g = prj.place_component(name, matrix, parent=getattr(self, "edit_context", None), glue_axis=axis)
        except Exception as e:  # put the model back as it was: no half-placed copy, no unused components
            prj._restore(before)
            del prj._undo[undo:]
            prj._redo[:] = redo
            if isinstance(e, ValueError):
                raise
            raise ValueError(f"{preset.name} could not be placed: the preset is damaged ({type(e).__name__}).") from e
        if not keep:
            self.set_mode("select")
            self._preset = None
        self._after_model_change()
        self.select_group(g.id)
        self._hint(f"{preset.name} placed (a copy of the component '{name}': open it to change it) · Ctrl+Z takes "
                   "it back" + (" · click to place another" if keep else ""))
        return True

    def _use_theme_preset(self, preset) -> bool:
        from dataclasses import replace

        from . import appearance as ap

        t = pu.theme_of(preset)
        t = replace(t, name=ap.unique_name(t.name), builtin=False, preset="")
        ap.save_theme(t)
        self.apply_ui_theme(t)
        self._hint(f"Added the theme {t.name} to your themes and switched to it (☰ › Theme studio to change it)")
        return True

    # ------------------------------------------------------------------ sharing
    def _community_author(self) -> str:
        return str(store.settings().value(cm.AUTHOR_KEY, "") or "")

    def _share_names(self, kind, bids, mids) -> tuple:
        """A first (name, category) for the Share window."""
        prj = self.project
        if kind == "design":
            d = ds.design(pu._design_copy(prj, bids, mids)[2])
            return d.name, d.category
        g = pu._single_copy(prj, bids, mids)
        name = g.definition if g is not None else ""
        has_buildings = bool(bids) or (g is not None and bool(prj.group_items(g.id)[0]))
        return name or ("My building" if has_buildings else "My model"), "Buildings" if has_buildings else "Models"

    def _share_thumb(self, kind, bids=(), mids=(), material=None, theme=None) -> QtGui.QPixmap:
        """The preset's picture, THUMB × THUMB: a design's tile drawing, a component drawn from its triangles, a
        material's picture (its middle square) or a theme's colours."""
        size = pr.THUMB
        if kind == "design":
            found = pu._design_copy(self.project, bids, mids)
            if found is not None:
                return design_pixmap(found[2], size, 1.0)
        if kind == "material" and material is not None:
            img = np.ascontiguousarray(np.asarray(material)[..., :3].astype(np.uint8))
            h, w = img.shape[:2]
            s = min(h, w)
            sq = np.ascontiguousarray(img[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s])
            q = QtGui.QImage(sq.data, s, s, s * 3, QtGui.QImage.Format_RGB888).copy()
            return QtGui.QPixmap.fromImage(q.scaled(size, size, QtCore.Qt.IgnoreAspectRatio,
                                                    QtCore.Qt.SmoothTransformation))
        if kind == "theme" and theme is not None:
            return self._theme_swatch(theme, size)
        return self._selection_pixmap(bids, mids, size)

    def _selection_pixmap(self, bids, mids, size) -> QtGui.QPixmap:
        return QtGui.QPixmap.fromImage(_selection_image(*self._selection_triangles(bids, mids), size))

    def _share_picture(self, kind, bids, mids):
        """_share_thumb in two steps: this one reads the project; the draw() -> PNG bytes it returns is safe on any
        thread."""
        size = pr.THUMB
        found = pu._design_copy(self.project, bids, mids) if kind == "design" else None
        if found is not None:
            key = found[2]
            return lambda: _png(design_image(key, size, 1.0))
        tris, cols = self._selection_triangles(bids, mids)
        return lambda: _png(_selection_image(tris, cols, size))

    def _selection_triangles(self, bids, mids) -> tuple:
        """([triangles (n, 3, 3) of each part], [their colours]) of the selection, groups and all."""
        prj = self.project
        all_b, all_m = set(bids), set(mids)
        try:
            loose_b, loose_m, whole = prj._picked(bids, mids, None)
            for g in whole:
                b, m = prj.group_items(g.id)
                all_b |= set(b)
                all_m |= set(m)
        except ValueError:
            pass
        tris, cols = [], []
        for bid in sorted(all_b):
            b = prj.building(bid)
            if b is None:
                continue
            t, c = building_triangles(prj, b)
            tris.append(t)
            cols.append(c)
        for mid in sorted(all_m):
            m = prj.model(mid)
            if m is None:
                continue
            for _name, V, F, _uv, image, color in m.world_parts():
                F = np.asarray(F, int)
                if not len(F):
                    continue
                c = _mean_colour(image, color if color is not None else (170, 170, 170))
                tris.append(np.asarray(V, float)[F])
                cols.append(np.tile(np.asarray(c, float), (len(F), 1)))
        return tris, cols

    @staticmethod
    def _theme_swatch(theme, size) -> QtGui.QPixmap:
        pm = QtGui.QPixmap(size, size)
        pm.fill(QtGui.QColor(theme.backdrop))
        p = QtGui.QPainter(pm)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        p.setPen(QtCore.Qt.NoPen)
        for k, c in enumerate(theme.blobs[:4]):
            p.setBrush(QtGui.QColor(c))
            p.drawEllipse(QtCore.QPointF(size * (0.25 + 0.5 * (k % 2)), size * (0.25 + 0.5 * (k // 2))),
                          size * 0.3, size * 0.3)
        p.setBrush(QtGui.QColor(theme.panel))
        p.drawRoundedRect(QtCore.QRectF(size * 0.15, size * 0.3, size * 0.7, size * 0.4), 18, 18)
        p.setBrush(QtGui.QColor(theme.accent))
        p.drawRoundedRect(QtCore.QRectF(size * 0.25, size * 0.42, size * 0.5, size * 0.16), 10, 10)
        p.end()
        return pm

    def report_preset(self, entry) -> None:
        """A tile's ⋯ › Report…: the Send feedback window with the preset named. Nothing is sent until Send."""
        from . import feedback_dialog

        feedback_dialog.open_feedback(self, f"Community preset that should not be there: {entry.name} by "
                                            f"{entry.author or 'someone who left no name'} (id {entry.id})\n"
                                            "What is wrong with it: ")

    def share_selection(self) -> None:
        """Right-click › Share to the community… (and the Community kind's Share…): the selection as a preset."""
        bids, mids = self._selection()
        if not bids and not mids:
            self.error("Select what to share first: a building, a group, a component, or a door or window.")
            return
        prj = self.project
        kind = pu.share_kind(prj, bids, mids)
        name, category = self._share_names(kind, bids, mids)
        thumb = self._share_thumb(kind, bids, mids)
        cats = list(ds.CATEGORIES) + ["Models"]
        self._open_share(kind, cats, thumb, name, category,
                         lambda info, png, b=set(bids), m=set(mids): pu.make_preset(prj, b, m, info, png))

    def share_material(self) -> None:
        """Materials › Share…: the current own material (a picture, a copied texture) as a preset."""
        mat = self._current_material()
        custom = getattr(self, "_custom_texture", None)
        if mat is None or custom is None or mat[0] != custom[0]:
            self.error("Share a material of your own: pick Image… or copy a texture (Alt+click) first.")
            return
        name, img = mat
        tile = (float(self.t_w.value()), float(self.t_h.value()))
        thumb = self._share_thumb("material", material=img)
        self._open_share("material", ["Materials"], thumb, name, "Materials",
                         lambda info, png: pu.make_material_preset(info["name"], img, tile, info, png))

    def share_theme(self, theme) -> None:
        """The Theme studio's Share this theme…: *theme* (an own appearance.Theme) as a preset."""
        thumb = self._share_thumb("theme", theme=theme)
        self._open_share("theme", ["Themes"], thumb, theme.name, "Themes",
                         lambda info, png: pu.make_theme_preset(theme, info, png))

    def _open_share(self, kind, categories, thumb, name, category, build):
        dlg = ShareDialog(self, kind, categories, thumb, self._community_author(), name=name, category=category,
                          online_ready=self.community.sharing_ready())
        self._share_dialog = dlg
        dlg.accepted.connect(lambda: self._share_chosen(dlg, build, thumb))
        dlg.open()
        return dlg

    def _share_chosen(self, dlg, build, thumb):
        info = dlg.values()
        store.settings().setValue(cm.AUTHOR_KEY, info["author"])
        png = _png_of(thumb)
        try:
            data = build(info, png)
        except (pr.PresetError, ValueError) as e:
            self.error(f"{info['name']} can't be shared: {e}")
            return
        if dlg.choice == "file":
            safe_name = "".join("_" if ch in '<>:"/\\|?*' else ch for ch in info["name"]).strip() or "preset"
            path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save preset file", f"{safe_name}{pr.SUFFIX}",
                                                            PRESET_FILTER)
            if path:
                try:
                    Path(path).write_bytes(data)
                except OSError as e:
                    self.error(f"Could not write {Path(path).name}: {e}")
                    return
                self.statusBar().showMessage(f"Saved {Path(path).name}: File › Import preset file… opens it")
            return
        meta = pr.read_preset(data, pu.catalogue())[0].meta
        self.statusBar().showMessage(f"Sending {info['name']}…" if self.community.sharing_ready()
                                     else f"Saving {info['name']} to Community…")
        self.community.submit(data, meta, png,
                              lambda pid, message: self._share_sent(pid, message, data, meta, png))

    def _share_sent(self, pid, message, data=None, meta=None, png=b""):
        saved = pid is not None
        if pid is None and message == cm.NOT_SET_UP and data is not None and meta is not None:
            self.community.save_local(data, meta, png, state="local")
            saved = True
            name = meta.get("name") or "Preset"
            message = f"Saved {name} to your Community tab on this PC. {cm.NOT_SET_UP}"
        if saved:
            self._community_listed(self.community.entries(), getattr(self, "_community_status", "cached"))
        self.statusBar().showMessage(message)
        self._hint(message)

    def _my_shared_lines(self) -> list:
        """A line per preset this computer sent or kept locally in Community."""
        sent = self.community.my_shared()
        sent_ids = {r["id"] for r in sent}
        lines = [f"{r['name']} · sent {r['date']} · {'published' if r['approved'] else 'being checked'}"
                 for r in sent]
        for e in self.community.local_entries():
            if e.local == "local" and e.id not in sent_ids:
                lines.append(f"{e.name} · saved {e.created} · on this PC")
        return lines

    def _fill_my_shared_menu(self, menu):
        """What this computer sent, as (greyed) menu lines."""
        menu.clear()
        for line in self._my_shared_lines() or ["Nothing shared from this computer yet"]:
            menu.addAction(line).setEnabled(False)

    def show_my_shared(self):
        """☰ Community › My shared presets…: the list, after the community's list is fetched (an approved one is
        in it)."""
        def show(*_):
            lines = self._my_shared_lines()
            box = QtWidgets.QMessageBox(self)
            box.setWindowTitle("My shared presets")
            box.setText("\n".join(lines) if lines else "Nothing shared from this computer yet: select something "
                                                       "you made, right-click it, Share to the community…")
            box.setInformativeText("Approved presets show in Designs › Community for everyone.")
            box.setAttribute(QtCore.Qt.WA_DeleteOnClose)
            box.open()
            self._my_shared_box = box

        self.community.refresh(show)

    # ------------------------------------------------------------------ preset files
    def export_preset_file(self, path, info=None) -> bool:
        """File › Export preset file…: the selection as a .ptpreset in *path* (no internet)."""
        bids, mids = self._selection()
        if not bids and not mids:
            self.error("Select what to export first: a building, a group, a component, or a door or window.")
            return False
        prj = self.project
        kind = pu.share_kind(prj, bids, mids)
        name, category = self._share_names(kind, bids, mids)
        info = info or {"name": name, "category": category, "description": "", "tags": [],
                        "author": self._community_author()}
        try:
            data = pu.make_preset(prj, bids, mids, info, _png_of(self._share_thumb(kind, bids, mids)))
        except (pr.PresetError, ValueError) as e:
            self.error(f"{info['name']} can't be exported: {e}")
            return False
        try:
            Path(path).write_bytes(data)
        except OSError as e:
            self.error(f"Could not write {Path(path).name}: {e}")
            return False
        self.statusBar().showMessage(f"Exported {info['name']} to {Path(path).name}")
        return True

    def import_preset_file(self, path) -> bool:
        """File › Import preset file… (and opening or dropping a .ptpreset): check it, then place it."""
        name = Path(path).name
        try:
            preset, _warnings = pr.read_preset(Path(path).read_bytes(), pu.catalogue())
        except OSError as e:
            self.error(f"Could not read {name}: {e}")
            return False
        except pr.PresetError as e:
            self.error(f"{name} can't be used: {e}" + (". Update SketchMapper to open it." if e.newer else "."))
            return False
        return self.start_preset_placing(preset)

    def export_preset_dialog(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Export preset file", f"preset{pr.SUFFIX}",
                                                        PRESET_FILTER)
        if path:
            self.export_preset_file(path)

    def import_preset_dialog(self):
        paths = self._ask_open_paths("Import preset files", PRESET_FILTER)
        if paths:
            self.open_many(paths, self.import_preset_file)

    def open_community(self):
        """☰ Community › Browse: the Designs panel on its Community kind."""
        self.open_panel("designs")
        panel = getattr(self, "designs_panel", None)
        if panel is not None:
            panel.show_kind(COMMUNITY, clear_search=True)


class CommunityOnlineDialog(QtWidgets.QDialog):
    """Connect SketchMapper's Community Library to the official library or a team link."""

    def __init__(self, win, parent=None):
        qparent = parent if isinstance(parent, QtWidgets.QWidget) else (
            win if isinstance(win, QtWidgets.QWidget) else None
        )
        super().__init__(qparent)
        self._win = win
        self._dark = th.qcolor(th.palette()["backdrop"]).lightness() <= 128
        self.setWindowTitle("Community Library — Connection")
        self.setMinimumWidth(560)

        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(18, 16, 18, 16)
        lay.setSpacing(12)

        title = QtWidgets.QLabel("Community Library")
        title.setStyleSheet("font-size: 16px; font-weight: 700;")
        lay.addWidget(title)

        muted = "#a8b8cc" if self._dark else "#475569"
        subtitle = QtWidgets.QLabel(
            "Browse and share 3D models with other SketchMapper users. If your team gave you a library "
            "link, paste it below — or leave it blank to use the official library. Models you share also "
            "stay saved right on this PC."
        )
        subtitle.setWordWrap(True)
        subtitle.setStyleSheet(f"color: {muted}; font-size: 12px;")
        lay.addWidget(subtitle)

        self.status_lbl = QtWidgets.QLabel()
        self.status_lbl.setWordWrap(True)
        self._set_status("Ready — click Check Connection to test, or press Save & Connect.")
        lay.addWidget(self.status_lbl)

        cur_cat = str(store.settings().value(cm.CATALOG_KEY, "") or "")
        cur_relay = str(store.settings().value(cm.RELAY_KEY, "") or cm.RELAY_URL or "")

        link_row = QtWidgets.QHBoxLayout()
        link_row.setSpacing(8)
        link_lbl = QtWidgets.QLabel("Library link:")
        link_lbl.setStyleSheet("font-weight: 600;")
        self.catalog_edit = QtWidgets.QLineEdit(cur_cat)
        self.catalog_edit.setPlaceholderText("Paste a team link, or leave blank for official")
        self.official_btn = QtWidgets.QPushButton("Use Official Library")
        self.official_btn.setCursor(QtCore.Qt.PointingHandCursor)
        self.official_btn.setToolTip("Clear any custom link and use the official SketchMapper library")
        self.official_btn.clicked.connect(self._use_official)
        link_row.addWidget(link_lbl)
        link_row.addWidget(self.catalog_edit, 1)
        link_row.addWidget(self.official_btn)
        lay.addLayout(link_row)

        storage_row = QtWidgets.QHBoxLayout()
        storage_row.setSpacing(8)
        cur_stream = _setting_bool(store.settings().value(cm.STREAM_ONLY_KEY, True), True)
        self.stream_only_box = QtWidgets.QCheckBox("Stream online only (don't save models to this PC's storage)")
        self.stream_only_box.setChecked(cur_stream)
        self.stream_only_box.setToolTip(
            "Load online models directly into memory without keeping copies on your disk"
        )
        self.clear_cache_btn = QtWidgets.QPushButton()
        self.clear_cache_btn.setCursor(QtCore.Qt.PointingHandCursor)
        self.clear_cache_btn.setToolTip(
            "Delete re-downloadable online cache files to free disk space (keeps your own saved models)"
        )
        self.clear_cache_btn.clicked.connect(self._clear_cached_storage)
        self._refresh_cache_button()
        storage_row.addWidget(self.stream_only_box, 1)
        storage_row.addWidget(self.clear_cache_btn)
        lay.addLayout(storage_row)

        tip_bg = "rgba(255, 255, 255, 14)" if self._dark else "rgba(15, 23, 42, 10)"
        tip_bd = "rgba(255, 255, 255, 24)" if self._dark else "rgba(15, 23, 42, 18)"
        tip = QtWidgets.QLabel(
            "Tip: You can also share models without a website — use File › Export / Import preset file "
            "(.ptpreset) to send them by WhatsApp, email, or USB."
        )
        tip.setWordWrap(True)
        tip.setStyleSheet(
            f"background: {tip_bg}; border: 1px solid {tip_bd}; border-radius: 9px;"
            f" padding: 8px 11px; color: {muted}; font-size: 11.5px;"
        )
        lay.addWidget(tip)

        self.advanced_toggle = QtWidgets.QToolButton()
        self.advanced_toggle.setText("▸  Advanced (for team admins)")
        self.advanced_toggle.setCheckable(True)
        self.advanced_toggle.setChecked(False)
        self.advanced_toggle.setCursor(QtCore.Qt.PointingHandCursor)
        self.advanced_toggle.setStyleSheet(
            f"QToolButton {{ border: none; background: transparent; color: {muted};"
            f" font-weight: 600; font-size: 12px; padding: 2px 0px; text-align: left; }}"
            f"QToolButton:hover {{ color: {'#e2e8f0' if self._dark else '#0f172a'}; }}"
        )
        self.advanced_toggle.toggled.connect(self._toggle_advanced)
        lay.addWidget(self.advanced_toggle)

        self.advanced_box = QtWidgets.QFrame()
        adv_bg = "rgba(255, 255, 255, 10)" if self._dark else "rgba(15, 23, 42, 8)"
        self.advanced_box.setStyleSheet(
            f"QFrame {{ background: {adv_bg}; border: 1px solid {tip_bd}; border-radius: 10px; }}"
            f"QLabel {{ background: transparent; border: none; }}"
        )
        adv_lay = QtWidgets.QVBoxLayout(self.advanced_box)
        adv_lay.setContentsMargins(12, 10, 12, 12)
        adv_lay.setSpacing(8)

        relay_row = QtWidgets.QHBoxLayout()
        relay_row.setSpacing(8)
        relay_lbl = QtWidgets.QLabel("Share submission link:")
        self.relay_edit = QtWidgets.QLineEdit(cur_relay)
        self.relay_edit.setPlaceholderText("Optional web relay address (leave blank — not your repo link)")
        relay_row.addWidget(relay_lbl)
        relay_row.addWidget(self.relay_edit, 1)
        adv_lay.addLayout(relay_row)

        admin_hint = QtWidgets.QLabel(
            "Community models are already hosted inside your existing GitHub repository "
            "(Aniq2001/vynl-3d-, folder community_catalog/) — no new repo needed."
        )
        admin_hint.setWordWrap(True)
        admin_hint.setStyleSheet(f"color: {muted}; font-size: 11.5px;")
        adv_lay.addWidget(admin_hint)

        quick_row = QtWidgets.QHBoxLayout()
        quick_row.setSpacing(8)
        self.github_btn = QtWidgets.QPushButton("Open Existing Library on GitHub ↗")
        self.github_btn.setCursor(QtCore.Qt.PointingHandCursor)
        self.github_btn.clicked.connect(self._open_github_new)
        self.starter_btn = QtWidgets.QPushButton("Export Starter Pack Folder…")
        self.starter_btn.setCursor(QtCore.Qt.PointingHandCursor)
        self.starter_btn.clicked.connect(self._build_starter)
        quick_row.addWidget(self.github_btn)
        quick_row.addWidget(self.starter_btn)
        adv_lay.addLayout(quick_row)

        self.advanced_box.hide()
        lay.addWidget(self.advanced_box)

        btns = QtWidgets.QHBoxLayout()
        btns.setSpacing(8)
        self.test_btn = QtWidgets.QPushButton("Check Connection")
        self.test_btn.setCursor(QtCore.Qt.PointingHandCursor)
        self.test_btn.clicked.connect(self._test_connection)
        btns.addWidget(self.test_btn)
        btns.addStretch(1)
        cancel_btn = QtWidgets.QPushButton("Cancel")
        cancel_btn.setCursor(QtCore.Qt.PointingHandCursor)
        cancel_btn.clicked.connect(self.reject)
        self.save_btn = QtWidgets.QPushButton("Save && Connect")
        self.save_btn.setProperty("primary", True)
        self.save_btn.setCursor(QtCore.Qt.PointingHandCursor)
        self.save_btn.setDefault(True)
        self.save_btn.setStyleSheet(
            "QPushButton { color: #ffffff; font-weight: 600; border: 1px solid #2563eb;"
            " border-radius: 9px; padding: 6px 15px;"
            " background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #3b82f6, stop:1 #2563eb); }"
            "QPushButton:hover { background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #60a5fa, stop:1 #1d4ed8); }"
            "QPushButton:pressed { background: #1d4ed8; }"
        )
        self.save_btn.clicked.connect(self._save_and_connect)
        btns.addWidget(cancel_btn)
        btns.addWidget(self.save_btn)
        lay.addLayout(btns)

    def _toggle_advanced(self, shown: bool) -> None:
        self.advanced_toggle.setText("▾  Advanced (for team admins)" if shown else "▸  Advanced (for team admins)")
        self.advanced_box.setVisible(shown)
        self.adjustSize()

    def _use_official(self) -> None:
        self.catalog_edit.clear()
        relay = self.relay_edit.text().strip()
        if relay.endswith(".git") or "github.com/" in relay.lower():
            self.relay_edit.clear()
        self._set_status("Using the official SketchMapper library — click Check Connection or Save & Connect.", "info")

    def _set_status(self, text: str, tone: str = "neutral") -> None:
        if self._dark:
            tones = {
                "neutral": "background: rgba(255, 255, 255, 16); border: 1px solid rgba(255, 255, 255, 26); color: #e2e8f0;",
                "ok": "background: rgba(34, 197, 94, 42); border: 1px solid rgba(74, 222, 128, 110); color: #86efac; font-weight: 600;",
                "warn": "background: rgba(245, 158, 11, 40); border: 1px solid rgba(251, 191, 36, 110); color: #fde68a; font-weight: 600;",
                "error": "background: rgba(239, 68, 68, 40); border: 1px solid rgba(248, 113, 113, 110); color: #fca5a5; font-weight: 600;",
                "info": "background: rgba(59, 130, 246, 40); border: 1px solid rgba(96, 165, 250, 110); color: #93c5fd; font-weight: 600;",
            }
        else:
            tones = {
                "neutral": "background: rgba(15, 23, 42, 12); border: 1px solid rgba(15, 23, 42, 22); color: #334155;",
                "ok": "background: rgba(34, 197, 94, 30); border: 1px solid rgba(22, 163, 74, 85); color: #15803d; font-weight: 600;",
                "warn": "background: rgba(245, 158, 11, 32); border: 1px solid rgba(217, 119, 6, 95); color: #b45309; font-weight: 600;",
                "error": "background: rgba(239, 68, 68, 28); border: 1px solid rgba(220, 38, 38, 85); color: #b91c1c; font-weight: 600;",
                "info": "background: rgba(37, 99, 235, 26); border: 1px solid rgba(37, 99, 235, 85); color: #1d4ed8; font-weight: 600;",
            }
        self.status_lbl.setStyleSheet(f"padding: 9px 12px; border-radius: 9px; font-size: 12px; {tones[tone]}")
        self.status_lbl.setText(text)

    def _test_connection(self) -> dict:
        res = cm.probe_catalog_url(self.catalog_edit.text().strip())
        if res["ok"]:
            n = int(res.get("preset_count", 0))
            self._set_status(f"● Connected — {n} community model{'s' if n != 1 else ''} ready to browse.", "ok")
        elif res.get("status_code") == 404:
            self._set_status(
                "● That community library isn't online yet. Ask your team for their link, "
                "or keep sharing models right on this PC.",
                "warn",
            )
        elif res.get("status_code") == 0:
            self._set_status("● No internet right now. Models already saved on this PC still work offline.", "warn")
        elif res.get("status_code") is None:
            self._set_status(
                "● That doesn't look like a valid library link. Paste the link your team gave you, "
                "or click Use Official Library.",
                "warn",
            )
        else:
            self._set_status(f"● {res['reason']}", "warn")
        return res

    def _open_github_new(self) -> None:
        QtGui.QDesktopServices.openUrl(QtCore.QUrl(cm.DEFAULT_REPO_URL))

    def _build_starter(self) -> None:
        folder = QtWidgets.QFileDialog.getExistingDirectory(self, "Choose folder for starter pack")
        if not folder:
            return
        author = str(store.settings().value(cm.AUTHOR_KEY, "") or "PostTerra Team")
        raw_slug = self.catalog_edit.text().strip()
        m = cm._GH_SHORT.match(raw_slug) or cm._GH_URL.match(raw_slug)
        slug = f"{m.group(1)}/{m.group(2)}" if m else "Aniq2001/vynl-3d-"
        try:
            res = cm.build_starter_catalog(folder, author=author, repo_slug=slug)
        except OSError as e:
            self._set_status(f"● Could not create starter pack folder: {e}", "error")
            return
        n = int(res["count"])
        self._set_status(
            f"● Starter pack created with {n} ready-to-use model{'s' if n != 1 else ''} in:\n{res['folder']}",
            "info",
        )

    def _warehouse_store(self):
        wh_store = getattr(self._win, "_warehouse", None)
        if wh_store is not None:
            return wh_store
        comm = getattr(self._win, "community", None)
        app_dir = store.app_data_dir()
        if comm is not None and comm.folder.parent.resolve() != app_dir.resolve():
            return None
        from .. import warehouse as wh

        wh_dir = app_dir / "warehouse"
        return wh.Warehouse(wh_dir, None) if wh_dir.is_dir() else None

    def _cache_bytes(self) -> int:
        total = 0
        comm = getattr(self._win, "community", None)
        if comm is not None and hasattr(comm, "cache_stats"):
            total += comm.cache_stats(include_local=False)[1]
        wh_store = self._warehouse_store()
        if wh_store is not None and hasattr(wh_store, "cache_stats"):
            total += wh_store.cache_stats()[1]
        return total

    def _refresh_cache_button(self) -> None:
        size = self._cache_bytes()
        if size > 0:
            self.clear_cache_btn.setText(f"Clear Cache ({_format_mb(size)})")
            self.clear_cache_btn.setEnabled(True)
        else:
            self.clear_cache_btn.setText("Cache Empty")
            self.clear_cache_btn.setEnabled(False)

    def _clear_cached_storage(self) -> None:
        files, freed = 0, 0
        comm = getattr(self._win, "community", None)
        if comm is not None and hasattr(comm, "clear_cache"):
            f, b = comm.clear_cache(include_local=False)
            files += f
            freed += b
        wh_store = self._warehouse_store()
        if wh_store is not None and hasattr(wh_store, "clear_cache"):
            f, b = wh_store.clear_cache()
            files += f
            freed += b
        self._refresh_cache_button()
        if freed > 0:
            self._set_status(
                f"● Cleared {files} cached file{'s' if files != 1 else ''} ({_format_mb(freed)} freed). "
                "Your own saved models were kept.",
                "ok",
            )
        else:
            self._set_status("● Cache is already empty — no extra model copies on disk.", "info")

    def _save_and_connect(self) -> None:
        raw_cat = self.catalog_edit.text().strip()
        raw_relay = self.relay_edit.text().strip()
        stream_only = self.stream_only_box.isChecked()
        if raw_cat:
            norm = cm.normalize_catalog_base(raw_cat)
            if not norm:
                self._set_status(
                    "● That doesn't look like a valid library link. Paste the link your team gave you, "
                    "or click Use Official Library.",
                    "warn",
                )
                return
            if norm.lower() == "https://raw.githubusercontent.com/aniq2001/vynl-3d-/main/":
                raw_cat = ""
        if raw_relay.endswith(".git") or "github.com/" in raw_relay.lower():
            raw_relay = ""
        box = store.settings()
        box.setValue(cm.CATALOG_KEY, raw_cat)
        box.setValue(cm.RELAY_KEY, raw_relay)
        box.setValue(cm.STREAM_ONLY_KEY, stream_only)
        if hasattr(self._win, "community"):
            self._win.community.set_endpoints(raw_cat, raw_relay)
            if hasattr(self._win.community, "set_stream_only"):
                self._win.community.set_stream_only(stream_only, clear_existing=stream_only)
        wh_store = getattr(self._win, "_warehouse", None)
        if wh_store is not None:
            wh_store.stream_only = stream_only
        if hasattr(self._win, "refresh_community"):
            self._win.refresh_community(force=True)
        self.accept()
