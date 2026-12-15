"""The community in the main window: the Community kind of the Designs panel, placing a shared preset with the
mouse (the "preset" mode), the Share window, and preset files.

* Community kind: the list of approved presets (community.py) with pictures; a click downloads the preset once,
  checks it, and starts placing it: a design preset like a built-in design (pushed into a wall, on the ground ...,
  with its own sizes and paint), a component preset where it glues (the ground, a floor, a wall). Ctrl+click places
  more; Esc cancels; each placing is one undo step. A material preset becomes the Paint Bucket's material.
* Share (right-click › Share to the community…, the Community kind's Share…, Materials › Share…, the Theme
  studio): the Share window, then the .ptpreset goes to the relay for review, or into a file.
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
from .designs_panel import COMMUNITY, design_pixmap, mesh_pixmap
from .share_dialog import ShareDialog

PRESET_FILTER = f"SketchMapper preset (*{pr.SUFFIX})"
WALL, ROOF = (214, 208, 196), (176, 150, 132)
THUMB_TRIANGLES = 30000  # a component's picture draws at most this many (the biggest)


def _png_of(pixmap: QtGui.QPixmap) -> bytes:
    buf = QtCore.QBuffer()
    buf.open(QtCore.QIODevice.WriteOnly)
    pixmap.toImage().save(buf, "PNG")
    return bytes(buf.data())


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
            folder = store.app_data_dir() / "community"
            fetcher = NetworkFetcher(self, cache_dir=folder / "web_cache")  # a child of the window: never GC'd early
            c = self._community = cm.Community(fetcher, folder, str(relay), raw_base=str(catalog))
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

    def open_community_online_setup(self) -> QtWidgets.QDialog:
        """Open the Online Community Catalog setup dialog (test live status, set repo/URL, build starter catalog)."""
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
        pm = QtGui.QPixmap(size, size)
        if not tris:
            pm.fill(QtGui.QColor(*WALL))
            return pm
        tris, cols = np.concatenate(tris), np.concatenate(cols)
        if len(tris) > THUMB_TRIANGLES:  # the biggest triangles say what it looks like
            area = np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1)
            keep = np.argsort(-area)[:THUMB_TRIANGLES]
            tris, cols = tris[keep], cols[keep]
        pic = mesh_pixmap(tris, cols, size, 1.0)
        pm.fill(QtGui.QColor(236, 240, 244))
        p = QtGui.QPainter(pm)
        p.drawPixmap(0, 0, pic)
        p.end()
        return pm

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
            path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save preset file", f"{info['name']}{pr.SUFFIX}",
                                                            PRESET_FILTER)
            if path:
                Path(path).write_bytes(data)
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
        lines = [f"{r['name']} · sent {r['date']} · {'approved' if r['approved'] else 'waiting for review'}"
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
    """Configure, test, and publish the online 3D Warehouse Community catalog (GitHub + Cloudflare relay)."""

    def __init__(self, win, parent=None):
        qparent = parent if isinstance(parent, QtWidgets.QWidget) else (
            win if isinstance(win, QtWidgets.QWidget) else None
        )
        super().__init__(qparent)
        self._win = win
        self.setWindowTitle("3D Warehouse Community — Online Catalog Setup")
        self.setMinimumWidth(560)

        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(10)

        title = QtWidgets.QLabel("Online Community Catalog")
        title.setStyleSheet("font-size: 15px; font-weight: 700;")
        lay.addWidget(title)

        info = QtWidgets.QLabel(
            "Connect SketchMapper's Community tab to any public GitHub repository (e.g. "
            "<b>Anthony03s/sketchmapper-community</b>) or HTTPS catalog URL hosting <code>index.json</code>."
        )
        info.setWordWrap(True)
        lay.addWidget(info)

        self.status_lbl = QtWidgets.QLabel("Click 'Test Connection' to check the live catalog URL.")
        self.status_lbl.setWordWrap(True)
        self.status_lbl.setStyleSheet("padding: 8px 10px; border-radius: 8px; background: rgba(128,128,128,0.12);")
        lay.addWidget(self.status_lbl)

        form = QtWidgets.QFormLayout()
        form.setSpacing(8)
        cur_cat = str(store.settings().value(cm.CATALOG_KEY, "") or "")
        cur_relay = str(store.settings().value(cm.RELAY_KEY, "") or cm.RELAY_URL or "")

        self.catalog_edit = QtWidgets.QLineEdit(cur_cat)
        self.catalog_edit.setPlaceholderText("Anthony03s/sketchmapper-community  (or https://.../)")
        self.relay_edit = QtWidgets.QLineEdit(cur_relay)
        self.relay_edit.setPlaceholderText("https://sketchmapper-community-relay.<name>.workers.dev (optional)")
        form.addRow("Catalog repo / URL:", self.catalog_edit)
        form.addRow("Share relay URL:", self.relay_edit)
        lay.addLayout(form)

        # Quick helper box for first-time publishing
        box = QtWidgets.QGroupBox("Publish your online catalog in 2 steps")
        bl = QtWidgets.QVBoxLayout(box)
        bl.setSpacing(6)
        hint = QtWidgets.QLabel(
            "1. Create a public GitHub repo named <b>sketchmapper-community</b>.<br>"
            "2. Click <b>Build Starter Catalog Folder…</b> to generate 8 ready-to-use architectural presets "
            "(<code>index.json</code>, thumbnails &amp; <code>publish_to_github.ps1</code>) and push them to GitHub."
        )
        hint.setWordWrap(True)
        bl.addWidget(hint)
        quick_row = QtWidgets.QHBoxLayout()
        self.github_btn = QtWidgets.QPushButton("1. Create GitHub Repo ↗")
        self.github_btn.clicked.connect(self._open_github_new)
        self.starter_btn = QtWidgets.QPushButton("2. Build Starter Catalog Folder…")
        self.starter_btn.clicked.connect(self._build_starter)
        quick_row.addWidget(self.github_btn)
        quick_row.addWidget(self.starter_btn)
        bl.addLayout(quick_row)
        lay.addWidget(box)

        btns = QtWidgets.QHBoxLayout()
        self.test_btn = QtWidgets.QPushButton("Test Connection")
        self.test_btn.clicked.connect(self._test_connection)
        btns.addWidget(self.test_btn)
        btns.addStretch(1)
        cancel_btn = QtWidgets.QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        self.save_btn = QtWidgets.QPushButton("Save & Go Online")
        self.save_btn.setDefault(True)
        self.save_btn.clicked.connect(self._save_and_connect)
        btns.addWidget(cancel_btn)
        btns.addWidget(self.save_btn)
        lay.addLayout(btns)

    def _test_connection(self) -> dict:
        res = cm.probe_catalog_url(self.catalog_edit.text().strip())
        if res["ok"]:
            self.status_lbl.setStyleSheet("padding: 8px 10px; border-radius: 8px; background: rgba(34,197,94,0.18); color: #16a34a; font-weight: 600;")
            self.status_lbl.setText(f"● {res['reason']}\n{res['url']}")
        else:
            self.status_lbl.setStyleSheet("padding: 8px 10px; border-radius: 8px; background: rgba(245,158,11,0.18); color: #b45309; font-weight: 600;")
            self.status_lbl.setText(f"● {res['reason']}\n{res['url']}")
        return res

    def _open_github_new(self) -> None:
        url = QtCore.QUrl("https://github.com/new?name=sketchmapper-community&visibility=public")
        QtGui.QDesktopServices.openUrl(url)

    def _build_starter(self) -> None:
        folder = QtWidgets.QFileDialog.getExistingDirectory(self, "Choose folder for starter online catalog")
        if not folder:
            return
        author = str(store.settings().value(cm.AUTHOR_KEY, "") or "PostTerra Team")
        raw_slug = self.catalog_edit.text().strip()
        slug = raw_slug if "/" in raw_slug and not raw_slug.startswith("http") else "Anthony03s/sketchmapper-community"
        res = cm.build_starter_catalog(folder, author=author, repo_slug=slug)
        self.status_lbl.setStyleSheet("padding: 8px 10px; border-radius: 8px; background: rgba(37,99,235,0.16); color: #1d4ed8; font-weight: 600;")
        self.status_lbl.setText(
            f"Built {res['count']} validated presets + index.json + publish_to_github.ps1 in:\n{res['folder']}"
        )

    def _save_and_connect(self) -> None:
        raw_cat = self.catalog_edit.text().strip()
        raw_relay = self.relay_edit.text().strip()
        box = store.settings()
        box.setValue(cm.CATALOG_KEY, raw_cat)
        box.setValue(cm.RELAY_KEY, raw_relay)
        if hasattr(self._win, "community"):
            self._win.community.set_endpoints(raw_cat, raw_relay)
        if hasattr(self._win, "refresh_community"):
            self._win.refresh_community(force=True)
        self.accept()
