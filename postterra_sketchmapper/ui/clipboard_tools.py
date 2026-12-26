"""Copy (Ctrl+C), Paste (Ctrl+V) and Duplicate (Ctrl+D) for buildings, 3D models, placed designs, groups & components.

Two layers:
1. **Pure clone engine** (`snapshot_selection`, `paste_snapshot`, `duplicate_items`, `default_offset`):
   Works headless on any `Project`. Deep-copies selected `Building`s (preserving solids, pitched roofs, per-building
   wall/roof/floor textures, colours, stickers, layers, and names) and `ModelObject`s (including placed Designs like
   A-Frame cabins, trusses, C-purlins, hollow steel, doors & windows), preserving group hierarchy and `ComponentDef`
   instancing while keeping `MeshPart` arrays shared so SketchMapper's speed instancing deduplicates GPU geometry.
   Every paste or duplicate runs under a single `prj.checkpoint()` undo step.

2. **`ClipboardTools` mixin** for `MainWindow` + `add_clipboard_menu_actions(menu, win)`:
   - `copy_selection()` (`Ctrl+C`): snapshots the current selection without hijacking focused text inputs.
   - `paste_selection(at_cursor=False)` (`Ctrl+V`): respects focused text inputs AND `paste_sticker()` when on the
     Stickers step with an image on the system clipboard; otherwise pastes `_scene_clipboard` with a clean incremental
     offset (or centred at the 3D cursor), selects the new items, and refreshes the view.
   - `duplicate_selection()` (`Ctrl+D`): duplicates the current selection beside itself in one step, selects the
     duplicates, and refreshes the view.
"""
from __future__ import annotations

import re
from dataclasses import replace

import numpy as np
from PySide6 import QtGui, QtWidgets

from .. import door_holes, opening_fit, overlap, soft_look
from ..project import (
    Layer,
    ModelObject,
    _transform_building,
    _transform_sticker_frame,
    _translation,
)

DEFAULT_PASTE_OFFSET = (0.5, 0.5, 0.0)
FALLBACK_DUPLICATE_OFFSET = (1.0, 0.0, 0.0)

TEXT_INPUT_TYPES = (
    QtWidgets.QLineEdit,
    QtWidgets.QTextEdit,
    QtWidgets.QPlainTextEdit,
    QtWidgets.QAbstractSpinBox,
)


# =========================================================================== pure clone engine (headless-safe)
def _items_bounds(buildings, models) -> tuple[np.ndarray, np.ndarray] | None:
    """Compute world (lo, hi) XYZ bounding box of snapshotted buildings and models."""
    lo_pts, hi_pts = [], []
    for b in buildings:
        x0, y0, x1, y1 = b.polygon.bounds
        z0 = float(b.base_z)
        z1 = float(b.top_z) if b.top_z is not None else float(b.roof_z)
        if b.solid is not None and len(b.solid.vertices):
            sv = np.asarray(b.solid.vertices, float)
            slo, shi = sv.min(axis=0), sv.max(axis=0)
            x0, y0, z0 = min(x0, float(slo[0])), min(y0, float(slo[1])), min(z0, float(slo[2]))
            x1, y1, z1 = max(x1, float(shi[0])), max(y1, float(shi[1])), max(z1, float(shi[2]))
        if getattr(b, "roof", None) is not None and len(b.roof.solid.vertices):
            rv = np.asarray(b.roof.solid.vertices, float)
            rlo, rhi = rv.min(axis=0), rv.max(axis=0)
            x0, y0, z0 = min(x0, float(rlo[0])), min(y0, float(rlo[1])), min(z0, float(rlo[2]))
            x1, y1, z1 = max(x1, float(rhi[0])), max(y1, float(rhi[1])), max(z1, float(rhi[2]))
        lo_pts.append([x0, y0, z0])
        hi_pts.append([x1, y1, z1])
    for m in models:
        mlo, mhi = m.bounds()
        lo_pts.append(mlo)
        hi_pts.append(mhi)
    if not lo_pts:
        return None
    return np.min(lo_pts, axis=0).astype(float), np.max(hi_pts, axis=0).astype(float)


def snapshot_count(snap: dict | None) -> int:
    """Number of buildings + models stored in a snapshot."""
    if not snap:
        return 0
    return len(snap.get("buildings", ())) + len(snap.get("models", ()))


def default_offset(snap: dict | None) -> tuple[float, float, float]:
    """Smart default (dx, dy, 0.0) offset so duplicates sit cleanly beside originals without stacking invisibly.

    - Thin planar elements aligned along X (e.g. an A-Frame truss, wide in X, thin in Y) step along +Y so bays line up.
    - Thin linear elements aligned along Y (e.g. a C-purlin or hollow steel beam) step along +X so parallel runs align.
    - Buildings, cabins and general 3D objects step along +X by their width plus a clean clearance gap.
    - Always keeps dz = 0.0 so Z elevation is preserved.
    """
    bounds = None if not snap else snap.get("bounds")
    if bounds is None and snap:
        bounds = _items_bounds(snap.get("buildings", ()), snap.get("models", ()))
    if bounds is None:
        return FALLBACK_DUPLICATE_OFFSET
    lo, hi = np.asarray(bounds[0], float), np.asarray(bounds[1], float)
    sx, sy = float(max(0.0, hi[0] - lo[0])), float(max(0.0, hi[1] - lo[1]))
    if sx < 1e-6 and sy < 1e-6:
        return FALLBACK_DUPLICATE_OFFSET
    # Thin planar frame oriented along X (like a structural truss): step cleanly along +Y
    if sx >= 0.5 and sy <= sx * 0.25:
        return (0.0, max(1.0, round(sy + 0.5, 2)), 0.0)
    # Thin linear member oriented along Y (like a C-purlin or RHS steel beam): step cleanly along +X
    if sy >= 0.5 and sx <= sy * 0.25:
        return (max(0.5, round(sx + 0.5, 2)), 0.0, 0.0)
    # General 3D object / building / multi-item cluster: place beside along +X with clear spacing
    gap = max(0.5, min(2.0, sx * 0.15))
    return (max(1.0, round(sx + gap, 2)), 0.0, 0.0)


def snapshot_selection(prj, bids, mids) -> dict:
    """Capture an independent snapshot of the selected buildings and models (with textures, stickers, layers, groups,
    and component definitions). Never mutates *prj*.

    Model `MeshPart` arrays are shared by reference (they are immutable local-space geometry), preserving SketchMapper's
    speed instancing (`id(p.vertices)`, `id(p.faces)`) when cloned back into the scene.
    """
    bid_set = {int(i) for i in (bids or ())} & {b.id for b in prj.buildings}
    picked = mid_set = {int(i) for i in (mids or ())} & {m.id for m in prj.models}
    if hasattr(prj, "_with_attached"):
        mid_set = prj._with_attached(bid_set, picked)

    if not bid_set and not mid_set:
        return {
            "buildings": [],
            "models": [],
            "stickers": [],
            "building_textures": {},
            "building_face_textures": {},
            "colors": dict(getattr(prj, "colors", {})),
            "layers": {},
            "attached": {},
            "groups": [],
            "definitions": {},
            "bounds": None,
            "center": None,
        }

    eye = np.eye(4)
    src_b = [_transform_building(b, eye) for b in prj.buildings if b.id in bid_set]
    src_m = [
        ModelObject(
            id=m.id,
            name=m.name,
            parts=list(m.parts),  # shared immutable local-space MeshPart refs for speed instancing
            matrix=np.array(m.matrix, float),
            layer=m.layer,
            source=m.source,
            color=None if m.color is None else tuple(m.color),
        )
        for m in prj.models
        if m.id in mid_set
    ]

    btex = {
        b.id: dict(prj.building_textures[b.id])
        for b in src_b
        if b.id in prj.building_textures
    }
    bftex = {
        b.id: dict(prj.building_face_textures[b.id])
        for b in src_b
        if b.id in getattr(prj, "building_face_textures", {})
    }

    stickers = [
        replace(
            st,
            center=np.array(st.center, float),
            normal=np.array(st.normal, float),
            decal=None,
        )
        for st in prj.stickers
        if (st.building_id is not None and st.building_id in bid_set)
        or (st.model_id is not None and st.model_id in mid_set)
    ]

    attached = {
        m.id: prj.attached[m.id]
        for m in src_m
        if prj.attached.get(m.id) in bid_set
    }

    used_layers = {b.layer for b in src_b} | {m.layer for m in src_m} | {g.tag for g in prj.groups if g.tag}
    layers = {
        lay.name: replace(lay)
        for lay in prj.layers
        if lay.name in used_layers
    }

    full_gids = prj.groups_within(bid_set, mid_set, picked) if getattr(prj, "groups", None) else []
    groups = [prj.group(gid).copy() for gid in full_gids]

    definitions = {}
    stack = [g.definition for g in groups if g.definition]
    while stack:
        dname = stack.pop()
        if dname in definitions:
            continue
        cdef = prj.definition(dname)
        if cdef is not None:
            definitions[dname] = replace(cdef, attributes=dict(cdef.attributes))
            for r in cdef.content.get("groups", []):
                if r.get("definition"):
                    stack.append(r["definition"])

    bounds = _items_bounds(src_b, src_m)
    center = None
    if bounds is not None:
        lo, hi = bounds
        center = np.array([(lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0, lo[2]], float)

    return {
        "buildings": src_b,
        "models": src_m,
        "stickers": stickers,
        "building_textures": btex,
        "building_face_textures": bftex,
        "colors": dict(getattr(prj, "colors", {})),
        "layers": layers,
        "attached": attached,
        "groups": groups,
        "definitions": definitions,
        "bounds": bounds,
        "center": center,
        "soft": soft_look.packed(prj, bid_set, mid_set),  # its own Soften / Smooth
    }


def _copy_model_name(prj, name: str) -> str:
    """Allocate a clean unique model name: consecutive copies of 'Truss' become 'Truss 2', 'Truss 3', 'Truss 4'."""
    raw = str(name).strip() or "Model"
    stem = re.sub(r"\s+\d+$", "", raw)
    if stem and stem != raw and any(m.name == stem for m in prj.models):
        return prj._unique_model_name(stem)
    return prj._unique_model_name(raw)


def paste_snapshot(
    prj,
    snap: dict | None,
    offset=(0.5, 0.5, 0.0),
    target_pos=None,
    *,
    parent_group: int | None = None,
    checkpoint: bool = True,
) -> tuple[list[int], list[int]]:
    """Clone all items from *snap* into *prj* under a single `prj.checkpoint()` undo step (none of its own with
    *checkpoint* False: the caller has made one, for several pastes undone together).

    - Shifts everything by *offset* `(dx, dy, dz)` (default `(0.5, 0.5, 0.0)`), OR if *target_pos* is given, places
      the selection centred in XY at `target_pos[:2]` (and with its lowest Z at `target_pos[2]` when a 3rd coordinate
      is provided and not `None`, preserving relative offsets & Z elevations of multi-item selections).
    - Allocates fresh building, model, and group IDs.
    - Restores missing layers and `ComponentDef`s, and reuses existing `ComponentDef`s so placed Designs keep sharing
      their component definition and GPU instancing geometry.
    - Returns `(new_bids, new_mids)`.
    """
    if not snap:
        return [], []
    src_b = snap.get("buildings") or []
    src_m = snap.get("models") or []
    if not src_b and not src_m:
        return [], []

    if target_pos is not None:
        bounds = snap.get("bounds")
        if bounds is None:
            bounds = _items_bounds(src_b, src_m)
        if bounds is not None:
            lo, hi = np.asarray(bounds[0], float), np.asarray(bounds[1], float)
            cx, cy, base_z = float((lo[0] + hi[0]) / 2.0), float((lo[1] + hi[1]) / 2.0), float(lo[2])
        else:
            cx = cy = base_z = 0.0
        tp = tuple(target_pos)
        dx = float(tp[0]) - cx
        dy = float(tp[1]) - cy
        dz = (float(tp[2]) - base_z) if (len(tp) >= 3 and tp[2] is not None) else 0.0
    else:
        off = tuple(offset)
        dx = float(off[0])
        dy = float(off[1])
        dz = float(off[2]) if len(off) >= 3 else 0.0

    a = _translation(dx, dy, dz)

    if checkpoint:
        prj.checkpoint()

    # Ensure every layer referenced by the snapshot exists in prj
    snap_layers = snap.get("layers") or {}
    for lay_name in {b.layer for b in src_b} | {m.layer for m in src_m} | {
            g.tag for g in (snap.get("groups") or ()) if getattr(g, "tag", "")}:
        if prj.layer(lay_name) is None:
            saved_lay = snap_layers.get(lay_name)
            color = tuple(saved_lay.color) if saved_lay is not None else prj._next_layer_color()
            prj.layers.append(Layer(lay_name, color))

    # Restore any missing ComponentDefs (reuse existing ones so instancing stays linked!)
    for dname, cdef in (snap.get("definitions") or {}).items():
        if prj.definition(dname) is None:
            prj.definitions.append(replace(cdef, attributes=dict(cdef.attributes)))

    next_b = max((b.id for b in prj.buildings), default=0) + 1
    next_m = prj._next_model_id()
    bmap: dict[int, int] = {}
    mmap: dict[int, int] = {}
    new_b: list[int] = []
    new_m: list[int] = []

    btex = snap.get("building_textures") or {}
    bftex = snap.get("building_face_textures") or {}
    for b in src_b:
        nb = replace(_transform_building(b, a), id=next_b)
        next_b += 1
        prj.buildings.append(nb)
        bmap[b.id] = nb.id
        new_b.append(nb.id)
        if b.id in btex:
            prj.building_textures[nb.id] = dict(btex[b.id])
        if b.id in bftex:
            prj.building_face_textures[nb.id] = dict(bftex[b.id])

    for m in src_m:
        nm = ModelObject(
            id=next_m,
            name=_copy_model_name(prj, m.name),
            parts=list(m.parts),  # shared immutable MeshPart refs for speed instancing
            matrix=a @ np.array(m.matrix, float),
            layer=m.layer,
            source=m.source,
            color=None if m.color is None else tuple(m.color),
        )
        next_m += 1
        prj.models.append(nm)
        mmap[m.id] = nm.id
        new_m.append(nm.id)

    soft_look.unpacked(prj, snap.get("soft") or {}, bmap, mmap)
    first_new_sticker = len(prj.stickers)
    for st in snap.get("stickers") or []:
        c, n = _transform_sticker_frame(a, st.center, st.normal)
        prj.stickers.append(
            replace(
                st,
                center=c,
                normal=n,
                building_id=bmap.get(st.building_id),
                model_id=mmap.get(st.model_id),
                decal=None,
            )
        )

    for old_m, old_b in (snap.get("attached") or {}).items():
        if old_m in mmap and old_b in bmap:
            prj.attached[mmap[old_m]] = bmap[old_b]

    # Clone groups (outer ones first) preserving hierarchy and ComponentDef instancing
    valid_parent = parent_group if (parent_group is not None and prj.group(parent_group) is not None) else None
    around_defs = prj._definitions_around(valid_parent) if valid_parent is not None else set()
    gmap: dict[int, int] = {}
    has_cutting = False
    for g in snap.get("groups") or []:
        ng = g.copy()
        ng.id = prj._next_group_id()
        ng.matrix = a @ np.array(g.matrix, float)
        if g.parent in gmap:
            ng.parent = gmap[g.parent]
        elif valid_parent is not None and ng.definition not in around_defs:
            ng.parent = valid_parent
        else:
            ng.parent = None
        ng.buildings = [bmap[i] for i in g.buildings if i in bmap]
        ng.models = [mmap[i] for i in g.models if i in mmap]
        if not ng.is_component and ng.name and re.match(r"^Group#\d+$", ng.name):
            if any(x.name == ng.name for x in prj.groups):
                ng.name = prj.next_group_name()
        prj.groups.append(ng)
        gmap[g.id] = ng.id
        if ng.definition:
            cdef = prj.definition(ng.definition)
            if cdef is not None and cdef.cut_opening:
                has_cutting = True
    door_holes.add(prj, gmap.values(), own=new_b)

    if new_b or (has_cutting and prj.building_mesh is not None):
        prj._rebuild()
    elif len(prj.stickers) > first_new_sticker:
        prj._refresh_stickers(only=set(range(first_new_sticker, len(prj.stickers))))

    return new_b, new_m


def duplicate_items(
    prj,
    bids,
    mids,
    offset=None,
    *,
    parent_group: int | None = None,
) -> tuple[list[int], list[int]]:
    """Duplicate selected buildings and/or models in one undo step with a smart default offset.

    When *offset* is `None`, computes a clean non-overlapping offset via `default_offset(snap)` while keeping Z
    elevation unchanged. Returns `(new_bids, new_mids)`.
    """
    snap = snapshot_selection(prj, bids, mids)
    if snapshot_count(snap) == 0:
        return [], []
    off = default_offset(snap) if offset is None else offset
    return paste_snapshot(prj, snap, offset=off, parent_group=parent_group)


# =========================================================================== Qt helpers & MainWindow mixin
def _text_input_focused() -> bool:
    """True when a text-entry widget currently owns keyboard focus (never hijack its Ctrl+C / Ctrl+V / Ctrl+D)."""
    app = QtWidgets.QApplication.instance()
    if app is None:
        return False
    return isinstance(app.focusWidget(), TEXT_INPUT_TYPES)


def _clipboard_has_image(win) -> bool:
    """True when the system clipboard (or the sticker PasteBox's mime source) currently holds an image."""
    from .paste_image import picture_from

    mime = None
    lp = getattr(win, "library_panel", None)
    box = getattr(lp, "paste_box", None) if lp is not None else None
    if box is not None and callable(getattr(box, "mime_source", None)):
        mime = box.mime_source()
    if mime is None:
        cb = QtWidgets.QApplication.clipboard()
        mime = cb.mimeData() if cb is not None else None
    if mime is None:
        return False
    return not isinstance(picture_from(mime), str)


def add_clipboard_menu_actions(menu: QtWidgets.QMenu, win, before=None) -> tuple:
    """Add Copy (Ctrl+C), Paste (Ctrl+V), and Duplicate (Ctrl+D) actions to *menu*.

    Reuses `win.copy_act`, `win.paste_act`, and `win.duplicate_act` (creating them once via
    `win._ensure_clipboard_actions()` if needed) so every keyboard shortcut exists once on `MainWindow`.
    When *before* is a QAction in *menu*, inserts the actions (with a trailing separator) right before it.
    """
    if hasattr(win, "_ensure_clipboard_actions"):
        win._ensure_clipboard_actions()
    copy_act = getattr(win, "copy_act", None)
    paste_act = getattr(win, "paste_act", None)
    dup_act = getattr(win, "duplicate_act", None)
    if copy_act is None:
        copy_act = QtGui.QAction("Copy", win, shortcut=QtGui.QKeySequence.Copy)
        copy_act.triggered.connect(lambda *_: win.copy_selection())
    if paste_act is None:
        paste_act = QtGui.QAction("Paste", win, shortcut=QtGui.QKeySequence.Paste)
        paste_act.triggered.connect(lambda *_: getattr(win, "paste_by_mouse", win.paste_selection)())
    if dup_act is None:
        dup_act = QtGui.QAction("Duplicate", win, shortcut=QtGui.QKeySequence("Ctrl+D"))
        dup_act.triggered.connect(lambda *_: win.duplicate_selection())

    actions = (copy_act, paste_act, dup_act)
    existing = set(menu.actions())
    if before is not None and before in existing:
        for act in actions:
            if act not in existing:
                menu.insertAction(before, act)
        menu.insertSeparator(before)
    else:
        for act in actions:
            if act not in existing:
                menu.addAction(act)
    return actions


class ClipboardTools:
    """MainWindow mixin adding Copy (Ctrl+C), Paste (Ctrl+V), and Duplicate (Ctrl+D) for scene items."""

    def _init_clipboard_tools(self):
        self._scene_clipboard: dict | None = None
        self._paste_count: int = 0
        self._ensure_clipboard_actions()
        # Wire Copy / Paste / Duplicate into ☰ Edit right before Delete
        if getattr(self, "main_menu", None) is not None:
            menus = {a.menu().title().replace("&", ""): a.menu()
                     for a in self.main_menu.actions() if a.menu()}
            edit = menus.get("Edit")
            if edit is not None:
                add_clipboard_menu_actions(edit, self, before=getattr(self, "delete_act", None))

    def _ensure_clipboard_actions(self):
        if getattr(self, "copy_act", None) is not None:
            return
        self.copy_act = QtGui.QAction(
            "Copy", self,
            shortcut=QtGui.QKeySequence.Copy,
            toolTip="Copy selected buildings, models, or groups (Ctrl+C)",
        )
        self.paste_act = QtGui.QAction(
            "Paste", self,
            shortcut=QtGui.QKeySequence.Paste,
            toolTip="Paste copied buildings, models, or groups — or a sticker picture on the Stickers step (Ctrl+V)",
        )
        self.duplicate_act = QtGui.QAction(
            "Duplicate", self,
            shortcut=QtGui.QKeySequence("Ctrl+D"),
            toolTip="Duplicate selected buildings, models, or groups in one step (Ctrl+D)",
        )
        self.copy_act.triggered.connect(lambda *_: self.copy_selection())
        self.paste_act.triggered.connect(lambda *_: getattr(self, "paste_by_mouse", self.paste_selection)())
        self.duplicate_act.triggered.connect(lambda *_: self.duplicate_selection())

        # Avoid Qt ambiguous-shortcut clash with paste_sticker_act on Ctrl+V; paste_selection() delegates to
        # paste_sticker() automatically when on the Stickers step with an image in the system clipboard.
        psa = getattr(self, "paste_sticker_act", None)
        if psa is not None:
            psa.setShortcut(QtGui.QKeySequence())

        for act in (self.copy_act, self.paste_act, self.duplicate_act):
            self.addAction(act)

    def has_clipboard(self) -> bool:
        """True when the scene clipboard holds at least one copied building or model."""
        return snapshot_count(getattr(self, "_scene_clipboard", None)) > 0

    def _clipboard_status(self, message: str):
        sb = self.statusBar() if hasattr(self, "statusBar") and callable(self.statusBar) else None
        if sb is not None:
            sb.showMessage(message)

    def _cursor_paste_point(self):
        """World (x, y) or (x, y, z) point under the 3D cursor for `paste_selection(at_cursor=True)`."""
        plotter = getattr(self, "plotter", None)
        iren = getattr(getattr(plotter, "iren", None), "interactor", None)
        if iren is None:
            return None
        x, y = iren.GetEventPosition()
        if hasattr(self, "_model_hit"):
            hit = self._model_hit(x, y)
            if hit is not None and hit.get("pos") is not None:
                n = np.asarray(hit.get("normal", (0.0, 0.0, 1.0)), float)
                if float(n[2]) > 0.5:
                    pos = np.asarray(hit["pos"], float)
                    return (float(pos[0]), float(pos[1]), float(pos[2]))
        if hasattr(self, "_ground_point"):
            p = self._ground_point(x, y)
            if p is not None:
                return (float(p[0]), float(p[1]))
        return None

    def copy_selection(self) -> bool:
        """Ctrl+C: copy selected buildings, models, placed designs, or groups to `_scene_clipboard`."""
        if getattr(self, "is_presenting", False) or _text_input_focused():
            return False
        bids, mids = self._selection()
        if not bids and not mids:
            self._clipboard_status("Select a building, model, or group to copy first")
            return False
        snap = snapshot_selection(self.project, bids, mids)
        n = snapshot_count(snap)
        if n == 0:
            self._clipboard_status("Select a building, model, or group to copy first")
            return False
        self._scene_clipboard = snap
        self._paste_count = 0
        noun = "item" if n == 1 else "items"
        self._clipboard_status(f"Copied {n} {noun} (Ctrl+V to paste)")
        return True

    def paste_selection(self, at_cursor: bool = False, target_pos=None) -> bool:
        """Ctrl+V: paste `_scene_clipboard` into the scene (or delegate to `paste_sticker()` on Stickers step)."""
        if getattr(self, "is_presenting", False) or _text_input_focused():
            return False

        # On the Stickers step (tab 2), respect image paste for stickers first
        tabs = getattr(self, "tabs", None)
        on_stickers = tabs is not None and tabs.currentIndex() == 2
        if on_stickers and hasattr(self, "paste_sticker"):
            if _clipboard_has_image(self) or not self.has_clipboard():
                return bool(self.paste_sticker())

        snap = getattr(self, "_scene_clipboard", None)
        if snapshot_count(snap) == 0:
            self._clipboard_status("Nothing to paste · select items and press Ctrl+C first")
            return False

        parent_gid = getattr(self, "edit_context", None)
        tp = target_pos if target_pos is not None else (self._cursor_paste_point() if at_cursor else None)
        hidden = self._overlap_hidden() if hasattr(self, "_overlap_hidden") else None
        stack_note = ""
        if tp is not None:
            new_b, new_m = paste_snapshot(self.project, snap, target_pos=tp, parent_group=parent_gid)
            if not new_b and not new_m:
                return False
            ok, dz, ref = overlap.check_new_items(self.project, new_b, new_m, allow_stack=True, hidden=hidden)
            if not ok:
                if self.project.undo():
                    self.project._redo.pop()
                self._clipboard_status(overlap.BLOCKED_MSG)
                return False
            if abs(dz) > 1e-6 and ref is not None:
                stack_note = f" · {overlap.stacked_msg(ref)}"
        else:
            step = default_offset(snap)
            count = getattr(self, "_paste_count", 0) + 1
            self._paste_count = count
            off = (step[0] * count, step[1] * count, step[2] * count)
            new_b, new_m = paste_snapshot(self.project, snap, offset=off, parent_group=parent_gid)
            if not new_b and not new_m:
                return False
            ok = self._copy_beside_on_wall(new_b, new_m, off, hidden) or overlap.check_new_items(
                self.project, new_b, new_m, allow_stack=False, hidden=hidden)[0]
            if not ok:
                cands, static = self._copy_colliders(new_b, new_m, hidden)
                delta = overlap.find_clear_paste_offset(cands, static, step, start_count=1)
                if delta is None:
                    if self.project.undo():
                        self.project._redo.pop()
                    self._clipboard_status(overlap.BLOCKED_MSG)
                    return False
                self.project.move_items(new_b, new_m, delta[0], delta[1], delta[2], checkpoint=False)

        self._after_model_change(select=list(new_b))
        self._set_selection(set(new_b), set(new_m))
        n = len(new_b) + len(new_m)
        noun = "item" if n == 1 else "items"
        self._clipboard_status(f"Pasted {n} {noun}{stack_note} · drag to move or Ctrl+D to duplicate again")
        return True

    def _copy_colliders(self, new_b, new_m, hidden) -> tuple:
        """(the overlap.Colliders of the copies, those of everything else)."""
        prj = self.project
        hb, hm = hidden if hidden is not None else (None, None)
        static = overlap.iter_colliders(prj, ignore_buildings=new_b, ignore_models=new_m,
                                        hidden_buildings=hb, hidden_models=hm)
        blds, models = (([get(i) for i in ids if get(i) is not None])
                        for get, ids in ((prj.building, new_b), (prj.model, new_m)))
        return overlap.mark_on_walls(prj, [overlap.collider_from_building(b) for b in blds] + [
            overlap.collider_from_model(m) for m in models if not overlap.is_ground_or_terrain_model(m)]), static

    def _copy_beside_on_wall(self, new_b, new_m, off, hidden) -> bool:
        """Copies of doors, windows, ... that were made *off* from the ones they are of: right beside those, on their
        wall. (A step north put the copy of a window in a south wall inside the house.) False for other things."""
        prj = self.project
        if not opening_fit.hung(prj, new_b, new_m):
            return False
        prj.move_items(new_b, new_m, *(-v for v in off), checkpoint=False)
        ways = opening_fit.beside(prj, new_b, new_m)
        cands, static = self._copy_colliders(new_b, new_m, hidden) if ways else ([], [])
        for v in ways:
            if overlap.first_overlap([overlap.shift_collider(c, *v) for c in cands], static) is None:
                prj.move_items(new_b, new_m, *v, checkpoint=False)
                return True
        prj.move_items(new_b, new_m, *off, checkpoint=False)
        return False

    def duplicate_selection(self) -> bool:
        """Ctrl+D: duplicate selected buildings, models, placed designs, or groups in one undo step."""
        if getattr(self, "is_presenting", False) or _text_input_focused():
            return False
        bids, mids = self._selection()
        if not bids and not mids:
            self._clipboard_status("Select a building, model, or group to duplicate first")
            return False
        parent_gid = getattr(self, "edit_context", None)
        snap = snapshot_selection(self.project, bids, mids)
        step = default_offset(snap)
        new_b, new_m = duplicate_items(self.project, bids, mids, parent_group=parent_gid)
        if not new_b and not new_m:
            return False
        hidden = self._overlap_hidden() if hasattr(self, "_overlap_hidden") else None
        ok = self._copy_beside_on_wall(new_b, new_m, step, hidden) or overlap.check_new_items(
            self.project, new_b, new_m, allow_stack=False, hidden=hidden)[0]
        if not ok:
            cands, static = self._copy_colliders(new_b, new_m, hidden)
            delta = overlap.find_clear_paste_offset(cands, static, step, start_count=1)
            if delta is None:
                if self.project.undo():
                    self.project._redo.pop()
                self._clipboard_status(overlap.BLOCKED_MSG)
                return False
            self.project.move_items(new_b, new_m, delta[0], delta[1], delta[2], checkpoint=False)

        self._after_model_change(select=list(new_b))
        self._set_selection(set(new_b), set(new_m))
        n = len(new_b) + len(new_m)
        noun = "item" if n == 1 else "items"
        self._clipboard_status(f"Duplicated {n} {noun} · drag to move, Ctrl+D again, or Ctrl+Z to undo")
        return True
