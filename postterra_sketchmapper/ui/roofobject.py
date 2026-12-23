"""A building's roof as an object of its own in the window (owner, 14 Dec: "make sure the roof can be edit
height/width and can be pull and push. dont make it stick with blocks unless user lock it with block"). A roof is free
unless locked to its walls (docs/superpowers/specs/2026-12-14-free-roof-design.md):

* the selected roof's labels (ui/roofsel.py) are typed into with a click, as a building's size labels
  (ui/sizeboxes.py asks _apply_roof_box): its height, width, length, pitch and eaves;
* Move, Rotate and Scale (a drag, Scale's grips), a Select drag and the arrow keys work on a selected free roof alone
  (_pose_for, _roof_item_drag, _grip_pose); a locked one takes its whole building, as before;
* Push/Pull on a free roof's face changes the roof, never its walls (_roof_push_marked, _roof_push_update);
* "Lock roof to walls": the right-click menu (_roof_lock_menu_item) and Entity Info (_fill_entity_roof,
  _entity_roof_lock_row).

The changes themselves are the project's (project.py, roof_alone.py)."""
from __future__ import annotations

import numpy as np
from PySide6 import QtWidgets

from .. import cad, roof_alone, roofs

LOCKED_WORDS = "Roof locked to its walls: it is fitted on them and follows them when they change"
FREE_WORDS = ("Roof free of its walls: it stays where it is when they change, and Move, Scale and Push/Pull work on "
              "it alone")


ROOF_FIRST = ("Push/Pull moves the walls · to push or pull the roof, click it with Select (Space) first, then press P")


def roof_face_is_solid_push(piece, f: int, copy: bool = False, custom_dir: bool = False) -> bool:
    """Whether Push/Pull on face *f* of a free roof *piece* must run ``Solid.push_pull`` directly on
    ``piece.solid`` instead of parametric ridge/side resizing (``roof_alone.pushed``).

    Returns True whenever the roof is hand-made (drawn shapes / lines / offsets / previous solid edits),
    when Ctrl-copy or a vertical/angled direction is active, when *f* has holes or lies inside a CutZone,
    or when ``piece.solid`` has a slope cut or extruded protrusion that a parametric rebuild would erase."""
    if piece is None:
        return False
    if copy or custom_dir or not piece.parametric:
        return True
    s = piece.solid
    if 0 <= int(f) < len(s.faces) and len(s.faces[int(f)]) > 1:
        return True
    zones = s.zones
    if zones:
        c = s.centroid(int(f))
        for z in zones:
            if z.holds(c):
                return True
            if abs(float(z.normal[2])) > roof_alone.UP or float(z.depth) > 0.0:
                return True
    return False


class RoofObject:
    # ------------------------------------------------------------------ the roof alone
    def _roof_alone(self):
        """The building whose free roof is selected on its own (Select: a click on the roof), or None."""
        get = getattr(self, "selected_roof_building", None)
        b = get() if get is not None else None
        return b if b is not None and not b.roof.spec.locked else None

    def _roof_pose_for(self, bids, mids):
        """Project.roof_pose of the free roof selected on its own when *bids* / *mids* are its building alone, else
        None."""
        b = self._roof_alone()
        if b is not None and [int(i) for i in bids] == [b.id] and not mids:
            return self.project.roof_pose(b.id)
        return None

    def _pose_for(self, bids, mids) -> dict:
        """The pose a Move of the selection starts from: the free roof alone while it is selected, else the selected
        buildings and models (Project.item_pose)."""
        roof = self._roof_pose_for(bids, mids)
        return roof if roof is not None else self.project.item_pose(list(bids), list(mids))

    def _roof_item_drag(self, hit) -> bool:
        """gui._begin_drag: Move, Rotate or Scale pressed on the building whose free roof is selected: the drag moves,
        turns or scales the roof alone (one undo step). False otherwise (a locked roof: the whole building)."""
        b = self._roof_alone()
        if b is None or hit.get("bid") != b.id or hit.get("mid") is not None:
            return False
        base = self.project.roof_pose(b.id)
        lo, hi = (np.asarray(v, float) for v in self.project._pose_bounds(base))
        ctr, pos = (lo[:2] + hi[:2]) / 2, np.asarray(hit["pos"], float)
        kind = {"movebld": "move", "rotatebld": "rotate", "scalebld": "scale"}[self.click_mode]
        if kind == "scale":  # SketchUp: a corner holds the opposite corner still, Ctrl the middle
            ctr = self._scale_origin(lo[:2], hi[:2], pos, ctr, base)
        self.project.checkpoint()
        self._drag = {"kind": kind, "ids": [b.id], "mids": [], "pos": pos, "origin": ctr, "copy": None,
                      "a0": float(np.arctan2(pos[1] - ctr[1], pos[0] - ctr[0])),
                      "axis": "z", "r0": max(0.1, float(np.hypot(pos[0] - ctr[0], pos[1] - ctr[1]))),
                      "base": base, "roof_alone": True}
        self._hint(f"The roof of building #{b.id} alone · type a value to make it exact")
        return True

    def _grip_target_roof(self):
        """Scale's grips (ui/scalegrips.py): ("roof", (id,), ()) while a free roof is selected on its own, else None."""
        b = self._roof_alone()
        return None if b is None else ("roof", (b.id,), ())

    def _grip_pose(self, target, holes: bool = True) -> dict:
        if target[0] == "roof":
            return self.project.roof_pose(target[1][0])
        return self.project.item_pose(list(target[1]), list(target[2]), holes)

    # ------------------------------------------------------------------ the selected roof's labels, typed
    def _apply_roof_box(self, box, bid: int, text: str) -> None:
        """ui/sizeboxes.py: a value typed into one of the selected roof's labels (raises ValueError to put right)."""
        prj = self.project
        if box.kind == "roof_pitch":
            prj.change_roof(bid, pitch=cad.parse_angle(text))
            return
        value = cad.parse_length(text)
        if box.kind in ("roof_eaves", "roof_parapet"):
            if value < 0:
                raise ValueError("The size can't be less than 0.")
            prj.change_roof(bid, **{"overhang" if box.kind == "roof_eaves" else "parapet": value})
            return
        if value <= 0:
            raise ValueError("The size must be more than 0.")
        what = {"roof_height": "height", "roof_width": "width", "roof_length": "length"}[box.kind]
        prj.set_roof_size(bid, **{what: value})

    # ------------------------------------------------------------------ Push/Pull on a free roof
    def _roof_push_marked(self, drag, b, hit):
        """facetools._begin_face_drag: classify a Push/Pull press on a roof piece's face.

        None (and a hint) while the roof is not selected: then Push/Pull is for the walls.

        * Unedited parametric free roof (normal drag): parametric ridge/side push (``roofpush``).
        * Edited / cut / extruded / hand-made roof face (or copy / vertical direction, or non-flush locked roof
          face): direct ``Solid.push_pull`` on ``b.roof.solid`` (``roof_solid``), never wiping out roof edits."""
        if drag is None or getattr(b, "roof", None) is None:
            return drag
        pos = np.asarray(hit["pos"], float)
        n = np.asarray(drag["normal"], float)
        rf = self.project._roof_face(b, pos, n)
        if rf is None:
            rf = self.project._roof_face(b, pos, np.asarray(hit["normal"], float))
        if rf is None:
            return drag
        if getattr(self, "selected_roof", None) != b.id:
            from ..project import _solid_of

            q = self.project._wall_point_below_roof_face(b, rf, pos) if self.project._flush(b.roof, rf) else None
            if q is not None and _solid_of(b).face_at(q, b.roof.solid.normal(rf)) is not None:
                return drag  # a gable's triangle: to the eye the wall under it, and pushed with it
            self._hint(ROOF_FIRST)
            self.statusBar().showMessage(ROOF_FIRST)
            return None
        if b.roof.spec.locked:
            if not self.project._flush(b.roof, rf):
                copy = bool(drag.get("pushcopy") or getattr(self, "_pushpull_copy", lambda: False)())
                if roofs.is_gable_edge(b.roof.solid, rf) and not roof_face_is_solid_push(b.roof, rf, copy=copy):
                    drag["roofpush"] = True  # the edge alone; the roof stays locked and made from its settings
                else:
                    drag["roof_solid"] = True
                drag["run"] = 1
            return drag
        copy = bool(drag.get("pushcopy") or getattr(self, "_pushpull_copy", lambda: False)())
        want_vert = bool(getattr(self, "_push_vertical", False)) and 0.15 < float(n[2]) < 0.999
        drag["roof_alone"] = True
        if roof_face_is_solid_push(b.roof, rf, copy=copy, custom_dir=want_vert):
            drag["roof_solid"] = True
            drag["run"] = 1
            return drag
        drag["roofpush"] = True
        drag["run"] = 1
        if float(n[2]) > roof_alone.UP:  # the top: its height, measured straight up
            drag["dir"] = np.array([0.0, 0.0, 1.0])
        return drag

    def _select_drawn_roof(self, b, faces_before: dict) -> None:
        """After a shape was drawn or cut on building *b*: on its roof, the roof is selected, so Push/Pull (P) can take
        the shape straight away. *faces_before*: {building id: how many faces its roof had}."""
        if b is None or b.roof is None or not hasattr(self, "select_roof"):
            return
        if len(b.roof.solid.faces) != faces_before.get(b.id, len(b.roof.solid.faces)):
            self.select_roof(b.id)

    def _roof_push_words(self, d, t, exactly="") -> str:
        b = self.project.building(d["ids"][0])
        n = np.asarray(d["normal"], float)
        if n[2] > roof_alone.UP:
            if b is not None and b.roof is not None and b.roof.parametric and b.roof.spec.kind == "flat":
                return f"Roof {'thicker' if t >= 0 else 'thinner'} by {exactly}{abs(t):.2f} m"
            return f"Roof {'raised' if t >= 0 else 'lowered'} {exactly}{abs(t):.2f} m at its ridge"
        if n[2] < -roof_alone.UP:
            return f"Roof's underside {'pulled out' if t >= 0 else 'pushed in'} {exactly}{abs(t):.2f} m"
        if b is not None and b.roof is not None:
            f = self.project._roof_face(b, np.asarray(d["pos"], float), n)
            if f is not None and roofs.is_gable_edge(b.roof.solid, f):
                return f"Roof's edge {'pulled out' if t >= 0 else 'pushed in'} {exactly}{abs(t):.2f} m"
        return f"Roof's side {'pulled out' if t >= 0 else 'pushed in'} {exactly}{abs(t):.2f} m"

    def _roof_push_preserves_cuts(self, d, nb) -> bool:
        """True when parametric roof push *nb* did not silently drop any user-made cuts on ``b.roof.solid``."""
        bid = d["ids"][0]
        b0 = d["base"]["buildings"].get(bid) if d.get("base") else self.project.building(bid)
        if b0 is None or b0.roof is None:
            return True
        before = len(b0.roof.solid.zones or ())
        if not before:
            return True
        after = len(nb.roof.solid.zones or ()) if nb.roof is not None else 0
        return after >= before

    def _roof_push_update(self, d, t) -> str:
        """facetools._face_drag_update: draw the roof pushed *t* (the project changes at the release)."""
        from ..outlines import extrude_buildings

        if d.get("pushcopy") or d.get("push_dir") is not None:
            d["roofpush"] = False
            d["roof_solid"] = True
            return self._roof_solid_push_update(d, t)
        bid = d["ids"][0]
        try:
            nb = self.project.roof_pushed(bid, d["pos"], d["normal"], t, base=d["base"])
        except ValueError as e:
            return str(e)
        if not self._roof_push_preserves_cuts(d, nb):
            d["roofpush"] = False
            d["roof_solid"] = True
            d["dir"] = np.asarray(d["normal"], float)
            return self._roof_solid_push_update(d, t)
        d["t"] = t
        if t:
            d["sign"] = 1.0 if t > 0 else -1.0  # a typed distance goes the way it was dragged
        bm = extrude_buildings([nb])
        self._live_show(nb.id, bm.vertices, bm.faces, bm.kinds, solid=roofs.whole(nb))
        return self._roof_push_words(d, t) + " · its walls stay · type a distance to make it exact"

    # ------------------------------------------------------------------ the lock
    def set_roof_lock(self, bid: int, locked: bool) -> bool:
        """Lock building *bid*'s roof to its walls or free it (one undo step); the roof stays selected."""
        roof_selected = getattr(self, "selected_roof", None) == bid
        try:
            self.project.set_roof_locked(bid, locked)
        except ValueError as e:
            self.statusBar().showMessage(str(e))
            return False
        self._after_model_change(select=[bid])
        if roof_selected:
            self.selected_roof = bid
            self.render_outlines()
            if hasattr(self, "_select_tree_from_lists"):
                self._select_tree_from_lists()
            if hasattr(self, "_refresh_sections"):
                self._refresh_sections()
            if hasattr(self, "_outliner_follow"):
                self._outliner_follow()
            if hasattr(self, "_refresh_tray"):
                self._refresh_tray()
        words = LOCKED_WORDS if locked else FREE_WORDS
        self._hint(words + " (Ctrl+Z to undo)")
        self.statusBar().showMessage(words)
        return True

    def _roof_lock_menu_item(self, menu, b) -> None:
        """The right-click menu on a roof (ui/sketchup_extras.py): "Lock roof to walls", ticked while it is."""
        act = menu.addAction("Lock roof to walls")
        act.setCheckable(True)
        act.setChecked(bool(b.roof.spec.locked))
        act.setToolTip("Locked, the roof is fitted on its walls and follows them; free, it stays where it is and can "
                       "be moved, sized and pushed or pulled on its own")
        act.triggered.connect(lambda _on=False, bid=b.id, now=bool(b.roof.spec.locked):
                              self.set_roof_lock(bid, not now))

    def _lock_box(self, b, text: str) -> QtWidgets.QCheckBox:
        check = QtWidgets.QCheckBox(text)
        check.setChecked(bool(b.roof.spec.locked))
        check.setToolTip("Locked: fitted on its walls and following them. Free: it stays where it is when they change")
        check.clicked.connect(lambda on, bid=b.id: self.set_roof_lock(bid, bool(on)))
        return check

    def _fill_entity_roof(self, title, form, box) -> bool:
        """Entity Info for a roof selected on its own (ui/tray.py asks here); False when none is."""
        get = getattr(self, "selected_roof_building", None)
        b = get() if get is not None else None
        if b is None:
            return False
        r = b.roof
        size = roof_alone.size_of(r)
        title.setText("Roof")
        form.addRow("Type", QtWidgets.QLabel(f"{roofs.LABELS.get(r.spec.kind, r.spec.kind)} roof"))
        form.addRow("On", QtWidgets.QLabel(getattr(b, "name", "") or f"Building #{b.id}"))
        form.addRow("Width × length", QtWidgets.QLabel(f"{size['width']:.2f} × {size['length']:.2f} m"))
        form.addRow("Height", QtWidgets.QLabel(f"{size['height']:.2f} m"))
        form.addRow("", self._lock_box(b, "Locked to walls"))
        note = QtWidgets.QLabel((LOCKED_WORDS if r.spec.locked else FREE_WORDS) + ". Click a size on the roof to "
                                "type it.")
        note.setWordWrap(True)
        note.setProperty("muted", True)
        box.addWidget(note)
        return True

    def _entity_roof_lock_row(self, form, b) -> None:
        """Entity Info for a building with a roof piece: its roof's lock (ui/tray.py)."""
        form.addRow("", self._lock_box(b, "Roof locked to walls"))
