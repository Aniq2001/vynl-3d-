"""Groups and components in the window (see groups.py for the model side).

- The naming boxes: Create Component (definition name, description, glue to, cut opening, always face camera,
  shadows face sun, component axes, advanced attributes, replace selection), the group name box and the
  "Name your model" box before a new empty model.
- Clicking anything in a group selects the whole group; double-click (or Enter) opens it for editing with the
  rest of the model faded; clicking empty space (or Edit > Close Group) closes it, and the other copies of a
  component follow the edit.
- Placing a copy of a component from the Components panel, glued to the face under the mouse.
- Copies set to always face the camera turn about their blue axis as the view moves.
"""
from __future__ import annotations

import math

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from .. import overlap
from ..groups import GLUE_CHOICES, GLUE_LABELS
from ..loose_faces import can_explode, whole_again

COMPONENT_TYPES = ("Undefined", "Part", "Assembly", "Product")
FADED_OPACITY = 0.18  # the rest of the model while a group is open
DOUBLE_CLICK_PX = 6


# =========================================================================== the naming boxes
class NameDialog(QtWidgets.QDialog):
    """A small box asking for a name (and maybe a description) before something is made."""

    def __init__(self, parent, title: str, heading: str, name: str = "", placeholder: str = "",
                 description: str | None = None, ok_text: str = "Create", note: str = ""):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setObjectName("NameDialog")
        self.setMinimumWidth(380)
        v = QtWidgets.QVBoxLayout(self)
        head = QtWidgets.QLabel(heading)
        head.setObjectName("DialogHeading")
        f = head.font()
        f.setPointSizeF(f.pointSizeF() + 2)
        f.setBold(True)
        head.setFont(f)
        v.addWidget(head)
        if note:
            n = QtWidgets.QLabel(note)
            n.setWordWrap(True)
            n.setProperty("muted", True)
            v.addWidget(n)
        form = QtWidgets.QFormLayout()
        self.name_edit = QtWidgets.QLineEdit(name)
        self.name_edit.setPlaceholderText(placeholder)
        self.name_edit.selectAll()
        form.addRow("Name", self.name_edit)
        self.desc_edit = None
        if description is not None:
            self.desc_edit = QtWidgets.QPlainTextEdit(description)
            self.desc_edit.setPlaceholderText("Optional")
            self.desc_edit.setFixedHeight(64)
            self.desc_edit.setTabChangesFocus(True)
            form.addRow("Description", self.desc_edit)
        v.addLayout(form)
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        self.ok_button = buttons.button(QtWidgets.QDialogButtonBox.Ok)
        self.ok_button.setText(ok_text)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        v.addWidget(buttons)
        self.name_edit.textChanged.connect(lambda t: self.ok_button.setEnabled(bool(t.strip())))
        self.ok_button.setEnabled(bool(name.strip()))

    def name(self) -> str:
        return self.name_edit.text().strip()

    def description(self) -> str:
        return self.desc_edit.toPlainText().strip() if self.desc_edit is not None else ""


class CreateComponentDialog(QtWidgets.QDialog):
    """The Create Component box: everything a component is made with, before it is made."""

    axesRequested = QtCore.Signal()  # "Set Component Axes": the window lets the user click the axes

    def __init__(self, parent, name: str, taken=(), glue: str = "none"):
        super().__init__(parent)
        self.setWindowTitle("Create Component")
        self.setObjectName("CreateComponentDialog")
        self.setMinimumWidth(420)
        self._taken = set(taken)
        self.axes = None  # 4x4 picked in the view, or None for the default axes
        v = QtWidgets.QVBoxLayout(self)

        general = QtWidgets.QGroupBox("General")
        f = QtWidgets.QFormLayout(general)
        self.name_edit = QtWidgets.QLineEdit(name)
        self.name_edit.selectAll()
        self.name_note = QtWidgets.QLabel()
        self.name_note.setProperty("muted", True)
        self.name_note.setWordWrap(True)
        self.desc_edit = QtWidgets.QPlainTextEdit()
        self.desc_edit.setPlaceholderText("What it is, for the Components list")
        self.desc_edit.setFixedHeight(60)
        self.desc_edit.setTabChangesFocus(True)
        f.addRow("Definition", self.name_edit)
        f.addRow("", self.name_note)
        f.addRow("Description", self.desc_edit)
        v.addWidget(general)

        align = QtWidgets.QGroupBox("Alignment")
        f = QtWidgets.QFormLayout(align)
        self.glue = QtWidgets.QComboBox()
        for key in GLUE_CHOICES:
            self.glue.addItem(GLUE_LABELS[key], key)
        self.glue.setCurrentIndex(max(0, GLUE_CHOICES.index(glue) if glue in GLUE_CHOICES else 0))
        self.glue.setToolTip("Which faces a copy sticks to when you place it: walls (vertical), floors and roofs "
                             "(horizontal), sloping roofs, any face, or none")
        self.axes_btn = QtWidgets.QPushButton("Set Component Axes")
        self.axes_btn.setToolTip("Click the origin, then a point along the red axis, in the 3D view")
        self.axes_btn.clicked.connect(self.axesRequested.emit)
        self.axes_label = QtWidgets.QLabel("Axes: lowest corner of the selection")
        self.axes_label.setProperty("muted", True)
        self.cut = QtWidgets.QCheckBox("Cut opening")
        self.cut.setToolTip("A copy glued to a wall or roof cuts a hole in it (windows, doors, skylights)")
        self.face_camera = QtWidgets.QCheckBox("Always face camera")
        self.face_camera.setToolTip("Copies turn about their blue axis to face you as the view moves (2D people, "
                                    "trees)")
        self.shadows_sun = QtWidgets.QCheckBox("Shadows face sun")
        self.shadows_sun.setChecked(True)
        self.shadows_sun.setToolTip("With Always face camera: the shadow is cast as if the copy faced the sun")
        f.addRow("Glue to", self.glue)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.axes_btn)
        row.addWidget(self.axes_label, 1)
        f.addRow(row)
        f.addRow(self.cut)
        f.addRow(self.face_camera)
        f.addRow(self.shadows_sun)
        v.addWidget(align)

        self.adv_toggle = QtWidgets.QToolButton(text="Advanced Attributes", checkable=True)
        self.adv_toggle.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.adv_toggle.setArrowType(Qt.RightArrow)
        self.adv = QtWidgets.QWidget()
        f = QtWidgets.QFormLayout(self.adv)
        f.setContentsMargins(8, 0, 0, 0)
        self.price = QtWidgets.QLineEdit(placeholderText="e.g. 120.00")
        self.size_attr = QtWidgets.QLineEdit(placeholderText="e.g. 1.2 x 0.1 x 2.1 m")
        self.url = QtWidgets.QLineEdit(placeholderText="https://")
        self.kind = QtWidgets.QComboBox()
        self.kind.addItems(COMPONENT_TYPES)
        f.addRow("Price", self.price)
        f.addRow("Size", self.size_attr)
        f.addRow("URL", self.url)
        f.addRow("Type", self.kind)
        self.adv.hide()
        self.adv_toggle.toggled.connect(self._show_advanced)
        v.addWidget(self.adv_toggle)
        v.addWidget(self.adv)

        self.replace = QtWidgets.QCheckBox("Replace selection with component")
        self.replace.setChecked(True)
        self.replace.setToolTip("Off: the selection stays as it is and the component only goes into the "
                                "Components list")
        v.addWidget(self.replace)
        buttons = QtWidgets.QDialogButtonBox()
        self.create_btn = buttons.addButton("Create", QtWidgets.QDialogButtonBox.AcceptRole)
        buttons.addButton("Cancel", QtWidgets.QDialogButtonBox.RejectRole)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        v.addWidget(buttons)

        self.name_edit.textChanged.connect(self._name_changed)
        self.glue.currentIndexChanged.connect(self._enable)
        self.face_camera.toggled.connect(self._enable)
        self._name_changed(name)
        self._enable()

    def _show_advanced(self, on):
        self.adv.setVisible(on)
        self.adv_toggle.setArrowType(Qt.DownArrow if on else Qt.RightArrow)
        self.adjustSize()

    def _name_changed(self, text):
        text = text.strip()
        self.create_btn.setEnabled(bool(text))
        self.name_note.setText(f"'{text}' is already in the model: the new one gets a number after it."
                               if text in self._taken else "")
        self.name_note.setVisible(text in self._taken)

    def _enable(self, *_):
        glue = self.glue.currentData()
        self.cut.setEnabled(glue != "none")
        if glue == "none":
            self.cut.setChecked(False)
        self.shadows_sun.setEnabled(self.face_camera.isChecked())

    def set_axes(self, matrix):
        self.axes = None if matrix is None else np.array(matrix, float)
        if self.axes is None:
            self.axes_label.setText("Axes: lowest corner of the selection")
        else:
            o, x = self.axes[:3, 3], self.axes[:3, 0]
            ang = math.degrees(math.atan2(x[1], x[0]))
            self.axes_label.setText(f"Axes: origin ({o[0]:.2f}, {o[1]:.2f}, {o[2]:.2f}), red at {ang:.0f}°")

    def values(self) -> dict:
        return {"name": self.name_edit.text().strip(), "description": self.desc_edit.toPlainText().strip(),
                "glue": self.glue.currentData(), "cut_opening": self.cut.isChecked() and self.cut.isEnabled(),
                "face_camera": self.face_camera.isChecked(), "shadows_face_sun": self.shadows_sun.isChecked(),
                "axes": self.axes, "replace_selection": self.replace.isChecked(),
                "attributes": {k: w.text().strip() for k, w in (("price", self.price), ("size", self.size_attr),
                                                                ("url", self.url))}
                | {"type": self.kind.currentText()}}


def _vtk_matrix(a):
    from .. import _vtk as vtk

    m = vtk.vtkMatrix4x4()
    for i in range(4):
        for j in range(4):
            m.SetElement(i, j, float(a[i][j]))
    return m


def _turn_about(origin, angle) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    a = np.eye(4)
    a[:2, :2] = [[c, -s], [s, c]]
    o = np.asarray(origin, float)[:2]
    a[:2, 3] = o - a[:2, :2] @ o
    return a


def facing_angle(matrix, toward) -> float:
    """How far (radians, about the vertical through the copy's origin) a copy must turn so its front (the -green
    side) faces the point or direction *toward* (seen from above)."""
    m = np.asarray(matrix, float)
    front = -m[:2, 1]
    want = np.asarray(toward, float)[:2]
    if np.linalg.norm(front) < 1e-9 or np.linalg.norm(want) < 1e-9:
        return 0.0
    return math.atan2(front[0] * want[1] - front[1] * want[0], float(front @ want))


# =========================================================================== the window part
class ComponentTools:
    """Mixed into MainWindow."""

    # ------------------------------------------------------------------ set-up
    def _components_state(self):
        if hasattr(self, "edit_path"):
            return
        self.edit_path: list = []  # open groups, outermost first
        self._known_items = (set(), set())
        self._last_click = None  # (time, x, y) for double clicks
        self._placing = None  # name of the component being placed
        self._axes_pick = None  # {"dialog", "points"} while Set Component Axes waits for clicks
        self._facecam = {}  # actor address -> group id, for copies that face the camera
        self._facecam_angles = {}
        self.hide_rest_of_model: bool = False
        self.hide_similar_components: bool = False

    def _init_components(self):
        self._components_state()
        self.make_group_act = QtGui.QAction("Make Group…", self, shortcut=QtGui.QKeySequence("Ctrl+G"),
                                            toolTip="Group the selection (asks for a name)")
        self.make_group_act.triggered.connect(lambda: self.make_group_dialog())
        self.make_component_act = QtGui.QAction("Make Component…", self, shortcut=QtGui.QKeySequence("G"),
                                                toolTip="Make a component from the selection (Create Component box)")
        self.make_component_act.triggered.connect(lambda: self.make_component_dialog())
        self.edit_group_act = QtGui.QAction("Edit Group / Component", self,
                                            toolTip="Open the selected group to change what is inside (or "
                                                    "double-click it)")
        self.edit_group_act.triggered.connect(lambda: self.open_selected_group())
        self.close_group_act = QtGui.QAction("Close Group / Component", self,
                                             toolTip="Stop editing inside the open group")
        self.close_group_act.triggered.connect(lambda: self.close_group())
        self.explode_act = QtGui.QAction("Explode", self, shortcut=QtGui.QKeySequence("Ctrl+Shift+G"),
                                         toolTip="Take the selected group or component apart, a building into "
                                                 "loose faces and edges, or an imported model into its parts")
        self.explode_act.triggered.connect(lambda: self.explode_selected())
        self.whole_act = QtGui.QAction("Make Whole", self,
                                       toolTip="An exploded building is one thing to click again (its shape stays)")
        self.whole_act.triggered.connect(lambda: self.make_whole_selected())
        self.merge_act = QtGui.QAction("Merge into one", self, shortcut=QtGui.QKeySequence("Ctrl+J"),
                                       toolTip="Merge the selected models, groups and components into one model "
                                               "(buildings among them go into one group with it)")
        self.merge_act.triggered.connect(lambda: self.merge_selected())
        self.make_unique_act = QtGui.QAction("Make Unique", self,
                                             toolTip="Give this copy of a component its own definition")
        self.make_unique_act.triggered.connect(lambda: self.make_unique_selected())
        self.lock_act = QtGui.QAction("Lock", self, toolTip="Lock or unlock the selected group")
        self.lock_act.triggered.connect(lambda: self.toggle_group_lock())
        self.select_instances_act = QtGui.QAction("Select Instances", self,
                                                  toolTip="Select every copy of this component")
        self.select_instances_act.triggered.connect(lambda: self.select_instances())
        edit = next((a.menu() for a in self.main_menu.actions()
                     if a.menu() is not None and a.text().replace("&", "") == "Edit"), None)
        if edit is not None:
            edit.addSeparator()
            for act in (self.make_group_act, self.make_component_act, self.edit_group_act, self.close_group_act,
                        self.explode_act, self.whole_act, self.merge_act, self.make_unique_act,
                        self.select_instances_act,
                        self.lock_act):
                edit.addAction(act)
        for act in (self.make_group_act, self.make_component_act, self.explode_act, self.merge_act):
            self.addAction(act)
        self.hide_rest_act = QtGui.QAction(
            "Hide Rest of Model", self, checkable=True, shortcut=QtGui.QKeySequence("Ctrl+Alt+H"),
            toolTip="Completely hide geometry outside the open group or component while editing (Ctrl+Alt+H)",
        )
        self.hide_rest_act.setChecked(bool(getattr(self, "hide_rest_of_model", False)))
        self.hide_rest_act.toggled.connect(lambda on: self.set_hide_rest_of_model(on))
        self.hide_similar_act = QtGui.QAction(
            "Hide Similar Components", self, checkable=True,
            toolTip="Completely hide other instances of the same component while editing inside one",
        )
        self.hide_similar_act.setChecked(bool(getattr(self, "hide_similar_components", False)))
        self.hide_similar_act.toggled.connect(lambda on: self.set_hide_similar_components(on))
        view = next((a.menu() for a in self.main_menu.actions()
                     if a.menu() is not None and a.text().replace("&", "") == "View"), None)
        if view is not None:
            comp_edit = next((a.menu() for a in view.actions()
                              if a.menu() is not None and a.text().replace("&", "") == "Component Edit"), None)
            if comp_edit is None:
                comp_edit = view.addMenu("Component Edit")
            comp_edit.addAction(self.hide_rest_act)
            comp_edit.addAction(self.hide_similar_act)
        for act in (self.hide_rest_act, self.hide_similar_act):
            self.addAction(act)
        self.plotter.renderer.AddObserver("StartEvent", self._turn_facecam)
        self.plotter.iren.add_observer("EndInteractionEvent", lambda *_: self._facecam_shadows())
        self._sync_group_actions()

    # ------------------------------------------------------------------ what is selected / open
    @property
    def edit_context(self):
        return self.edit_path[-1] if self.edit_path else None

    def _trim_context(self):
        """Drop open groups that no longer exist (after undo or a delete)."""
        keep = []
        for gid in self.edit_path:
            if self.project.group(gid) is None or (keep and self.project.group(gid).parent != keep[-1]):
                break
            keep.append(gid)
        if keep != self.edit_path:
            self.edit_path = keep

    def selected_group_ids(self) -> list:
        bids, mids = self._selection()
        return self.project.selected_groups(bids, mids, self.edit_context) if self.project.groups else []

    def _single_group(self):
        ids = self.selected_group_ids()
        return self.project.group(ids[0]) if len(ids) == 1 else None

    def _group_target(self, kind, iid):
        """What a click on the item selects: a group id, or None for the item itself. An item outside the open
        group closes it first (as clicking outside it does)."""
        prj = self.project
        if not prj.groups:
            return None
        while self.edit_path and not prj.is_inside(kind, iid, self.edit_context):
            self.close_group(select=False)
        return prj.pick_target(kind, iid, self.edit_context)

    def _hit_items(self, bid=None, mid=None) -> tuple:
        """([building ids], [model ids]) that a click on the item stands for: its whole group, or just it."""
        kind, iid = ("model", mid) if mid is not None else ("building", bid)
        gid = self._group_target(kind, iid) if iid is not None else None
        if gid is not None:
            b, m = self.project.group_items(gid)
            return sorted(b), sorted(m)
        return ([bid] if mid is None and bid is not None else []), ([mid] if mid is not None else [])

    def _loose(self, bid) -> bool:
        """Is the building directly in the open group (or loose when none is open), so its faces can be edited?"""
        prj = self.project
        if bid is None or not prj.groups:
            return True
        return prj.is_inside("building", bid, self.edit_context) and prj.pick_target(
            "building", bid, self.edit_context) is None

    def _editable(self, bid) -> bool:
        """Can the faces of this building be edited now (not shut inside a closed group)? Hints if not."""
        if bid is None or not self.project.groups:
            return True
        gid = self._group_target("building", bid)
        if gid is None:
            return True
        self._hint(f"That is inside {self.project.group_label(gid)}: double-click it to edit inside it")
        return False

    def select_group(self, gid, toggle=False):
        """Select everything in a group (Ctrl: add it to the selection, or take it out)."""
        bids, mids = self.project.group_items(gid)
        current_b, current_m = set(self._selected_building_ids()), set(self.selected_models)
        if toggle and bids <= current_b and mids <= current_m:
            want_b, want_m = current_b - bids, current_m - mids
        else:
            want_b, want_m = (current_b | bids, current_m | mids) if toggle else (bids, mids)
        self._set_selection(want_b, want_m)
        self.statusBar().showMessage(f"Selected {self.project.group_label(gid)} · double-click to edit inside it")

    def _set_selection(self, bids, mids):
        lst = self.bld_list
        lst.blockSignals(True)
        for i in range(lst.count()):
            item = lst.item(i)
            item.setSelected(item.data(Qt.UserRole) in bids)
        lst.blockSignals(False)
        self.selected_models = set(mids)
        self._building_selection_changed()
        self._model_selection_changed()
        self._select_tree_from_lists()
        self._update_edit_actions()

    def _is_double_click(self, x, y) -> bool:
        now = QtCore.QTime.currentTime().msecsSinceStartOfDay()
        last, self._last_click = self._last_click, (now, x, y)
        if last is None:
            return False
        t, px, py = last
        quick = 0 <= now - t <= QtWidgets.QApplication.doubleClickInterval()
        if quick and abs(px - x) + abs(py - y) <= DOUBLE_CLICK_PX:
            self._last_click = None
            return True
        return False

    def _group_click(self, hit, ctrl, x, y) -> bool | None:
        """The Select tool's click on a model: whole groups, double-click to open. None: not a group matter."""
        double = self._is_double_click(x, y)
        if hit is None:
            if double and self.edit_path:
                self.close_group()
                return True
            if self.edit_path and not ctrl:  # a click on empty space closes the open group
                self.close_group()
                return True
            return None
        kind, iid = ("model", hit["mid"]) if hit.get("mid") is not None else ("building", hit.get("bid"))
        if iid is None or not self.project.groups:
            return None
        gid = self._group_target(kind, iid)
        if gid is None:
            return None
        if double and not ctrl:
            self.open_group(gid)
            return True
        self.select_group(gid, toggle=ctrl)
        return True

    # ------------------------------------------------------------------ opening and closing groups
    def open_selected_group(self):
        g = self._single_group()
        if g is None:
            self._hint("Select one group or component first, then Edit it (or double-click it)")
            return False
        return self.open_group(g.id)

    def open_group(self, gid) -> bool:
        prj = self.project
        g = prj.group(gid)
        if g is None:
            return False
        if g.locked:
            self._hint(f"{prj.group_label(gid)} is locked: Edit › Lock unlocks it")
            return False
        self.edit_path = prj.group_chain(gid)[::-1]
        self._known_items = ({b.id for b in prj.buildings}, {m.id for m in prj.models})
        self._set_selection(set(), set())
        self._snap_cache = None
        self.render_model()
        self.render_stickers()
        self.render_outlines()
        self._sync_group_actions()
        what = "component" if g.is_component else "group"
        self._hint(f"Editing {prj.group_label(gid)} · what you draw goes into this {what} · click outside it "
                   "(or Edit › Close Group) when done")
        self._refresh_tray()
        return True

    def close_group(self, select=True) -> bool:
        if not self.edit_path:
            return False
        gid = self.edit_path[-1]
        self._sync_open_components()
        self.edit_path = self.edit_path[:-1]
        self._trim_context()
        self._after_model_change()
        if select and self.project.group(gid) is not None:
            self.select_group(gid)
        self._hint("Editing " + self.project.group_label(self.edit_context) if self.edit_path else "select")
        self._sync_group_actions()
        return True

    def close_all_groups(self):
        while self.edit_path:
            self.close_group(select=False)

    def _sync_open_components(self) -> bool:
        """The open component copies give their content to the other copies (innermost first)."""
        changed = False
        for gid in reversed(self.edit_path):
            changed = self.project.sync_definition(gid) or changed
        return changed

    def _components_after_change(self):
        """Called before every redraw after a change: new items join the open group, other copies follow."""
        prj = self.project
        self._trim_context()
        if self.edit_path:
            prj.adopt_items(self.edit_context, *self._known_items)
            self._sync_open_components()
            self._known_items = ({b.id for b in prj.buildings}, {m.id for m in prj.models})
        self._sync_group_actions()

    def outside_context(self) -> tuple:
        """(building ids, model ids) outside the open group: drawn faded and not clickable."""
        if not self.edit_path:
            return set(), set()
        inb, inm = self.project.group_items(self.edit_context)
        return ({b.id for b in self.project.buildings} - inb, {m.id for m in self.project.models} - inm)

    def similar_component_items(self) -> tuple:
        """(building ids, model ids) in OTHER instances of the open component definition (empty for plain groups)."""
        if not self.edit_path:
            return set(), set()
        prj = self.project
        edit_gid = self.edit_context
        g = prj.group(edit_gid)
        if g is None or not g.is_component:
            return set(), set()
        around = set(prj.group_chain(edit_gid))
        inside = {x.id for x in prj.subtree(edit_gid)}
        sb, sm = set(), set()
        for other in prj.instances(g.definition):
            if other.id in around or other.id in inside:
                continue
            ob, om = prj.group_items(other.id)
            sb |= ob
            sm |= om
        return sb, sm

    def edit_hidden_context(self) -> tuple:
        """(building ids, model ids) completely hidden during component/group edit isolation."""
        if not self.edit_path:
            return set(), set()
        hide_rest = bool(getattr(self, "hide_rest_of_model", False))
        hide_sim = bool(getattr(self, "hide_similar_components", False))
        if not hide_rest and not hide_sim:
            return set(), set()
        out_b, out_m = self.outside_context()
        sim_b, sim_m = self.similar_component_items()
        sim_b &= out_b
        sim_m &= out_m
        rest_b, rest_m = out_b - sim_b, out_m - sim_m
        hb = (rest_b if hide_rest else set()) | (sim_b if hide_sim else set())
        hm = (rest_m if hide_rest else set()) | (sim_m if hide_sim else set())
        return hb, hm

    def faded_context(self) -> tuple:
        """(building ids, model ids) outside the open group that remain visible as dimmed/faded actors."""
        out_b, out_m = self.outside_context()
        if not out_b and not out_m:
            return set(), set()
        hid_b, hid_m = self.edit_hidden_context()
        return out_b - hid_b, out_m - hid_m

    def set_hide_rest_of_model(self, on: bool) -> bool:
        """Toggle SketchUp's View › Component Edit › Hide Rest of Model."""
        on = bool(on)
        self.hide_rest_of_model = on
        act = getattr(self, "hide_rest_act", None)
        if act is not None and act.isChecked() != on:
            act.blockSignals(True)
            act.setChecked(on)
            act.blockSignals(False)
        self._snap_cache = None
        if self.edit_path:
            self.render_model()
            self.render_stickers()
            self.render_outlines()
        if hasattr(self, "statusBar"):
            self.statusBar().showMessage(
                "Hide Rest of Model: ON (only active group/component visible while editing)"
                if on else "Hide Rest of Model: OFF"
            )
        return on

    def set_hide_similar_components(self, on: bool) -> bool:
        """Toggle SketchUp's View › Component Edit › Hide Similar Components."""
        on = bool(on)
        self.hide_similar_components = on
        act = getattr(self, "hide_similar_act", None)
        if act is not None and act.isChecked() != on:
            act.blockSignals(True)
            act.setChecked(on)
            act.blockSignals(False)
        self._snap_cache = None
        if self.edit_path:
            self.render_model()
            self.render_stickers()
            self.render_outlines()
        if hasattr(self, "statusBar"):
            self.statusBar().showMessage(
                "Hide Similar Components: ON (other copies hidden while editing a component)"
                if on else "Hide Similar Components: OFF"
            )
        return on

    # ------------------------------------------------------------------ the naming boxes
    def make_group_dialog(self, name=None) -> bool:
        bids, mids = self._selection()
        if not bids and not mids:
            self._hint("Select what goes into the group first (Ctrl+click adds)")
            return False
        if name is None:
            dlg = NameDialog(self, "Make Group", "Name the group", self.project.next_group_name(), "Group name",
                             ok_text="Make Group")
            if dlg.exec() != QtWidgets.QDialog.Accepted:
                return False
            name = dlg.name()
        try:
            g = self.project.make_group(bids, mids, name, context=self.edit_context)
        except ValueError as e:
            self._hint(str(e))
            return False
        self._after_model_change()
        self.select_group(g.id)
        self.statusBar().showMessage(f"Made the group '{g.name}' (Ctrl+Z to undo)")
        return True

    def make_component_dialog(self, values=None) -> bool:
        bids, mids = self._selection()
        if not bids and not mids:
            self._hint("Select what the component is made of first (Ctrl+click adds)")
            return False
        if values is None:
            dlg = CreateComponentDialog(self, self.project.next_component_name(),
                                        [d.name for d in self.project.definitions])
            dlg.axesRequested.connect(lambda: self._start_axes_pick(dlg))
            dlg.finished.connect(lambda _r: self._end_axes_pick())
            if dlg.exec() != QtWidgets.QDialog.Accepted:
                return False
            values = dlg.values()
        values = dict(values)
        attributes = values.pop("attributes", None)
        try:
            d, g = self.project.make_component(bids, mids, context=self.edit_context, **values)
        except ValueError as e:
            self._hint(str(e))
            return False
        if attributes:
            d.attributes = dict(attributes)
        self._after_model_change()
        if g is not None:
            self.select_group(g.id)
        self.statusBar().showMessage(f"Made the component '{d.name}' (Ctrl+Z to undo)"
                                     if g is not None else f"'{d.name}' is in the Components list")
        self._refresh_tray()
        return True

    def new_model_dialog(self) -> bool:
        """Name the new model, then start an empty one (File › New). Work that isn't saved is asked about first."""
        if not self._may_close("a new model"):
            return False
        dlg = NameDialog(self, "New model", "Name your new model", "", "e.g. Shop house, Jalan Padungan",
                         description="", ok_text="Create model",
                         note="The name shows on the top bar, in Present mode and in Model Info.")
        if dlg.exec() != QtWidgets.QDialog.Accepted:
            return False
        self.new_scene()
        self.project.title = dlg.name()
        self.project.description = dlg.description()
        self.top_bar.set_file_name(self.project.display_title)
        self._refresh_tray()
        self.greet_new_design()  # Khubaib stands by the origin and says hi
        return True

    # ------------------------------------------------------------------ Set Component Axes
    def _start_axes_pick(self, dlg):
        self._axes_pick = {"dialog": dlg, "points": []}
        dlg.hide()
        self._hint("Set Component Axes: click the origin, then a point along the red axis (Esc cancels)")

    def _end_axes_pick(self):
        self._axes_pick = None

    def _axes_click(self, x, y) -> bool:
        pick = self._axes_pick
        hit = self._pick(x, y, self.model_actors)
        p = hit[2] if hit is not None else self._ground_point(x, y)
        if p is None:
            return False
        pick["points"].append(np.asarray(p, float))
        if len(pick["points"]) == 1:
            self._hint("Now click a point along the red axis")
            return True
        o, q = pick["points"]
        d = q[:2] - o[:2]
        if np.linalg.norm(d) < 1e-6:
            pick["points"].pop()
            self._hint("Click a point away from the origin, along the red axis")
            return True
        d /= np.linalg.norm(d)
        a = np.eye(4)
        a[:2, 0] = d
        a[:2, 1] = (-d[1], d[0])
        a[:3, 3] = o
        dlg = pick["dialog"]
        self._axes_pick = None
        dlg.set_axes(a)
        dlg.show()
        dlg.raise_()
        self._hint("Axes set")
        return True

    def _tool_chosen(self, mode):
        """A tool button or key. (Esc, which closes the open group or component when nothing is going on, is
        ui/navigation.py's escape_pressed.)"""
        if getattr(self, "_cut_key", None) and self._cut_key(mode):  # L / A while drawing a Cut curve (cuttools)
            return
        if self._poly_key(mode):  # A / L while drawing a Polygon: the next side curved or straight (sketchtools)
            return
        if self._face_line_key(mode):  # R while a Line is under way on a wall: a line round every wall (facetools)
            return
        self.set_mode(mode)

    # ------------------------------------------------------------------ typed commands
    def _cmd_group(self):
        yield from self._select_step("what goes into the group")
        self.make_group_dialog()

    def _cmd_component(self):
        yield from self._select_step("what the component is made of")
        self.make_component_dialog()

    def _cmd_explode(self):
        if not self.selected_group_ids() and not self._explodable_models() and not self._explodable_buildings():
            yield from self._select_step("groups, components, buildings or models")
        self.explode_selected()

    # ------------------------------------------------------------------ other commands
    def _explodable_models(self) -> list:
        """Selected models made of several parts that are loose where you are editing (not inside a selected
        group, which explodes as a whole)."""
        prj = self.project
        mids = self.selected_models
        if not mids:
            return []
        owners = prj._owner_maps()[1] if prj.groups else {}
        by_id = {m.id: m for m in prj.models}
        return [mid for mid in sorted(mids) if mid in by_id and owners.get(mid) == self.edit_context
                and sum(1 for p in by_id[mid].parts if len(p.faces)) > 1]

    def _loose_buildings(self, fits) -> list:
        """Selected buildings that *fits* and that are loose where you are editing (not inside a selected group)."""
        prj = self.project
        owners = prj._owner_maps()[0] if prj.groups else {}
        return [bid for bid in sorted(self._selection()[0]) if owners.get(bid) == self.edit_context
                and fits(prj.building(bid))]

    def _explodable_buildings(self) -> list:
        return self._loose_buildings(can_explode)

    def make_whole_selected(self) -> bool:
        """The selected exploded buildings are one thing to click again (one undo step)."""
        bids = self._loose_buildings(lambda b: b is not None and b.exploded)
        if not bids:
            self._hint("Select an exploded building to make it whole")
            return False
        try:
            whole_again(self.project, bids)
        except ValueError as e:
            self._hint(str(e))
            return False
        self._after_model_change()
        self._set_selection(set(bids), set())
        self.statusBar().showMessage("Whole again: a click takes all of it (Ctrl+Z to undo)")
        return True

    def explode_selected(self) -> bool:
        """Take the selected groups and components apart, the selected buildings into loose faces and edges, and the
        selected models into their parts."""
        prj = self.project
        ids = self.selected_group_ids()
        models = self._explodable_models()
        whole = self._explodable_buildings()
        if not ids and not models and not whole:
            self._hint("Select a group, a component, a building or a model made of several parts to explode")
            return False
        bids, mids, done, problem = [], [], [], None
        try:
            for gid in ids:
                b, m, _kids = prj.explode(gid)
                bids += b
                mids += m
                done.append("1 group")
            for mid in models:
                name = prj.model(mid).name
                parts = prj.explode_model(mid)
                mids += parts
                done.append(f"'{name}' into {len(parts)} models")
            if whole:
                prj.explode_buildings(whole)
                bids += whole
                n = len(whole)
                done.append(f"{n} building{'s' if n > 1 else ''}: a click takes one face or edge now, "
                            "the Eraser one edge")
        except ValueError as e:
            problem = str(e)
        if not done:
            self._hint(problem)
            return False
        self._after_model_change()
        self._set_selection(set(bids), set(mids))
        groups = sum(1 for d in done if d == "1 group")
        said = ([f"{groups} group(s)"] if groups else []) + [d for d in done if d != "1 group"]
        self.statusBar().showMessage("Exploded " + ", ".join(said) + " (Ctrl+Z to undo)")
        if problem:
            self._hint(problem)
        return True

    def _can_merge(self) -> bool:
        bids, mids = self._selection()
        return len(bids) + len(mids) >= 2

    def merge_selected(self) -> bool:
        """Merge the selection into one model (and one group when buildings are among it): Scene list right-click,
        Edit › Merge into one, Ctrl+J. One undo step."""
        bids, mids = self._selection()
        try:
            model, group = self.project.merge_items(bids, mids, context=self.edit_context)
        except ValueError as e:
            self._hint(str(e))
            if hasattr(self, "statusBar"):
                self.statusBar().showMessage(str(e))
            return False
        self.hidden_models -= set(mids)
        self._after_model_change()
        if group is not None:
            b, m = self.project.group_items(group.id)
            self._set_selection(set(b), set(m))
        elif model is not None:
            self._set_selection(set(), {model.id})
        what = " and ".join(f"{n:,} {w}{'' if n == 1 else 's'}" for n, w in ((len(mids), "model"),
                                                                          (len(bids), "building")) if n)
        into = (f"one group '{group.name}' (its models joined into one)" if model is not None and group is not None else
                f"one group '{group.name}'" if group is not None else f"one model '{model.name}'")
        self.statusBar().showMessage(f"Merged {what} into {into} (Ctrl+Z to undo)")
        return True

    def make_unique_selected(self) -> bool:
        g = self._single_group()
        if g is None or not g.is_component:
            self._hint("Select one copy of a component first")
            return False
        d = self.project.make_unique(g.id)
        self._after_model_change()
        self.select_group(g.id)
        self.statusBar().showMessage(f"This copy is now '{d.name}' (Ctrl+Z to undo)")
        self._refresh_tray()
        return True

    def toggle_group_lock(self) -> bool:
        ids = self.selected_group_ids()
        if not ids:
            self._hint("Select a group or component to lock")
            return False
        lock = not all(self.project.group(g).locked for g in ids)
        for gid in ids:
            self.project.set_group_locked(gid, lock)
        self._sync_group_actions()
        self.render_outlines()
        self.statusBar().showMessage(("Locked" if lock else "Unlocked") + " (Ctrl+Z to undo)")
        self._refresh_tray()
        return True

    def select_instances(self, name=None) -> bool:
        if name is None:
            g = self._single_group()
            if g is None or not g.is_component:
                self._hint("Select one copy of a component first")
                return False
            name = g.definition
        bids, mids = set(), set()
        for g in self.project.instances(name):
            b, m = self.project.group_items(g.id)
            bids |= b
            mids |= m
        self.close_all_groups()
        self._set_selection(bids, mids)
        self.statusBar().showMessage(f"{len(self.project.instances(name))} copies of '{name}' selected")
        return True

    def _sync_group_actions(self):
        if not hasattr(self, "make_group_act"):
            return
        has = self._has_selection()
        g = self._single_group()
        ids = self.selected_group_ids()
        self.make_group_act.setEnabled(has)
        self.make_component_act.setEnabled(has)
        self.edit_group_act.setEnabled(g is not None)
        self.close_group_act.setEnabled(bool(self.edit_path))
        self.explode_act.setEnabled(bool(ids) or bool(self._explodable_models()) or bool(self._explodable_buildings()))
        self.whole_act.setEnabled(bool(self._loose_buildings(lambda b: b is not None and b.exploded)))
        self.merge_act.setEnabled(self._can_merge())
        self.make_unique_act.setEnabled(g is not None and g.is_component
                                        and len(self.project.instances(g.definition)) > 1)
        self.select_instances_act.setEnabled(g is not None and g.is_component)
        self.lock_act.setEnabled(bool(ids))
        locked = bool(ids) and all(self.project.group(x).locked for x in ids)
        self.lock_act.setText("Unlock" if locked else "Lock")

    # ------------------------------------------------------------------ placing copies
    def start_placing(self, name) -> bool:
        if self.project.definition(name) is None:
            return False
        self.set_mode("select")
        self._placing = name
        d = self.project.definition(name)
        where = {"none": "anywhere", "any": "on any face", "horizontal": "on a floor, roof or the ground",
                 "vertical": "on a wall", "sloped": "on a sloping roof"}[d.glue]
        self._hint(f"Click {where} to place '{name}' · Esc stops")
        return True

    def _place_click(self, x, y) -> bool:
        name = self._placing
        d = self.project.definition(name)
        if d is None:
            self._placing = None
            return False
        hit = self._pick(x, y, self.model_actors)
        if hit is not None:
            point, normal = hit[2], hit[3]
            cam = np.array(self._renderer_at(x, y).GetActiveCamera().GetPosition())
            if np.dot(normal, cam - point) < 0:
                normal = -normal
        else:
            point = self._ground_point(x, y)
            normal = np.array([0.0, 0.0, 1.0])
            if point is None:
                return False
        before_b = {b.id for b in self.project.buildings}
        before_m = {m.id for m in self.project.models}
        try:
            matrix, axis = self.project.glue_matrix(name, point, normal)
            g = self.project.place_component(name, matrix, parent=self.edit_context, glue_axis=axis)
        except ValueError as e:
            self._hint(str(e))
            return False
        stack_note = ""
        if not d.cut_opening and d.glue not in ("vertical", "sloped"):
            new_b = [x.id for x in self.project.buildings if x.id not in before_b]
            new_m = [x.id for x in self.project.models if x.id not in before_m]
            hidden = self._overlap_hidden() if hasattr(self, "_overlap_hidden") else None
            ok, dz, ref = overlap.check_new_items(self.project, new_b, new_m, allow_stack=True, hidden=hidden)
            if not ok:
                if self.project.undo():
                    self.project._redo.pop()
                self._overlap_notify_blocked(ref)
                return False
            if abs(dz) > 1e-6 and ref is not None:
                stack_note = f"{overlap.stacked_msg(ref)} · "
        self._after_model_change()
        self.select_group(g.id)
        self.statusBar().showMessage(f"{stack_note}Placed a copy of '{name}' · click again for another, Esc to stop")
        return True

    # ------------------------------------------------------------------ always face the camera
    def facecam_groups(self) -> list:
        """Top-most copies whose component always faces the camera."""
        prj = self.project
        out = []
        for g in prj.groups:
            d = prj.definition(g.definition)
            if d is not None and d.face_camera:
                out.append(g)
        ids = {g.id for g in out}
        return [g for g in out if not (set(prj.group_chain(g.id)[1:]) & ids)]

    def _turn_facecam(self, *_):
        """Before each frame: turn the face-the-camera copies towards the main view's camera."""
        if not self._facecam:
            return
        cam = np.array(self.plotter.renderer.GetActiveCamera().GetPosition())
        for addr, (actor, gid) in list(self._facecam.items()):
            g = self.project.group(gid)
            if g is None:
                continue
            o = g.matrix[:3, 3]
            angle = facing_angle(g.matrix, cam - o)
            if abs(angle - self._facecam_angles.get(addr, 1e9)) < math.radians(0.5):
                continue
            self._facecam_angles[addr] = angle
            actor.SetUserMatrix(_vtk_matrix(_turn_about(o, angle)))

    def _facecam_split(self) -> list:
        """[(group, building ids, model ids)] for the copies that face the camera (drawn as their own actors)."""
        return [(g, *self.project.group_items(g.id)) for g in self.facecam_groups()]

    def _facecam_shadows(self):
        if not getattr(self, "_shadows_on", False):
            return
        for g in self.facecam_groups():
            d = self.project.definition(g.definition)
            if d is not None and not d.shadows_face_sun:
                self.render_shadows()
                return

    def facecam_shadow_angle(self, g, sun_vec) -> float:
        """How far a face-the-camera copy is turned for its shadow: towards the sun, or as it faces the camera."""
        d = self.project.definition(g.definition)
        o = g.matrix[:3, 3]
        if d is not None and d.shadows_face_sun:
            return facing_angle(g.matrix, np.asarray(sun_vec, float))
        cam = np.array(self.plotter.renderer.GetActiveCamera().GetPosition())
        return facing_angle(g.matrix, cam - o)

    # ------------------------------------------------------------------ marks in the view
    def render_group_marks(self, render=False):
        """A box round each selected group (blue) and round the open group (dashed grey look: thin and faint)."""
        p = self.plotter
        for name in ("group_highlight", "context_box"):
            p.remove_actor(name, render=False)
        if self.is_presenting or not self.project.groups:
            if render:
                p.render()
            return
        from .cadtools import _box_edges, _lines

        boxes = []
        for gid in self.selected_group_ids():
            b = self.project.group_bounds(gid)
            if b is not None:
                boxes += _box_edges(np.asarray(b[0]) - 0.08, np.asarray(b[1]) + 0.08)
        if boxes:
            p.add_mesh(_lines(boxes), color=self.view_style.highlight, line_width=3, pickable=False,
                       name="group_highlight", reset_camera=False, lighting=False)
        if self.edit_path:
            b = self.project.group_bounds(self.edit_context)
            if b is not None:
                p.add_mesh(_lines(_box_edges(np.asarray(b[0]) - 0.15, np.asarray(b[1]) + 0.15)), color="#8a8f98",
                           line_width=1, pickable=False, name="context_box", reset_camera=False, lighting=False,
                           opacity=0.8)
        if render:
            p.render()

    def _refresh_tray(self):
        tray = getattr(self, "tray", None)
        if tray is not None:
            tray.refresh()

    # ------------------------------------------------------------------ the scene tree
    def _nest_tree_groups(self, tree, expanded=()):
        """Put the building and model rows of the scene tree under rows for their groups (nested like the
        groups), group rows first."""
        prj = self.project
        if not prj.groups:
            return
        rows = {}
        for i in range(tree.topLevelItemCount()):
            it = tree.topLevelItem(i)
            key = self._tree_key(it)
            if key[0] in ("building", "roof", "model"):
                rows[key] = it
        made = {}
        hidden_b, hidden_m = self.hidden_ids, self.hidden_models
        sel_b, sel_m = set(self._selected_building_ids()), set(self.selected_models)
        sel_roof = self.selected_roof_building() if hasattr(self, "selected_roof_building") else None
        sel_roof_id = sel_roof.id if sel_roof is not None else None
        depth = {g.id: len(prj.group_chain(g.id)) for g in prj.groups}
        for g in sorted(prj.groups, key=lambda g: depth[g.id]):
            bids, mids = prj.group_items(g.id)
            label = prj.group_label(g.id)
            kind = "Component" if g.is_component else "Group"
            count = len(bids) + len(mids)
            gi = QtWidgets.QTreeWidgetItem([label, f"{kind} · {count} item{'s' if count != 1 else ''}"
                                                   + (" · locked" if g.locked else "")])
            gi.setData(0, Qt.UserRole, ("grp", g.id))
            gi.setFlags(gi.flags() | Qt.ItemIsEditable | Qt.ItemIsUserCheckable)
            shown = not (bids <= hidden_b and mids <= hidden_m) if (bids or mids) else True
            gi.setCheckState(0, Qt.Checked if shown else Qt.Unchecked)
            gi.setToolTip(0, f"{kind} · double-click to rename · untick to hide · right-click for more")
            bold = gi.font(0)
            bold.setBold(True)
            gi.setFont(0, bold)
            parent = made.get(g.parent)
            if parent is None:
                tree.insertTopLevelItem(sum(1 for x in made.values() if x.parent() is None), gi)
            else:
                parent.addChild(gi)
            made[g.id] = gi
            keys = []
            for i in g.buildings:
                keys.append(("building", i))
                if ("roof", i) in rows:
                    keys.append(("roof", i))
            keys += [("model", i) for i in g.models]
            for key in keys:
                it = rows.get(key)
                if it is None:
                    continue
                tree.takeTopLevelItem(tree.indexOfTopLevelItem(it))
                gi.addChild(it)
                if key[0] == "building":
                    it.setSelected(key[1] in sel_b and key[1] != sel_roof_id)
                elif key[0] == "roof":
                    it.setSelected(key[1] == sel_roof_id)
                else:
                    it.setSelected(key[1] in sel_m)
            gi.setExpanded(g.id in expanded or g.id in self.edit_path)
            gi.setSelected(bool(bids or mids) and bids <= sel_b and mids <= sel_m and sel_roof_id is None)

    def _tree_group_selected(self, gids) -> bool:
        """Group rows picked in the scene tree select everything in them."""
        if not gids:
            return False
        bids, mids = set(), set()
        for gid in gids:
            b, m = self.project.group_items(gid)
            bids |= b
            mids |= m
        self._set_selection(bids, mids)
        return True

    def _group_tree_changed(self, item, gid):
        g = self.project.group(gid)
        if g is None:
            return
        bids, mids = self.project.group_items(gid)
        visible = item.checkState(0) == Qt.Checked
        shown_now = not (bids <= self.hidden_ids and mids <= self.hidden_models)
        if visible != shown_now:
            if visible:
                self.hidden_ids -= bids
                self.hidden_models -= mids
            else:
                self.hidden_ids |= bids
                self.hidden_models |= mids
            self.render_model()
            self.render_stickers()
            self.render_outlines()
            self._tree_timer.start()
            return
        text = item.text(0).strip()
        if text and text != self.project.group_label(gid):
            if g.is_component and text.startswith("<") and text.endswith(">"):
                self.project.update_definition(g.definition, new_name=text[1:-1])
            else:
                self.project.rename_group(gid, text)
            self._tree_timer.start()
            self._refresh_tray()
            self.statusBar().showMessage("Renamed (Ctrl+Z to undo)")

    def _group_tree_menu(self, menu, gid):
        g = self.project.group(gid)
        if g is None:
            return
        menu.addAction("Zoom to", lambda: self.zoom_to_items(*self.project.group_items(gid)))
        menu.addAction("Select", lambda: self._tree_group_selected([gid]))
        menu.addAction("Edit inside", lambda: self.open_group(gid))
        menu.addAction("Rename", lambda: self._rename_group_box(gid))
        menu.addAction("Unlock" if g.locked else "Lock",
                       lambda: (self.project.set_group_locked(gid, not g.locked), self._tree_timer.start(),
                                self._refresh_tray()))
        if hasattr(self, "_map_round_photo_action"):  # a TIF laid with Location Lock: its map (ui/maplayer.py)
            self._map_round_photo_action(menu, sorted(self.project.group_items(gid)[1]))
        if g.is_component:
            menu.addAction("Select Instances", lambda: self.select_instances(g.definition))
            if len(self.project.instances(g.definition)) > 1:
                menu.addAction("Make Unique", lambda: (self._tree_group_selected([gid]), self.make_unique_selected()))
        menu.addSeparator()
        if len(self.project.group_items(gid)[1]) >= 2:
            menu.addAction("Merge into one model", lambda: (self._tree_group_selected([gid]), self.merge_selected()))
        menu.addAction("Explode", lambda: (self._tree_group_selected([gid]), self.explode_selected()))
        menu.addAction("Delete", lambda: self.delete_items(*[sorted(s) for s in self.project.group_items(gid)]))

    def _rename_group_box(self, gid) -> bool:
        g = self.project.group(gid)
        if g is None:
            return False
        if g.is_component:
            dlg = NameDialog(self, "Rename component", "Name this copy", g.name, "Copy name (optional)",
                             ok_text="Rename", note=f"A copy of '{g.definition}'. To rename the component itself, "
                                                    "use Entity Info or the Components panel.")
            dlg.ok_button.setEnabled(True)
            dlg.name_edit.textChanged.disconnect()
        else:
            dlg = NameDialog(self, "Rename group", "Name the group", g.name, "Group name", ok_text="Rename")
        if dlg.exec() != QtWidgets.QDialog.Accepted:
            return False
        self.project.rename_group(gid, dlg.name())
        self._tree_timer.start()
        self._refresh_tray()
        return True

    # ------------------------------------------------------------------ painting a whole group
    def _paint_group(self, bids, mids, hit) -> bool:
        mat = self._current_material()
        if mat is None:
            self.error("Choose a material first (Materials panel, or Stickers step › Surface material).")
            return False
        name, img = mat
        if bids:
            kind = self.project.surface_kind_at(hit.get("bid"), hit["pos"], hit["normal"])  # a spire is roof
            self.project.set_surface_texture(kind, img, self.t_w.value(), self.t_h.value(), name,
                                             building_ids=list(bids), clear_stickers=True)
        if mids:  # the models take the real picture on all their parts (design_materials.py)
            from ..design_materials import paint_models

            paint_models(self.project, sorted(mids), img, (self.t_w.value(), self.t_h.value()),
                         checkpoint=not bids)
        self._after_model_change()
        self.statusBar().showMessage(f"Painted the group with {name} (Ctrl+Z to undo)")
        return True
