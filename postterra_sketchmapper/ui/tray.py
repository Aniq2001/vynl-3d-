"""The panel tray down the right edge: one icon per panel, the open panel in a dock beside it.

Entity Info, Outliner, Components, Instructor, 3D Warehouse, Materials, Styles, Tags, Shadows, Fog, Scenes, Display,
Soften / Smooth and Model Info. Most panels are new views of things the app already does (the Paint tool's
materials, layers, the sun, saved views, face styles); they are refreshed when the selection, the tool or the
project changes (TrayPanels.refresh is cheap when nothing changed).

The 3D Warehouse panel (ui/warehousetools.py) searches ready-made models with pictures: free Poly Haven models,
My warehouse, files downloaded from SketchUp's 3D Warehouse in the browser, the Model library folder and the
Designs; a click places one."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from .. import cad, units
from ..groups import GLUE_CHOICES, GLUE_LABELS
from . import motion, store
from .designs_panel import DesignsPanel
from .floatpanel import FloatPanel
from .shapes import ShapesPanel
from .. import group_tags
from .sizes_editor import sizes_editor_for
from .escalator_anim_tools import escalator_anim_widget_for
from .toolrail import RailBar, ToolRail

USER_MATERIAL_ROLE = Qt.UserRole + 11  # key (str) of a copied user-folder material item in mat_list

PANELS = (  # key, title, icon (icons/<name>.svg; panel-*: tools/draw_tool_icons.py), tooltip
    ("entity", "Entity Info", "panel-entity", "What is selected: name, tag, size, group and component settings"),
    ("outliner", "Outliner", "panel-outliner", "Tree of every group, component, building and model"),
    ("shapes", "Shapes", "shapes", "Ready building shapes to drop in: circle, oval, L, U, star and more"),
    ("designs", "Designs", "panel-designs", "Ready buildings, stairs, lifts, pillars, doors, windows, balconies, roofs, "
                                     "wall designs and outdoor things"),
    ("components", "Components", "panel-components", "The components in this model: place copies, edit how they glue"),
    ("stickers", "Stickers in scene", "sticker", "Every sticker placed in the model: click one to select it and see "
                                                 "it, rename it or delete it"),
    ("instructor", "Instructor", "panel-instructor", "How to use the tool you have now"),
    ("library", "3D Warehouse", "panel-library", "Ready-made models to search and place: free models, My "
                                                      "warehouse, SketchUp's 3D Warehouse downloads, designs"),
    ("materials", "Materials", "panel-materials", "Pick a material, then click faces with the Paint tool"),
    ("styles", "Styles", "panel-styles", "Face style, edges, background"),
    ("tags", "Tags", "tag", "Tags (layers): show, hide, lock and colour groups of things"),
    ("storeys", "Levels / Storeys", "floorplan", "Multi-storey floors and levels: active drawing height, visibility, "
                                                 "solo, floor slabs and duplicate level up"),
    ("shadows", "Shadows", "panel-shadows", "Sun and shadows for a place, day and time"),
    ("fog", "Fog", "panel-fog", "Atmospheric distance fog for the 3D view"),
    ("scenes", "Scenes", "panel-scenes", "Saved views: add, update, rename, go to"),
    ("display", "Display", "panel-display", "What the 3D view shows: axes, ground, edges, section, points"),
    ("soften", "Soften / Smooth", "panel-soften", "Hide fold edges and shade curved surfaces smoothly"),
    ("modelinfo", "Model Info", "panel-modelinfo", "Name, description, location, units and statistics"),
)

INSTRUCTOR = {  # tool -> (what it does, steps, keys)
    "select": ("Select things to work on.",
               ["Click a building, model or group to select it.",
                "Click a sticker to select it: drag it to move it along the walls, pull a corner grip to resize it "
                "(Shift stretches it), a side grip to stretch it one way.",
                "Ctrl+click adds, Shift+click adds or takes out, Ctrl+Shift+click takes out.",
                "Double-click a group or component (or press Enter) to edit inside it.",
                "Click empty space to close the group you are editing."],
               ["Ctrl: add / remove", "Enter: edit the selected group", "Delete: erase the selection",
                "G: Make Component", "Ctrl+G: Make Group"]),
    "rect": ("Draw a rectangle: flat on the ground, or on a face.",
             ["Click the first corner on the ground (or on a face).", "Click the opposite corner, or type the size "
              "like 8,6 and press Enter.", "Push/Pull (P) pulls it up into a block."],
             ["Esc: cancel", "Type numbers: exact size", "Right, Left or Up arrow first: a flat face on that plane"]),
    "poly": ("Draw a flat shape with straight or curved sides.",
             ["Click each corner on the ground.", "Press A and the next side is curved: it carries on smoothly from "
              "the side before. L makes the sides straight again.",
              "Click the first corner again, or press Enter, to finish.", "Push/Pull (P) pulls it up into a block."],
             ["A: curved sides", "L: straight sides", "Enter: finish", "Esc: cancel"]),
    "curve": ("Bend a wall into a curve.",
              ["Press on a wall (or near the edge of a roof) and drag out or in.",
               "Release, then type the exact bulge if you like, e.g. 2 or -1.5."],
              ["Snap (F9) rounds the bulge", "After a bend: 5r = radius 5 m, 12s = 12 pieces",
               "The building keeps its colours and textures", "Ctrl+Z: undo"]),
    "shape": ("Place a ready shape.", ["Pick a shape in the Shapes panel (set its Size, Turn and Height there).",
                                       "Click the ground where it goes, or drag the tile onto the 3D view."],
              ["Ctrl+click: place more", "Esc: cancel"]),
    "design": ("Place a design from the library.",
               ["Pick a kind and a design in the Designs panel, and set its sizes there.",
                "Ready buildings: click the ground where the middle of the front wall goes.",
                "Stairs, escalators, lifts, pillars, outdoor things: click the ground or a floor.",
                "Doors, windows: click a wall. The opening is pushed into the wall and the frame put in.",
                "Balconies, canopies, awnings: click a wall where they hang.",
                "Roofs, wall designs: click a building."],
               ["Ctrl+click: place more", "Esc: cancel", "Ctrl+Z: take it back"]),
    "ornament": ("Place an ornament traced from a photo.",
                 ["Pick a photo (☰ Tools › Ornament from a photo…): it is traced and cleaned up by itself.",
                  "Push into a wall: click a wall. Its outline is pushed in and the piece put in.",
                  "Hang on a wall: click a wall. Stand on the ground: click the ground or a floor."],
                 ["Ctrl+click: place more copies", "Esc: cancel", "Ctrl+Z: take it back"]),
    "warehouse": ("Place a model from the 3D Warehouse.",
                  ["A box shows where it goes: click the ground, a floor or a flat roof.",
                   "It comes in as a component: copies share it, and Entity Info shows where it came from."],
                  ["Ctrl+click: place more copies", "Esc: cancel", "Ctrl+Z: take it back"]),
    "circle": ("Draw a round building.", ["Click the centre.", "Click or type the radius."],
               ["24s: 24 sides (right after a circle: it is made again)", "Esc: cancel"]),
    "freehand": ("Draw a freehand shape on the ground or on a face.",
                 ["Press and drag along the ground or a wall/roof face to sketch a freehand curve.",
                  "Release to simplify and close the shape (or click points and press Enter)."],
                 ["Type a tolerance (e.g. 0.15) to adjust smoothing", "Esc: cancel", "Ctrl+Z: undo"]),
    "arc_center": ("Draw an arc from its centre point.",
                   ["Click the centre point on the ground or on a face.",
                    "Click the start point (or type the radius and press Enter).",
                    "Move round and click the end point, or type an angle like 90 or -45."],
                   ["Type 24s for 24 arc segments", "Type a radius or sweep angle in degrees",
                    "Enter: finish", "Esc: cancel"]),
    "pie": ("Draw a closed pie / wedge sector from its centre.",
            ["Click the centre point on the ground or on a face.",
             "Click the start point (or type the radius and press Enter).",
             "Move round and click the end point (or type an angle like 90 or 270) to close the wedge."],
            ["Type 24s for 24 arc segments", "Type a radius or sweep angle in degrees",
             "Esc: cancel", "Ctrl+Z: undo"]),
    "line": ("Split a face with a line.", ["Click an edge of a face (clicks inside bend the line).",
                                           "Click another edge: the face is split.",
                                           "Then Push/Pull the new part in or out, or Move it."],
             ["Type a length: the next point that far, the way the mouse points",
              "R on a wall: a line round every wall", "On the ground, hold Alt: keep the side on its axis",
              "Esc: cancel"]),
    "offset": ("Copy a face's outline inside or round it.",
               ["Click a face (or a 3D line).", "Move inwards or outwards and click, or type a distance."],
               ["Double-click: the last distance again", "Esc: cancel"]),
    "pushpull": ("Push or pull a face to change the shape.",
                 ["Press on a roof, wall or face and drag, or click it, move and click again.", "Release, then type an exact distance if you like."],
                 ["Type a number after dragging: exact distance",
                  "Ctrl (hold, or tap first): a new part, a line where the face was"]),
    "movebld": ("Move the selection (or what you press on).",
                ["Press on a building, model or group and drag, or click it, move and click again.",
                 "An edge or a corner of a building moves on its own.", "Type an exact distance after the drag."],
                ["Snap (F9) rounds the distance", "Ctrl: move copies until Ctrl again, then 5x or /5 for more",
                 "Hold Shift: keep it on the axis it is going along", "Arrows: lock red / green / blue"]),
    "rotatebld": ("Turn the selection about its middle.", ["Press on it and drag around the middle.",
                  "Or click the centre (a corner, or beside it), then the start, then the end."],
                  ["15° steps while snapping is on", "Ctrl: turn copies until Ctrl again", "Type 30 or a slope like 3:12",
                   "Right / Left arrow: tilt models round red / green", "Press a dimension, guide, the selected "
                   "sticker or the section edge: turn just that"]),
    "scalebld": ("Resize the selection.", ["Drag away from or towards the middle.", "Or type a factor like 2."],
                 ["Type a length like 10m: the side you pulled becomes that long", "Ctrl: about the middle"]),
    "eraser": ("Erase edges, lines and labels.", ["Click an edge, a line, a sticker or a label.",
                                                 "Or drag over them."],
               ["Only the line goes: the block stays, and two blocks that meet flush there become one",
                "An edge of a model or group erases all of it; the middle of a face erases nothing",
                "Ctrl: soften a line", "Alt: show it again", "Shift: hide",
                "Ctrl+Z: undo"]),
    "tape": ("Measure distances.", ["Click the first point.", "Click the second point: the distance shows."],
             []),
    "text": ("Add a leader-arrow text callout or note.",
             ["Click a face (auto area), edge (auto length) or corner (auto 3D coords).",
              "Click where to place the label (or press Enter for default offset), or click empty space for a note."],
             ["Enter: place at default offset", "Esc: cancel", "Entity Info / right-click: Edit Text"]),
    "section": ("Cut the model open with named section planes and live 3D poche cut fill.",
                ["Click a wall or roof to add a named section plane and drag to position it.",
                 "Manage multiple section planes, Reverse Cut, Align View, and Section Fill in the Display panel "
                 "or by right-clicking a section plane."],
                ["Display panel: Active / Visible / Reverse / Align View / Fill color"]),
    "paint": ("Paint faces with a material.", ["Pick a material in the Materials panel.",
                                               "Click a wall or roof: that building's walls or roof take it.",
                                               "Click a group: the whole group takes it.",
                                               "Satellite photo / Street map: a roof takes the map's picture of "
                                               "its place (the design must be on the map)."],
              ["Alt+click: take the material of what you click (Sample Paint)",
               "Roofs from the map (Materials panel): every roof at once"]),
    "place": ("Place a sticker on a wall or roof.",
              ["Pick a sticker in the library.", "Click where it goes; each click places one more.",
               "Press Done (or Esc) when they are all on: click any sticker then to select it again."],
              ["Esc / Done: stop placing", "Stickers in scene: every sticker placed"]),
    "move": ("Move a sticker.", ["Drag a sticker along the walls.", "Or click where the selected sticker goes."],
             []),
    "orbit": ("Orbit round the model.", ["Press where you want to turn about and drag.",
                                         "Shift+drag slides (pans) the view instead."],
              ["Hold Alt: turn freely (the horizon may tilt)", "Middle button: orbit in any tool",
               "Wheel: zoom at the mouse", "Space: Select"]),
    "pan": ("Slide the view.", ["Drag: what you press on follows the mouse."],
            ["Right button or Shift+middle: pan in any tool", "Space: Select"]),
    "zoom": ("Zoom in and out.", ["Press on what you want to get close to.", "Drag up to zoom in, down to zoom out."],
             ["Shift+drag: field of view", "Type 35: field of view 35°", "Wheel: zoom at the mouse, no limit",
              "Shift+Z: Zoom Extents", "Space: Select"]),
    "zoomwin": ("Zoom to a box.", ["Drag a box round what you want to see.", "It fills the view when you let go."],
                ["Shift+Z: Zoom Extents", "Space: Select"]),
}


def _row(*widgets) -> QtWidgets.QHBoxLayout:
    h = QtWidgets.QHBoxLayout()
    for w in widgets:
        h.addWidget(w)
    return h


def _clear(layout):
    while layout.count():
        item = layout.takeAt(0)
        w = item.widget()
        if w is not None:
            w.hide()
            w.setParent(None)
            w.deleteLater()
        elif item.layout() is not None:
            _clear(item.layout())


def _mirror_check(box: QtWidgets.QCheckBox, source):
    """Keep a check box in step with an existing checkable QAction or QCheckBox (both ways)."""
    checked = source.isChecked()
    box.setChecked(checked)
    box.toggled.connect(lambda on: source.setChecked(on) if source.isChecked() != on else None)
    source.toggled.connect(lambda on: box.setChecked(on) if box.isChecked() != on else None)
    return box


class TrayPanels:
    """Mixed into MainWindow."""

    # ------------------------------------------------------------------ the tray and its dock
    def _init_tray(self):
        self._tray_sig = {}
        self.soften_angle = 20.0
        self.smooth_normals = False
        self.tray_actions = {}
        self._scene_return = False  # Scene was showing when a tray panel took its place: closing the panel brings it back
        # Scene is the first icon: it shares the right-hand column with the panels below it (one at a time)
        self.scene_act = QtGui.QAction("Scene", self, checkable=True, checked=True,
                                       toolTip="Scene: everything in the model, and the settings of what is selected")
        self.scene_act.setProperty("tablerIcon", "panel-scene")
        self.scene_act.triggered.connect(self._scene_icon_clicked)
        group = QtGui.QActionGroup(self)
        group.setExclusionPolicy(QtGui.QActionGroup.ExclusionPolicy.ExclusiveOptional)
        for key, title, icon, tip in PANELS:
            act = QtGui.QAction(title, self, checkable=True, toolTip=f"{title}: {tip}")
            act.setProperty("tablerIcon", icon)
            act.toggled.connect(lambda on, k=key: self._tray_toggled(k, on))
            group.addAction(act)
            self.tray_actions[key] = act
        # Levels / Storeys opens from the Window menu: one icon more and Fit, Show and the view picker lose the tool row
        self.tray_rail = ToolRail([self.scene_act, None] + [self.tray_actions[k] for k, *_ in PANELS if k != "storeys"])
        self.tray_rail.setObjectName("TrayRail")
        # it never stretches sideways: lying on the top it sits straight after the tools, not across the window
        self.tray_rail.setSizePolicy(QtWidgets.QSizePolicy.Maximum, QtWidgets.QSizePolicy.Preferred)
        # movable like the tool bar: drag its grip to any edge or float it; right-click or View › Panel icons
        tb = RailBar("Panel icons", self.tray_rail, self, name="TrayHolder", what="panel icons")
        self.addToolBar(Qt.RightToolBarArea, tb)
        tb.set_place("right")
        tb.placeWanted.connect(self.place_tray)
        tb.topLevelChanged.connect(lambda *_: QtCore.QTimer.singleShot(0, self, self._tray_moved))
        tb.orientationChanged.connect(lambda *_: QtCore.QTimer.singleShot(0, self, self._tray_moved))
        self.tray_bar = tb

        self.tray_stack = QtWidgets.QStackedWidget()
        self.tray_pages = {}
        builders = {"entity": self._tray_entity, "outliner": self._tray_outliner,
                    "shapes": self._tray_shapes, "designs": self._tray_designs,
                    "components": self._tray_components, "stickers": self._tray_stickers,  # ui/stickertools.py
                    "instructor": self._tray_instructor, "library": self._tray_library,
                    "materials": self._tray_materials, "styles": self._tray_styles, "tags": self._tray_tags,
                    "storeys": self._tray_storeys,
                    "shadows": self._tray_shadows, "fog": self._tray_fog, "scenes": self._tray_scenes,
                    "display": self._tray_display, "soften": self._tray_soften, "modelinfo": self._tray_modelinfo}
        for key, title, _icon, _tip in PANELS:
            inner = QtWidgets.QWidget()
            inner.setObjectName("TrayPage")
            lay = QtWidgets.QVBoxLayout(inner)
            lay.setContentsMargins(10, 8, 10, 10)
            lay.setSpacing(7)
            builders[key](lay)
            lay.addStretch(1)
            scroll = QtWidgets.QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
            scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
            scroll.verticalScrollBar().setSingleStep(16)
            scroll.setWidget(inner)
            self.tray_stack.addWidget(scroll)
            self.tray_pages[key] = scroll
        # a card of liquid glass over the 3D view, in the Scene's place (see ui/floatpanel.py)
        dock = FloatPanel("Panels", self.plotter.interactor.parentWidget(), "right", "tray")
        dock.setWidget(self.tray_stack)
        dock.setMinimumWidth(220)
        dock.visibilityChanged.connect(self._tray_dock_visible)
        self.tray_dock = dock
        self.scene_dock.visibilityChanged.connect(self._scene_visibility)
        self.scene_act.setChecked(self.scene_dock.isVisibleTo(self))
        self.tray = self  # refresh() is called through self.tray
        self._tray_timer = QtCore.QTimer(self, interval=250, timeout=self.refresh)
        self._tray_timer.start()
        view = next((a.menu() for a in self.main_menu.actions()
                     if a.menu() is not None and a.text().replace("&", "") == "View"), None)
        if view is not None:
            trays = view.addMenu("Panel tray")
            for key, title, _icon, _tip in PANELS:
                trays.addAction(title, lambda k=key: self.open_panel(k))
        self.retint_tray()

    def retint_tray(self):
        from . import theme as th

        pal = th.palette(self.theme_name)
        self.tray_rail.retint(pal["text"], pal["accent_text"])
        if getattr(self, "shapes_panel", None) is not None:
            self.shapes_panel.retint(pal["accent_soft"], pal["accent"])

    def open_panel(self, key, toggle=False):
        """Show one panel of the tray (toggle: a second call closes it)."""
        act = self.tray_actions[key]
        if toggle and act.isChecked():
            act.setChecked(False)
            return
        if act.isChecked():
            self._tray_toggled(key, True)
        else:
            act.setChecked(True)

    def _tray_toggled(self, key, on):
        if on and self._dt_takes_panel(key):  # the Default Tray shows it: its section opens (ui/default_tray.py)
            return
        if on:
            title = dict((k, t) for k, t, *_ in PANELS)[key]
            page = self.tray_pages[key]
            was_visible = self.tray_dock.isVisibleTo(self)
            prev = self.tray_stack.currentWidget()
            self.tray_stack.setCurrentWidget(page)
            self.tray_dock.setWindowTitle(title)
            if not was_visible:
                # the panel takes the Scene's place in the column (never a second column beside it: that left the
                # 3D view a narrow strip) and keeps the column's width
                width = getattr(self, "_panel_widths", {}).get("right", 256)
                if self.scene_dock.isVisibleTo(self) and self._same_column(self.scene_dock, self.tray_dock):
                    width = self.scene_dock.wanted_width()
                    self._scene_return = True
                    self.scene_dock.hide()
                self.tray_dock.set_width(max(width, self._tray_page_need(key)))
                self.tray_dock.show()
            elif self.tray_dock.wanted_width() < self._tray_page_need(key):
                self.tray_dock.set_width(self._tray_page_need(key))  # a wider page
            self._tray_sig.pop(key, None)
            self.refresh()
            if (not was_visible or prev is not page) and page.widget() is not None and page.isVisible():
                motion.reveal_panel(page.widget(), ms=190, rise=5)
        elif not any(a.isChecked() for a in self.tray_actions.values()):
            self.tray_dock.hide()

    def _tray_dock_visible(self, visible):
        if self.is_presenting:  # Present hides the card for a while: the panel stays chosen
            return
        if not visible and not self.tray_dock.isVisibleTo(self):
            for act in self.tray_actions.values():
                if act.isChecked():
                    act.blockSignals(True)
                    act.setChecked(False)
                    act.blockSignals(False)
            self._restore_scene()

    # ------------------------------------------------------------------ Scene and the tray share one column
    def _tray_page_need(self, key) -> int:
        """How wide the column must be for this page to fit (its pages never scroll sideways)."""
        page = self.tray_pages[key]
        return page.widget().minimumSizeHint().width() + page.verticalScrollBar().sizeHint().width() + 22

    def _same_column(self, a, b) -> bool:
        return a.side == b.side

    def _restore_scene(self):
        """A tray panel that had taken the Scene's place was closed: the Scene comes back, as wide as the panel was."""
        if not self._scene_return:
            return
        self._scene_return = False
        self.scene_dock.set_width(self.tray_dock.wanted_width())
        self.scene_dock.show()

    def _scene_icon_clicked(self, checked):
        """The Scene icon: show the Scene (in place of an open tray panel), or fold it away."""
        if checked:
            key = self.current_panel()
            if key is not None and self._same_column(self.scene_dock, self.tray_dock):
                self._scene_return = True  # closing the panel brings the Scene back in its place
                self.tray_actions[key].setChecked(False)
            if not self.scene_dock.isVisibleTo(self):
                self.scene_dock.show()
        else:
            self._scene_return = False
            self.scene_dock.hide()
        self.scene_act.setChecked(self.scene_dock.isVisibleTo(self))

    def _scene_visibility(self, *_):
        """The Scene icon follows the Scene panel (its ×, ☰ View › Panels, Present). Scene and a tray panel never
        show side by side in one column: the Scene coming back closes the panel."""
        shown = self.scene_dock.isVisibleTo(self)
        self.scene_act.setChecked(shown)
        if shown and self.tray_dock.isVisibleTo(self) and self._same_column(self.scene_dock, self.tray_dock):
            self._scene_return = False
            key = self.current_panel()
            if key is not None:
                self.tray_actions[key].setChecked(False)
            else:
                self.tray_dock.hide()

    def current_panel(self):
        return next((k for k, a in self.tray_actions.items() if a.isChecked()), None)

    def refresh(self):
        """Fill in the open panel again if what it shows has changed."""
        key = self.current_panel()
        if key is None or not self.tray_dock.isVisibleTo(self):
            return
        fill = getattr(self, f"_fill_{key}", None)
        if fill is None:
            return
        sig = self._panel_signature(key)
        if self._tray_sig.get(key) == sig:
            return
        self._tray_sig[key] = sig
        fill()

    def _panel_signature(self, key):
        prj = self.project
        base = (id(prj), len(prj._undo), len(prj._redo))
        sel = (tuple(sorted(self._selected_building_ids())), tuple(sorted(self.selected_models)),
               tuple(self.edit_path))
        if key == "entity":
            label = getattr(self, "selected_label_now", lambda: None)()  # a picked label (ui/labelpick.py)
            measures = tuple(getattr(self, "selected_measurements_now", lambda: ())())
            gl, gp = getattr(self, "selected_guides_now", lambda: ((), ()))()
            return base + sel + (tuple(sorted(self.hidden_ids)), tuple(sorted(self.hidden_models)),
                                 tuple(sorted(getattr(self, "hidden_roof_ids", ()))), label,
                                 measures, (tuple(gl), tuple(gp)),
                                 getattr(self, "selected_roof", None), getattr(prj, "display_unit", "m"),
                                 getattr(prj, "active_storey_id", None))  # a roof selected on its own (roofsel.py)
        if key == "outliner":
            return base + sel + (
                tuple(sorted(getattr(self, "hidden_ids", ()))),
                tuple(sorted(getattr(self, "hidden_buildings", ()))),
                tuple(sorted(getattr(self, "hidden_models", ()))),
                tuple(sorted(getattr(self, "hidden_roof_ids", ()))),
                getattr(self, "selected_roof", None),
                tuple((g.id, g.name, g.definition, g.parent, g.locked,
                       tuple(g.buildings), tuple(g.models)) for g in prj.groups),
                tuple((b.id, b.name, getattr(b, "locked", False),
                       getattr(b, "roof", None) is not None,
                       bool(b.roof.spec.locked) if getattr(b, "roof", None) is not None else False)
                      for b in prj.buildings),
                tuple((m.id, m.name, getattr(m, "locked", False)) for m in prj.models),
            )
        if key == "fog":
            return base + (repr(getattr(self, "_fog_state", None)), repr(getattr(prj, "fog", None)))
        if key == "components":
            return base + sel + (tuple(d.name for d in prj.definitions),)
        if key == "stickers":  # every placed sticker (ui/stickertools.py)
            return self._stickers_signature()
        if key == "instructor":
            return (self.click_mode, self._placing)
        if key == "designs":  # it edits the placed design that is selected (ui/design_edit.py)
            return base + sel + (self.click_mode,)
        if key == "tags":
            return base + tuple((lay.name, lay.visible, lay.locked, lay.color) for lay in prj.layers) + (
                prj.current_layer,)
        if key == "storeys":
            return base + (
                getattr(prj, "display_unit", "m"),
                getattr(prj, "active_storey_id", None),
                tuple((s.id, s.name, s.elevation, s.height, s.visible, s.locked)
                      for s in getattr(prj, "storeys", ())),
                len(prj.buildings),
                len(getattr(prj, "rooms", ())),
            )
        if key == "scenes":
            anim_sig = tuple(sorted(getattr(prj, "animation_settings", {}).items()))
            return base + (getattr(self, "_current_scene", None), anim_sig) + tuple(
                (
                    s.get("id", ""),
                    s["name"],
                    bool(s.get("include_in_animation", True)),
                    bool(s.get("include_camera", True)),
                    bool(s.get("include_hidden", True)),
                    bool(s.get("include_tags", True)),
                    bool(s.get("include_section", True)),
                    bool(s.get("include_style", True)),
                    bool(s.get("include_shadows", True)),
                    bool(s.get("include_axes", True)),
                )
                for s in prj.scenes
            )
        if key == "display":
            return base + (
                tuple((sp["id"], sp["name"], sp["symbol"], sp["active"], sp["visible"])
                      for sp in getattr(prj, "section_planes", ())),
                bool(getattr(prj, "section_fill_enabled", True)),
                str(getattr(prj, "section_fill_color", "#262b33")),
                getattr(self, "_selected_section_id", None),
            )
        if key == "modelinfo":
            return base + (prj.title, prj.description, len(prj.buildings), len(prj.models), len(prj.groups),
                           str(prj.location.to_dict()), getattr(prj, "display_unit", "m"),
                           len(getattr(prj, "storeys", ())))
        if key == "library":
            return (str(self._library_dir()),)
        if key == "styles":
            return (self.face_style, self.theme_name)
        if key == "materials":
            return base + sel + (len(getattr(prj, "pbr_overrides", {})), repr(getattr(prj, "pbr_overrides", {})))
        if key == "display":
            lights_sig = tuple(
                (lt.id, lt.enabled, lt.kelvin, lt.intensity, lt.cone_angle)
                for lt in getattr(prj, "scene_lights", ())
            )
            return base + (
                getattr(prj, "lighting_preset", "Daylight"),
                bool(getattr(self, "show_light_gizmos", True)),
                lights_sig,
            )
        return base

    # ------------------------------------------------------------------ Entity Info
    def _tray_shapes(self, lay):
        """Ready building shapes, like Canva's: click a tile then the ground, or drag a tile onto the 3D view."""
        self.shapes_panel = ShapesPanel(getattr(self, "new_h", None))
        self.shapes_panel.chosen.connect(self.start_shape)
        for box in (self.shapes_panel.size_box, self.shapes_panel.turn, self.shapes_panel.height_box):
            box.valueChanged.connect(self._shape_settings_changed)
        lay.addWidget(self.shapes_panel)

    def _tray_designs(self, lay):
        """The design library: stairs, escalators, pillars, doors and windows (pushed into a wall), roofs, walls."""
        self.designs_panel = DesignsPanel()
        self.designs_panel.chosen.connect(self.start_design)
        self.designs_panel.sizes_changed.connect(self._design_settings_changed)
        self.designs_panel.from_photo.connect(lambda: self.open_ornament_dialog())
        self._wire_community(self.designs_panel)  # its Community kind (ui/communitytools.py)
        lay.addWidget(self.designs_panel)

    def _fill_designs(self):
        """The selection, the tool or the model changed: the Designs panel edits the placed design that is
        selected (stairs: its steps, Step height, Scale ...), or is for placing a new one."""
        from .design_edit import follow_selection

        follow_selection(self)

    def _tray_entity(self, lay):
        self.ei_box = QtWidgets.QVBoxLayout()
        lay.addLayout(self.ei_box)

    def _fill_entity(self):
        box = self.ei_box
        _clear(box)
        prj = self.project
        bids, mids = self._selection()
        title = QtWidgets.QLabel()
        title.setObjectName("TrayTitle")
        f = title.font()
        f.setBold(True)
        f.setPointSizeF(f.pointSizeF() + 1)
        title.setFont(f)
        box.addWidget(title)
        form = QtWidgets.QFormLayout()
        box.addLayout(form)
        if hasattr(self, "_fill_entity_label") and self._fill_entity_label(title, form, box):
            return  # a picked measurement, dimension or text label (ui/labelpick.py)
        if hasattr(self, "_fill_entity_roof") and self._fill_entity_roof(title, form, box):
            return  # a roof selected on its own (ui/roofobject.py)
        groups = self.selected_group_ids()
        g = prj.group(groups[0]) if len(groups) == 1 else None
        if self.edit_path and not bids and not mids:
            title.setText("Editing " + prj.group_label(self.edit_context))
            form.addRow(QtWidgets.QLabel("Click empty space, or Edit › Close Group, when you are done."))
            return
        if not bids and not mids:
            title.setText("No selection")
            note = QtWidgets.QLabel(f"{len(prj.buildings)} buildings · {len(prj.models)} models · "
                                    f"{len(prj.groups)} groups and components")
            note.setWordWrap(True)
            note.setProperty("muted", True)
            box.addWidget(note)
            return
        gb, gm = prj.group_items(g.id) if g is not None else (set(), set())
        if g is not None and gb == set(bids) and gm == set(mids):
            self._fill_entity_group(g, title, form, box)
        elif len(bids) == 1 and not mids:
            b = prj.building(bids[0])
            title.setText("Building")
            name = QtWidgets.QLineEdit(b.name)
            name.setPlaceholderText(f"Building #{b.id}")
            name.editingFinished.connect(lambda: (prj.rename_building(b.id, name.text()), self._refresh_building_list(),
                                                  self._tree_timer.start()) if name.text() != b.name else None)
            unit = getattr(prj, "display_unit", "m")
            form.addRow("Name", name)
            form.addRow("Tag", self._tag_combo(bids, mids))
            form.addRow("Area", QtWidgets.QLabel(units.format_area(b.area, unit=unit, decimals=1)))
            form.addRow("Height", QtWidgets.QLabel(units.format_length(b.height, unit=unit)))
            form.addRow("Base", QtWidgets.QLabel(units.format_length(b.base_z, unit=unit)))
            if getattr(prj, "storeys", None):
                from .. import storeys as _st_mod

                lvl = next((s.name for s in prj.storeys if _st_mod.building_on_storey(b, s)), None)
                if lvl is not None:
                    form.addRow("Level", QtWidgets.QLabel(lvl))
            shape = ("Exploded: loose faces and edges" if b.exploded else
                     "Faces (shaped)" if b.solid is not None else "Block")
            if b.roof is not None:  # a roof piece of its own (roofs.py)
                from ..roofs import LABELS

                shape += f" · roof: {LABELS.get(b.roof.spec.kind, b.roof.spec.kind)}"
            form.addRow("Shape", QtWidgets.QLabel(shape))
            if b.roof is not None and hasattr(self, "_entity_roof_lock_row"):  # free or locked (ui/roofobject.py)
                self._entity_roof_lock_row(form, b)
            self._entity_hidden_row(form, bids, mids)
            row = QtWidgets.QHBoxLayout()
            for text, act in (("Explode", self.explode_act), ("Make Whole", self.whole_act)):
                if act.isEnabled():
                    btn = QtWidgets.QPushButton(text)
                    btn.setToolTip(act.toolTip())
                    btn.setEnabled(b.id not in prj.locked_items()[0])
                    btn.clicked.connect(act.trigger)
                    row.addWidget(btn)
            row.addStretch(1)
            box.addLayout(row)
        elif len(mids) == 1 and not bids:
            m = prj.model(mids[0])
            title.setText("Model")
            name = QtWidgets.QLineEdit(m.name)
            name.editingFinished.connect(lambda: (prj.rename_model(m.id, name.text()), self._tree_timer.start())
                                         if name.text().strip() and name.text() != m.name else None)
            form.addRow("Name", name)
            form.addRow("Tag", self._tag_combo(bids, mids))
            lo, hi = m.bounds()
            e = np.asarray(hi) - np.asarray(lo)
            unit = getattr(prj, "display_unit", "m")
            if unit == "m":
                size_text = f"{e[0]:.2f} × {e[1]:.2f} × {e[2]:.2f} m"
            else:
                size_text = (f"{units.format_length(e[0], unit=unit)} × {units.format_length(e[1], unit=unit)} × "
                             f"{units.format_length(e[2], unit=unit)}")
            form.addRow("Size", QtWidgets.QLabel(size_text))
            form.addRow("Triangles", QtWidgets.QLabel(f"{m.triangles:,}"))
            pieces = sum(1 for p in m.parts if len(p.faces))
            if pieces > 1:
                form.addRow("Parts", QtWidgets.QLabel(f"{pieces:,}"))
            if m.source:
                src = QtWidgets.QLabel(Path(m.source).name)
                src.setToolTip(m.source)
                form.addRow("From", src)
            self._entity_hidden_row(form, bids, mids)
            if hasattr(self, "copy_model_texture"):
                trow = QtWidgets.QHBoxLayout()
                cbtn = QtWidgets.QPushButton("Copy texture")
                cbtn.setToolTip("Copy this model's texture (Ctrl+Shift+C)")
                cbtn.clicked.connect(lambda: self.copy_model_texture())
                pbtn = QtWidgets.QPushButton("Paste texture")
                pbtn.setToolTip("Paste copied texture or clipboard image onto this model (Ctrl+Shift+V)")
                pbtn.setEnabled(m.id not in prj.locked_items()[1])
                pbtn.clicked.connect(lambda: self.paste_model_texture([m.id]))
                trow.addWidget(cbtn)
                trow.addWidget(pbtn)
                box.addLayout(trow)
            is_photo = (len(m.parts) == 1 and getattr(m.parts[0], "name", "") == "photo"
                        and getattr(m.parts[0], "image", None) is not None) or str(
                            getattr(m, "source", "")).lower().endswith((".tif", ".tiff"))
            if is_photo and hasattr(self, "open_tiff_studio"):
                ebtn = QtWidgets.QPushButton("Edit / Enhance TIFF…")
                ebtn.setObjectName("EntityEditTiffBtn")
                ebtn.setToolTip("Open in TIFF / GeoTIFF Photo Studio to cut, enhance pixels, and keep location locked")
                ebtn.clicked.connect(lambda _c=False, mdl=m: self.open_tiff_studio(model=mdl))
                box.addWidget(ebtn)
            esc_ui = escalator_anim_widget_for(self, m)
            if esc_ui is not None:
                box.addWidget(esc_ui)
            if pieces > 1:
                explode = QtWidgets.QPushButton("Explode")
                explode.setToolTip("Make each part a model of its own, in the same place (Ctrl+Shift+G)")
                explode.setEnabled(m.id not in prj.locked_items()[1])
                explode.clicked.connect(self.explode_selected)
                row = QtWidgets.QHBoxLayout()
                row.addWidget(explode)
                row.addStretch(1)
                box.addLayout(row)
        else:
            title.setText(f"{len(bids) + len(mids)} entities")
            form.addRow("Buildings", QtWidgets.QLabel(str(len(bids))))
            form.addRow("Models", QtWidgets.QLabel(str(len(mids))))
            if groups:
                form.addRow("Groups", QtWidgets.QLabel(str(len(groups))))
            form.addRow("Tag", self._tag_combo(bids, mids))
            self._entity_hidden_row(form, bids, mids)
            if mids and hasattr(self, "copy_model_texture"):
                trow = QtWidgets.QHBoxLayout()
                cbtn = QtWidgets.QPushButton("Copy texture")
                cbtn.setToolTip("Copy texture from the first selected model (Ctrl+Shift+C)")
                cbtn.clicked.connect(lambda: self.copy_model_texture())
                pbtn = QtWidgets.QPushButton("Paste texture")
                pbtn.setToolTip("Paste copied texture or clipboard image onto all selected models (Ctrl+Shift+V)")
                pbtn.clicked.connect(lambda: self.paste_model_texture())
                trow.addWidget(cbtn)
                trow.addWidget(pbtn)
                box.addLayout(trow)
            row = QtWidgets.QHBoxLayout()
            for text, act in (("Make Group…", self.make_group_act), ("Make Component…", self.make_component_act)):
                b = QtWidgets.QPushButton(text)
                b.clicked.connect(act.trigger)
                row.addWidget(b)
            box.addLayout(row)

    def _fill_entity_group(self, g, title, form, box):
        prj = self.project
        d = prj.definition(g.definition)
        n = len(prj.instances(g.definition)) if d is not None else 0
        title.setText(f"Component ({n} in model)" if d is not None else "Group")
        sizes = sizes_editor_for(self, g) if d is not None else None  # a placed design (stairs, a ladder ...)
        if sizes is not None:
            box.insertWidget(box.indexOf(title) + 1, sizes)
        esc_ui = escalator_anim_widget_for(self, g)
        if esc_ui is not None:
            anchor = sizes if sizes is not None else title
            box.insertWidget(box.indexOf(anchor) + 1, esc_ui)
        name = QtWidgets.QLineEdit(g.name)
        name.setPlaceholderText("Instance name" if d is not None else "Group name")
        name.editingFinished.connect(lambda: (prj.rename_group(g.id, name.text()), self._tree_timer.start())
                                     if name.text().strip() != g.name else None)
        form.addRow("Instance" if d is not None else "Name", name)
        if d is not None:
            definition = QtWidgets.QLineEdit(d.name)

            def rename_definition():
                text = definition.text().strip()
                if text and text != d.name:
                    try:
                        prj.update_definition(d.name, new_name=text)
                    except ValueError as e:
                        self._hint(str(e))
                    self._tree_timer.start()
            definition.editingFinished.connect(rename_definition)
            form.addRow("Definition", definition)
            desc = QtWidgets.QLineEdit(d.description)
            desc.setPlaceholderText("What it is, for all its copies")
            desc.editingFinished.connect(lambda: (prj.update_definition(d.name, description=desc.text()),
                                                  self._tree_timer.start())
                                         if prj.definition(d.name) is d and desc.text().strip() != d.description else None)
            form.addRow("Description", desc)
        tag = self._tag_combo(*[sorted(s) for s in prj.group_items(g.id)])
        tag.setCurrentText(group_tags.of_group(prj, g))  # its own, not those of the things in it
        tag.setToolTip("The tag of the whole group: it hides and locks everything in it. What is inside keeps its own tags.")
        form.addRow("Tag", tag)
        bounds = prj.group_bounds(g.id)
        if bounds is not None:
            e = np.asarray(bounds[1]) - np.asarray(bounds[0])
            form.addRow("Size", QtWidgets.QLabel(f"{e[0]:.2f} × {e[1]:.2f} × {e[2]:.2f} m"))
        locked = QtWidgets.QCheckBox("Locked")
        locked.setChecked(g.locked)
        locked.toggled.connect(lambda on: (prj.set_group_locked(g.id, on), self._sync_group_actions(),
                                           self._tree_timer.start()))
        form.addRow("", locked)
        self._entity_hidden_row(form, *[sorted(s) for s in prj.group_items(g.id)])
        if d is not None:
            self._behaviour_rows(form, d)
        gb, gm = prj.group_items(g.id)
        if not gb and len(gm) == 1 and hasattr(self, "open_tiff_studio"):
            m = prj.model(next(iter(gm)))
            if m is not None:
                is_photo = (len(m.parts) == 1 and getattr(m.parts[0], "name", "") == "photo"
                            and getattr(m.parts[0], "image", None) is not None) or str(
                                getattr(m, "source", "")).lower().endswith((".tif", ".tiff"))
                if is_photo:
                    ebtn = QtWidgets.QPushButton("Edit / Enhance TIFF…")
                    ebtn.setObjectName("EntityEditTiffBtn")
                    ebtn.setToolTip(
                        "Open in TIFF / GeoTIFF Photo Studio to cut, enhance pixels, and keep location locked")
                    ebtn.clicked.connect(lambda _c=False, mdl=m: self.open_tiff_studio(model=mdl))
                    box.addWidget(ebtn)
        row = QtWidgets.QHBoxLayout()
        for text, fn, ok in (("Edit", lambda: self.open_group(g.id), not g.locked),
                             ("Explode", self.explode_selected, not g.locked),
                             ("Make Unique", self.make_unique_selected, d is not None and n > 1)):
            b = QtWidgets.QPushButton(text)
            b.setEnabled(ok)
            b.clicked.connect(fn)
            row.addWidget(b)
        box.addLayout(row)

    def _behaviour_rows(self, form, d):
        """Glue to, Cut opening, Always face camera, Shadows face sun: for all copies of the component."""
        prj = self.project
        glue = QtWidgets.QComboBox()
        for key in GLUE_CHOICES:
            glue.addItem(GLUE_LABELS[key], key)
        glue.setCurrentIndex(GLUE_CHOICES.index(d.glue))
        cut = QtWidgets.QCheckBox("Cut opening")
        cut.setChecked(d.cut_opening)
        cut.setEnabled(d.glue != "none")
        face = QtWidgets.QCheckBox("Always face camera")
        face.setChecked(d.face_camera)
        sun = QtWidgets.QCheckBox("Shadows face sun")
        sun.setChecked(d.shadows_face_sun)
        sun.setEnabled(d.face_camera)

        def change(**kw):
            try:
                prj.update_definition(d.name, **kw)
            except ValueError as e:
                self._hint(str(e))
                return
            self._after_model_change()
            if getattr(self, "_shadows_on", False):
                self.render_shadows()
        glue.activated.connect(lambda *_: change(glue=glue.currentData(),
                                                 cut_opening=d.cut_opening and glue.currentData() != "none"))
        cut.toggled.connect(lambda on: change(cut_opening=on))
        face.toggled.connect(lambda on: change(face_camera=on))
        sun.toggled.connect(lambda on: change(shadows_face_sun=on))
        form.addRow("Glue to", glue)
        form.addRow("", cut)
        form.addRow("", face)
        form.addRow("", sun)

    def _tag_combo(self, bids, mids):
        combo = QtWidgets.QComboBox()
        layers = {b.layer for b in self.project.buildings if b.id in set(bids)}
        layers |= {m.layer for m in self.project.models if m.id in set(mids)}
        self._fill_layer_combo(combo, next(iter(layers)) if len(layers) == 1 else None)
        combo.activated.connect(lambda *_: self._move_selection_to_layer(combo.currentText()))
        return combo

    def _entity_hidden_row(self, form, bids, mids):
        hidden = QtWidgets.QCheckBox("Hidden")
        hidden.setChecked(bool(bids or mids) and set(bids) <= self.hidden_ids and set(mids) <= self.hidden_models)

        def toggle(on):
            if on:
                self.hidden_ids |= set(bids)
                self.hidden_models |= set(mids)
            else:
                self.hidden_ids -= set(bids)
                self.hidden_models -= set(mids)
            self.render_model()
            self.render_stickers()
            self.render_outlines()
            self._tree_timer.start()
        hidden.toggled.connect(toggle)
        form.addRow("", hidden)

    # ------------------------------------------------------------------ Components
    def _tray_components(self, lay):
        top = QtWidgets.QHBoxLayout()
        make = QtWidgets.QPushButton("Make Component…")
        make.setToolTip("Make a component from the selection (G)")
        make.clicked.connect(lambda: self.make_component_dialog())
        purge = QtWidgets.QPushButton("Purge unused")
        purge.setToolTip("Remove components that have no copy in the model")
        purge.clicked.connect(self._purge_components)
        top.addWidget(make)
        top.addWidget(purge)
        lay.addLayout(top)
        get = QtWidgets.QPushButton("Get models (3D Warehouse)…")
        get.setToolTip("Ready-made models to place: free models, My warehouse, SketchUp's 3D Warehouse downloads")
        get.clicked.connect(lambda: self.open_warehouse())
        lay.addWidget(get)
        lay.addWidget(QtWidgets.QLabel("In Model"))
        self.comp_list = QtWidgets.QListWidget()
        self.comp_list.setVerticalScrollMode(QtWidgets.QAbstractItemView.ScrollPerPixel)
        self.comp_list.setMinimumHeight(110)
        self.comp_list.setMaximumHeight(200)
        self.comp_list.currentRowChanged.connect(lambda *_: self._fill_component_details())
        self.comp_list.itemDoubleClicked.connect(lambda item: self.start_placing(item.data(Qt.UserRole)))
        lay.addWidget(self.comp_list)
        self.comp_details = QtWidgets.QVBoxLayout()
        lay.addLayout(self.comp_details)

    def _fill_components(self):
        current = self.comp_list.currentItem().data(Qt.UserRole) if self.comp_list.currentItem() else None
        g = self._single_group()
        if g is not None and g.is_component:
            current = g.definition
        self.comp_list.blockSignals(True)
        self.comp_list.clear()
        used = self.project.used_definitions()
        for d in self.project.definitions:
            n = len(self.project.instances(d.name))
            note = f"{n} in model" if n else ("inside other components" if d.name in used else "not in the model")
            it = QtWidgets.QListWidgetItem(f"{d.name}  ·  {note}")
            it.setData(Qt.UserRole, d.name)
            it.setToolTip(d.description or d.name)
            self.comp_list.addItem(it)
            if d.name == current:
                self.comp_list.setCurrentItem(it)
        if self.comp_list.currentRow() < 0 and self.comp_list.count():
            self.comp_list.setCurrentRow(0)
        self.comp_list.blockSignals(False)
        self._fill_component_details()

    def _fill_component_details(self):
        box = self.comp_details
        _clear(box)
        item = self.comp_list.currentItem()
        if item is None:
            note = QtWidgets.QLabel("No components yet. Select buildings or models and press G (Make Component).")
            note.setWordWrap(True)
            note.setProperty("muted", True)
            box.addWidget(note)
            return
        prj = self.project
        d = prj.definition(item.data(Qt.UserRole))
        if d is None:
            return
        form = QtWidgets.QFormLayout()
        name = QtWidgets.QLineEdit(d.name)

        def rename():
            text = name.text().strip()
            if text and text != d.name:
                try:
                    prj.update_definition(d.name, new_name=text)
                except ValueError as e:
                    self._hint(str(e))
                self._tree_timer.start()
        name.editingFinished.connect(rename)
        desc = QtWidgets.QPlainTextEdit(d.description)
        desc.setFixedHeight(54)
        desc.setTabChangesFocus(True)
        save = QtWidgets.QPushButton("Save description")
        save.clicked.connect(lambda: prj.update_definition(d.name, description=desc.toPlainText()))
        form.addRow("Name", name)
        form.addRow("Description", desc)
        form.addRow("", save)
        self._behaviour_rows(form, d)
        for key in ("price", "size", "url", "type"):
            if d.attributes.get(key):
                form.addRow(key.capitalize(), QtWidgets.QLabel(str(d.attributes[key])))
        box.addLayout(form)
        row = QtWidgets.QHBoxLayout()
        place = QtWidgets.QPushButton("Place a copy")
        place.setToolTip("Then click in the 3D view (it glues to the faces its Glue to setting allows)")
        place.clicked.connect(lambda: self.start_placing(d.name))
        sel = QtWidgets.QPushButton("Select instances")
        sel.setEnabled(bool(prj.instances(d.name)))
        sel.clicked.connect(lambda: self.select_instances(d.name))
        row.addWidget(place)
        row.addWidget(sel)
        box.addLayout(row)

    def _purge_components(self):
        gone = self.project.purge_definitions()
        self.statusBar().showMessage(f"Purged {len(gone)} unused component(s)" + (" (Ctrl+Z to undo)" if gone
                                                                                 else ""))
        self._tray_sig.clear()
        self.refresh()

    # ------------------------------------------------------------------ Instructor
    def _tray_instructor(self, lay):
        self.instr_text = QtWidgets.QLabel()
        self.instr_text.setWordWrap(True)
        self.instr_text.setTextFormat(Qt.RichText)
        self.instr_text.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        lay.addWidget(self.instr_text)

    def _fill_instructor(self):
        import html

        if self._placing is not None:
            mode, label = "place_component", "Place component"
            what, steps, keys = (f"Place a copy of '{self._placing}'.",
                                 ["Move over a face the component may glue to.", "Click to place it.",
                                  "Click again for more copies."], ["Esc: stop placing"])
        else:
            from ..gui import TOOLS

            mode = self.click_mode
            label = next((lbl for m, lbl, _k, _t in TOOLS if m == mode),
                         getattr(self, "tool_labels", {}).get(mode, mode.title()))
            what, steps, keys = INSTRUCTOR.get(mode, ("", [], []))
        parts = [f"<h3 style='margin:0 0 6px 0'>{html.escape(label)}</h3>", f"<p>{html.escape(what)}</p>"]
        if steps:
            parts.append("<b>Tool operation</b><ol style='margin-top:2px'>"
                         + "".join(f"<li>{html.escape(s)}</li>" for s in steps) + "</ol>")
        if keys:
            parts.append("<b>Modifier keys</b><ul style='margin-top:2px'>"
                         + "".join(f"<li>{html.escape(k)}</li>" for k in keys) + "</ul>")
        self.instr_text.setText("".join(parts))

    # ------------------------------------------------------------------ Model library
    def _library_dir(self) -> Path:
        return store.app_data_dir() / "models"

    def _tray_library(self, lay):
        """The 3D Warehouse panel: search with pictures, a click places (ui/warehousetools.py)."""
        self._warehouse_tray(lay)

    def _fill_library(self):
        self._warehouse_tray_fill()

    def _open_library_folder(self):
        folder = self._library_dir()
        folder.mkdir(parents=True, exist_ok=True)
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(folder)))

    # ------------------------------------------------------------------ Materials
    def _tray_materials(self, lay):
        from ..texturing import PRESETS, preset_texture
        from ..gui import thumb_icon

        self.mat_list = QtWidgets.QListWidget()
        self.mat_list.setVerticalScrollMode(QtWidgets.QAbstractItemView.ScrollPerPixel)
        self.mat_list.setViewMode(QtWidgets.QListView.IconMode)
        self.mat_list.setIconSize(QtCore.QSize(56, 56))
        self.mat_list.setResizeMode(QtWidgets.QListView.Adjust)
        self.mat_list.setMovement(QtWidgets.QListView.Static)
        self.mat_list.setGridSize(QtCore.QSize(88, 86))
        self.mat_list.setWordWrap(True)
        self.mat_list.setMinimumHeight(190)
        for name in PRESETS:
            img = preset_texture(name)[0]
            it = QtWidgets.QListWidgetItem(thumb_icon(img, 56), name)
            it.setData(Qt.UserRole, name)
            self.mat_list.addItem(it)
        self._map_material_items(self.mat_list)  # Satellite photo, Street map
        self._refresh_user_material_items()  # previously copied user folder textures
        self.mat_list.setContextMenuPolicy(Qt.CustomContextMenu)
        self.mat_list.customContextMenuRequested.connect(self._user_material_context_menu)
        self.mat_list.itemClicked.connect(self._on_material_item_clicked)
        lay.addWidget(self.mat_list)
        btns = QtWidgets.QGridLayout()
        btns.setSpacing(4)
        colour = QtWidgets.QPushButton("Colour…")
        colour.setToolTip("A plain colour material")
        colour.clicked.connect(self._pick_colour_material)
        image = QtWidgets.QPushButton("Image…")
        image.setToolTip("Materials from your own pictures (a photo of brick, tiles…): they stay in the list")
        image.clicked.connect(lambda: self._image_material())
        folder = QtWidgets.QPushButton("Folder…")
        folder.setObjectName("MaterialFolder")
        folder.setToolTip("Copy textures from a local folder into your Materials library")
        folder.clicked.connect(lambda: self._pick_user_material_folder())
        self.mat_folder_btn = folder
        paste_img = QtWidgets.QPushButton("Paste")
        paste_img.setToolTip("Paste an image from your clipboard (browser Copy image, Win+Shift+S, or image file)")
        paste_img.clicked.connect(lambda: self.paste_clipboard_into_materials())
        share = QtWidgets.QPushButton("Share…")
        share.setObjectName("MaterialShare")
        share.setToolTip("Share your own material (a picture, a copied texture) with the community")
        share.clicked.connect(lambda: self.share_material())
        btns.addWidget(colour, 0, 0)
        btns.addWidget(image, 0, 1)
        btns.addWidget(folder, 0, 2)
        btns.addWidget(paste_img, 1, 0)
        btns.addWidget(share, 1, 1, 1, 2)
        lay.addLayout(btns)
        self.mat_apply_mdl_btn = QtWidgets.QPushButton("Apply to selected model")
        self.mat_apply_mdl_btn.setToolTip("Apply the active material above directly onto all selected 3D models "
                                          "(Ctrl+Z to undo)")
        self.mat_apply_mdl_btn.setEnabled(bool(getattr(self, "selected_models", ())))
        self.mat_apply_mdl_btn.clicked.connect(lambda: self.apply_current_material_to_selected_models())
        lay.addWidget(self.mat_apply_mdl_btn)
        f = QtWidgets.QFormLayout()
        self.mat_w = QtWidgets.QDoubleSpinBox(suffix=" m", decimals=2, minimum=0.1, maximum=100, singleStep=0.1)
        self.mat_h = QtWidgets.QDoubleSpinBox(suffix=" m", decimals=2, minimum=0.1, maximum=100, singleStep=0.1)
        for mine, theirs in ((self.mat_w, self.t_w), (self.mat_h, self.t_h)):
            mine.setValue(theirs.value())
            mine.valueChanged.connect(lambda v, t=theirs: t.setValue(v) if t.value() != v else None)
            theirs.valueChanged.connect(lambda v, m=mine: m.setValue(v) if m.value() != v else None)
            mine.lineEdit().textEdited.connect(self._tile_as_shown)
        f.addRow("Tile width", self.mat_w)
        f.addRow("Tile height", self.mat_h)
        lay.addLayout(f)
        self.mat_note = QtWidgets.QLabel("Pick a material: the Paint tool (B) comes on. Click a wall or roof. "
                                         "Alt+click takes a face's material.")
        self.mat_note.setWordWrap(True)
        self.mat_note.setProperty("muted", True)
        lay.addWidget(self.mat_note)
        if hasattr(self, "_build_pbr_materials_section"):
            self._build_pbr_materials_section(lay)
        self._ambientcg_box(lay)  # Free materials (ambientCG)
        self._map_paint_card(lay)  # Roofs from the map

    def _fill_materials(self):
        if hasattr(self, "_sync_pbr_panel"):
            self._sync_pbr_panel()

    def _ambientcg_box(self, lay):
        """Free materials from ambientCG.com (CC0): search, then a click paints with one at its real size."""
        from .ambientcg_box import AmbientCGBox
        from .mappicker import NetworkFetcher

        folder = store.app_data_dir() / "ambientcg"
        fetcher = NetworkFetcher(self, cache_dir=folder / "web_cache", cache_mb=16)  # downloads are not kept
        self.acg_box = AmbientCGBox(fetcher, folder, self._use_ambientcg)
        lay.addWidget(self.acg_box)

    def pick_ambientcg(self, material) -> None:
        """Paint with ambientCG material *material* (an ambientcg.Material): downloaded once, at its real size."""
        if getattr(self, "acg_box", None) is None:
            self.open_panel("materials")
        self.acg_box.pick(material)

    def _use_ambientcg(self, title, image, size_m):
        self._set_material(title, image, tuple(size_m))
        self.set_mode("paint")
        self.mat_note.setText(f"Painting with {title} ({size_m[0]:g} × {size_m[1]:g} m): click a wall or roof.")

    def _user_material_library(self):
        """Return the persistent user-folder materials store under ``store.app_data_dir() / 'user_materials'``."""
        from ..user_materials import UserMaterialLibrary

        root = store.app_data_dir() / "user_materials"
        lib = getattr(self, "_user_materials_lib", None)
        if lib is None or lib.root != root:
            lib = UserMaterialLibrary(root)
            self._user_materials_lib = lib
        return lib

    def _refresh_user_material_items(self) -> list[QtWidgets.QListWidgetItem]:
        """Reload all copied user-folder materials into ``self.mat_list`` with 56×56 thumbnails."""
        mat_list = getattr(self, "mat_list", None)
        if mat_list is None:
            return []
        from ..gui import thumb_icon

        active_key = getattr(self, "_active_user_material_key", None)
        # Remove previous user-folder entries while keeping built-in presets and map materials intact
        for row in range(mat_list.count() - 1, -1, -1):
            it = mat_list.item(row)
            if it is not None and it.data(USER_MATERIAL_ROLE):
                mat_list.takeItem(row)

        lib = self._user_material_library()
        added: list[QtWidgets.QListWidgetItem] = []
        active_item = None
        for item in lib.list_materials():
            try:
                img = lib.load_thumb(item.key)
            except Exception:
                continue
            lw = QtWidgets.QListWidgetItem(thumb_icon(img, 56), item.name)
            lw.setData(Qt.UserRole, f"user:{item.key}")
            lw.setData(USER_MATERIAL_ROLE, item.key)
            src_detail = item.source_path or item.source_folder or str(lib.item_path(item))
            folder_line = f"Folder: {item.source_folder}" if item.source_folder else ""
            tip_lines = [item.name, f"Source: {src_detail}"]
            if folder_line and item.source_folder != src_detail:
                tip_lines.append(folder_line)
            tip_lines.append("Right-click for its size, its folder, or to remove it")
            lw.setToolTip("\n".join(tip_lines))
            mat_list.addItem(lw)
            added.append(lw)
            if active_key and item.key == active_key:
                active_item = lw

        if active_item is not None:
            mat_list.setCurrentItem(active_item)
        if hasattr(self, "_dt_apply_mat_view") and getattr(self, "mat_tabs", None) is not None:
            self._dt_apply_mat_view()
        return added

    def _on_material_item_clicked(self, item: QtWidgets.QListWidgetItem):
        if item is None:
            return
        user_key = item.data(USER_MATERIAL_ROLE)
        if user_key:
            self.choose_user_material(str(user_key))
            return
        self.choose_material(item.data(Qt.UserRole))

    _own_paint = None  # (the own picture chosen last, the _custom_texture it became)

    def _own_picture_held(self) -> str | None:
        """The key of the own picture the Paint Bucket holds now; None: a colour, a preset, a copy, No texture, or a
        picture that was removed."""
        if self._own_paint is None or self._ptx_custom() is not self._own_paint[1]:
            return None
        item = self._user_material_library().get(self._own_paint[0].key)
        return item.key if item is not None and item.sha256 == self._own_paint[0].sha256 else None

    def choose_user_material(self, key: str, *, keep_tile: bool = False) -> bool:
        """Activate a copied user-folder material for the Paint Bucket tool and model texturing. *keep_tile*: with the
        size that is in the tile boxes, not its own."""
        lib = self._user_material_library()
        item = lib.get(key)
        if item is None:
            return False
        try:
            img = lib.load_picture(key)
        except Exception as exc:
            self.statusBar().showMessage(f"Could not load material '{item.name}': {exc}")
            return False
        self._paint_projected_active = False
        self._active_user_material_key = key
        self._set_material(item.name, img, tile=None if keep_tile else (item.tile_w, item.tile_h))
        self._own_paint = item, self._custom_texture
        self.set_mode("paint")
        if getattr(self, "mat_note", None) is not None:
            self.mat_note.setText(
                f"Painting with {item.name}: click a wall, roof or 3D model (Alt+click takes a face's material)."
            )
        mat_list = getattr(self, "mat_list", None)
        if mat_list is not None:
            for row in range(mat_list.count()):
                lw = mat_list.item(row)
                if lw is not None and lw.data(USER_MATERIAL_ROLE) == key:
                    mat_list.setCurrentItem(lw)
                    mat_list.scrollToItem(lw)
                    break
        if hasattr(self, "_dt_sync_swatch"):
            self._dt_sync_swatch()
        return True

    def _pick_user_material_folder(self):
        s = store.settings()
        last_dir = str(s.value("materials/last_folder", "") or "")
        folder = QtWidgets.QFileDialog.getExistingDirectory(
            self,
            "Copy textures from folder",
            last_dir,
        )
        if not folder:
            return None
        s.setValue("materials/last_folder", folder)
        s.sync()
        return self.import_user_material_folder(folder)

    def pick_own_pictures(self, tile=None):
        """Choose picture files of your own: they stay in Materials and in the Textures box; the first one paints.
        *tile*: the size (metres) that new ones get and that is painted, as the tile boxes have it."""
        from ..gui import IMAGE_FILTER

        s = store.settings()
        last_dir = str(s.value("materials/last_picture_folder", "") or "")
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(self, "Choose your own pictures", last_dir, IMAGE_FILTER)
        if not paths:
            return None
        s.setValue("materials/last_picture_folder", str(Path(paths[0]).parent))
        s.sync()
        return self.add_own_pictures(paths, tile)

    @staticmethod
    def _too_large_text(names) -> str:
        """What to say about picture files that have too many pixels to read; "" without any."""
        if not names:
            return ""
        return f"{', '.join(names[:3])} {'is' if len(names) == 1 else 'are'} too large: save it smaller first"

    def add_own_pictures(self, paths, tile=None):
        """Copy the picture files *paths* into Materials and paint with the first one (*tile*: pick_own_pictures)."""
        paths = [Path(p) for p in paths]
        try:
            got = self._user_material_library().import_files(paths, size=tile)
        except OSError:  # its list cannot be written
            got = None
        if got is None or (got.not_kept and not got.items):
            return self._paint_not_kept(paths, tile)
        large = self._too_large_text(got.too_large)
        if not got.items:
            bad = [p.name for p in paths if p.name not in got.too_large]
            msg = f"Could not read {', '.join(bad[:3])}: choose a picture file (PNG, JPG, TIF, BMP, WEBP)"
            self.statusBar().showMessage(" · ".join(t for t in (bad and msg, large) if t))
            return got
        self._show_own_materials()
        self.choose_user_material(got.items[0].key, keep_tile=tile is not None)
        msg = f"Painting with {got.items[0].name}: click faces to paint them · right-click its picture for its size"
        unreadable = got.failed - len(got.too_large) - got.not_kept
        if unreadable:
            msg += f" · {unreadable} unreadable"
        if got.not_kept:
            msg += f" · {got.not_kept} could not be kept"
        self.statusBar().showMessage(" · ".join(t for t in (msg, large) if t))
        return got

    def _paint_not_kept(self, paths, tile=None):
        """Paint with the first of the picture files *paths* that can be read: they could not be kept (the folder for
        them is read-only, the disk is full…). *tile*: pick_own_pictures."""
        from ..user_materials import DEFAULT_TILE_SIZE, load_rgb_image

        for p in paths:
            try:
                image = load_rgb_image(p, see_through=True)
            except Exception:
                continue
            wide = DEFAULT_TILE_SIZE[0]
            self._paint_projected_active = False
            self._active_user_material_key = None
            self._set_material(p.stem, image, None if tile else (wide, wide * image.shape[0] / image.shape[1]))
            self.set_mode("paint")
            self._ptx_sync_none()
            self.statusBar().showMessage(f"Painting with {p.stem}: click faces to paint them · it could not be kept for "
                                         f"the next time: nothing can be saved in {self._user_material_library().root}")
            return None
        self.statusBar().showMessage(f"Could not read {', '.join(p.name for p in paths[:3])}")
        return None

    def set_own_picture_size(self, key: str, width: float | None = None) -> bool:
        """How wide (metres) the picture *key* is painted; its height follows from its shape. Everything in the design
        that shows it takes the new size, in one undo step. The paint held and the tool in use stay."""
        from .. import materials as mats

        lib = self._user_material_library()
        item = lib.get(key)
        if item is None:
            return False
        try:
            looks, shape = self._own_picture_looks(item)
        except Exception:  # its file is gone: only the size is kept
            looks, shape = set(), item.tile_h / item.tile_w
        # both sides within the 1 mm to 10 km that can be painted
        low = math.ceil(max(0.01, 0.001 / shape) * 100 - 1e-6) / 100
        high = math.floor(min(10000.0, 10000.0 / shape) * 100 + 1e-6) / 100
        if width is None:
            width, ok = QtWidgets.QInputDialog.getDouble(
                self, "Size of the picture", f"Width of “{item.name.replace('&', '&&')}” in metres, from {low:g} to "
                f"{high:g} (its height follows):", item.tile_w, low, high, 2)
            if not ok:
                return False
        if not low <= width <= high:
            self.statusBar().showMessage(f"The width of {item.name} must be between {low:g} and {high:g} m")
            return False
        new = (float(width), float(width) * shape)
        own = self._own_picture_held()

        def shows_it(name, image) -> bool:
            look = mats.look_of(image) if image is not None else None
            return look in looks and (look[0] != "#" or name == item.name)  # not each paint of that plain colour

        custom, samples = self._ptx_custom(), [s for s, _piece in self._ptx_entries] + [self._copied_texture]
        copy_held = own is None and custom is not None and not self._paint_fits() and shows_it(*custom)
        copies = [s for s in samples if s is not None and not s.fit and not s.is_projected
                  and shows_it(s.label, s.image)]
        try:
            kept = lib.set_size(key, *new)
        except OSError:
            return self._own_list_locked()
        if kept is None or self._ptx_own != self._ptx_own_keys():  # another window of the app changed the pictures
            self._refresh_user_material_items()
        if kept is None:
            return False
        if own == key or copy_held:
            self._set_tile(new)
        for s in copies:
            s.tile = new
        n = mats.resize_picture(self.project, looks, new, item.name, leave=self._is_placed_picture)
        text = f"{item.name} is now {new[0]:g} × {round(new[1], 4):g} m"
        if n:
            self._mt_changed(f"{text} on {n} face{'s' if n != 1 else ''} (Ctrl+Z to undo)")
        else:
            self.statusBar().showMessage(f"{text} for what you paint next: nothing painted has changed")
        return True

    def _own_list_locked(self) -> bool:
        """The list of your pictures cannot be written now (read-only, no room…): it stays, and the status bar says so."""
        lib = self._user_material_library()
        lib.reload()
        self.statusBar().showMessage(f"Nothing was changed: the list of your pictures cannot be written ({lib.root})")
        return False

    def _own_picture_looks(self, item) -> tuple:
        """(materials.look_of the own picture *item* in all the ways it can be on a face, its height / its width). One
        with see-through places can be painted with them, on white (a folder's), or without (pasted)."""
        from ..materials import look_of
        from ..user_materials import load_rgb_image

        lib = self._user_material_library()
        picture = lib.load_picture(item.key)
        looks = {look_of(picture)}
        if item.source_folder and not item.picked:
            picture = load_rgb_image(lib.item_path(item), see_through=True)
        if picture.shape[2] == 4:
            more = {look_of(v) for v in (picture, picture[..., :3], lib.load_image(item.key))}
            looks |= {k for k in more if k[0] != "#"}  # not every face in that plain colour
        return looks, picture.shape[0] / picture.shape[1]

    def _is_placed_picture(self, m) -> bool:
        """Is model *m* a picture itself (a map, a photo on the ground, an image placed on a face), not painted?"""
        from .image_place_tools import PLACED_IMAGE_SOURCE_PREFIX

        return self._ig_is_picture(m) or str(m.source or "").startswith(PLACED_IMAGE_SOURCE_PREFIX)

    def _show_own_materials(self) -> None:
        """The Materials panel's list made anew, on the page that has the own materials."""
        from .tray_heads import HOME_LIBRARY

        self._refresh_user_material_items()
        if getattr(self, "mat_library", None) is not None and self.mat_library.currentText() != HOME_LIBRARY:
            self.mat_library.setCurrentText(HOME_LIBRARY)
        if getattr(self, "mat_tabs", None) is not None and self.mat_tabs.currentIndex() != 0:
            self.mat_tabs.setCurrentIndex(0)

    def import_user_material_folder(self, folder_path, *, recursive: bool = True):
        """Copy texture images from *folder_path* into Materials, refresh thumbnails, and select the first one."""
        lib = self._user_material_library()
        folder = Path(folder_path)
        folder_name = folder.name or str(folder)
        try:
            summary = lib.import_from_folder(folder, recursive=recursive)
        except OSError as exc:
            self.statusBar().showMessage(f"Could not read folder '{folder_name}': {exc}")
            return None

        self._show_own_materials()

        target_key = None
        if summary.items:
            target_key = summary.items[0].key
        elif summary.skipped > 0:
            norm_folder = str(folder.resolve())
            for existing in lib.list_materials():
                if existing.source_folder == norm_folder:
                    target_key = existing.key
                    break
        if target_key is not None:
            self.choose_user_material(target_key)

        if summary.added > 0:
            noun = "texture" if summary.added == 1 else "textures"
            msg = f"Copied {summary.added} {noun} from {folder_name} into Materials"
            extras = []
            if summary.skipped:
                extras.append(f"{summary.skipped} already in Materials")
            if summary.failed:
                extras.append(f"{summary.failed} unreadable")
            if extras:
                msg += f" ({', '.join(extras)})"
        elif summary.skipped > 0:
            noun = "texture" if summary.skipped == 1 else "textures"
            msg = f"All {summary.skipped} {noun} from {folder_name} are already in Materials"
        elif summary.failed > 0:
            msg = f"Could not read {summary.failed} image file(s) in {folder_name}"
        else:
            msg = f"No supported texture images found in {folder_name}"
        large = self._too_large_text(summary.too_large)
        self.statusBar().showMessage(f"{msg} · {large}" if large else msg)
        return summary

    def refresh_user_material_folder(self, folder_path: str | None = None):
        """Re-scan a previously imported user folder (or all imported folders) for newly added textures."""
        lib = self._user_material_library()
        summary = lib.refresh_folders(folder_path=folder_path)
        self._refresh_user_material_items()
        if summary.items:
            self.choose_user_material(summary.items[0].key)
        label = Path(folder_path).name if folder_path else "material folders"
        if summary.added > 0:
            noun = "texture" if summary.added == 1 else "textures"
            self.statusBar().showMessage(f"Refreshed {label}: copied {summary.added} new {noun} into Materials")
        else:
            self.statusBar().showMessage(f"{label} is up to date")
        return summary

    def open_user_materials_folder(self) -> Path:
        """Open SketchMapper's local copied user materials folder in the system file manager."""
        folder = self._user_material_library().root
        folder.mkdir(parents=True, exist_ok=True)
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(folder)))
        return folder

    def remove_user_material(self, key: str) -> bool:
        """Delete a user-folder material from the local library and refresh ``self.mat_list``."""
        lib = self._user_material_library()
        item = lib.get(key)
        if item is None:
            return False
        name = item.name
        try:
            ok = lib.remove_material(key)
        except OSError:
            return self._own_list_locked()
        if ok:
            if getattr(self, "_active_user_material_key", None) == key:
                self._active_user_material_key = None
            self._refresh_user_material_items()
            self.statusBar().showMessage(f"Removed '{name}' from Materials")
        else:  # another window of the app removed it
            self._refresh_user_material_items()
        return ok

    def _build_user_material_context_menu(self, key: str) -> QtWidgets.QMenu | None:
        lib = self._user_material_library()
        item = lib.get(key)
        if item is None:
            return None
        from . import theme as th

        menu = QtWidgets.QMenu(self.mat_list)
        menu.addAction("Size…", lambda _c=False, k=key: self.set_own_picture_size(k))
        if item.source_folder:  # a picture chosen by itself has no folder to look through
            menu.addAction(
                "Refresh from folder",
                lambda _c=False, folder=item.source_folder: self.refresh_user_material_folder(folder),
            )
        menu.addAction("Open materials folder", lambda _c=False: self.open_user_materials_folder())
        menu.addSeparator()
        menu.addAction("Remove from Materials", lambda _c=False, k=key: self.remove_user_material(k))
        return th.round_menu(menu) if hasattr(th, "round_menu") else menu

    def _user_material_context_menu(self, pos: QtCore.QPoint) -> None:
        it = self.mat_list.itemAt(pos)
        if it is None:
            return
        key = it.data(USER_MATERIAL_ROLE)
        if not key:
            return
        menu = self._build_user_material_context_menu(str(key))
        if menu is None:
            return
        menu.exec(self.mat_list.viewport().mapToGlobal(pos))
        menu.deleteLater()

    def choose_material(self, name):
        """Use this preset material (or user-folder material) and switch to the Paint tool."""
        if isinstance(name, str) and name.startswith("user:"):
            return self.choose_user_material(name[5:])
        self._active_user_material_key = None
        i = self.t_source.findText(name)
        if i >= 0:
            self.t_source.setCurrentIndex(i)
        self.set_mode("paint")
        self.mat_note.setText(f"Painting with {name}: click a wall or roof (a group takes it all).")
        if hasattr(self, "_dt_sync_swatch"):
            self._dt_sync_swatch()

    def _pick_colour_material(self):
        c = QtWidgets.QColorDialog.getColor(QtGui.QColor(200, 200, 200), self, "Colour material")
        if c.isValid():
            self.use_colour_material((c.red(), c.green(), c.blue()))

    def use_colour_material(self, rgb):
        rgb = tuple(int(v) for v in rgb[:3])
        name = "Colour #%02x%02x%02x" % rgb
        self._paint_projected_active = False
        self._active_user_material_key = None
        self._custom_texture = (name, np.full((8, 8, 3), rgb, np.uint8))
        self._paint_projected_active = False
        self.t_source.blockSignals(True)
        self.t_source.setCurrentIndex(self.t_source.count() - 1)  # "Custom image…" without asking for a file
        self.t_source.blockSignals(False)
        self.set_mode("paint")
        self.mat_note.setText(f"Painting with {name}: click a wall or roof.")
        if hasattr(self, "_dt_sync_swatch"):
            self._dt_sync_swatch()
        self._ptx_sync_none()  # the Textures box marks what paints

    def _image_material(self):
        """Materials › Image…: your own picture, painted with the tile size that is set in the panel."""
        self.pick_own_pictures(tile=(self.t_w.shown(), self.t_h.shown()))

    # ------------------------------------------------------------------ Styles
    def _tray_styles(self, lay):
        from .sketchtools import FACE_STYLES

        face_sec = motion.CollapsibleSection("Face style", open_=True)
        self.style_buttons = {}
        for key, label in FACE_STYLES:
            b = QtWidgets.QRadioButton(label)
            b.setCursor(Qt.PointingHandCursor)
            b.setChecked(key == self.face_style)
            b.toggled.connect(lambda on, k=key: self.set_face_style(k) if on and self.face_style != k else None)
            face_sec.body_layout.addWidget(b)
            self.style_buttons[key] = b
        self.style_face_section = face_sec
        lay.addWidget(face_sec)

        edge_sec = motion.CollapsibleSection("Edges and background", open_=True)
        edge_sec.body_layout.addWidget(_mirror_check(QtWidgets.QCheckBox("Edges"), self.show_outlines))
        back = QtWidgets.QCheckBox("Back edges (dashed)")
        back.setToolTip("The edges behind the faces, as dashed lines (K)")
        back.setChecked(self.back_edges)
        back.toggled.connect(lambda on: self.set_back_edges(on) if on != self.back_edges else None)
        edge_sec.body_layout.addWidget(back)
        self.style_back_edges = back
        dark = QtWidgets.QCheckBox("Dark background")
        dark.setChecked(self.theme_name != "light")
        dark.toggled.connect(lambda on: self.set_theme("dark" if on else "light"))
        edge_sec.body_layout.addWidget(dark)
        self.style_dark = dark
        self.style_edges_section = edge_sec
        lay.addWidget(edge_sec)

    def _fill_styles(self):
        for key, b in self.style_buttons.items():
            if b.isChecked() != (key == self.face_style):
                b.blockSignals(True)
                b.setChecked(key == self.face_style)
                b.blockSignals(False)
        self.style_dark.blockSignals(True)
        self.style_dark.setChecked(self.theme_name != "light")
        self.style_dark.blockSignals(False)

    # ------------------------------------------------------------------ Tags
    def _tray_tags(self, lay):
        note = QtWidgets.QLabel("Tags are the app's layers: tick to show, Locked to keep things still, "
                                "double-click to rename.")
        note.setWordWrap(True)
        note.setProperty("muted", True)
        lay.addWidget(note)
        home = self.layers_box.parentWidget().layout()
        at = home.indexOf(self.layers_box)
        self.layers_box.setTitle("Tags (layers)")
        lay.addWidget(self.layers_box)  # the Layers box moves here; the Buildings page keeps a button to it
        self.layers_box.show()
        link = QtWidgets.QPushButton("Tags (layers)…")
        link.setToolTip("Layers are now Tags, in the panel tray on the right")
        link.clicked.connect(lambda: self.open_panel("tags"))
        self.tags_link = link
        if at >= 0:
            home.insertWidget(at, link)

    # ------------------------------------------------------------------ Levels / Storeys
    def _tray_storeys(self, lay):
        self._storey_busy = False
        self.storey_active_label = QtWidgets.QLabel("Working level: Ground (default)")
        self.storey_active_label.setWordWrap(True)
        self.storey_active_label.setProperty("muted", True)
        lay.addWidget(self.storey_active_label)

        self.storey_tree = QtWidgets.QTreeWidget()
        self.storey_tree.setObjectName("StoreyTree")
        self.storey_tree.setHeaderLabels(["Level", "Z", "Height"])
        self.storey_tree.setRootIsDecorated(False)
        self.storey_tree.setUniformRowHeights(True)
        self.storey_tree.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.storey_tree.setMinimumHeight(130)
        hdr = self.storey_tree.header()
        hdr.setStretchLastSection(False)
        hdr.setSectionResizeMode(0, QtWidgets.QHeaderView.Stretch)
        hdr.setSectionResizeMode(1, QtWidgets.QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(2, QtWidgets.QHeaderView.ResizeToContents)
        self.storey_tree.itemChanged.connect(self._storey_item_changed)
        self.storey_tree.itemDoubleClicked.connect(self._storey_item_double_clicked)
        lay.addWidget(self.storey_tree)

        hrow = QtWidgets.QHBoxLayout()
        hrow.addWidget(QtWidgets.QLabel("Height"))
        self.storey_height_edit = QtWidgets.QLineEdit("3.0m")
        self.storey_height_edit.setPlaceholderText("e.g. 3m, 10', 10'6\"")
        self.storey_height_edit.setToolTip("Floor-to-floor height for new levels (supports m, cm, mm, ft, in, e.g. 10'6\")")
        hrow.addWidget(self.storey_height_edit, 1)
        lay.addLayout(hrow)

        grid = QtWidgets.QGridLayout()
        grid.setSpacing(5)
        self.storey_add_btn = QtWidgets.QPushButton("Add Level")
        self.storey_add_btn.setToolTip("Add a new storey level above the top level (starts with Ground Floor)")
        self.storey_add_btn.clicked.connect(self._storey_add_clicked)

        self.storey_active_btn = QtWidgets.QPushButton("Set Active")
        self.storey_active_btn.setToolTip("Draw new buildings at this level's Z elevation")
        self.storey_active_btn.clicked.connect(self._storey_set_active_clicked)

        self.storey_solo_btn = QtWidgets.QPushButton("Solo")
        self.storey_solo_btn.setToolTip("Show only the selected level and hide all other levels")
        self.storey_solo_btn.clicked.connect(self._storey_solo_clicked)

        self.storey_show_all_btn = QtWidgets.QPushButton("Show All")
        self.storey_show_all_btn.setToolTip("Make every level visible")
        self.storey_show_all_btn.clicked.connect(self._storey_show_all_clicked)

        self.storey_slab_btn = QtWidgets.QPushButton("Add Slab")
        self.storey_slab_btn.setToolTip("Add a structural floor/roof slab at this level's Z elevation")
        self.storey_slab_btn.clicked.connect(self._storey_add_slab_clicked)

        self.storey_dup_btn = QtWidgets.QPushButton("Duplicate Up")
        self.storey_dup_btn.setToolTip("Copy all buildings and rooms on this level up onto a new upper level")
        self.storey_dup_btn.clicked.connect(self._storey_duplicate_up_clicked)

        self.storey_del_btn = QtWidgets.QPushButton("Delete Level")
        self.storey_del_btn.setToolTip("Remove the selected level (buildings stay in the model)")
        self.storey_del_btn.clicked.connect(self._storey_delete_clicked)

        self.storey_clear_active_btn = QtWidgets.QPushButton("Ground Plane")
        self.storey_clear_active_btn.setToolTip("Clear the active working level and return to the base ground elevation")
        self.storey_clear_active_btn.clicked.connect(self._storey_clear_active_clicked)

        buttons = (
            self.storey_add_btn, self.storey_active_btn,
            self.storey_solo_btn, self.storey_show_all_btn,
            self.storey_slab_btn, self.storey_dup_btn,
            self.storey_del_btn, self.storey_clear_active_btn,
        )
        for i, btn in enumerate(buttons):
            btn.setCursor(Qt.PointingHandCursor)
            grid.addWidget(btn, i // 2, i % 2)
        lay.addLayout(grid)

        note = QtWidgets.QLabel("Tick to show/hide a level. Double-click a level to make it the active drawing elevation.")
        note.setWordWrap(True)
        note.setProperty("muted", True)
        lay.addWidget(note)

    def _storey_selected_id(self) -> int | None:
        item = self.storey_tree.currentItem()
        if item is not None:
            sid = item.data(0, Qt.UserRole)
            if sid is not None:
                return int(sid)
        if self.project.active_storey_id is not None:
            return int(self.project.active_storey_id)
        return self.project.storeys[0].id if self.project.storeys else None

    def _storey_after_change(self, msg: str = "", select_sid: int | None = None):
        self._tray_sig.pop("storeys", None)
        self._tray_sig.pop("entity", None)
        self._tray_sig.pop("modelinfo", None)
        self._after_model_change()
        self._fill_storeys(select_sid=select_sid)
        if msg:
            self.statusBar().showMessage(msg)

    def _fill_storeys(self, select_sid: int | None = None):
        prj = self.project
        unit = getattr(prj, "display_unit", "m")
        prev_sid = select_sid
        if prev_sid is None and self.storey_tree.currentItem() is not None:
            prev_sid = self.storey_tree.currentItem().data(0, Qt.UserRole)
        active = prj.active_storey()
        if active is not None:
            self.storey_active_label.setText(
                f"Active: {active.name} ({units.format_length(active.elevation, unit=unit)})"
            )
        else:
            self.storey_active_label.setText("Working level: Ground (no active level)")
        self._storey_busy = True
        try:
            self.storey_tree.clear()
            selected_item = None
            for st in reversed(prj.storeys):  # top floor first, Ground Floor at the bottom
                prefix = "● " if prj.active_storey_id == st.id else ""
                item = QtWidgets.QTreeWidgetItem([
                    f"{prefix}{st.name}",
                    units.format_length(st.elevation, unit=unit),
                    units.format_length(st.height, unit=unit),
                ])
                item.setData(0, Qt.UserRole, int(st.id))
                item.setFlags(item.flags() | Qt.ItemIsUserCheckable | Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                item.setCheckState(0, Qt.Checked if st.visible else Qt.Unchecked)
                if prj.active_storey_id == st.id:
                    font = item.font(0)
                    font.setBold(True)
                    for col in range(3):
                        item.setFont(col, font)
                cnt_b = len(prj.storey_buildings(st.id))
                cnt_r = len(prj.storey_rooms(st.id))
                item.setToolTip(
                    0,
                    f"{st.name} · Z={units.format_length(st.elevation, unit=unit)} · "
                    f"H={units.format_length(st.height, unit=unit)} · {cnt_b} building(s), {cnt_r} room(s)",
                )
                self.storey_tree.addTopLevelItem(item)
                if prev_sid is not None and int(prev_sid) == int(st.id):
                    selected_item = item
            if selected_item is None and self.storey_tree.topLevelItemCount() > 0:
                if active is not None:
                    for i in range(self.storey_tree.topLevelItemCount()):
                        it = self.storey_tree.topLevelItem(i)
                        if it.data(0, Qt.UserRole) == active.id:
                            selected_item = it
                            break
                if selected_item is None:
                    selected_item = self.storey_tree.topLevelItem(0)
            if selected_item is not None:
                self.storey_tree.setCurrentItem(selected_item)
        finally:
            self._storey_busy = False
        has_levels = bool(prj.storeys)
        for btn in (self.storey_active_btn, self.storey_solo_btn, self.storey_show_all_btn,
                    self.storey_slab_btn, self.storey_dup_btn, self.storey_del_btn):
            btn.setEnabled(has_levels)
        self.storey_clear_active_btn.setEnabled(active is not None)

    def _storey_parse_height(self) -> float:
        text = self.storey_height_edit.text().strip()
        if not text:
            return 3.0
        try:
            h = float(cad.parse_length(text))
            return h if h > 0 else 3.0
        except cad.CadInputError:
            return 3.0

    def _storey_item_changed(self, item, column):
        if self._storey_busy or column != 0:
            return
        sid = item.data(0, Qt.UserRole)
        if sid is None:
            return
        visible = item.checkState(0) == Qt.Checked
        st = self.project.storey(int(sid))
        if st is None or st.visible == visible:
            return
        self.project.set_storey_visible(int(sid), visible)
        state = "shown" if visible else "hidden"
        self._storey_after_change(f"Level '{st.name}' {state} (Ctrl+Z to undo)", select_sid=int(sid))

    def _storey_item_double_clicked(self, item, _column):
        sid = item.data(0, Qt.UserRole)
        if sid is None:
            return
        st = self.project.set_active_storey(int(sid))
        unit = getattr(self.project, "display_unit", "m")
        self._storey_after_change(
            f"Active working level: {st.name} (Z = {units.format_length(st.elevation, unit=unit)})",
            select_sid=st.id,
        )

    def _storey_add_clicked(self):
        h = self._storey_parse_height()
        if not self.project.storeys:
            self.project.init_default_storeys(height=h)
            st = self.project.storeys[0]
        else:
            st = self.project.add_storey(height=h)
        unit = getattr(self.project, "display_unit", "m")
        self._storey_after_change(
            f"Added level '{st.name}' at {units.format_length(st.elevation, unit=unit)} (Ctrl+Z to undo)",
            select_sid=st.id,
        )

    def _storey_set_active_clicked(self):
        sid = self._storey_selected_id()
        if sid is None:
            return
        st = self.project.set_active_storey(sid)
        unit = getattr(self.project, "display_unit", "m")
        self._storey_after_change(
            f"Active working level: {st.name} (Z = {units.format_length(st.elevation, unit=unit)})",
            select_sid=st.id,
        )

    def _storey_clear_active_clicked(self):
        self.project.set_active_storey(None)
        self._storey_after_change("Active level cleared (drawing on base ground)")

    def _storey_solo_clicked(self):
        sid = self._storey_selected_id()
        if sid is None:
            return
        st = self.project.solo_storey(sid)
        self._storey_after_change(f"Solo level: {st.name} (Ctrl+Z to undo)", select_sid=st.id)

    def _storey_show_all_clicked(self):
        self.project.show_all_storeys()
        self._storey_after_change("All levels shown (Ctrl+Z to undo)")

    def _storey_add_slab_clicked(self):
        sid = self._storey_selected_id()
        if sid is None:
            return
        try:
            slab = self.project.add_floor_slab(sid)
        except ValueError as e:
            self.statusBar().showMessage(str(e))
            return
        self._storey_after_change(f"Added slab '{slab.name}' (Ctrl+Z to undo)", select_sid=sid)

    def _storey_duplicate_up_clicked(self):
        sid = self._storey_selected_id()
        if sid is None:
            return
        dst = self.project.duplicate_storey_up(sid)
        unit = getattr(self.project, "display_unit", "m")
        self._storey_after_change(
            f"Duplicated level up to '{dst.name}' at {units.format_length(dst.elevation, unit=unit)} (Ctrl+Z to undo)",
            select_sid=dst.id,
        )

    def _storey_delete_clicked(self):
        sid = self._storey_selected_id()
        if sid is None:
            return
        gone = self.project.remove_storey(sid)
        self._storey_after_change(f"Deleted level '{gone.name}' (Ctrl+Z to undo)")

    # ------------------------------------------------------------------ Shadows
    def _tray_shadows(self, lay):
        on = _mirror_check(QtWidgets.QCheckBox("Show shadows"), self.sun_on)
        lay.addWidget(on)
        f = QtWidgets.QFormLayout()
        self.sh_time = QtWidgets.QSlider(Qt.Horizontal)
        self.sh_time.setRange(self.sun_time.minimum(), self.sun_time.maximum())
        self.sh_time.setValue(self.sun_time.value())
        self.sh_time.valueChanged.connect(lambda v: self.sun_time.setValue(v) if self.sun_time.value() != v else None)
        self.sun_time.valueChanged.connect(lambda v: self.sh_time.setValue(v) if self.sh_time.value() != v else None)
        self.sh_time_label = QtWidgets.QLabel()
        self.sun_time.valueChanged.connect(lambda v: self.sh_time_label.setText(f"{v // 4:02d}:{(v % 4) * 15:02d}"))
        self.sh_time_label.setText(f"{self.sun_time.value() // 4:02d}:{(self.sun_time.value() % 4) * 15:02d}")
        self.sh_date = QtWidgets.QDateEdit(self.sun_date.date())
        self.sh_date.setCalendarPopup(True)
        self.sh_date.setDisplayFormat("d MMMM")
        self.sh_date.dateChanged.connect(lambda d: self.sun_date.setDate(d) if self.sun_date.date() != d else None)
        self.sun_date.dateChanged.connect(lambda d: self.sh_date.setDate(d) if self.sh_date.date() != d else None)
        self.sh_lat = QtWidgets.QDoubleSpinBox(suffix="°", decimals=2, minimum=-89, maximum=89, singleStep=0.5)
        self.sh_lat.setValue(self.sun_lat.value())
        self.sh_lat.valueChanged.connect(lambda v: self.sun_lat.setValue(v) if self.sun_lat.value() != v else None)
        self.sun_lat.valueChanged.connect(lambda v: self.sh_lat.setValue(v) if self.sh_lat.value() != v else None)
        f.addRow("Time", self.sh_time)
        f.addRow("", self.sh_time_label)
        f.addRow("Date", self.sh_date)
        f.addRow("Latitude", self.sh_lat)
        lay.addLayout(f)
        loc = QtWidgets.QPushButton("Use the model's location…")
        loc.setToolTip("Set where the model is on Earth (the latitude follows)")
        loc.clicked.connect(self._shadow_location)
        lay.addWidget(loc)
        note = QtWidgets.QLabel("Buildings cast shadows on the ground; copies of components that face the camera "
                                "cast theirs too (facing the sun when Shadows face sun is on).")
        note.setWordWrap(True)
        note.setProperty("muted", True)
        lay.addWidget(note)

    def _shadow_location(self):
        if self.ask_location():
            lat = self.project.location.lat
            if lat is not None:
                self.sun_lat.setValue(float(lat))

    # ------------------------------------------------------------------ Scenes
    def _tray_scenes(self, lay):
        self._filling_scenes = False
        self._scene_props_busy = False
        self.scene_list = QtWidgets.QListWidget()
        self.scene_list.setObjectName("ScenesListWidget")
        self.scene_list.setVerticalScrollMode(QtWidgets.QAbstractItemView.ScrollPerPixel)
        self.scene_list.setMinimumHeight(120)
        self.scene_list.itemDoubleClicked.connect(lambda it: self.go_to_scene(self.scene_list.row(it)))
        self.scene_list.itemChanged.connect(self._on_scene_include_toggled)
        self.scene_list.currentRowChanged.connect(lambda _row: self._sync_scene_prop_checks())
        lay.addWidget(self.scene_list)
        grid = QtWidgets.QGridLayout()
        grid.setSpacing(4)
        buttons = (("Add", lambda: (self.add_scene_now(), self._scenes_changed()), "Save current state as a new scene"),
                   ("Go to", lambda: self._scene_do(self.go_to_scene), "Switch to the selected scene (or double-click it)"),
                   ("Update", lambda: self._scene_do(self._update_scene),
                    "Recapture enabled properties into the selected scene (Ctrl+Z to undo)"),
                   ("Rename…", lambda: self._scene_do(self._rename_scene), "Rename the selected scene"),
                   ("Move up", lambda: self._scene_move(-1), "Move scene earlier in the tab bar"),
                   ("Move down", lambda: self._scene_move(1), "Move scene later in the tab bar"),
                   ("Delete", lambda: self._scene_do(self._delete_scene), "Delete the selected scene"))
        for i, (text, fn, tip) in enumerate(buttons):
            b = QtWidgets.QPushButton(text)
            b.setToolTip(tip)
            b.setCursor(Qt.PointingHandCursor)
            b.clicked.connect(fn)
            if text == "Update":
                b.setObjectName("SceneUpdateBtn")
                self.scene_update_btn = b
            grid.addWidget(b, i // 2, i % 2)
        lay.addLayout(grid)
        if hasattr(self, "_build_walkthrough_controls"):
            self._build_walkthrough_controls(lay)

        props_sec = motion.CollapsibleSection("Properties to save", open_=True)
        props_grid = QtWidgets.QGridLayout()
        props_grid.setContentsMargins(0, 2, 0, 2)
        props_grid.setHorizontalSpacing(8)
        props_grid.setVerticalSpacing(3)
        prop_specs = (
            ("include_camera", "Camera", "Save and restore camera location & projection"),
            ("include_hidden", "Hidden", "Save and restore hidden buildings, models & roofs"),
            ("include_tags", "Tags", "Save and restore tag (layer) visibility states"),
            ("include_section", "Section", "Save and restore active section plane & cut state"),
            ("include_style", "Style / Fog", "Save and restore face style, X-Ray, Back Edges & Fog"),
            ("include_shadows", "Shadows", "Save and restore shadows on/off, sun date, time & latitude"),
            ("include_axes", "Axes", "Save and restore active drawing axes"),
        )
        self.scene_prop_checks = {}
        for idx, (flag, label, tip) in enumerate(prop_specs):
            chk = QtWidgets.QCheckBox(label)
            chk.setObjectName(f"SceneProp_{flag}")
            chk.setToolTip(tip)
            chk.setChecked(True)
            chk.setEnabled(False)
            chk.toggled.connect(lambda on, f=flag: self._scene_prop_toggled(f, on))
            props_grid.addWidget(chk, idx // 2, idx % 2)
            self.scene_prop_checks[flag] = chk
        props_sec.body_layout.addLayout(props_grid)
        self.scene_props_section = props_sec
        lay.addWidget(props_sec)

    def _sync_scene_prop_checks(self):
        checks = getattr(self, "scene_prop_checks", None)
        if not checks:
            return
        row = self.scene_list.currentRow() if hasattr(self, "scene_list") else -1
        scenes = getattr(self.project, "scenes", [])
        has_scene = 0 <= row < len(scenes)
        scene = scenes[row] if has_scene else None
        self._scene_props_busy = True
        try:
            for flag, chk in checks.items():
                chk.setEnabled(has_scene)
                chk.setChecked(bool(scene.get(flag, True)) if scene is not None else True)
            if getattr(self, "scene_update_btn", None) is not None:
                self.scene_update_btn.setEnabled(has_scene)
        finally:
            self._scene_props_busy = False

    def _scene_prop_toggled(self, flag: str, on: bool):
        if getattr(self, "_scene_props_busy", False):
            return
        row = self.scene_list.currentRow()
        scenes = getattr(self.project, "scenes", [])
        if 0 <= row < len(scenes):
            self.project.update_scene(row, **{flag: bool(on)})

    def _fill_scenes(self):
        row = self.scene_list.currentRow()
        if row < 0 and getattr(self, "_current_scene", None) is not None:
            row = int(self._current_scene)
        self._filling_scenes = True
        self.scene_list.blockSignals(True)
        try:
            self.scene_list.clear()
            for s in self.project.scenes:
                it = QtWidgets.QListWidgetItem(s["name"])
                it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
                it.setCheckState(Qt.Checked if bool(s.get("include_in_animation", True)) else Qt.Unchecked)
                it.setToolTip("Double-click to view · tick to include in walkthrough animation")
                self.scene_list.addItem(it)
            if self.scene_list.count():
                self.scene_list.setCurrentRow(min(max(row, 0), self.scene_list.count() - 1))
        finally:
            self.scene_list.blockSignals(False)
            self._filling_scenes = False
        self._sync_scene_prop_checks()
        if hasattr(self, "_sync_walkthrough_ui"):
            self._sync_walkthrough_ui()

    def _on_scene_include_toggled(self, item):
        if getattr(self, "_filling_scenes", False):
            return
        i = self.scene_list.row(item)
        scenes = self.project.scenes
        if 0 <= i < len(scenes):
            scenes[i]["include_in_animation"] = item.checkState() == Qt.Checked
            if hasattr(self, "_sync_walkthrough_ui"):
                self._sync_walkthrough_ui()

    def _scenes_changed(self):
        self._tray_sig.pop("scenes", None)
        self.refresh()
        if hasattr(self, "_fill_scenes") and hasattr(self, "scene_list") and not self.tray_dock.isVisible():
            self._fill_scenes()
        if hasattr(self, "_sync_walkthrough_ui"):
            self._sync_walkthrough_ui()

    def _scene_do(self, fn):
        i = self.scene_list.currentRow()
        if 0 <= i < len(self.project.scenes):
            fn(i)
            self._scenes_changed()

    def _scene_move(self, step):
        i = self.scene_list.currentRow()
        j = i + step
        scenes = self.project.scenes
        if 0 <= i < len(scenes) and 0 <= j < len(scenes):
            scenes[i], scenes[j] = scenes[j], scenes[i]
            self._refresh_scenes_bar(force=True)
            self._scenes_changed()
            self.scene_list.setCurrentRow(j)

    # ------------------------------------------------------------------ Display
    def _tray_display(self, lay):
        v = lay
        axes = QtWidgets.QCheckBox("Axes (corner)")
        axes.setChecked(bool(self.plotter.renderer.axes_enabled))
        axes.toggled.connect(self._show_axes)
        v.addWidget(_mirror_check(QtWidgets.QCheckBox("Axes"), self.show_axes_act))
        v.addWidget(axes)
        v.addWidget(_mirror_check(QtWidgets.QCheckBox("Ground and grid"), self.show_ground))
        v.addWidget(_mirror_check(QtWidgets.QCheckBox("Edges"), self.show_outlines))
        v.addWidget(_mirror_check(QtWidgets.QCheckBox("Scan points"), self.show_points))
        if hasattr(self, "section_cut_act"):
            v.addWidget(_mirror_check(QtWidgets.QCheckBox("Section cut"), self.section_cut_act))
            v.addWidget(_mirror_check(QtWidgets.QCheckBox("Section plane"), self.section_plane_act))
        if hasattr(self, "section_fill_act"):
            fill_row = QtWidgets.QHBoxLayout()
            fill_row.setSpacing(6)
            fill_row.addWidget(_mirror_check(QtWidgets.QCheckBox("Section fill"), self.section_fill_act))
            self.section_fill_color_btn = QtWidgets.QPushButton("Color")
            self.section_fill_color_btn.setFixedWidth(64)
            self.section_fill_color_btn.setToolTip("Architectural poche fill colour for active section cuts")
            self.section_fill_color_btn.clicked.connect(self.pick_section_fill_color)
            fill_row.addWidget(self.section_fill_color_btn)
            v.addLayout(fill_row)
            sec_hdr = QtWidgets.QLabel("Section Planes")
            sec_hdr.setProperty("muted", True)
            v.addWidget(sec_hdr)
            self.section_list = QtWidgets.QListWidget()
            self.section_list.setMaximumHeight(120)
            self.section_list.setToolTip("Named section planes (double-click to toggle Active cut)")
            self.section_list.currentItemChanged.connect(self._section_list_selected)
            self.section_list.itemDoubleClicked.connect(lambda *_: self._section_tray_toggle_active())
            v.addWidget(self.section_list)
            sec_r1 = QtWidgets.QHBoxLayout()
            sec_r1.setSpacing(4)
            self.sec_add_btn = QtWidgets.QPushButton("+ Add")
            self.sec_add_btn.clicked.connect(self.add_section_plane_dialog)
            self.sec_active_btn = QtWidgets.QPushButton("Active")
            self.sec_active_btn.setToolTip("Toggle whether the selected section plane cuts the model")
            self.sec_active_btn.clicked.connect(self._section_tray_toggle_active)
            self.sec_vis_btn = QtWidgets.QPushButton("Visible")
            self.sec_vis_btn.setToolTip("Show or hide the selected section plane frame")
            self.sec_vis_btn.clicked.connect(self._section_tray_toggle_visible)
            for btn in (self.sec_add_btn, self.sec_active_btn, self.sec_vis_btn):
                sec_r1.addWidget(btn)
            v.addLayout(sec_r1)
            sec_r2 = QtWidgets.QHBoxLayout()
            sec_r2.setSpacing(4)
            self.sec_rev_btn = QtWidgets.QPushButton("Reverse")
            self.sec_rev_btn.setToolTip("Flip the cut direction of the selected section plane")
            self.sec_rev_btn.clicked.connect(self._section_tray_reverse)
            self.sec_align_btn = QtWidgets.QPushButton("Align View")
            self.sec_align_btn.setToolTip("Look straight into the selected section plane")
            self.sec_align_btn.clicked.connect(self._section_tray_align)
            self.sec_del_btn = QtWidgets.QPushButton("Delete")
            self.sec_del_btn.setToolTip("Delete the selected section plane (Ctrl+Z to undo)")
            self.sec_del_btn.clicked.connect(self._section_tray_delete)
            for btn in (self.sec_rev_btn, self.sec_align_btn, self.sec_del_btn):
                sec_r2.addWidget(btn)
            v.addLayout(sec_r2)
            self._fill_display()
        if hasattr(self, "rail_labels_act"):
            v.addWidget(_mirror_check(QtWidgets.QCheckBox("Tool names on the rail"), self.rail_labels_act))
        v.addWidget(_mirror_check(QtWidgets.QCheckBox("Animations"), self.motion_act))
        show = QtWidgets.QPushButton("Show everything hidden")
        show.clicked.connect(self._show_all_hidden)
        v.addWidget(show)
        if hasattr(self, "_build_lighting_display_section"):
            self._build_lighting_display_section(v)

    def _fill_display(self):
        if hasattr(self, "_sync_lighting_panel"):
            self._sync_lighting_panel()

    def _selected_tray_section_id(self) -> int | None:
        lst = getattr(self, "section_list", None)
        if lst is None:
            return getattr(self, "_selected_section_id", None)
        it = lst.currentItem()
        if it is not None:
            sid = it.data(Qt.UserRole)
            if sid is not None:
                return int(sid)
        return getattr(self, "_selected_section_id", None)

    def _section_list_selected(self, cur, _prev=None):
        if cur is None:
            return
        sid = cur.data(Qt.UserRole)
        if sid is not None and getattr(self, "_selected_section_id", None) != int(sid):
            self._selected_section_id = int(sid)
            sp = self.project.section_plane_by_id(int(sid))
            if sp is not None:
                self.section = {
                    "id": int(sp["id"]),
                    "name": str(sp["name"]),
                    "symbol": str(sp["symbol"]),
                    "origin": np.asarray(sp["origin"], float),
                    "normal": np.asarray(sp["normal"], float),
                    "active": bool(sp.get("active", True)),
                    "visible": bool(sp.get("visible", True)),
                }

    def _section_tray_toggle_active(self):
        sid = self._selected_tray_section_id()
        if sid is None:
            return
        sp = self.project.section_plane_by_id(sid)
        if sp is not None:
            self.set_section_plane_active(sid, not sp.get("active", True))

    def _section_tray_toggle_visible(self):
        sid = self._selected_tray_section_id()
        if sid is None:
            return
        sp = self.project.section_plane_by_id(sid)
        if sp is not None:
            self.set_section_plane_visible(sid, not sp.get("visible", True))

    def _section_tray_reverse(self):
        sid = self._selected_tray_section_id()
        if sid is not None:
            self.reverse_section_plane(sid)

    def _section_tray_align(self):
        sid = self._selected_tray_section_id()
        if sid is not None:
            self.align_view_to_section(sid)

    def _section_tray_delete(self):
        sid = self._selected_tray_section_id()
        if sid is not None:
            self.delete_section_plane(sid)

    def _fill_display(self):
        lst = getattr(self, "section_list", None)
        if lst is None:
            return
        prj = self.project
        color = str(getattr(prj, "section_fill_color", "#262b33"))
        btn = getattr(self, "section_fill_color_btn", None)
        if btn is not None:
            qc = QtGui.QColor(color)
            fg = "#ffffff" if qc.isValid() and qc.lightness() < 128 else "#111111"
            btn.setStyleSheet(f"background:{color}; color:{fg}; border:1px solid #555; border-radius:4px;")
        want_sid = getattr(self, "_selected_section_id", None)
        lst.blockSignals(True)
        lst.clear()
        sel_row = -1
        for i, sp in enumerate(getattr(prj, "section_planes", ())):
            flags = []
            if sp.get("active", True):
                flags.append("Active")
            else:
                flags.append("Off")
            if not sp.get("visible", True):
                flags.append("Hidden")
            item = QtWidgets.QListWidgetItem(f"[{sp['symbol']}] {sp['name']} ({' · '.join(flags)})")
            item.setData(Qt.UserRole, int(sp["id"]))
            lst.addItem(item)
            if want_sid is not None and int(sp["id"]) == int(want_sid):
                sel_row = i
        if sel_row >= 0:
            lst.setCurrentRow(sel_row)
        elif lst.count():
            lst.setCurrentRow(0)
        lst.blockSignals(False)
        has_planes = lst.count() > 0
        for bname in ("sec_active_btn", "sec_vis_btn", "sec_rev_btn", "sec_align_btn", "sec_del_btn"):
            w = getattr(self, bname, None)
            if w is not None:
                w.setEnabled(has_planes)

    def _refresh_section_tray(self):
        if hasattr(self, "_tray_sig"):
            self._tray_sig.pop("display", None)
        self._fill_display()

    def _show_axes(self, on):
        widget = getattr(self.plotter.renderer, "axes_widget", None)
        if widget is not None:
            widget.SetEnabled(bool(on))
        elif on:
            self.plotter.add_axes(viewport=(0.86, 0.0, 1.0, 0.14))
        self.plotter.render()

    def _show_all_hidden(self):
        self.hidden_ids.clear()
        self.hidden_models.clear()
        self.render_model()
        self.render_stickers()
        self.render_outlines()
        self._tree_timer.start()

    # ------------------------------------------------------------------ Soften / Smooth
    def _tray_soften(self, lay):
        f = QtWidgets.QFormLayout()
        self.soft_slider = QtWidgets.QSlider(Qt.Horizontal)
        self.soft_slider.setRange(0, 180)
        self.soft_slider.setValue(int(self.soften_angle))
        self.soft_label = QtWidgets.QLabel(f"{self.soften_angle:.0f}°")
        self.soft_slider.valueChanged.connect(lambda v: self.soft_label.setText(f"{v}°"))
        self.soft_slider.sliderReleased.connect(self._soften_changed)
        f.addRow("Angle between normals", self.soft_slider)
        f.addRow("", self.soft_label)
        lay.addLayout(f)
        self.smooth_box = QtWidgets.QCheckBox("Smooth normals")
        self.smooth_box.setToolTip("Shade curved surfaces smoothly where faces meet at less than the angle")
        self.smooth_box.toggled.connect(lambda *_: self._soften_changed())
        lay.addWidget(self.smooth_box)
        note = QtWidgets.QLabel("Edges where faces fold by less than the angle are softened (not drawn in Hidden "
                                "line, Wireframe and X-ray). Smooth normals shades those faces as one curved "
                                "surface.")
        note.setWordWrap(True)
        note.setProperty("muted", True)
        lay.addWidget(note)

    def _soften_changed(self):
        """The slider or the box was used: the whole view (what is selected comes first: ui/soften_part.py)."""
        self.set_soften(self.soft_slider.value(), self.smooth_box.isChecked())

    def set_soften(self, angle, smooth=None):
        self.soften_angle = float(angle)
        if smooth is not None:
            self.smooth_normals = bool(smooth)
        self._edge_cache = {}
        self.render_model()
        if hasattr(self, "_render_style_edges"):
            self._render_style_edges()
            self.plotter.render()

    def _smooth_on(self) -> bool:
        return bool(getattr(self, "smooth_normals", False))

    def _shading_kw(self) -> dict:
        if not self._smooth_on():
            return {"smooth_shading": False}
        return {"smooth_shading": True, "split_sharp_edges": True, "feature_angle": float(self.soften_angle)}

    # ------------------------------------------------------------------ Model Info
    def _tray_modelinfo(self, lay):
        f = QtWidgets.QFormLayout()
        self.mi_name = QtWidgets.QLineEdit()
        self.mi_name.setPlaceholderText("Untitled design")
        self.mi_name.editingFinished.connect(self._model_name_changed)
        self.mi_desc = QtWidgets.QPlainTextEdit()
        self.mi_desc.setFixedHeight(60)
        self.mi_desc.setTabChangesFocus(True)
        save = QtWidgets.QPushButton("Save description")
        save.clicked.connect(lambda: setattr(self.project, "description", self.mi_desc.toPlainText().strip()))
        self.mi_loc = QtWidgets.QLabel()
        self.mi_loc.setWordWrap(True)
        loc = QtWidgets.QPushButton("Location…")
        loc.clicked.connect(lambda: (self.ask_location(), self._tray_sig.pop("modelinfo", None), self.refresh()))
        self.mi_stats = QtWidgets.QLabel()
        self.mi_stats.setWordWrap(True)
        self.mi_file = QtWidgets.QLabel()
        self.mi_file.setWordWrap(True)
        self.mi_file.setProperty("muted", True)
        self.mi_units = QtWidgets.QComboBox()
        self.mi_units.setObjectName("ModelUnitsCombo")
        for code in units.UNIT_MODES:
            self.mi_units.addItem(units.UNIT_LABELS[code], code)
        self.mi_units.currentIndexChanged.connect(self._model_unit_changed)
        f.addRow("Name", self.mi_name)
        f.addRow("Description", self.mi_desc)
        f.addRow("", save)
        f.addRow("Units", self.mi_units)
        f.addRow("Location", self.mi_loc)
        f.addRow("", loc)
        lay.addLayout(f)
        stats_sec = motion.CollapsibleSection("Statistics & maintenance", open_=True)
        stats_sec.body_layout.addWidget(self.mi_stats)
        purge = QtWidgets.QPushButton("Purge unused components")
        purge.setCursor(Qt.PointingHandCursor)
        purge.clicked.connect(self._purge_components)
        stats_sec.body_layout.addWidget(purge)
        small = QtWidgets.QPushButton("Make the model compact…")
        small.setCursor(Qt.PointingHandCursor)
        small.setToolTip("A smaller file and a lighter model for slower PCs, with the textures locked")
        small.clicked.connect(lambda: self.compact_dialog())
        stats_sec.body_layout.addWidget(small)
        stats_sec.body_layout.addWidget(self.mi_file)
        self.mi_stats_section = stats_sec
        lay.addWidget(stats_sec)

    def _model_name_changed(self):
        self.project.title = self.mi_name.text().strip()
        self.top_bar.set_file_name(self.project.display_title)

    def _model_unit_changed(self, idx: int):
        code = self.mi_units.itemData(idx)
        if code and code != getattr(self.project, "display_unit", "m"):
            self.set_display_unit(str(code))

    def set_display_unit(self, unit: str) -> str:
        """Change the active project's display unit mode and refresh formatted panels & 3D dimensions."""
        norm = self.project.set_display_unit(unit)
        if hasattr(self, "mi_units"):
            i = self.mi_units.findData(norm)
            if i >= 0 and self.mi_units.currentIndex() != i:
                self.mi_units.blockSignals(True)
                self.mi_units.setCurrentIndex(i)
                self.mi_units.blockSignals(False)
        for key in ("modelinfo", "entity", "storeys"):
            self._tray_sig.pop(key, None)
        if hasattr(self, "render_outlines"):
            self.render_outlines()
        self.refresh()
        self.statusBar().showMessage(f"Model units: {units.UNIT_LABELS.get(norm, norm)}")
        return norm

    def _fill_modelinfo(self):
        prj = self.project
        if not self.mi_name.hasFocus():
            self.mi_name.setText(prj.title)
        if not self.mi_desc.hasFocus():
            self.mi_desc.setPlainText(getattr(prj, "description", ""))
        unit = getattr(prj, "display_unit", "m")
        idx = self.mi_units.findData(unit)
        if idx >= 0 and self.mi_units.currentIndex() != idx:
            self.mi_units.blockSignals(True)
            self.mi_units.setCurrentIndex(idx)
            self.mi_units.blockSignals(False)
        self.mi_loc.setText(prj.location.describe() if prj.location.is_set else "Not set")
        tris = sum(m.triangles for m in prj.models)
        n_comp = sum(1 for g in prj.groups if g.is_component)
        stats = [("Buildings", len(prj.buildings)), ("Models", len(prj.models)),
                 ("Model triangles", f"{tris:,}"), ("Groups", len(prj.groups) - n_comp),
                 ("Component copies", n_comp), ("Component definitions", len(prj.definitions)),
                 ("Stickers", len(prj.stickers)), ("Tags (layers)", len(prj.layers)), ("Scenes", len(prj.scenes)),
                 ("Text labels", len(prj.annotations))]
        if getattr(prj, "storeys", None):
            stats.append(("Levels / Storeys", len(prj.storeys)))
        self.mi_stats.setText("<br>".join(f"{k}: <b>{v}</b>" for k, v in stats))
        self.mi_file.setText(f"Data file: {prj.source}" if prj.source else "")

    # ------------------------------------------------------------------ Outliner & Fog (ui/sketchup_pro_panels.py)
    def _tray_outliner(self, lay):
        builder = getattr(self, "_build_outliner_panel", None)
        if callable(builder):
            builder(lay)
            return
        note = QtWidgets.QLabel("Outliner: hierarchical tree of every group, component, building and 3D model.")
        note.setWordWrap(True)
        note.setProperty("muted", True)
        lay.addWidget(note)

    def _fill_outliner(self):
        fn = getattr(self, "refresh_outliner", None)
        if callable(fn):
            fn()

    def _tray_fog(self, lay):
        builder = getattr(self, "_build_fog_panel", None)
        if callable(builder):
            builder(lay)
            return
        note = QtWidgets.QLabel("Fog: atmospheric distance fog controls for the 3D viewport.")
        note.setWordWrap(True)
        note.setProperty("muted", True)
        lay.addWidget(note)

    def _fill_fog(self):
        fn = getattr(self, "_supro_sync_fog_widgets", None)
        if callable(fn):
            fn()
