"""SketchUp's Large Tool Set: a tall movable bar of tools, two per row, in SketchUp's groups split by lines (a mixin for
the main window).

The buttons are the window's own actions (the tool actions, Make Component, Zoom Extents, Previous view), so a tool
picked here is the tool picked on the rail, in ☰ Tools and by its key. Sandbox and Solid Tools open their menus beside
the button; Flip is ui/flip_planes.py; Mirror and Axes run their commands; 2 Point Arc is ui/arc_two.py; Freehand, Arc (from the centre)
and Pie live in ui/sketchup_draw_tools.py, so every single Large Tool Set button is live. The icons are our own line
drawings (icons/su-*.svg) or the app's, never SketchUp's art.

Options (☰ View › Toolbars): the Large Tool Set, the drawing tools rail and the panel icons each on or off, the
SketchUp layout (Large Tool Set + Default Tray) and the PostTerra layout in one click, and the tool's one-line
instruction in the status bar, as SketchUp's bottom line. The bar's edge is kept like the rail's (store.bar_place
"lts"); what is shown is kept under "su/toolbars/…".

Hooks (no method here shares a name with another window part: tests/test_window_parts.py): gui calls
``_init_large_tool_set`` (after ☰ Tools is arranged), ``_lts_present_widgets`` and ``_retint_su_panels`` (with
ui/default_tray.py); ``_bars`` and ``BAR_ORDER`` in gui know the bar as "lts".
"""
from __future__ import annotations

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from . import store
from . import theme as th
from .toolrail import RailBar, ToolRail

# (slug, SketchUp's name, how), in SketchUp's groups. how: "tool:<mode>" the window's tool action, "act:<attribute>"
# one of the window's actions, "menu:<attribute>" a menu opened beside the button, "cmd:<command>" a typed command,
# None: no SketchMapper tool (a greyed button whose tooltip says so)
LARGE_TOOL_SET = (
    (("select", "Select", "tool:select"), ("lasso", "Lasso", "tool:lasso"), ("paint", "Paint Bucket", "tool:paint"),
     ("eraser", "Eraser", "tool:eraser"), ("tag", "Tag", "tool:tagtool"),
     ("make_component", "Make Component", "act:make_component_act")),
    (("line", "Line", "tool:line"), ("freehand", "Freehand", "tool:freehand"), ("rect", "Rectangle", "tool:rect"),
     ("rrect", "Rotated Rectangle", "tool:rrect"), ("circle", "Circle", "tool:circle"),
     ("polygon", "Polygon", "tool:ngon"), ("arc", "Arc", "tool:arc_center"), ("arc2", "2 Point Arc", "tool:arc2"),
     ("arc3", "3 Point Arc", "tool:arc3"), ("pie", "Pie", "tool:pie")),
    (("move", "Move", "tool:movebld"), ("pushpull", "Push/Pull", "tool:pushpull"),
     ("rotate", "Rotate", "tool:rotatebld"), ("followme", "Follow Me", "tool:followme"),
     ("scale", "Scale", "tool:scalebld"), ("offset", "Offset", "tool:offset"),
     ("flip", "Flip", "tool:flip"), ("mirror", "Mirror", "cmd:mirror")),
    (("tape", "Tape Measure", "tool:tape"), ("dimension", "Dimension", "tool:dimension"),
     ("protractor", "Protractor", "tool:protractor"), ("text", "Text", "tool:text"), ("axes", "Axes", "cmd:axes"),
     ("text3d", "3D Text", "tool:text3d")),
    (("orbit", "Orbit", "tool:orbit"), ("pan", "Pan", "tool:pan"), ("zoom", "Zoom", "tool:zoom"),
     ("zoomwin", "Zoom Window", "tool:zoomwin"), ("zoom_extents", "Zoom Extents", "act:zoom_extents_act"),
     ("previous", "Previous", "act:previous_view_act")),
    (("poscam", "Position Camera", "tool:poscam"), ("walk", "Walk", "tool:walk"), ("look", "Look Around", "tool:look"),
     ("section", "Section Plane", "tool:section")),
    (("sandbox", "Sandbox", "menu:sandbox_menu"), ("solid", "Solid Tools", "menu:solid_tools_menu")),
)

# the icon of each button: the app's own where the action has one, else ours (icons/su-*.svg)
ICONS = {
    "select": "pointer", "lasso": "su-lasso", "paint": "bucket", "eraser": "eraser", "tag": "tag",
    "make_component": "su-make-component", "line": "line", "freehand": "su-freehand", "rect": "square",
    "rrect": "su-rect-rotated", "circle": "circle", "polygon": "polygon", "arc": "su-arc", "arc2": "su-arc-2pt",
    "arc3": "su-arc-3pt", "pie": "su-pie", "move": "arrows-move", "pushpull": "arrow-autofit-height",
    "rotate": "rotate-clockwise", "followme": "su-follow-me", "scale": "arrows-maximize", "offset": "offset",
    "flip": "su-flip", "mirror": "su-mirror", "tape": "ruler-measure", "dimension": "su-dimension",
    "protractor": "su-protractor", "text": "typography", "axes": "su-axes", "text3d": "su-text-3d",
    "orbit": "rotate-360", "pan": "su-pan", "zoom": "su-zoom", "zoomwin": "su-zoom-window",
    "zoom_extents": "su-zoom-extents", "previous": "su-previous", "poscam": "su-position-camera", "walk": "su-walk",
    "look": "su-look-around", "section": "section", "sandbox": "su-sandbox", "solid": "su-solid-tools",
}

# what to use instead, for any tools SketchMapper doesn't have (now empty: all Large Tool Set tools are live)
MISSING_HINTS = {}

OWN_TIPS = {  # buttons of our own (the tool and window actions keep their own tooltips)
    "flip": "Flip: click the red, green or blue plane to turn the selection over (Ctrl+click: a copy)",
    "mirror": "Mirror: flip the selection across a line you pick",
    "axes": "Axes: turn the drawing axes (click the origin, then a point along the new red axis)",
    "sandbox": "Sandbox: terrain from scratch or from contours, Smoove, Stamp, Drape",
    "solid": "Solid Tools: Union, Subtract, Intersect, Trim, Split, Outer Shell",
}

# the status bar's line for each tool, as SketchUp's bottom line (tools not here: the first part of their tooltip)
STATUS_LINES = {
    "select": "Click or drag to select. Shift = add or take out. Ctrl = add. Shift + Ctrl = take out.",
    "lasso": "Draw a loop round what to select. Clockwise = what it touches, anticlockwise = only what is inside. Shift = add or take out. Ctrl = add. Shift + Ctrl = take out.",
    "rect": "Click the first corner, then the opposite corner, or type the size (8,6). Tab = at an angle.",
    "rrect": "Click a corner, then the end of the first side at any angle, then the width.",
    "poly": "Click each corner. Click the first corner again, or press Enter, to finish.",
    "circle": "Click the centre, then click or type the radius.",
    "ngon": "Click the centre, then click a corner or type the radius. 8s = 8 sides.",
    "curve": "Press on a wall and drag out or in to bend it. Then type the exact bulge.",
    "arc_center": "Click the centre, click or type the radius, then click or type the sweep angle. 24s = 24 segments.",
    "arc2": "Click both ends, then pull the middle out. Type how far, 5r = the radius.",
    "flip": "Click one of the three planes. Ctrl = flip a copy.",
    "arc3": "Click the start, then a point on the arc, then the end.",
    "pie": "Click the centre, click or type the radius, then click or type the sweep angle for a closed wedge. 24s = 24 segments.",
    "line": "Click an edge of a face, then another edge, to split the face.",
    "freehand": "Press and drag to sketch a freehand curve (or click points and press Enter). Type a tolerance to smooth.",
    "offset": "Click a face or a 3D line, move to one side and click, or type the distance.",
    "cut": "Draw a shape on a wall, then push it in or pull it out. Tab = next shape.",
    "roof": "Pick a roof type, then click a building. Tab = next type.",
    "pushpull": "Press on a face and drag, or click, move and click. Type the exact distance. Ctrl = a new part.",
    "movebld": "Press on what to move and drag, or click, move and click. Ctrl = copies until Ctrl again. Shift = keep it on its axis.",
    "rotatebld": "Drag round the middle, or click the centre, the start and the end. Type an angle. Ctrl = turn copies.",
    "scalebld": "Drag away from or towards the middle. Type a factor like 2, or a length like 10m.",
    "eraser": "Click an edge, line or label to erase it, or drag over them. Ctrl = soften. Shift = hide.",
    "tape": "Click two points to measure the distance between them.",
    "text": "Click a wall, roof or the ground, then type the label.",
    "section": "Click a wall or roof to cut the model open there. Drag to move the cut.",
    "paint": "Click a wall or roof to paint it. Alt = take a face's material.",
    "place": "Click a wall or roof to place the sticker. Esc = done.",
    "move": "Drag a sticker along the walls.",
    "orbit": "Drag to orbit. Shift = pan. The wheel zooms.",
    "pan": "Drag to slide the view.",
    "zoom": "Drag up to zoom in, down to zoom out. Type a field of view.",
    "zoomwin": "Drag a box round what should fill the view.",
}

PLACES = ("left", "top", "right", "bottom")


def icon_for(slug: str) -> str:
    """The icon file name (icons/<name>.svg) of a Large Tool Set button."""
    return ICONS[slug]


def _setting(key: str, default: bool) -> bool:
    value = store.settings().value(key, None)
    if value is None:
        return default
    return str(value).lower() in ("true", "1")


def _set_setting(key: str, value) -> None:
    s = store.settings()
    s.setValue(key, value)
    s.sync()


class TwoLaneRail(ToolRail):
    """A ToolRail that always stands two buttons per row (lies in two rows on the top or bottom), as SketchUp's Large
    Tool Set does however tall the window is. Only a window too short for two per row gets three."""

    def _measure(self) -> None:
        for lanes in (3, 2):
            self._flow(lanes)
            self._sizes[lanes] = self.layout().minimumSize()
        self._fit()

    def _fit(self) -> None:
        if not self._sizes:
            return
        want = 2
        if self.isVisible():
            two = self._sizes[2]
            room = self.width() >= two.width() if self._orientation == Qt.Horizontal else self.height() >= two.height()
            want = 2 if room else 3
        if want != self._lanes:
            self._flow(want)

    def sizeHint(self) -> QtCore.QSize:
        if not self._sizes or not self._lanes:
            return super().sizeHint()
        return QtCore.QSize(self._sizes[2])

    def minimumSizeHint(self) -> QtCore.QSize:
        if not self._sizes or not self._lanes:
            return super().minimumSizeHint()
        now, three = self._sizes[self._lanes], self._sizes[3]
        if self._orientation == Qt.Horizontal:
            return QtCore.QSize(three.width(), now.height())
        return QtCore.QSize(now.width(), three.height())


class ToolLine(QtWidgets.QLabel):
    """The status bar's tool line: cut short with … when the row is narrow, never making the window wider."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        self.setMinimumWidth(0)

    def paintEvent(self, e) -> None:
        p = QtGui.QPainter(self)
        p.setPen(self.palette().color(self.foregroundRole()))
        shown = self.fontMetrics().elidedText(self.text(), Qt.ElideRight, max(0, self.width() - 2))
        p.drawText(self.rect(), int(Qt.AlignVCenter | Qt.AlignLeft), shown)
        p.end()


class _FillParent(QtCore.QObject):
    """Keeps a child laid over the whole of its parent (the tool line over the status message's place)."""

    def __init__(self, child):
        super().__init__(child)
        self._child = child

    def eventFilter(self, obj, e) -> bool:
        if e.type() == QtCore.QEvent.Resize and obj is self._child.parentWidget():
            self._child.setGeometry(obj.rect())
        return False


class ToolSetBar(RailBar):
    """The Large Tool Set's movable bar: the four edges, the animations, and Hide."""

    hideWanted = QtCore.Signal()

    def place_menu(self) -> QtWidgets.QMenu:
        menu = super().place_menu()
        menu.addSeparator()
        hide = menu.addAction("Hide the Large Tool Set")
        hide.setToolTip("☰ View › Toolbars › Large Tool Set brings it back")
        hide.triggered.connect(lambda *_: self.hideWanted.emit())
        return menu


_BAR_QSS = """
QToolBar#LargeToolSetHolder { background: transparent; border: none; padding: 6px 0px 6px 6px; }
QToolBar#LargeToolSetHolder[place="right"] { padding: 6px 6px 6px 0px; }
QToolBar#LargeToolSetHolder[place="top"] { padding: 4px 6px 0px 6px; }
QToolBar#LargeToolSetHolder[place="bottom"] { padding: 0px 6px 4px 6px; }
QToolBar#LargeToolSetHolder::handle { width: 10px; height: 10px; background: transparent; }
"""


class LargeToolSet:
    """Mixed into MainWindow."""

    # ------------------------------------------------------------------ the bar
    def _init_large_tool_set(self):
        self.lts_actions = {}
        entries = []
        for i, group in enumerate(LARGE_TOOL_SET):
            if i:
                entries.append(None)
            for slug, label, how in group:
                act = self._lts_action(slug, label, how)
                self.lts_actions[slug] = act
                entries.append(act)
        self.lts_rail = TwoLaneRail(entries)
        self.lts_rail.setToolTip("")
        bar = ToolSetBar("Large Tool Set", self.lts_rail, self, name="LargeToolSetHolder", what="Large Tool Set")
        bar.setStyleSheet(_BAR_QSS)
        bar.placeWanted.connect(self.place_large_tool_set)
        bar.hideWanted.connect(lambda: self.show_large_tool_set(False))
        bar.topLevelChanged.connect(lambda *_: QtCore.QTimer.singleShot(0, self, self._lts_moved))
        bar.orientationChanged.connect(lambda *_: QtCore.QTimer.singleShot(0, self, self._lts_moved))
        self.lts_bar = bar
        self.lts_rail.set_icon_size(store.ui_layout()["icons"])
        bar.hide()  # shown below if it was left on
        place = store.bar_place("lts") or ("right" if getattr(self, "_mirrored", False) else "left")
        self._place_bar("lts", place, keep=False)
        self._lts_menu()
        self._lts_status_line()
        for key in ("lts", "rail", "tray"):
            self._lts_show_bar(key, _setting(f"su/toolbars/{key}", key != "lts"), keep=False)

    def _lts_action(self, slug, label, how) -> QtGui.QAction:
        """The button's action: the window's own (a tool, Make Component, Zoom Extents ...) or one of ours."""
        kind, _, name = (how or "").partition(":")
        act = None
        if kind == "tool":
            act = self.tool_actions.get(name)
        elif kind == "act":
            act = getattr(self, name, None)
        if act is not None:  # shared: its key, its tooltip, checked when its tool is the tool
            if not act.property("tablerIcon"):
                act.setProperty("tablerIcon", ICONS[slug])
            return act
        act = QtGui.QAction(label, self)
        act.setProperty("tablerIcon", ICONS[slug])
        if kind == "menu":
            act.setToolTip(OWN_TIPS.get(slug, label))
            act.triggered.connect(lambda _=False, s=slug, m=name: self._lts_open_menu(s, m))
        elif kind == "cmd":
            act.setToolTip(OWN_TIPS.get(slug, label))
            act.triggered.connect(lambda _=False, c=name: self.run_command(c))
        else:  # not in SketchMapper: greyed, the tooltip says what to use instead
            act.setEnabled(False)
            act.setToolTip(f"{label}: not in SketchMapper yet. {MISSING_HINTS.get(slug, '')}".strip())
        return act

    def _lts_open_menu(self, slug, name):
        """Sandbox and Solid Tools: their menu opens beside the button, as SketchUp's fly-outs."""
        menu = getattr(self, name, None)
        if menu is None:
            self.statusBar().showMessage(f"{self.lts_actions[slug].text()} is not ready yet", 4000)
            return
        act = self.lts_actions[slug]
        button = next((b for b in self.lts_rail.buttons() if b.defaultAction() is act), None)
        if button is not None and button.isVisible():
            at = button.mapToGlobal(QtCore.QPoint(button.width() + 2, 0))
        else:
            at = QtGui.QCursor.pos()
        menu.popup(at)  # not exec: no second event loop inside the button's click

    def _lts_moved(self):
        self._bar_moved("lts")

    def place_large_tool_set(self, place: str, keep: bool = True) -> None:
        """Put the Large Tool Set on the left, top, right or bottom edge (its right-click menu, or a drag)."""
        self._place_bar("lts", place, keep)

    def show_large_tool_set(self, on: bool) -> None:
        self._lts_show_bar("lts", on)

    def _lts_bar_of(self, key):
        return {"lts": getattr(self, "lts_bar", None), "rail": self.rail_bar,
                "tray": getattr(self, "tray_bar", None)}.get(key)

    def _lts_show_bar(self, key: str, on: bool, keep: bool = True) -> None:
        """Show or hide one of the bars (*keep*: for the next start too)."""
        bar = self._lts_bar_of(key)
        if bar is None:
            return
        on = bool(on)
        if self.is_presenting:  # Present has hidden them all: the choice shows on leaving
            shown = self._present_state["shown"]
            if bar in shown:
                shown[bar] = on
        else:
            bar.setVisible(on)
        act = getattr(self, "toolbar_actions", {}).get(key)
        if act is not None and act.isChecked() != on:
            act.setChecked(on)
        if keep:
            _set_setting(f"su/toolbars/{key}", on)
        self._balance_edges()
        self._queue_place_panels()

    # ------------------------------------------------------------------ ☰ View › Toolbars
    def _lts_menu(self):
        view = self._menu_named("View")
        if view is None:
            return
        menu = QtWidgets.QMenu("Toolbars", view)
        menu.setToolTipsVisible(True)
        self.toolbar_actions = {}
        for key, text, tip in (
                ("lts", "Large Tool Set (SketchUp's tools, two per row)",
                 "SketchUp's Large Tool Set: every drawing, editing, measuring and camera tool in its groups"),
                ("rail", "Drawing tools (the tool rail)", "PostTerra's tool rail: the tools you use most"),
                ("tray", "Panel icons", "The icons that open one panel at a time (Scene, Entity Info, Designs…)")):
            act = menu.addAction(text)
            act.setCheckable(True)
            act.setToolTip(tip)
            act.triggered.connect(lambda on, k=key: self._lts_show_bar(k, on))
            self.toolbar_actions[key] = act
        menu.addSeparator()
        su = menu.addAction("SketchUp layout (Large Tool Set + Default Tray)", self.use_sketchup_layout)
        su.setToolTip("The Large Tool Set on the left and the Default Tray on the right, as in SketchUp")
        pt = menu.addAction("PostTerra layout (as it was)", self.use_postterra_layout)
        pt.setToolTip("The tool rail and the panel icons; no Large Tool Set or Default Tray")
        menu.addSeparator()
        self.status_line_act = menu.addAction("Tool instruction in the status bar")
        self.status_line_act.setCheckable(True)
        self.status_line_act.setToolTip("The bottom line says what the tool does and its keys, as SketchUp's does")
        self.status_line_act.setChecked(_setting("su/status_line", True))
        self.status_line_act.toggled.connect(self._lts_status_line_toggled)
        before = next((a for a in view.actions() if a.menu() is not None and a.menu().title() == "Tool bar"), None)
        if before is not None:
            view.insertMenu(before, menu)
        else:
            view.addMenu(menu)
        self.toolbars_menu = menu

    def use_sketchup_layout(self) -> None:
        """SketchUp's look in one click: the Large Tool Set on the left (the tool rail off: its tools are all in it, or
        in ☰ Tools and their keys) and the Default Tray on the right."""
        self.place_large_tool_set("left")
        self._lts_show_bar("lts", True)
        self._lts_show_bar("rail", False)
        self._lts_show_bar("tray", True)
        if hasattr(self, "show_default_tray"):
            if self.default_tray_place() != "right":
                self.dock_default_tray("right")
            self.show_default_tray(True)

    def use_postterra_layout(self) -> None:
        """Back to PostTerra's own look: the tool rail and the panel icons, no Large Tool Set or Default Tray."""
        self._lts_show_bar("lts", False)
        self._lts_show_bar("rail", True)
        self._lts_show_bar("tray", True)
        if hasattr(self, "show_default_tray"):
            self.show_default_tray(False)

    # ------------------------------------------------------------------ the status bar's line
    def _lts_status_line(self):
        line = ToolLine()
        line.setObjectName("StatusToolLine")
        line.setTextFormat(Qt.PlainText)
        line.setToolTip("What the tool does and its keys (☰ View › Toolbars switches this line off)")
        host = getattr(self, "status_message", None)  # the message's place in the meter's row (ui/memorymeter.py)
        if host is not None:  # laid over it: a message takes its turn there, the row keeps its room to type
            line.setParent(host)
            line.setGeometry(host.rect())
            host.installEventFilter(_FillParent(line))
        else:
            self.statusBar().addWidget(line, 1)
        self.status_tool_line = line
        self._lts_status_mode = None
        self.statusBar().messageChanged.connect(lambda *_: self._lts_sync_status())
        self._lts_timer = QtCore.QTimer(self, interval=250, timeout=self._lts_sync_status)
        self._lts_timer.start()
        self._lts_sync_status()

    def _lts_status_line_toggled(self, on):
        _set_setting("su/status_line", bool(on))
        self._lts_sync_status()

    def tool_status_text(self, mode) -> str:
        """The one-line instruction of tool *mode* (SketchUp's status bar line)."""
        if mode in STATUS_LINES:
            return STATUS_LINES[mode]
        act = self.tool_actions.get(mode)
        if act is None:
            return ""
        parts = act.toolTip().split(" · ")
        text = parts[1] if len(parts) > 1 else ""
        return text[:1].upper() + text[1:] if text else ""

    def _lts_sync_status(self):
        line = getattr(self, "status_tool_line", None)
        if line is None:
            return
        mode = getattr(self, "click_mode", None)
        if mode != self._lts_status_mode:
            self._lts_status_mode = mode
            line.setText(self.tool_status_text(mode))
        act = getattr(self, "status_line_act", None)
        want = (act is None or act.isChecked()) and not self.statusBar().currentMessage() and bool(line.text())
        if line.isVisibleTo(self.statusBar()) != want:
            line.setVisible(want)

    # ------------------------------------------------------------------ hooks
    def _lts_present_widgets(self) -> tuple:
        """What Present hides of these two panels (with ui/default_tray.py's)."""
        out = [self.lts_bar] if getattr(self, "lts_bar", None) is not None else []
        out += list(getattr(self, "_dt_present_widgets", lambda: ())())
        return tuple(out)

    def _retint_su_panels(self):
        """The Large Tool Set's icons and grip, and the Default Tray, in the theme's colours."""
        if getattr(self, "lts_rail", None) is not None:
            pal = th.palette(self.theme_name)
            self.lts_rail.retint(pal["text"], pal["accent_text"])
            self.lts_bar.retint_grip(pal["muted"])
        retint = getattr(self, "_dt_retint", None)
        if retint is not None:
            retint()
