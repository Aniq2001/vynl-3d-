"""Vynl 3D desktop app: PySide6 window with a PyVista 3D view."""
from __future__ import annotations

import os

os.environ.setdefault("QT_API", "pyside6")

import math
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np
import pyvista as pv
import shapely
import vtk
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt
from pyvistaqt import QtInteractor
from shapely.geometry import Polygon

from . import demo_data
from .loaders import SUPPORTED_EXTS, OutlineFile, PointCloud, load_file
from .modeling import (edge_geometry, line_ray_param, nearest_edge, ray_plane_z, rectangle, shadow_polygon,
                       snap_point, sun_direction)
from .outlines import ROOF, WALL, OutlineParams, triangulate_polygon
from .project import Project
from .library import StickerLibrary
from .steps import STEPS, buildings_summary, done_steps
from .texturing import PRESETS, load_image, preset_texture, text_image
from .ui import store
from .ui import theme as th
from .ui.library_panel import LibraryPanel
from .ui.rightpanel import RightPanel, visible_sections
from .ui.toolrail import ToolRail
from .ui.topbar import TopBar
from .ui.widgets import Fold, HintCard, OkCard, card

APP_NAME = "Vynl 3D"
MAX_DISPLAY_POINTS = 3_000_000
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp", ".gif"}
_POINT_GLOBS = "*.las *.laz *.bin *.xyz *.pts"
_MESH_GLOBS = "*.obj *.ply *.stl *.glb *.gltf *.off"
# one filter for every Open dialog: projects and data files can be opened from either button
OPEN_FILTER = (f"All supported files (*.vynl {_POINT_GLOBS} {_MESH_GLOBS});;"
               "Vynl 3D project (*.vynl);;"
               f"Point clouds, CloudCompare / Cloud Mapper BIN ({_POINT_GLOBS});;"
               f"Meshes ({_MESH_GLOBS});;"
               "All files (*)")
IMAGE_FILTER = "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp *.gif)"

CLASS_COLORS = np.full((256, 3), 170, np.uint8)
CLASS_COLORS[2] = (160, 125, 85)  # ground
CLASS_COLORS[3] = (150, 200, 120)
CLASS_COLORS[4] = (90, 170, 80)
CLASS_COLORS[5] = (40, 120, 40)  # vegetation
CLASS_COLORS[6] = (230, 80, 60)  # building
CLASS_COLORS[9] = (60, 120, 220)  # water

STEP_HINTS = {
    "start": "Step 1 · Open a LAS / BIN / OBJ file, start an empty scene, or try the demo files",
    "loaded": "Step 2 · Buildings step → Find outlines",
    "outline_file": "Outlines loaded from the file as 3D blocks · Stickers step → add a sticker, "
                    "then click a wall",
    "outline_file_mesh": "Outlines + mesh loaded · put stickers straight on the mesh, or Buildings step → "
                         "Build 3D blocks to sticker the outlines",
    "outline_file_empty": "No buildings could be made from the lines in this file",
    "outlines": "Step 2 · Check the outlines, delete the wrong ones, then Build 3D blocks",
    "built": "Step 2 · Check the heights and names, delete the wrong ones, then go on to Stickers",
    "model": "Click a building or sticker to select it · draw and edit with the tool rail · decorate in the Stickers step",
    "empty": "Empty scene · Rectangle (R) or Polygon (L) to draw a building, then Push/Pull (U) its roof",
}

# (mode, tool rail label, shortcut, what it does). The same list drives the tool rail, the ☰ Tools menu and
# the hints. Drag tools take the mouse when pressed on the model; elsewhere it orbits.
TOOLS = [
    ("select", "Select", "Esc", "Click a building or sticker to select it (Ctrl+click adds) · drag to orbit"),
    ("rect", "Rectangle", "R", "Click two corners on the ground to draw a new building · Esc cancels"),
    ("poly", "Polygon", "L", "Click the corners of a new building · click the first corner or press Enter to finish"),
    ("pushpull", "Push/Pull", "U", "Drag a roof up or down to change the height · drag a wall in or out"),
    ("movebld", "Move", "M", "Drag a building to move it (selected buildings move together)"),
    ("rotatebld", "Rotate", "Q", "Drag around a building to turn it (15° steps while snapping is on)"),
    ("tape", "Measure", "T", "Click two points to measure the distance between them"),
    ("paint", "Paint", "B", "Click a wall or roof to give that building the material set under Surface material"),
    ("place", "Place sticker", "K", "Click on a wall or roof to place the selected sticker · drag to orbit"),
    ("move", "Move sticker", "J", "Drag a sticker along the walls · or click where the selected sticker should go"),
]
STEP_HINTS.update({mode: tip for mode, _label, _key, tip in TOOLS})
VIEW_KINDS = {  # direction from the model to the camera, and the screen's up direction
    "3D": ((1.0, 1.0, 1.0), (0, 0, 1)),
    "Top": ((0.0, 0.0, 1.0), (0, 1, 0)),
    "Front": ((0.0, -1.0, 0.0), (0, 0, 1)),
    "Back": ((0.0, 1.0, 0.0), (0, 0, 1)),
    "Left": ((-1.0, 0.0, 0.0), (0, 0, 1)),
    "Right": ((1.0, 0.0, 0.0), (0, 0, 1)),
}
DEFAULT_EXTRA_VIEWS = ["Top", "Front", "Right"]


class _View:
    """One of the side-by-side views: a VTK renderer with its own camera and view direction."""

    def __init__(self, renderer, kind):
        self.renderer, self.kind, self.fitted = renderer, kind, False


DRAG_TOOLS = {"move", "pushpull", "movebld", "rotatebld"}
MODEL_TOOLS = {"pushpull", "movebld", "rotatebld", "paint", "place", "move"}  # need 3D blocks / a mesh


# =========================================================================== small helpers
def _addr(vtk_obj) -> str:
    """Stable identity of a VTK object (picker results may come back as a different Python wrapper)."""
    return vtk_obj.GetAddressAsString("vtkObject")


def np_to_qimage(img: np.ndarray) -> QtGui.QImage:
    img = np.ascontiguousarray(img)
    h, w = img.shape[:2]
    if img.shape[2] == 3:
        img = np.ascontiguousarray(np.dstack([img, np.full((h, w), 255, np.uint8)]))
    return QtGui.QImage(img.data, w, h, 4 * w, QtGui.QImage.Format_RGBA8888).copy()


def thumb_icon(img: np.ndarray, size: int = 64) -> QtGui.QIcon:
    pm = QtGui.QPixmap.fromImage(np_to_qimage(img)).scaled(size, size, Qt.KeepAspectRatio, Qt.SmoothTransformation)
    canvas = QtGui.QPixmap(size, size)
    canvas.fill(QtGui.QColor("#555a62"))
    p = QtGui.QPainter(canvas)
    p.drawPixmap((size - pm.width()) // 2, (size - pm.height()) // 2, pm)
    p.end()
    return QtGui.QIcon(canvas)


def poly_mesh(vertices, faces, uv=None) -> pv.PolyData:
    m = pv.PolyData.from_regular_faces(np.asarray(vertices, float), np.asarray(faces, np.int64))
    if uv is not None:
        m.active_texture_coordinates = np.asarray(uv, np.float32)
    return m


def make_texture(img: np.ndarray, repeat: bool) -> pv.Texture:
    tex = pv.Texture(np.ascontiguousarray(img))
    tex.repeat = repeat
    tex.interpolate = True
    if repeat:
        try:
            tex.mipmap = True
        except Exception:
            pass
    return tex


def lines_mesh(polylines) -> pv.PolyData:
    pts, cells, base = [], [], 0
    for pl in polylines:
        n = len(pl)
        pts.append(pl)
        cells.append(np.concatenate([[n], np.arange(base, base + n)]))
        base += n
    # lines only: building PolyData from bare points would add a vertex cell per point as well
    return pv.PolyData(np.vstack(pts), lines=np.concatenate(cells))


def saved_lines_mesh(lines, theme: str = "dark", default=(255, 210, 31)) -> pv.PolyData:
    """Polylines from a CloudCompare file, closed ones closed, each in its saved colour
    (very light colours are darkened on the light theme so they stay visible)."""
    polys, colors = [], []
    for ln in lines:
        pts = ln.points
        if len(pts) < 2:
            continue
        polys.append(np.vstack([pts, pts[:1]]) if ln.closed and len(pts) > 2 else pts)
        colors.append(th.readable_outline_rgb(ln.color, theme) if ln.color is not None else tuple(default))
    m = lines_mesh(polys)
    m.cell_data["rgb"] = np.asarray(colors, np.uint8)
    return m


def spin(lo, hi, value, step=0.1, decimals=1, suffix="", tip=""):
    s = QtWidgets.QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(decimals)
    s.setSingleStep(step)
    s.setValue(value)
    if suffix:
        s.setSuffix(suffix)
    if tip:
        s.setToolTip(tip)
    return s


class ColorButton(QtWidgets.QPushButton):
    changed = QtCore.Signal(tuple)

    def __init__(self, text, rgb):
        super().__init__(text)
        self.rgb = tuple(rgb)
        self._paint()
        self.clicked.connect(self._pick)

    def _paint(self):
        r, g, b = self.rgb
        fg = "#000" if (r * 299 + g * 587 + b * 114) / 1000 > 128 else "#fff"
        self.setStyleSheet(f"QPushButton {{ background: rgb({r},{g},{b}); color: {fg}; }}")

    def _pick(self):
        c = QtWidgets.QColorDialog.getColor(QtGui.QColor(*self.rgb), self, self.text())
        if c.isValid():
            self.rgb = (c.red(), c.green(), c.blue())
            self._paint()
            self.changed.emit(self.rgb)


class _TaskSignals(QtCore.QObject):
    done = QtCore.Signal(object)
    failed = QtCore.Signal(str)


class _Task(QtCore.QRunnable):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn
        self.signals = _TaskSignals()

    def run(self):
        try:
            result = self.fn()
        except Exception as e:  # reported in the UI
            self.signals.failed.emit(f"{e}\n\n{traceback.format_exc()}")
            return
        self.signals.done.emit(result)


# =========================================================================== text sticker dialog
class TextStickerDialog(QtWidgets.QDialog):
    FONTS = {"Arial Bold": "arialbd.ttf", "Arial": "arial.ttf", "Impact": "impact.ttf",
             "Georgia Bold": "georgiab.ttf", "Courier New Bold": "courbd.ttf", "Segoe UI Bold": "segoeuib.ttf"}

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Text sticker")
        self.text = QtWidgets.QPlainTextEdit("OPEN\nDAILY")
        self.text.setFixedHeight(70)
        self.font = QtWidgets.QComboBox()
        self.font.addItems(self.FONTS)
        self.size = QtWidgets.QSpinBox()
        self.size.setRange(24, 400)
        self.size.setValue(160)
        self.fg = ColorButton("Text colour", (255, 255, 255))
        self.use_bg = QtWidgets.QCheckBox("Background")
        self.use_bg.setChecked(True)
        self.bg = ColorButton("Background colour", (200, 30, 45))
        self.preview = QtWidgets.QLabel()
        self.preview.setMinimumSize(320, 140)
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setStyleSheet("background: #555a62;")

        form = QtWidgets.QFormLayout()
        form.addRow("Text", self.text)
        form.addRow("Font", self.font)
        form.addRow("Size (px)", self.size)
        form.addRow(self.fg)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.use_bg)
        row.addWidget(self.bg)
        form.addRow(row)
        btns = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        lay = QtWidgets.QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(self.preview)
        lay.addWidget(btns)
        for sig in (self.text.textChanged, self.font.currentIndexChanged, self.size.valueChanged,
                    self.fg.changed, self.bg.changed, self.use_bg.toggled):
            sig.connect(self._update)
        self._update()

    def image(self) -> np.ndarray:
        return text_image(self.text.toPlainText() or " ", color=self.fg.rgb,
                          background=self.bg.rgb if self.use_bg.isChecked() else None,
                          font_size=self.size.value(), font=self.FONTS[self.font.currentText()])

    def name(self) -> str:
        return (self.text.toPlainText().split("\n")[0] or "text")[:24]

    def _update(self, *_):
        pm = QtGui.QPixmap.fromImage(np_to_qimage(self.image()))
        self.preview.setPixmap(pm.scaled(320, 140, Qt.KeepAspectRatio, Qt.SmoothTransformation))


# =========================================================================== main window
class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP_NAME)
        self.resize(1560, 940)
        self.setAcceptDrops(True)
        self.project = Project()
        self.synchronous = False  # run "background" work inline (self-test)
        self._tasks = []
        self.click_mode = "select"
        self._press_pos = None
        self._drag = None  # what a drag tool is doing right now (dict), or None
        self._draw_pts = []  # corners clicked so far with Rectangle / Polygon
        self._tape_start = None
        self.measurements = []  # [(a, b, distance)]
        self._measure_names = []
        self.ground_actor = None
        self.grid_actor = None
        self._shadows_on = False
        self.model_actors = []
        self.model_objs = []  # SceneObjects behind model_actors (for picking buildings)
        self.sticker_actors = {}
        self.hidden_ids = set()  # buildings hidden with the scene tree's tick boxes
        self._tree_busy = False
        self.extra_views = []
        self.view_count_actions = {}
        self.points_actor = None
        self.outline_actor = None
        self.highlight_actor = None
        self._custom_texture = None
        self._sticker_timer = QtCore.QTimer(self, singleShot=True, interval=150, timeout=self._apply_sticker_edits)
        self.theme_name = store.theme()
        self.view_style = th.view_style(self.theme_name)
        self._step_key = None  # what the step bar shows now (redrawn only when it changes)
        self.step_hints = {}  # step index -> HintCard on that step's page
        self.next_buttons = {}  # step index -> "Next: … →" button

        central = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(central)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self.view_bar = QtWidgets.QWidget()
        self.view_bar.setObjectName("ViewBar")
        self.view_bar.setAttribute(Qt.WA_StyledBackground, True)
        self.view_bar.setFixedHeight(30)
        self.view_bar_layout = QtWidgets.QHBoxLayout(self.view_bar)
        self.view_bar_layout.setContentsMargins(0, 0, 0, 0)
        self.view_bar_layout.setSpacing(2)
        lay.addWidget(self.view_bar)
        self.plotter = QtInteractor(central)
        # PyVista's 3D widget grabs dropped files and can only read plain meshes (a LAS drop silently failed);
        # let drops through to this window, which opens LAS/BIN/OBJ, images and projects.
        self.plotter.interactor.setAcceptDrops(False)
        lay.addWidget(self.plotter.interactor)
        self.setCentralWidget(central)

        self._tree_timer = QtCore.QTimer(self, singleShot=True, interval=60, timeout=self._refresh_scene_tree)
        self._setup_plotter()
        self._build_panel()
        self._build_scene_dock()
        self._build_toolbar()
        self._build_menu()
        self._build_top_bar()
        self.progress = QtWidgets.QProgressBar(maximumWidth=160)
        self.progress.setRange(0, 0)
        self.progress.hide()
        self.statusBar().addPermanentWidget(self.progress)
        self._hint("start")
        self._sync_enabled()
        # keep Undo / Redo / Delete greyed out when they have nothing to do
        self.bld_list.itemSelectionChanged.connect(self._update_edit_actions)
        self.placed_list.currentRowChanged.connect(self._update_edit_actions)
        self._edit_timer = QtCore.QTimer(self, interval=200, timeout=self._update_edit_actions)
        self._edit_timer.start()
        self._update_edit_actions()
        self.bld_list.itemSelectionChanged.connect(self._select_tree_from_lists)
        self.placed_list.currentRowChanged.connect(self._select_tree_from_lists)
        self.scene_dock.dockLocationChanged.connect(self._sync_panel_actions)
        self.dock.dockLocationChanged.connect(self._sync_panel_actions)
        self._sync_panel_actions()
        self._build_view_bar()
        self.resizeDocks([self.dock, self.scene_dock], [340, 290], Qt.Horizontal)
        self.set_theme(self.theme_name)

    def _update_edit_actions(self):
        idle = self._drag is None
        self.undo_act.setEnabled(idle and self.project.can_undo)
        self.redo_act.setEnabled(idle and self.project.can_redo)
        self.delete_act.setEnabled(bool(self._selected_building_ids()) or self.current_sticker() is not None)
        self.refresh_steps()  # stickers, undo and redo change which steps are done

    # ------------------------------------------------------------------ steps and theme
    def go_to_step(self, i):
        """Show the page of step *i* (0 Open file, 1 Buildings, 2 Stickers, 3 Export)."""
        self.tabs.setCurrentIndex(int(i))

    def refresh_steps(self):
        """Step bar ticks, the Buildings summary, Find outlines and the hint cards follow the project."""
        if not hasattr(self, "top_bar"):
            return
        prj = self.project
        i = self.tabs.currentIndex()
        key = (frozenset(done_steps(prj)), i if 0 <= i < len(STEPS) else None)
        if key != self._step_key:
            self._step_key = key
            self.top_bar.step_bar.set_state(*key)
        self.summary_card.set_text(*buildings_summary(prj))
        scan = prj.points_data is not None or prj.mesh_data is not None
        self.find_btn.setVisible(scan)
        self.find_fold.setVisible(scan)
        self.build_btn.setText("Rebuild 3D blocks" if prj.building_mesh is not None else "Build 3D blocks")
        hints = {0: STEP_HINTS["start"],
                 1: STEP_HINTS[("built" if prj.building_mesh is not None else "outlines") if prj.buildings
                               else "loaded"]}
        item = self.library_panel.current()
        hints[2] = (f"Now click a wall to place {item.name}. Drag its corners to resize." if item is not None
                    else "Pick a sticker, then click a wall to place it.")
        for step, text in hints.items():
            if self.step_hints[step].text() != text:
                self.step_hints[step].set_text(text)

    def _toggle_sun(self, on):
        """The Sun button on the rail opens the Sun section and switches sun and shadows on (and off again)."""
        self.sun_on.setChecked(bool(on))
        self._refresh_sections()

    def _renderer_colours(self, r):
        vs = self.view_style
        r.GradientBackgroundOn()
        r.SetBackground(*QtGui.QColor(vs.bg).getRgbF()[:3])
        r.SetBackground2(*QtGui.QColor(vs.bg_top).getRgbF()[:3])

    def set_theme(self, name):
        """Switch the whole window, and the 3D views, between the light and the dark look."""
        name = "dark" if name == "dark" else "light"
        self.theme_name = name
        self.view_style = vs = th.view_style(name)
        app = QtWidgets.QApplication.instance()
        if app is not None:
            th.apply_theme(app, name)
        self.plotter.set_background(vs.bg, top=vs.bg_top)
        for v in self.extra_views:
            self._renderer_colours(v.renderer)
        pal = th.PALETTES[name]
        self.rail.retint(pal["text"], pal["accent_text"])
        self.top_bar.retint(name)
        self.library_panel.retint(name)
        store.set_theme(name)
        self.render_ground(render=False)
        self.render_outlines()

    # ------------------------------------------------------------------ setup
    def _setup_plotter(self):
        p = self.plotter
        p.set_background(self.view_style.bg, top=self.view_style.bg_top)
        p.add_axes()
        p.enable_depth_peeling(number_of_peels=6)
        vtk.vtkMapper.SetResolveCoincidentTopologyToPolygonOffset()
        self.main_view = _View(p.renderer, "3D")
        self.main_view.fitted = True
        self.order = [self.main_view]
        p.renderer.AddObserver("StartEvent", self._sync_view_props)
        self.picker = vtk.vtkCellPicker()
        self.picker.SetTolerance(0.0005)
        self.picker.PickFromListOn()
        iren = p.iren.interactor
        # priority above the camera controls, so a sticker drag can stop the view from rotating
        self._obs = {
            "press": iren.AddObserver("LeftButtonPressEvent", self._on_left_press, 10.0),
            "move": iren.AddObserver("MouseMoveEvent", self._on_mouse_move, 10.0),
            "release": iren.AddObserver("LeftButtonReleaseEvent", self._on_left_release, 10.0),
        }
        # Once the camera control has the mouse (any press that is not a sticker drag) it captures the
        # release, so clicks are also detected on the camera style (PyVista issue #4976).
        p.iren.add_observer("LeftButtonReleaseEvent", self._on_style_release)

    def _scroll(self, widget):
        sa = QtWidgets.QScrollArea()
        sa.setWidgetResizable(True)
        sa.setFrameShape(QtWidgets.QFrame.NoFrame)
        sa.setWidget(widget)
        return sa

    def _build_panel(self):
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.addTab(self._scroll(self._data_tab()), "1 · Data")
        self.tabs.addTab(self._scroll(self._outline_tab()), "2 · Outlines")
        self.tabs.addTab(self._scroll(self._sticker_tab()), "3 · Stickers")
        self.tabs.addTab(self._scroll(self._export_tab()), "4 · Export")
        self.tabs.tabBar().hide()  # the step bar in the top bar picks the page
        dock = QtWidgets.QDockWidget("Workflow", self)
        dock.setFeatures(QtWidgets.QDockWidget.DockWidgetMovable | QtWidgets.QDockWidget.DockWidgetFloatable)
        dock.setWidget(self.tabs)
        dock.setMinimumWidth(330)
        self.addDockWidget(Qt.LeftDockWidgetArea, dock)  # the step panel sits on the left
        self.dock = dock

    # ------------------------------------------------------------------ step pages
    @staticmethod
    def _heading(text, intro=""):
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        v.setContentsMargins(0, 0, 0, 4)
        v.setSpacing(2)
        h = QtWidgets.QLabel(text)
        h.setProperty("heading", True)
        v.addWidget(h)
        if intro:
            m = QtWidgets.QLabel(intro, wordWrap=True)
            m.setProperty("muted", True)
            v.addWidget(m)
        return w

    @staticmethod
    def _label(text):
        lbl = QtWidgets.QLabel(text)
        lbl.setStyleSheet("font-weight: 600; margin-top: 6px;")
        return lbl

    def _page_end(self, v, i, next_name=None):
        """Every step page ends with its hint card (unless placed earlier) and a "Next: … →" button."""
        if i not in self.step_hints:
            self.step_hints[i] = HintCard()
            v.addWidget(self.step_hints[i])
        if next_name:
            b = QtWidgets.QPushButton(f"Next: {next_name} →")
            b.setProperty("primary", True)
            b.setMinimumHeight(34)
            b.setCursor(Qt.PointingHandCursor)
            b.clicked.connect(lambda: self.go_to_step(i + 1))
            self.next_buttons[i] = b
            v.addWidget(b)

    def _data_tab(self):
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        v.addWidget(self._heading("Open a file", "A point cloud (LAS, LAZ, BIN), a mesh (OBJ, PLY, GLB), a "
                                                 "CloudCompare / Cloud Mapper outline file or a saved project."))
        b = QtWidgets.QPushButton("Open file…")
        b.setProperty("primary", True)
        b.setMinimumHeight(38)
        b.setCursor(Qt.PointingHandCursor)
        b.clicked.connect(lambda: self.open_data())
        v.addWidget(b)
        row = QtWidgets.QHBoxLayout()
        empty = QtWidgets.QPushButton("New empty scene")
        empty.clicked.connect(self.new_scene)
        demo = QtWidgets.QPushButton("Generate demo files…")
        demo.clicked.connect(self.generate_demo)
        row.addWidget(empty)
        row.addWidget(demo)
        v.addLayout(row)

        v.addWidget(self._label("Recent files"))
        self.recent_list = QtWidgets.QListWidget()
        self.recent_list.setMaximumHeight(150)
        self.recent_list.setToolTip("Click a file to open it again")
        self.recent_list.itemClicked.connect(self._open_recent)
        self.recent_empty = QtWidgets.QLabel("Files you open appear here.")
        self.recent_empty.setProperty("muted", True)
        v.addWidget(self.recent_list)
        v.addWidget(self.recent_empty)
        self._refresh_recent()

        adv = QtWidgets.QWidget()
        av = QtWidgets.QVBoxLayout(adv)
        av.setContentsMargins(0, 0, 0, 0)
        g = QtWidgets.QGroupBox("Import options")
        f = QtWidgets.QFormLayout(g)
        self.up_axis = QtWidgets.QComboBox()
        self.up_axis.addItems(["Auto (OBJ/GLB: Y up, others: Z up)", "Z up", "Y up"])
        self.up_axis.setToolTip("Which axis points to the sky in the mesh file.")
        self.bin_layout = QtWidgets.QComboBox()
        for label, key in [("Auto detect", "auto"), ("float32 X Y Z I (KITTI / Velodyne)", "xyzi_f4"),
                           ("float32 X Y Z", "xyz_f4"), ("float64 X Y Z", "xyz_f8"), ("float64 X Y Z I", "xyzi_f8")]:
            self.bin_layout.addItem(label, key)
        self.bin_layout.setToolTip("For raw .bin scans. CloudCompare / Cloud Mapper .bin files (outlines, "
                                   "meshes, clouds) are recognised automatically.")
        f.addRow("Up axis", self.up_axis)
        f.addRow(".bin layout", self.bin_layout)
        av.addWidget(g)

        self.info = QtWidgets.QLabel("No data loaded.")
        self.info.setWordWrap(True)
        self.info.setTextFormat(Qt.RichText)
        v.addWidget(self._label("This file"))
        v.addWidget(card(self.info))

        g = QtWidgets.QGroupBox("Point display")
        f = QtWidgets.QFormLayout(g)
        self.color_mode = QtWidgets.QComboBox()
        self.color_mode.addItems(["RGB", "Elevation", "Classification"])
        self.color_mode.currentIndexChanged.connect(lambda *_: self.render_points())
        self.point_size = QtWidgets.QSpinBox()
        self.point_size.setRange(1, 12)
        self.point_size.setValue(2)
        self.point_size.valueChanged.connect(self._point_size_changed)
        self.show_points = QtWidgets.QCheckBox("Show points")
        self.show_points.setChecked(True)
        self.show_points.toggled.connect(self._toggle_points)
        f.addRow("Colour by", self.color_mode)
        f.addRow("Point size", self.point_size)
        f.addRow(self.show_points)
        av.addWidget(g)
        v.addWidget(Fold("Advanced", adv))
        v.addStretch(1)
        self._page_end(v, 0, "Buildings")
        return w

    def _refresh_recent(self):
        self.recent_list.clear()
        for path in store.recent_files():
            if not Path(path).exists():  # moved or deleted since: leave it out
                continue
            item = QtWidgets.QListWidgetItem(Path(path).name)
            item.setToolTip(path)
            item.setData(Qt.UserRole, path)
            self.recent_list.addItem(item)
        has = self.recent_list.count() > 0
        self.recent_list.setVisible(has)
        self.recent_empty.setVisible(not has)

    def _open_recent(self, item):
        path = item.data(Qt.UserRole)
        if path:
            (self.open_project if Path(path).suffix.lower() == ".vynl" else self.open_data)(path)

    def _remember_file(self, path):
        store.add_recent_file(path)
        self._refresh_recent()

    def _outline_tab(self):
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        v.addWidget(self._heading("Check your buildings", "Click a building in the 3D view or the Scene list to "
                                                          "check its height, rename it or fix it."))
        self.summary_card = OkCard()
        v.addWidget(self.summary_card)

        # the selected building: name, height, delete / hide
        self.sel_box = box = QtWidgets.QWidget()
        bv = QtWidgets.QVBoxLayout(box)
        bv.setContentsMargins(0, 0, 0, 0)
        self.sel_title = self._label("Selected building")
        bv.addWidget(self.sel_title)
        f = QtWidgets.QFormLayout()
        self.bld_name = QtWidgets.QLineEdit(placeholderText="Name")
        self.bld_name.setToolTip("Type a name and press Enter")
        self.bld_name.returnPressed.connect(self.rename_selected_building)
        self.bld_height = spin(1, 500, 10, 0.5, 1, " m")
        self.set_h = QtWidgets.QPushButton("Set")
        self.set_h.setToolTip("Give the selected buildings this height")
        self.set_h.clicked.connect(self.set_building_height)
        hrow = QtWidgets.QHBoxLayout()
        hrow.addWidget(self.bld_height, 1)
        hrow.addWidget(self.set_h)
        f.addRow("Name", self.bld_name)
        f.addRow("Height", hrow)
        bv.addLayout(f)
        row = QtWidgets.QHBoxLayout()
        self.del_bld = QtWidgets.QPushButton("Delete")
        self.del_bld.clicked.connect(self.delete_buildings)
        self.hide_bld = QtWidgets.QPushButton("Hide")
        self.hide_bld.clicked.connect(self.toggle_selected_hidden)
        row.addWidget(self.del_bld)
        row.addWidget(self.hide_bld)
        bv.addLayout(row)
        v.addWidget(box)

        row = QtWidgets.QHBoxLayout()
        self.build_btn = QtWidgets.QPushButton("Build 3D blocks")
        self.build_btn.setMinimumHeight(34)
        self.build_btn.clicked.connect(self.build_3d)
        self.unbuild_btn = QtWidgets.QPushButton("Remove 3D blocks")
        self.unbuild_btn.clicked.connect(self.clear_3d)
        row.addWidget(self.build_btn, 2)
        row.addWidget(self.unbuild_btn, 1)
        v.addLayout(row)
        self.show_outlines = QtWidgets.QCheckBox("Show outlines")
        self.show_outlines.setChecked(True)
        self.show_outlines.toggled.connect(lambda *_: self.render_outlines())
        v.addWidget(self.show_outlines)

        self.find_btn = self.extract_btn = QtWidgets.QPushButton("Find outlines")
        self.find_btn.setMinimumHeight(34)
        self.find_btn.setToolTip("Find the building outlines in the point cloud or mesh")
        self.find_btn.clicked.connect(self.extract_outlines)
        v.addWidget(self.find_btn)

        adv = QtWidgets.QWidget()
        av = QtWidgets.QVBoxLayout(adv)
        av.setContentsMargins(0, 0, 0, 0)
        d = OutlineParams()
        self.pc_group = g = QtWidgets.QGroupBox("Point cloud settings")
        f = QtWidgets.QFormLayout(g)
        self.p_cell = spin(0.1, 5, d.cell_size, 0.1, 2, " m", "Raster resolution. About the point spacing works best.")
        self.p_minh = spin(0, 50, d.min_height, 0.5, 1, " m", "Points this high above ground can be buildings.")
        self.p_mina = spin(1, 5000, d.min_area, 5, 0, " m²", "Smaller blobs are ignored.")
        self.p_maxs = spin(10, 1000, d.max_building_size, 10, 0, " m",
                           "Ground filter window. Raise it for very large halls.")
        self.p_simp = spin(0, 5, d.simplify, 0.1, 2, " m", "How much the outline may be straightened.")
        self.p_reg = QtWidgets.QCheckBox("Square up corners")
        self.p_reg.setChecked(d.regularize)
        self.p_ang = spin(1, 45, d.angle_tol, 1, 0, "°", "Edges within this angle of the main direction are snapped.")
        self.p_cls = QtWidgets.QCheckBox("Use LAS classification (class 6 = building)")
        self.p_cls.setChecked(d.use_classification)
        self.p_veg = QtWidgets.QCheckBox("Drop vegetation (multi-return pulses)")
        self.p_veg.setChecked(d.drop_vegetation)
        self.p_rough = QtWidgets.QCheckBox("Drop trees (blobs without flat surfaces)")
        self.p_rough.setToolTip("Used when the file has no building classification, e.g. raw .bin scans.")
        self.p_rough.setChecked(d.drop_rough)
        f.addRow("Cell size", self.p_cell)
        f.addRow("Min height above ground", self.p_minh)
        f.addRow("Min building area", self.p_mina)
        f.addRow("Max building size", self.p_maxs)
        f.addRow("Simplify", self.p_simp)
        f.addRow(self.p_reg)
        f.addRow("Snap angle", self.p_ang)
        f.addRow(self.p_cls)
        f.addRow(self.p_veg)
        f.addRow(self.p_rough)
        av.addWidget(g)

        self.mesh_group = g = QtWidgets.QGroupBox("Mesh settings")
        f = QtWidgets.QFormLayout(g)
        self.m_method = QtWidgets.QComboBox()
        self.m_method.addItem("Footprint (seen from above, includes overhangs)", "footprint")
        self.m_method.addItem("Section (cut through the walls)", "section")
        self.m_sec = spin(0.1, 100, 1.0, 0.5, 1, " m", "Height of the cut above the lowest point.")
        self.m_reg = QtWidgets.QCheckBox("Square up corners")
        f.addRow("Method", self.m_method)
        f.addRow("Section height", self.m_sec)
        f.addRow(self.m_reg)
        av.addWidget(g)
        self.find_fold = Fold("Advanced: find outlines in a scan", adv)
        v.addWidget(self.find_fold)

        # the selection list behind the Scene tree: kept for selection, not shown
        self.bld_list = QtWidgets.QListWidget()
        self.bld_list.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        self.bld_list.itemSelectionChanged.connect(self._building_selection_changed)
        self.bld_list.hide()
        v.addWidget(self.bld_list)
        v.addStretch(1)
        self._page_end(v, 1, "Stickers")
        return w

    def _sticker_tab(self):
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        v.addWidget(self._heading("Add stickers", "Logos, signs and pictures, placed on the walls and roofs."))

        # the sticker library, kept on disk between sessions (starter stickers on the very first run)
        self.sticker_store = StickerLibrary(store.app_data_dir() / "stickers")
        try:
            self.sticker_store.ensure_starters()
        except OSError as e:  # a read-only profile folder: the library still works for this session's view
            print(f"Could not add the starter stickers: {e}", file=sys.stderr)
        self.lib_list = QtWidgets.QListWidget()
        self.library_panel = LibraryPanel(self.sticker_store, self.lib_list)
        self.library_panel.picked.connect(self._library_picked)
        self.library_panel.uploadClicked.connect(self.add_library_images)
        self.library_panel.textClicked.connect(self.add_text_sticker)
        self.library_panel.listChanged.connect(lambda: self.refresh_steps() if hasattr(self, "top_bar") else None)
        v.addWidget(self.library_panel)
        self.step_hints[2] = HintCard()
        v.addWidget(self.step_hints[2])

        # Select / Place / Move sticker: kept in step with the tool rail, which is the visible way to choose
        g = QtWidgets.QGroupBox("Mouse click on the model")
        g.hide()
        gv = QtWidgets.QHBoxLayout(g)
        gv.setSpacing(2)
        self.mode_buttons = {}
        for key in ("select", "place", "move"):
            label, tip = next((lbl, t) for m, lbl, _k, t in TOOLS if m == key)
            rb = QtWidgets.QPushButton(label)
            rb.setCheckable(True)
            rb.setMinimumHeight(32)
            rb.setToolTip(tip)
            rb.clicked.connect(lambda _=False, k=key: self.set_mode(k))
            self.mode_buttons[key] = rb
            gv.addWidget(rb)
        self.mode_buttons["select"].setChecked(True)
        v.addWidget(g)

        # the size of the selected sticker: shown in the right panel's "Selected sticker" section
        self.s_w = spin(0.05, 500, 4.0, 0.25, 2, " m")
        self.s_h = spin(0.05, 500, 2.0, 0.25, 2, " m")
        self.s_lock = QtWidgets.QCheckBox("Keep proportions")
        self.s_lock.setChecked(True)
        self.s_rot = spin(-180, 180, 0, 5, 0, "°")
        self.s_rot_slider = QtWidgets.QSlider(Qt.Horizontal)
        self.s_rot_slider.setRange(-180, 180)
        self.s_op = QtWidgets.QSlider(Qt.Horizontal)
        self.s_op.setRange(5, 100)
        self.s_op.setValue(100)
        self.s_w.valueChanged.connect(self._width_changed)
        self.s_h.valueChanged.connect(self._height_changed)
        self.s_lock.toggled.connect(lambda *_: self._width_changed())
        self.s_rot.valueChanged.connect(self._sticker_edit)
        self.s_rot.valueChanged.connect(lambda val: self._sync_pair(self.s_rot_slider, int(round(val))))
        self.s_rot_slider.valueChanged.connect(lambda val: self.s_rot.setValue(val))
        self.s_op.valueChanged.connect(self._sticker_edit)

        # the placed stickers: an internal list (the Scene tree shows them under their building)
        self.placed_list = QtWidgets.QListWidget()
        self.placed_list.currentRowChanged.connect(self._placed_changed)
        self.placed_list.hide()
        v.addWidget(self.placed_list)

        g = QtWidgets.QGroupBox("Surface material")
        f = QtWidgets.QFormLayout(g)
        self.t_scope = QtWidgets.QComboBox()
        self.t_scope.addItem("All buildings", "all")
        self.t_scope.addItem("Selected buildings", "selected")
        self.t_scope.setToolTip("Select buildings by clicking them with 'Rotate view' on (Ctrl+click for more)")
        self.t_target = QtWidgets.QComboBox()
        self.t_target.addItem("Walls", "walls")
        self.t_target.addItem("Roof", "roof")
        self.t_target.addItem("Walls + roof", "all")
        self.t_source = QtWidgets.QComboBox()
        self.t_source.addItems(PRESETS + ["Custom image…"])
        self.t_source.currentIndexChanged.connect(self._texture_source_changed)
        self.t_w = spin(0.1, 100, 3.0, 0.1, 2, " m", "Real-world width of one repeat of the image.")
        self.t_h = spin(0.1, 100, 3.0, 0.1, 2, " m", "Real-world height of one repeat of the image.")
        row = QtWidgets.QHBoxLayout()
        ab = QtWidgets.QPushButton("Apply")
        ab.clicked.connect(self.apply_surface_from_ui)
        cb = QtWidgets.QPushButton("Clear")
        cb.clicked.connect(self.clear_surface_from_ui)
        row.addWidget(ab)
        row.addWidget(cb)
        f.addRow("Apply to", self.t_scope)
        f.addRow("Surface", self.t_target)
        f.addRow("Material", self.t_source)
        f.addRow("Tile width", self.t_w)
        f.addRow("Tile height", self.t_h)
        f.addRow(row)
        row = QtWidgets.QHBoxLayout()
        self.wall_color = ColorButton("Wall colour", self.project.colors[WALL])
        self.roof_color = ColorButton("Roof colour", self.project.colors[ROOF])
        self.wall_color.changed.connect(lambda c: self._set_color(WALL, c))
        self.roof_color.changed.connect(lambda c: self._set_color(ROOF, c))
        row.addWidget(self.wall_color)
        row.addWidget(self.roof_color)
        f.addRow(row)
        v.addWidget(Fold("Surface material (brick, glass…)", g))
        self._texture_source_changed()
        v.addStretch(1)
        self._page_end(v, 2, "Export")
        return w

    def _export_tab(self):
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        v.addWidget(self._heading("Export", "Save the outlines, the decorated 3D model, a picture or the project."))

        def group(title, buttons, extra=None):
            parts = [self._label(title)]
            if extra is not None:
                parts.append(extra)
            for text, fn in buttons:
                b = QtWidgets.QPushButton(text)
                b.clicked.connect(fn)
                parts.append(b)
            v.addWidget(card(*parts))

        group("Building outlines (2D, real-world coordinates)",
              [("GeoJSON… (QGIS, ArcGIS, web maps)", lambda: self.export_outlines(".geojson")),
               ("DXF… (AutoCAD, CAD tools)", lambda: self.export_outlines(".dxf"))])
        self.georef = QtWidgets.QCheckBox("Use real-world coordinates (otherwise centred near 0,0)")
        group("3D model with stickers & textures",
              [("GLB… (Blender, web, SketchUp, Windows 3D Viewer)", lambda: self.export_3d(".glb")),
               ("OBJ + MTL + PNG…", lambda: self.export_3d(".obj"))], extra=self.georef)
        group("Picture", [("Save screenshot…", self.save_screenshot)])
        group("Project (outlines, stickers, materials)",
              [("Save project…", self.save_project), ("Open project…", self.open_project)])
        v.addStretch(1)
        return w

    def _build_sun_box(self):
        """The Sun and shadows section of the right panel (the Sun button on the tool rail opens it)."""
        g = QtWidgets.QGroupBox("Sun and shadows")
        f = QtWidgets.QFormLayout(g)
        self.sun_on = QtWidgets.QCheckBox("Show sun and shadows")
        self.sun_lat = spin(-89, 89, 40.0, 0.5, 2, "°", "Latitude of the site (north positive, south negative)")
        self.sun_date = QtWidgets.QDateEdit(QtCore.QDate.currentDate())
        self.sun_date.setCalendarPopup(True)
        self.sun_date.setDisplayFormat("d MMMM")
        self.sun_time = QtWidgets.QSlider(Qt.Horizontal)
        self.sun_time.setRange(4 * 4, 20 * 4)  # quarter hours
        self.sun_time.setValue(14 * 4)
        self.sun_time_label = QtWidgets.QLabel()
        self.sun_info = QtWidgets.QLabel()
        self.sun_info.setWordWrap(True)
        f.addRow(self.sun_on)
        f.addRow("Latitude", self.sun_lat)
        f.addRow("Date", self.sun_date)
        f.addRow("Time", self.sun_time)
        f.addRow("", self.sun_time_label)
        f.addRow(self.sun_info)
        for sig in (self.sun_on.toggled, self.sun_lat.valueChanged, self.sun_date.dateChanged, self.sun_time.valueChanged):
            sig.connect(lambda *_: self.apply_sun())
        note = QtWidgets.QLabel("North is +Y (up in the top view, as in projected LAS coordinates). "
                                "Times are local solar time: 12:00 is when the sun is highest.")
        note.setWordWrap(True)
        note.setProperty("muted", True)
        f.addRow(note)
        self._update_sun_labels()
        self.sun_box = g
        return g

    def _build_toolbar(self):
        # Undo / Redo / Delete: one action each, shared by the top bar and the ☰ Edit menu so every shortcut
        # exists once
        self.undo_act = QtGui.QAction("Undo", self, shortcut=QtGui.QKeySequence.Undo, toolTip="Undo (Ctrl+Z)")
        self.redo_act = QtGui.QAction("Redo", self, shortcut=QtGui.QKeySequence("Ctrl+Y"), toolTip="Redo (Ctrl+Y)")
        self.delete_act = QtGui.QAction("Delete", self, shortcut=QtGui.QKeySequence(Qt.Key_Delete),
                                        toolTip="Delete the selected buildings or sticker (Delete)")
        self.undo_act.triggered.connect(self.undo)
        self.redo_act.triggered.connect(self.redo)
        self.delete_act.triggered.connect(self.delete_selection)
        for act in (self.undo_act, self.redo_act, self.delete_act):
            self.addAction(act)
        group = QtGui.QActionGroup(self)
        group.setExclusive(True)
        self.tool_actions = {}
        rail_actions = []
        for mode, label, key, tip in TOOLS:
            act = QtGui.QAction(label, self, checkable=True)
            act.setShortcut(QtGui.QKeySequence(key))
            act.setToolTip(f"{label} ({key}) · {tip}")
            act.setProperty("tablerIcon", th.TOOL_ICONS[mode])
            act.triggered.connect(lambda _=False, m=mode: self.set_mode(m))
            group.addAction(act)
            self.addAction(act)
            self.tool_actions[mode] = act
            rail_actions.append(act)
            if mode in ("tape", "paint"):
                rail_actions.append(None)
        self.tool_actions["select"].setChecked(True)
        self.sun_act = QtGui.QAction("Sun", self, checkable=True, toolTip="Sun and shadows")
        self.sun_act.setProperty("tablerIcon", "sun")
        self.sun_act.triggered.connect(self._toggle_sun)
        self.rail = ToolRail(rail_actions, bottom=[self.sun_act])
        tb = QtWidgets.QToolBar("Tools", self)
        tb.setObjectName("RailHolder")
        tb.setMovable(False)
        tb.setFloatable(False)
        tb.toggleViewAction().setVisible(False)
        tb.addWidget(self.rail)
        self.addToolBar(Qt.LeftToolBarArea, tb)
        self.rail_bar = tb
        finish = QtGui.QAction("Finish polygon", self)
        finish.setShortcuts([QtGui.QKeySequence(Qt.Key_Return), QtGui.QKeySequence(Qt.Key_Enter)])
        finish.triggered.connect(self.finish_polygon)
        self.addAction(finish)

    def _build_top_bar(self):
        self.top_bar = TopBar(self.main_menu, self.undo_act, self.redo_act, STEPS)
        tb = QtWidgets.QToolBar("Top bar", self)
        tb.setObjectName("TopBarHolder")
        tb.setMovable(False)
        tb.setFloatable(False)
        tb.toggleViewAction().setVisible(False)
        tb.addWidget(self.top_bar)
        self.addToolBar(Qt.TopToolBarArea, tb)
        self.top_bar_holder = tb
        self.top_bar.step_bar.stepClicked.connect(self.go_to_step)
        self.top_bar.exportClicked.connect(lambda: self.go_to_step(3))
        self.top_bar.themeToggled.connect(lambda: self.set_theme("light" if self.theme_name == "dark" else "dark"))
        self.top_bar.mode_seg.setEnabled(False)  # Present mode is switched on in a later part
        self.tabs.currentChanged.connect(lambda *_: self.refresh_steps())
        self.top_bar.set_file_name("No file open")

    def _build_drawing_box(self):
        """Snap and New height, for the Rectangle / Polygon / Push-Pull tools (bottom of the Scene panel)."""
        g = QtWidgets.QGroupBox("Drawing")
        f = QtWidgets.QFormLayout(g)
        self.snap = QtWidgets.QComboBox()
        for label, step in (("Off", 0.0), ("0.1 m", 0.1), ("0.5 m", 0.5), ("1 m", 1.0)):
            self.snap.addItem(label, step)
        self.snap.setCurrentIndex(2)
        self.snap.setToolTip("Round drawn corners and drag distances; also snaps to existing corners and 15° turns")
        self.new_h = spin(0.5, 500, 6.0, 0.5, 1, " m", "Height of buildings drawn with Rectangle / Polygon")
        f.addRow("Snap", self.snap)
        f.addRow("New height", self.new_h)
        self.drawing_box = g
        return g

    def _build_menu(self):
        mb = self.main_menu = QtWidgets.QMenu("Menu", self)
        m = mb.addMenu("&File")
        m.addAction("New empty scene", self.new_scene, QtGui.QKeySequence.New)
        m.addAction("Open…", lambda: self.open_data(), QtGui.QKeySequence.Open)
        m.addAction("Open project…", self.open_project)
        m.addAction("Save project…", self.save_project, QtGui.QKeySequence.Save)
        m.addSeparator()
        m.addAction("Generate demo files…", self.generate_demo)
        m.addAction("Save screenshot…", self.save_screenshot)
        m.addSeparator()
        m.addAction("Quit", self.close, QtGui.QKeySequence.Quit)
        m = mb.addMenu("&Edit")
        m.addAction(self.undo_act)
        m.addAction(self.redo_act)
        m.addSeparator()
        m.addAction(self.delete_act)
        m = mb.addMenu("&Tools")
        for mode, _label, _key, _tip in TOOLS:
            m.addAction(self.tool_actions[mode])
        m = mb.addMenu("&View")
        m.addAction("Reset view", self.reset_view, QtGui.QKeySequence(Qt.Key_Home))
        m.addAction("Top view", lambda: self._set_view_kind(self.main_view, "Top"), "V")
        views = m.addMenu("Split view")
        vg = QtGui.QActionGroup(self)
        for n, label in ((1, "One view"), (2, "Two views side by side"), (3, "Three views side by side")):
            act = QtGui.QAction(label, self, checkable=True, shortcut=QtGui.QKeySequence(f"Ctrl+{n}"))
            act.triggered.connect(lambda _=False, n=n: self.set_view_count(n))
            vg.addAction(act)
            views.addAction(act)
            self.view_count_actions[n] = act
        self.view_count_actions[1].setChecked(True)
        panels = m.addMenu("Panels")
        self.scene_side_actions, self.workflow_side_actions = {}, {}
        for dock, title, acts in ((self.scene_dock, "Scene tree", self.scene_side_actions),
                                  (self.dock, "Workflow panel", self.workflow_side_actions)):
            g = QtGui.QActionGroup(self)
            for side in ("left", "right"):
                act = QtGui.QAction(f"{title} on the {side}", self, checkable=True)
                act.triggered.connect(lambda _=False, d=dock, s=side: self.set_panel_side(d, s))
                g.addAction(act)
                panels.addAction(act)
                acts[side] = act
            panels.addSeparator()
        panels.addAction("Swap left and right", self.swap_panels)
        panels.addSeparator()
        panels.addAction(self.scene_dock.toggleViewAction())
        panels.addAction(self.dock.toggleViewAction())
        m.addAction("Toggle points", lambda: self.show_points.toggle(), "P")
        m.addAction("Toggle outlines", lambda: self.show_outlines.toggle(), "O")
        self.show_ground = QtGui.QAction("Ground and grid", self, checkable=True, checked=True)
        self.show_ground.toggled.connect(lambda *_: self.render_ground())
        m.addAction(self.show_ground)
        m.addAction("Clear measurements", self.clear_measurements)
        m = mb.addMenu("&Help")
        m.addAction("Quick guide", self.show_guide, QtGui.QKeySequence.HelpContents)
        self.menuBar().hide()  # the ☰ button in the top bar opens this menu

        # the menu is only shown on demand, so its shortcuts must also live on the window
        def walk(menu):
            for act in menu.actions():
                if act.menu() is not None:
                    walk(act.menu())
                elif not act.isSeparator() and not act.shortcut().isEmpty() and act not in self.actions():
                    self.addAction(act)
        walk(mb)

    # ------------------------------------------------------------------ status / tasks
    def _hint(self, key_or_text):
        text = STEP_HINTS.get(key_or_text, key_or_text)
        self._last_hint = text
        self.statusBar().showMessage(text)

    def _busy(self, on, label=""):
        self.dock.setEnabled(not on)
        self.top_bar_holder.setEnabled(not on)
        self.rail_bar.setEnabled(not on)
        self.progress.setVisible(on)
        if on:
            QtWidgets.QApplication.setOverrideCursor(Qt.WaitCursor)
            self.statusBar().showMessage(label)
        else:
            QtWidgets.QApplication.restoreOverrideCursor()

    def run_task(self, label, fn, on_done):
        if self.synchronous:
            on_done(fn())
            return
        self._busy(True, label)
        task = _Task(fn)
        self._tasks.append(task)

        def finish(result):
            self._tasks.remove(task)
            self._busy(False)
            try:
                on_done(result)
            except Exception as e:
                self.error(str(e), traceback.format_exc())

        def fail(msg):
            self._tasks.remove(task)
            self._busy(False)
            self.error(msg.split("\n\n")[0], msg)

        task.signals.done.connect(finish)
        task.signals.failed.connect(fail)
        QtCore.QThreadPool.globalInstance().start(task)

    def error(self, msg, details=""):
        if self.synchronous:
            raise RuntimeError(f"{msg}\n{details}")
        box = QtWidgets.QMessageBox(QtWidgets.QMessageBox.Warning, APP_NAME, msg, parent=self)
        if details:
            box.setDetailedText(details)
        box.exec()

    def _guard(self, fn, *args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            self.error(str(e), traceback.format_exc())

    def _sync_enabled(self):
        prj = self.project
        self.pc_group.setEnabled(prj.is_point_cloud)
        self.mesh_group.setEnabled(prj.is_mesh)
        self.extract_btn.setEnabled(prj.data is not None)
        self.build_btn.setEnabled(bool(prj.buildings))
        self.unbuild_btn.setEnabled(prj.building_mesh is not None)
        self.refresh_steps()

    # ------------------------------------------------------------------ data
    def _ask_open_path(self, title):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, title, "", OPEN_FILTER)
        return path

    def open_data(self, path=None):
        if path is None:
            path = self._ask_open_path("Open file")
            if not path:
                return
        if Path(path).suffix.lower() == ".vynl":
            return self.open_project(path)
        up = {0: "auto", 1: "z", 2: "y"}[self.up_axis.currentIndex()]
        layout = self.bin_layout.currentData()
        self.run_task(f"Loading {Path(path).name}…", lambda: load_file(path, up_axis=up, bin_layout=layout),
                      lambda data: self._data_loaded(data, path, up, layout))

    def _data_loaded(self, data, path, up, layout):
        prj = self.project
        prj.set_data(data, path, up, layout)
        self.top_bar.set_file_name(Path(path).name)
        self._remember_file(path)
        self._clear_scene()
        pc = prj.points_data
        if pc is not None:
            self.color_mode.blockSignals(True)
            self.color_mode.setCurrentIndex(0 if pc.colors is not None else 1)
            self.color_mode.blockSignals(False)
            # an outline file with blocks or a mesh starts with its scan hidden (P shows it)
            self.show_points.setChecked(prj.target_mesh() is None)
            self.render_points()
        self.render_model()
        self.render_outlines()
        self._refresh_building_list()
        self._refresh_placed_list()
        self._update_info()
        self._sync_enabled()
        self.reset_view()
        if not prj.is_outline_file:
            self.tabs.setCurrentIndex(1)
            self._hint("loaded")
        elif not prj.buildings:
            self.tabs.setCurrentIndex(1)
            self._hint("outline_file_empty")
        else:
            self.tabs.setCurrentIndex(2)
            self._hint("outline_file" if prj.building_mesh is not None else "outline_file_mesh")
            self.statusBar().showMessage(f"{len(prj.buildings)} building block(s) from {data.layout} outlines")

    def _update_info(self):
        prj = self.project
        d = prj.data
        if d is None:
            self.info.setText("No data loaded.")
            return
        name = Path(prj.source).name
        if isinstance(d, OutlineFile):
            pts = np.vstack([p.points for p in d.lines]) if d.lines else np.zeros((0, 3))
            kind = (f"Saved outlines ({d.layout or 'not recognised'}) · {len(d.lines)} lines → "
                    f"{len(d.buildings)} building block(s)")
            extra = []
            if d.cloud is not None:
                extra.append(f"Scan: {len(d.cloud.points):,} points")
            if d.mesh is not None:
                textured = sum(1 for p in d.mesh.parts if p.image is not None)
                extra.append(f"Mesh: {sum(len(p.faces) for p in d.mesh.parts):,} triangles, "
                             f"{textured} textured part(s)")
        elif isinstance(d, PointCloud):
            pts = d.points
            kind = f"Point cloud · {len(pts):,} points"
            extra = []
            if d.classification is not None:
                cls, cnt = np.unique(d.classification, return_counts=True)
                extra.append("Classes: " + ", ".join(f"{c}: {n:,}" for c, n in zip(cls, cnt)))
            extra.append("Colours: yes" if d.colors is not None else "Colours: no")
            if len(pts) > MAX_DISPLAY_POINTS:
                extra.append(f"Showing every {int(np.ceil(len(pts) / MAX_DISPLAY_POINTS))}th point")
        else:
            pts, faces = d.combined()
            textured = sum(1 for p in d.parts if p.image is not None)
            kind = f"Mesh · {len(faces):,} triangles · {len(d.parts)} part(s), {textured} textured"
            extra = []
        ext = pts.max(0) - pts.min(0) if len(pts) else np.zeros(3)
        lines = [f"<b>{name}</b>", kind, f"Size: {ext[0]:.1f} × {ext[1]:.1f} × {ext[2]:.1f} m", *extra]
        if np.any(d.offset):
            lines.append(f"Recentred by ({d.offset[0]:,.0f}, {d.offset[1]:,.0f}) — exports can restore it")
        self.info.setText("<br>".join(lines))

    def generate_demo(self):
        folder = QtWidgets.QFileDialog.getExistingDirectory(self, "Folder for demo files")
        if not folder:
            return
        files = demo_data.write_demo_files(folder)
        self.statusBar().showMessage(f"Demo files written to {folder}")
        self.open_data(str(files["las"]))

    # ------------------------------------------------------------------ rendering
    def _clear_scene(self):
        for a in [self.points_actor, self.outline_actor, self.highlight_actor, *self.model_actors,
                  *self.sticker_actors.values()]:
            if a is not None:
                self.plotter.remove_actor(a, render=False)
        for name in ("ground", "grid", "dims", "preview", "preview_label", "shadows"):
            self.plotter.remove_actor(name, render=False)
        self.points_actor = self.outline_actor = self.highlight_actor = None
        self.hidden_ids = set()
        self.model_actors = []
        self.model_objs = []
        self.sticker_actors = {}
        self._draw_pts, self._tape_start = [], None
        self.clear_measurements(render=False)

    def render_points(self):
        if self.points_actor is not None:
            self.plotter.remove_actor(self.points_actor, render=False)
            self.points_actor = None
        pc = self.project.points_data
        if pc is None:
            return
        step = max(1, int(np.ceil(len(pc.points) / MAX_DISPLAY_POINTS)))
        sl = slice(None, None, step)
        cloud = pv.PolyData(pc.points[sl])
        mode = self.color_mode.currentText()
        if mode == "RGB" and pc.colors is not None:
            cloud["rgb"] = pc.colors[sl]
            kw = dict(scalars="rgb", rgb=True)
        elif mode == "Classification" and pc.classification is not None:
            cloud["rgb"] = CLASS_COLORS[pc.classification[sl]]
            kw = dict(scalars="rgb", rgb=True)
        else:
            cloud["Elevation"] = pc.points[sl, 2]
            kw = dict(scalars="Elevation", cmap="terrain", show_scalar_bar=False)
        self.points_actor = self.plotter.add_mesh(cloud, style="points", point_size=self.point_size.value(),
                                                  pickable=False, name="points", reset_camera=False, **kw)
        self.points_actor.SetVisibility(self.show_points.isChecked())
        self.plotter.render()

    def _toggle_points(self, on):
        if self.points_actor is not None:
            self.points_actor.SetVisibility(on)
        self.render_ground()

    def _point_size_changed(self, size):
        if self.points_actor is not None:
            self.points_actor.GetProperty().SetPointSize(size)
            self.plotter.render()

    def render_model(self):
        for a in self.model_actors:
            self.plotter.remove_actor(a, render=False)
        self.model_actors = []
        self.model_objs = self.project.model_objects(hidden=self.hidden_ids)
        for i, o in enumerate(self.model_objs):
            mesh = poly_mesh(o.vertices, o.faces, o.uv if o.image is not None else None)
            common = dict(name=f"model_{i}", reset_camera=False, smooth_shading=False, ambient=0.25, diffuse=0.85)
            if o.uv is not None and o.image is not None:
                actor = self.plotter.add_mesh(mesh, texture=make_texture(o.image, True), color="white", **common)
            else:
                rgb = np.array(o.color if o.color is not None else (200, 200, 200)) / 255
                actor = self.plotter.add_mesh(mesh, color=rgb, **common)
            self.model_actors.append(actor)
        self.render_ground(render=False)
        self.render_shadows(render=False)
        self.plotter.render()
        self._tree_timer.start()

    def render_ground(self, render=True):
        """Ground plane + 5 m grid under the model (hidden while scan points are shown)."""
        for name in ("ground", "grid"):
            self.plotter.remove_actor(name, render=False)
        prj = self.project
        points_visible = self.points_actor is not None and self.show_points.isChecked()
        if not self.show_ground.isChecked() or points_visible or (prj.building_mesh is None and not prj.is_mesh):
            if render:
                self.plotter.render()
            return
        pts = [np.asarray(b.polygon.exterior.coords) for b in prj.buildings]
        if prj.is_mesh:
            pts.append(prj.data.combined()[0][:, :2])
        xy = np.vstack(pts)[:, :2] if pts else np.zeros((1, 2))
        lo, hi = xy.min(axis=0), xy.max(axis=0)
        size = max(60.0, float((hi - lo).max()) * 2.5)
        cx, cy = (lo + hi) / 2
        step = 5.0
        cx, cy = round(cx / step) * step, round(cy / step) * step
        size = np.ceil(size / (2 * step)) * 2 * step
        z = prj.ground_z() - 0.02
        plane = pv.Plane(center=(cx, cy, z), direction=(0, 0, 1), i_size=size, j_size=size)
        vs = self.view_style
        self.plotter.add_mesh(plane, color=vs.ground, ambient=0.35, diffuse=0.7, pickable=False, name="ground",
                              reset_camera=False)
        ticks = np.arange(-size / 2, size / 2 + step / 2, step)
        lines = [np.array([[cx + t, cy - size / 2, z + 0.01], [cx + t, cy + size / 2, z + 0.01]]) for t in ticks]
        lines += [np.array([[cx - size / 2, cy + t, z + 0.01], [cx + size / 2, cy + t, z + 0.01]]) for t in ticks]
        self.plotter.add_mesh(lines_mesh(lines), color=vs.grid, line_width=1, pickable=False, name="grid",
                              reset_camera=False, lighting=False, opacity=0.6)
        if render:
            self.plotter.render()

    def _outline_polylines(self, buildings):
        polys = []
        for b in buildings:
            for ring in [b.polygon.exterior, *b.polygon.interiors]:
                xy = np.asarray(ring.coords)[:, :2]
                n = len(xy)
                top = np.column_stack([xy, np.full(n, b.roof_z + 0.08)])
                bottom = np.column_stack([xy, np.full(n, b.base_z + 0.08)])
                polys += [top, bottom]
                polys += [np.vstack([bottom[k], top[k]]) for k in range(n - 1)]
        return polys

    def render_outlines(self):
        for a in (self.outline_actor, self.highlight_actor):
            if a is not None:
                self.plotter.remove_actor(a, render=False)
        self.outline_actor = self.highlight_actor = None
        blds = self.project.buildings
        vs = self.view_style
        saved = self.project.data.lines if self.project.is_outline_file else []
        if saved and self.show_outlines.isChecked():  # the lines exactly as saved, in their own colours
            default = QtGui.QColor(vs.outline).getRgb()[:3]
            self.outline_actor = self.plotter.add_mesh(saved_lines_mesh(saved, self.theme_name, default),
                                                       scalars="rgb", rgb=True,
                                                       line_width=2, pickable=False, name="outlines",
                                                       reset_camera=False, lighting=False)
        elif blds and self.show_outlines.isChecked():
            self.outline_actor = self.plotter.add_mesh(lines_mesh(self._outline_polylines(blds)), color=vs.outline,
                                                       line_width=2, pickable=False, name="outlines",
                                                       reset_camera=False, lighting=False)
        sel = set(self._selected_building_ids())
        hb = [b for b in blds if b.id in sel]
        if hb:  # selected buildings are always shown, even with outlines hidden
            self.highlight_actor = self.plotter.add_mesh(lines_mesh(self._outline_polylines(hb)), color=vs.highlight,
                                                         line_width=5, pickable=False, name="highlight",
                                                         reset_camera=False, lighting=False)
        self._render_dimensions(hb[0] if len(hb) == 1 else None)
        self.plotter.render()

    def _render_dimensions(self, b):
        """Wall lengths and height of the one selected building."""
        self.plotter.remove_actor("dims", render=False)
        if b is None:
            return
        ring = np.asarray(b.polygon.exterior.coords)[:, :2]
        pts, labels = [], []
        for p, q in zip(ring[:-1], ring[1:]):
            pts.append([*(p + q) / 2, b.roof_z + 0.4])
            labels.append(f"{np.linalg.norm(q - p):.2f} m")
        pts.append([*ring[0], (b.base_z + b.roof_z) / 2])
        labels.append(f"height {b.height:.2f} m")
        vs = self.view_style
        self.plotter.add_point_labels(np.array(pts), labels, name="dims", font_size=13, text_color=vs.label_text,
                                      shape_color=vs.label_bg, shape_opacity=0.85, show_points=False,
                                      always_visible=True, reset_camera=False)

    def _render_sticker(self, st, render=True):
        key = id(st)
        if key in self.sticker_actors:
            self.plotter.remove_actor(self.sticker_actors.pop(key), render=False)
        if st.decal is None or len(st.decal.faces) == 0 or st.building_id in self.hidden_ids:
            return
        mesh = poly_mesh(st.decal.vertices, st.decal.faces, st.decal.uv)
        actor = self.plotter.add_mesh(mesh, texture=make_texture(st.image, False), color="white",
                                      opacity=st.opacity, pickable=True, name=f"sticker_{key}",
                                      reset_camera=False, ambient=0.3, diffuse=0.8, smooth_shading=False)
        actor.mapper.SetRelativeCoincidentTopologyPolygonOffsetParameters(-2.0, -8.0)
        self.sticker_actors[key] = actor
        if render:
            self.plotter.render()

    def render_stickers(self):
        for a in self.sticker_actors.values():
            self.plotter.remove_actor(a, render=False)
        self.sticker_actors = {}
        for st in self.project.stickers:
            self._render_sticker(st, render=False)
        self.plotter.render()

    def render_all(self):
        self._clear_scene()
        self.render_points()
        self.render_model()
        self.render_outlines()
        self.render_stickers()

    def reset_view(self):
        """Fit every visible view to the model (keeping each view's direction)."""
        for v in self.order:
            self._fit_view(v)
        self.plotter.render()

    # ------------------------------------------------------------------ split views
    # One render window, split into side-by-side viewports. Every view shows the same actors
    # (mirrored from the main view before each frame) through its own camera.
    def _new_view_renderer(self):
        r = vtk.vtkRenderer()
        self._renderer_colours(r)
        r.SetUseDepthPeeling(True)
        r.SetMaximumNumberOfPeels(6)
        return r

    def set_view_count(self, n):
        """Show 1, 2 or 3 views side by side."""
        n = max(1, min(3, int(n)))
        while len(self.extra_views) < n - 1:
            self.extra_views.append(_View(self._new_view_renderer(), DEFAULT_EXTRA_VIEWS[len(self.extra_views)]))
        keep = self.extra_views[: n - 1]
        order = [v for v in self.order if v is self.main_view or any(v is k for k in keep)]
        order += [v for v in keep if not any(v is o for o in order)]
        ren_win = self.plotter.ren_win
        for v in self.extra_views:
            shown = any(v is o for o in order)
            if shown and not ren_win.HasRenderer(v.renderer):
                ren_win.AddRenderer(v.renderer)
            elif not shown and ren_win.HasRenderer(v.renderer):
                ren_win.RemoveRenderer(v.renderer)
        self.order = order
        self._apply_viewports()
        self._build_view_bar()
        self._sync_view_props()
        for v in order:
            if not v.fitted:
                self._fit_view(v)
        if n in self.view_count_actions:
            self.view_count_actions[n].setChecked(True)
        self._hint(getattr(self, "_last_hint", "start"))
        self.plotter.render()

    def _apply_viewports(self):
        n, gap = len(self.order), 0.0015
        for i, v in enumerate(self.order):
            v.renderer.SetViewport(i / n + (gap if i else 0.0), 0.0, (i + 1) / n - (gap if i < n - 1 else 0.0), 1.0)

    def move_view(self, index, step):
        """Swap a view with its neighbour on the left (step -1) or right (+1)."""
        j = index + step
        if 0 <= index < len(self.order) and 0 <= j < len(self.order):
            self.order[index], self.order[j] = self.order[j], self.order[index]
            self._apply_viewports()
            self._build_view_bar()
            self.plotter.render()

    def _set_view_kind(self, view, kind):
        view.kind = kind
        self._fit_view(view)
        self._build_view_bar()
        self.plotter.render()

    def _build_view_bar(self):
        while self.view_bar_layout.count():
            w = self.view_bar_layout.takeAt(0).widget()
            if w is not None:
                w.deleteLater()
        n = len(self.order)
        for i, v in enumerate(self.order):
            seg = QtWidgets.QFrame()
            seg.setStyleSheet("QToolButton { padding: 0 6px; }")
            h = QtWidgets.QHBoxLayout(seg)
            h.setContentsMargins(6, 1, 4, 1)
            h.setSpacing(2)
            combo = QtWidgets.QComboBox()
            combo.addItems(list(VIEW_KINDS))
            combo.setCurrentText(v.kind)
            combo.setToolTip("What this view looks at")
            combo.currentTextChanged.connect(lambda k, v=v: self._set_view_kind(v, k))
            h.addWidget(combo)
            h.addStretch(1)
            for text, step, tip in (("◀", -1, "Move this view to the left"), ("▶", 1, "Move this view to the right")):
                b = QtWidgets.QToolButton(text=text, toolTip=tip)
                b.setEnabled(0 <= i + step < n)
                b.clicked.connect(lambda _=False, i=i, s=step: self.move_view(i, s))
                h.addWidget(b)
            fit = QtWidgets.QToolButton(text="Fit", toolTip="Fit the model in this view")
            fit.clicked.connect(lambda _=False, v=v: (self._fit_view(v), self.plotter.render()))
            h.addWidget(fit)
            self.view_bar_layout.addWidget(seg, 1)

    def _content_bounds(self):
        actors = [*self.model_actors, *self.sticker_actors.values()]
        if self.points_actor is not None and self.points_actor.GetVisibility():
            actors.append(self.points_actor)
        boxes = [np.array(a.GetBounds()) for a in actors]
        boxes = [b for b in boxes if np.all(np.isfinite(b)) and b[0] <= b[1]]
        if not boxes:
            b = np.array(self.plotter.renderer.ComputeVisiblePropBounds())
            return b if b[0] <= b[1] else np.array([-30.0, 30.0, -30.0, 30.0, 0.0, 10.0])
        boxes = np.array(boxes)
        return np.ravel(np.column_stack([boxes[:, ::2].min(axis=0), boxes[:, 1::2].max(axis=0)]))

    def _fit_view(self, view, bounds=None):
        b = np.asarray(self._content_bounds() if bounds is None else bounds, float)
        center = (b[::2] + b[1::2]) / 2
        d, up = VIEW_KINDS[view.kind]
        d = np.asarray(d, float) / np.linalg.norm(d)
        size = max(float(np.max(b[1::2] - b[::2])), 1.0)
        cam = view.renderer.GetActiveCamera()
        cam.SetFocalPoint(*center)
        cam.SetPosition(*(center + d * size * 3))
        cam.SetViewUp(*up)
        cam.SetParallelProjection(view.kind != "3D")
        view.renderer.ResetCamera(*b)
        view.renderer.ResetCameraClippingRange()
        view.fitted = True

    def _renderer_at(self, x, y):
        """The view under display point (x, y)."""
        if len(self.order) == 1:
            return self.plotter.renderer
        w, h = self.plotter.ren_win.GetSize()
        for v in self.order:
            x0, y0, x1, y1 = v.renderer.GetViewport()
            if x0 * w <= x <= x1 * w and y0 * h <= y <= y1 * h:
                return v.renderer
        return self.plotter.renderer

    def _sync_view_props(self, *_):
        """Show the main view's actors in the other views too (runs before every frame)."""
        extras = [v for v in self.order if v is not self.main_view]
        if not extras:
            return
        wanted = {}
        props = self.plotter.renderer.GetViewProps()
        props.InitTraversal()
        for _ in range(props.GetNumberOfItems()):
            p = props.GetNextProp()
            if p is not None and not isinstance(p, (vtk.vtkTextActor, vtk.vtkCornerAnnotation)):
                wanted[_addr(p)] = p
        for v in extras:
            have = {}
            hp = v.renderer.GetViewProps()
            hp.InitTraversal()
            for _ in range(hp.GetNumberOfItems()):
                p = hp.GetNextProp()
                have[_addr(p)] = p
            changed = False
            for key, p in have.items():
                if key not in wanted:
                    v.renderer.RemoveViewProp(p)
                    changed = True
            for key, p in wanted.items():
                if key not in have:
                    v.renderer.AddViewProp(p)
                    changed = True
            if changed:
                v.renderer.ResetCameraClippingRange()

    # ------------------------------------------------------------------ dock panels left / right
    def set_panel_side(self, dock, side):
        dock.setFloating(False)
        self.addDockWidget(Qt.LeftDockWidgetArea if side == "left" else Qt.RightDockWidgetArea, dock)
        dock.show()
        self._sync_panel_actions()

    def swap_panels(self):
        left = self.dockWidgetArea(self.scene_dock) == Qt.LeftDockWidgetArea
        self.set_panel_side(self.scene_dock, "right" if left else "left")
        self.set_panel_side(self.dock, "left" if left else "right")

    def _sync_panel_actions(self, *_):
        for dock, acts in ((self.scene_dock, self.scene_side_actions), (self.dock, self.workflow_side_actions)):
            side = "left" if self.dockWidgetArea(dock) == Qt.LeftDockWidgetArea else "right"
            acts[side].setChecked(True)

    # ------------------------------------------------------------------ scene tree
    def _build_scene_dock(self):
        tree = QtWidgets.QTreeWidget()
        tree.setColumnCount(2)
        tree.setHeaderLabels(["Scene", ""])
        tree.header().setStretchLastSection(False)
        tree.header().setSectionResizeMode(0, QtWidgets.QHeaderView.Stretch)
        tree.header().setSectionResizeMode(1, QtWidgets.QHeaderView.ResizeToContents)
        tree.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        tree.setEditTriggers(QtWidgets.QAbstractItemView.DoubleClicked | QtWidgets.QAbstractItemView.EditKeyPressed)
        tree.setContextMenuPolicy(Qt.CustomContextMenu)
        tree.itemSelectionChanged.connect(self._tree_selection_changed)
        tree.itemChanged.connect(self._tree_item_changed)
        tree.customContextMenuRequested.connect(self._tree_menu)
        self.scene_tree = tree
        tree.setHeaderHidden(True)  # the dock title already says "Scene"
        self.scene_note = note = QtWidgets.QLabel("Tick = visible · double-click a name to rename · "
                                                  "right-click for more")
        note.setWordWrap(True)
        note.setProperty("muted", True)
        note.setStyleSheet("padding: 2px 4px;")
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        v.setContentsMargins(0, 0, 0, 0)
        v.addWidget(tree)
        v.addWidget(note)
        self.right_panel = RightPanel(w, {"sticker": self._build_sticker_box(),
                                          "building": self._build_building_box(),
                                          "drawing": self._build_drawing_box(),
                                          "sun": self._build_sun_box()})
        dock = QtWidgets.QDockWidget("Scene", self)
        dock.setObjectName("scene")
        dock.setFeatures(QtWidgets.QDockWidget.DockWidgetMovable | QtWidgets.QDockWidget.DockWidgetFloatable
                         | QtWidgets.QDockWidget.DockWidgetClosable)
        dock.setWidget(self.right_panel)
        dock.setMinimumWidth(270)
        self.addDockWidget(Qt.RightDockWidgetArea, dock)  # Scene + properties on the right
        self.scene_dock = dock

    def _build_sticker_box(self):
        """Selected sticker: picture, name, where it is, size, rotation, opacity and Delete."""
        g = QtWidgets.QGroupBox("Selected sticker")
        v = QtWidgets.QVBoxLayout(g)
        head = QtWidgets.QHBoxLayout()
        self.st_thumb = QtWidgets.QLabel()
        self.st_thumb.setFixedSize(48, 48)
        self.st_name = QtWidgets.QLabel()
        self.st_name.setStyleSheet("font-weight: 600;")
        self.st_where = QtWidgets.QLabel()
        self.st_where.setProperty("muted", True)
        names = QtWidgets.QVBoxLayout()
        names.addWidget(self.st_name)
        names.addWidget(self.st_where)
        head.addWidget(self.st_thumb)
        head.addLayout(names, 1)
        v.addLayout(head)
        size = QtWidgets.QHBoxLayout()
        for label, box in (("W", self.s_w), ("H", self.s_h)):
            size.addWidget(QtWidgets.QLabel(label))
            size.addWidget(box, 1)
        v.addLayout(size)
        v.addWidget(self.s_lock)
        f = QtWidgets.QFormLayout()
        rot = QtWidgets.QHBoxLayout()
        rot.addWidget(self.s_rot_slider, 1)
        rot.addWidget(self.s_rot)
        f.addRow("Rotation", rot)
        f.addRow("Opacity", self.s_op)
        v.addLayout(f)
        b = QtWidgets.QPushButton("Delete sticker")
        b.clicked.connect(self.delete_sticker)
        v.addWidget(b)
        self.sticker_box = g
        return g

    def _build_building_box(self):
        """Selected building(s): area, height, walls, ground height, materials and Delete."""
        g = QtWidgets.QGroupBox("Selected building")
        f = QtWidgets.QFormLayout(g)
        self.bi = {}
        for key, label in (("area", "Area"), ("height", "Height"), ("walls", "Walls"), ("ground", "Ground at"),
                           ("walls_mat", "Wall material"), ("roof_mat", "Roof material")):
            self.bi[key] = QtWidgets.QLabel()
            self.bi[key].setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            f.addRow(label, self.bi[key])
        b = QtWidgets.QPushButton("Delete")
        b.setToolTip("Delete the selected buildings (Delete)")
        b.clicked.connect(self.delete_buildings)
        f.addRow(b)
        self.building_box = g
        return g

    def _refresh_sections(self):
        """Show the right panel's sections for what is selected / active, and fill them in."""
        if not hasattr(self, "right_panel"):
            return
        ids = self._selected_building_ids()
        st = self.current_sticker()
        sun = getattr(self, "sun_act", None)
        names = visible_sections(st is not None, len(ids), self.click_mode, sun is not None and sun.isChecked())
        if st is not None:
            self.st_thumb.setPixmap(thumb_icon(st.image, 48).pixmap(48, 48))
            self.st_name.setText(st.name)
            b = self.project.building(st.building_id) if st.building_id is not None else None
            self.st_where.setText((b.name or f"Building #{b.id}") if b is not None else "On the scan / mesh")
        if ids:
            self._fill_building_box(ids)
        if names != self.right_panel.shown():
            self.right_panel.show_sections(names)
        n = len(self.project.buildings)
        self.scene_note.setText(f"{n} building{'s' if n != 1 else ''} · tick = visible · double-click a name to "
                                "rename · right-click for more")

    def _fill_building_box(self, ids):
        blds = [b for b in self.project.buildings if b.id in set(ids)]
        if not blds:
            return
        rows = {r["id"]: r for r in self.project.scene_outline()["buildings"]}
        z0 = float(self.project.offset[2]) if self.project.offset is not None else 0.0
        if len(blds) == 1:
            b = blds[0]
            self.building_box.setTitle(b.name or f"Building #{b.id}")
            height = f"{b.height:.1f} m"
            ground = f"{b.base_z + z0:.1f} m"
        else:
            self.building_box.setTitle(f"{len(blds)} buildings selected")
            hs = [b.height for b in blds]
            gs = [b.base_z + z0 for b in blds]
            height = f"{min(hs):.1f} – {max(hs):.1f} m"
            ground = f"{min(gs):.1f} – {max(gs):.1f} m"
        mats = lambda key: ", ".join(sorted({str(rows[b.id][key]) for b in blds if b.id in rows})) or "–"
        self.bi["area"].setText(f"{sum(b.area for b in blds):,.0f} m²")
        self.bi["height"].setText(height)
        self.bi["walls"].setText(str(sum(len(b.polygon.exterior.coords) - 1 for b in blds)))
        self.bi["ground"].setText(ground)
        self.bi["walls_mat"].setText(mats("walls"))
        self.bi["roof_mat"].setText(mats("roof"))

    def _tree_items(self, parent=None):
        parent = parent or self.scene_tree.invisibleRootItem()
        for i in range(parent.childCount()):
            item = parent.child(i)
            yield item
            yield from self._tree_items(item)

    @staticmethod
    def _tree_key(item):
        data = item.data(0, Qt.UserRole)
        return tuple(data) if data else (None, None)

    def _refresh_scene_tree(self):
        tree = self.scene_tree
        out = self.project.scene_outline()
        expanded = {self._tree_key(it)[1] for it in self._tree_items()
                    if self._tree_key(it)[0] == "building" and it.isExpanded()}
        selected = set(self._selected_building_ids())
        current_sticker = self.placed_list.currentRow()
        tree.blockSignals(True)
        tree.clear()

        def sticker_item(s):
            c = QtWidgets.QTreeWidgetItem([f"Sticker: {s['name']}", ""])
            c.setData(0, Qt.UserRole, ("sticker", s["index"]))
            c.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            return c

        for row in out["buildings"]:
            it = QtWidgets.QTreeWidgetItem([row["name"] or f"Building #{row['id']}",
                                            f"{row['area']:,.0f} m² · {row['height']:.1f} m"])
            it.setData(0, Qt.UserRole, ("building", row["id"]))
            it.setFlags(it.flags() | Qt.ItemIsEditable | Qt.ItemIsUserCheckable)
            it.setCheckState(0, Qt.Unchecked if row["id"] in self.hidden_ids else Qt.Checked)
            it.setToolTip(0, f"#{row['id']} · double-click to rename · untick to hide")
            for label, value in (("Walls", row["walls"]), ("Roof", row["roof"])):
                c = QtWidgets.QTreeWidgetItem([f"{label}: {value}", ""])
                c.setData(0, Qt.UserRole, ("part", row["id"]))
                c.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                it.addChild(c)
            for s in row["stickers"]:
                c = sticker_item(s)
                it.addChild(c)
            tree.addTopLevelItem(it)
            it.setExpanded(row["id"] in expanded)
            it.setSelected(row["id"] in selected)
        if out["other_stickers"]:
            g = QtWidgets.QTreeWidgetItem(["Stickers on the scan / mesh", ""])
            g.setData(0, Qt.UserRole, ("group", None))
            g.setFlags(Qt.ItemIsEnabled)
            for s in out["other_stickers"]:
                g.addChild(sticker_item(s))
            tree.addTopLevelItem(g)
            g.setExpanded(True)
        for it in self._tree_items():
            kind, key = self._tree_key(it)
            if kind == "sticker" and key == current_sticker:
                it.setSelected(True)
        tree.blockSignals(False)

    def _tree_selection_changed(self):
        if self._tree_busy:
            return
        keys = [self._tree_key(it) for it in self.scene_tree.selectedItems()]
        bids = [k for kind, k in keys if kind == "building"]
        stickers = [k for kind, k in keys if kind == "sticker"]
        self._tree_busy = True
        try:
            if stickers:
                self.placed_list.setCurrentRow(stickers[-1])
            if bids or not stickers:
                self.bld_list.clearSelection()
                for i in range(self.bld_list.count()):
                    item = self.bld_list.item(i)
                    if item.data(Qt.UserRole) in bids:
                        item.setSelected(True)
        finally:
            self._tree_busy = False

    def _select_tree_from_lists(self, *_):
        if self._tree_busy:
            return
        self._tree_busy = True
        try:
            selected, current = set(self._selected_building_ids()), self.placed_list.currentRow()
            self.scene_tree.blockSignals(True)
            for it in self._tree_items():
                kind, key = self._tree_key(it)
                it.setSelected((kind == "building" and key in selected) or (kind == "sticker" and key == current))
            self.scene_tree.blockSignals(False)
            self.scene_tree.viewport().update()
        finally:
            self._tree_busy = False

    def _tree_item_changed(self, item, _column):
        kind, bid = self._tree_key(item)
        b = self.project.building(bid) if kind == "building" else None
        if b is None:
            return
        visible = item.checkState(0) == Qt.Checked
        if visible == (bid in self.hidden_ids):  # the tick box changed
            self.set_building_hidden(bid, not visible)
            return
        text, default = item.text(0).strip(), f"Building #{b.id}"
        if text != (b.name or default):
            self.project.rename_building(bid, "" if text == default else text)
            self._refresh_building_list()
            self._tree_timer.start()
            self.statusBar().showMessage(f"Building #{bid} renamed (Ctrl+Z to undo)")

    def set_building_hidden(self, bid, hidden=True):
        (self.hidden_ids.add if hidden else self.hidden_ids.discard)(bid)
        self.render_model()
        self.render_stickers()
        self.statusBar().showMessage(f"Building #{bid} {'hidden' if hidden else 'shown'}")
        self._sync_selected_building_box()

    def show_all_buildings(self):
        self.hidden_ids.clear()
        self.render_model()
        self.render_stickers()

    def zoom_to_building(self, bid):
        b = self.project.building(bid)
        if b is None:
            return
        x0, y0, x1, y1 = b.polygon.bounds
        pad = 0.15 * max(x1 - x0, y1 - y0, b.height, 1.0)
        bounds = (x0 - pad, x1 + pad, y0 - pad, y1 + pad, b.base_z, b.roof_z + pad)
        for v in self.order:
            self._fit_view(v, bounds)
        self.plotter.render()

    def _tree_menu(self, pos):
        item = self.scene_tree.itemAt(pos)
        if item is None:
            return
        kind, key = self._tree_key(item)
        menu = QtWidgets.QMenu(self)
        if kind in ("building", "part"):
            bid = key
            menu.addAction("Zoom to", lambda: self.zoom_to_building(bid))
            menu.addAction("Show" if bid in self.hidden_ids else "Hide",
                           lambda: (self.set_building_hidden(bid, bid not in self.hidden_ids), self._tree_timer.start()))
            if kind == "building":
                menu.addAction("Rename", lambda: self.scene_tree.editItem(item, 0))
            menu.addSeparator()
            menu.addAction("Delete building", lambda: (self._select_building(bid), self.delete_buildings()))
        elif kind == "sticker":
            menu.addAction("Delete sticker", lambda: (self.placed_list.setCurrentRow(key), self.delete_sticker()))
        if self.hidden_ids:
            menu.addSeparator()
            menu.addAction("Show all buildings", lambda: (self.show_all_buildings(), self._tree_timer.start()))
        if not menu.isEmpty():
            menu.exec(self.scene_tree.viewport().mapToGlobal(pos))

    # ------------------------------------------------------------------ outlines
    def outline_params(self) -> OutlineParams:
        return OutlineParams(cell_size=self.p_cell.value(), min_height=self.p_minh.value(),
                             min_area=self.p_mina.value(), max_building_size=self.p_maxs.value(),
                             simplify=self.p_simp.value(), regularize=self.p_reg.isChecked(),
                             angle_tol=self.p_ang.value(), use_classification=self.p_cls.isChecked(),
                             drop_vegetation=self.p_veg.isChecked(), drop_rough=self.p_rough.isChecked())

    def extract_outlines(self):
        prj = self.project
        if prj.data is None:
            return self.error("Open a LAS, BIN or OBJ file first.")
        params = self.outline_params()
        method, sec, reg = self.m_method.currentData(), self.m_sec.value(), self.m_reg.isChecked()
        self.run_task("Extracting building outlines…",
                      lambda: prj.extract_outlines(params, mesh_method=method, section_height=sec, mesh_regularize=reg),
                      self._outlines_done)

    def _outlines_done(self, blds):
        self._refresh_building_list()
        self.render_outlines()
        if self.project.building_mesh is not None:
            self.render_model()
            self.render_stickers()
        self._sync_enabled()
        if blds:
            total = sum(b.area for b in blds)
            self.statusBar().showMessage(f"Found {len(blds)} building(s), {total:,.0f} m² in total")
            self._hint("outlines")
        else:
            self._hint("No buildings found — try a smaller min height / area, or untick classification")

    def _refresh_building_list(self, select=None):
        keep = set(self._selected_building_ids()) if select is None else set(select)
        self.bld_list.blockSignals(True)
        self.bld_list.clear()
        for b in self.project.buildings:
            holes = f" · {len(b.polygon.interiors)} courtyard(s)" if len(b.polygon.interiors) else ""
            name = f"   {b.name}" if b.name else ""
            item = QtWidgets.QListWidgetItem(
                f"#{b.id}{name}   {b.area:,.0f} m²   height {b.height:.1f} m   "
                f"{len(b.polygon.exterior.coords) - 1} corners{holes}")
            item.setData(Qt.UserRole, b.id)
            self.bld_list.addItem(item)
            item.setSelected(b.id in keep)
        self.bld_list.blockSignals(False)
        self._tree_timer.start()
        self._sync_selected_building_box()

    def _selected_building_ids(self):
        return [it.data(Qt.UserRole) for it in self.bld_list.selectedItems()]

    def _building_selection_changed(self):
        ids = self._selected_building_ids()
        if ids:
            b = next(b for b in self.project.buildings if b.id == ids[0])
            self.bld_height.setValue(b.height)
        self._sync_selected_building_box(ids)
        self.render_outlines()

    def _sync_selected_building_box(self, ids=None):
        """The "Selected building" part of the Buildings page: name, height, Delete and Hide / Show."""
        ids = self._selected_building_ids() if ids is None else ids
        one = self.project.building(ids[0]) if len(ids) == 1 else None
        self.sel_box.setEnabled(bool(ids))
        if one is not None:
            self.sel_title.setText(one.name or f"Building #{one.id}")
        else:
            self.sel_title.setText(f"{len(ids)} buildings selected" if ids else "Selected building")
        self.bld_name.setEnabled(one is not None)
        self.bld_name.setText(one.name if one is not None else "")
        self.bld_name.setPlaceholderText(f"Building #{one.id}" if one is not None else "Click a building first")
        hidden = bool(ids) and all(bid in self.hidden_ids for bid in ids)
        self.hide_bld.setText("Show" if hidden else "Hide")
        self._refresh_sections()

    def rename_selected_building(self):
        ids = self._selected_building_ids()
        if len(ids) != 1:
            return
        self.project.rename_building(ids[0], self.bld_name.text())
        self._refresh_building_list()
        self._sync_selected_building_box(ids)
        self.statusBar().showMessage(f"Building #{ids[0]} renamed")

    def toggle_selected_hidden(self):
        """Hide the selected buildings (or show them again when they are all hidden)."""
        ids = self._selected_building_ids()
        hide = not all(bid in self.hidden_ids for bid in ids)
        for bid in ids:
            (self.hidden_ids.add if hide else self.hidden_ids.discard)(bid)
        self.render_model()
        self.render_stickers()
        self._tree_timer.start()
        self._sync_selected_building_box(ids)
        self.statusBar().showMessage(f"{len(ids)} building(s) {'hidden' if hide else 'shown'}")

    def delete_buildings(self):
        ids = self._selected_building_ids()
        if not ids:
            return
        self.project.remove_buildings(ids)  # their stickers go too
        self.placed_list.setCurrentRow(-1)
        self._after_model_change(select=[])

    def set_building_height(self):
        for i, bid in enumerate(self._selected_building_ids()):  # one undo step for the whole selection
            self.project.set_building_height(bid, self.bld_height.value(), checkpoint=(i == 0))
        self._refresh_building_list()
        self.render_outlines()
        if self.project.building_mesh is not None:
            self.render_model()
            self.render_stickers()

    def build_3d(self):
        if not self.project.buildings:
            return self.error("Extract outlines first.")
        self.project.build_3d()
        self.render_model()
        self.render_stickers()
        if self.project.points_data is not None:
            self.show_points.setChecked(False)
        self._sync_enabled()
        self.tabs.setCurrentIndex(2)
        self._hint("model")

    def clear_3d(self):
        self.project.clear_3d()
        self.render_model()
        self.render_stickers()
        if self.project.points_data is not None:
            self.show_points.setChecked(True)
        self._sync_enabled()

    # ------------------------------------------------------------------ sticker library
    @property
    def library(self):
        """The stickers shown in the library grid, in grid order: [{"name", "image"}]."""
        return [{"name": it.name, "image": it.image} for it in self.library_panel.shown()]

    def add_library_image(self, name, image, category=None):
        """Save a picture in the library (the chosen category, or Logos under "All") and pick it for placing."""
        try:
            self.library_panel.add_image(name, image, category)
        except OSError as e:
            self._hint(f"Could not save '{name}' in the sticker library: {e}")

    def _library_picked(self, item):
        """A tile was chosen: the next click on a wall places it."""
        self.placed_list.setCurrentRow(-1)
        self._library_changed(self.lib_list.currentRow())
        self.set_mode("place")
        self.refresh_steps()

    def add_library_images(self):
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(self, "Sticker images", "", IMAGE_FILTER)
        for p in paths:
            self._guard(lambda p=p: self.add_library_image(Path(p).stem, load_image(p)))

    def add_text_sticker(self):
        dlg = TextStickerDialog(self)
        if dlg.exec() == QtWidgets.QDialog.Accepted:
            self.add_library_image(dlg.name(), dlg.image(), "Text")

    def remove_library_item(self):
        item = self.library_panel.current()
        if item is not None:
            self.library_panel.remove_item(item)

    def _library_changed(self, row):
        if row >= 0 and self.s_lock.isChecked() and self.current_sticker() is None:
            self._width_changed()

    def _current_aspect(self):
        st = self.current_sticker()
        img = st.image if st is not None else (self.library[self.lib_list.currentRow()]["image"]
                                               if self.lib_list.currentRow() >= 0 else None)
        return img.shape[0] / img.shape[1] if img is not None else None

    # ------------------------------------------------------------------ sticker editing
    def current_sticker(self):
        row = self.placed_list.currentRow()
        return self.project.stickers[row] if 0 <= row < len(self.project.stickers) else None

    def set_mode(self, mode):
        """Switch the tool used by the left mouse button (tool rail, ☰ Tools menu and shortcuts)."""
        self._cancel_drawing()
        self.click_mode = mode
        act = self.tool_actions.get(mode)
        if act is not None and not act.isChecked():
            act.setChecked(True)
        for key, btn in self.mode_buttons.items():
            btn.setChecked(key == mode)
        if mode == "select":
            prj = self.project
            self._hint("model" if prj.target_mesh() is not None else ("empty" if prj.data is None and
                                                                      prj.building_mesh is not None else "start"))
        elif mode in MODEL_TOOLS and self.project.target_mesh() is None:
            self._hint("This tool works on 3D buildings: draw one, or Buildings step → Build 3D blocks")
        else:
            self._hint(mode)
        self._refresh_sections()

    def _width_changed(self, *_):
        aspect = self._current_aspect()
        if self.s_lock.isChecked() and aspect:
            self.s_h.blockSignals(True)
            self.s_h.setValue(self.s_w.value() * aspect)
            self.s_h.blockSignals(False)
        self._sticker_edit()

    def _height_changed(self, *_):
        aspect = self._current_aspect()
        if self.s_lock.isChecked() and aspect:
            self.s_w.blockSignals(True)
            self.s_w.setValue(self.s_h.value() / aspect)
            self.s_w.blockSignals(False)
        self._sticker_edit()

    def _sticker_edit(self, *_):
        if self.current_sticker() is not None:
            self._sticker_timer.start()

    def _apply_sticker_edits(self):
        st = self.current_sticker()
        if st is None:
            return
        self._guard(self.project.update_sticker, st, width=self.s_w.value(), height=self.s_h.value(),
                    rotation=self.s_rot.value(), opacity=self.s_op.value() / 100)
        self._render_sticker(st)

    @staticmethod
    def _sync_pair(widget, value):
        """Set *widget* without its signals (keeps the rotation spin box and slider in step)."""
        widget.blockSignals(True)
        widget.setValue(value)
        widget.blockSignals(False)

    def _placed_changed(self, row):
        st = self.current_sticker()
        if st is not None:
            for wdg, val in ((self.s_w, st.width), (self.s_h, st.height), (self.s_rot, st.rotation),
                             (self.s_rot_slider, int(round(st.rotation))), (self.s_op, int(round(st.opacity * 100)))):
                self._sync_pair(wdg, val)
        self._refresh_sections()

    def _refresh_placed_list(self, select=None):
        self.placed_list.blockSignals(True)
        self.placed_list.clear()
        for i, st in enumerate(self.project.stickers):
            item = QtWidgets.QListWidgetItem(thumb_icon(st.image, 32), f"{st.name}  ·  {st.width:.2f} × {st.height:.2f} m")
            self.placed_list.addItem(item)
        self.placed_list.blockSignals(False)
        if select is not None:
            self.placed_list.setCurrentRow(select)
        self._tree_timer.start()
        self._refresh_sections()

    def delete_sticker(self):
        st = self.current_sticker()
        if st is None:
            return
        key = id(st)
        if key in self.sticker_actors:
            self.plotter.remove_actor(self.sticker_actors.pop(key))
        self.project.remove_sticker(st)
        self._refresh_placed_list()
        self.plotter.render()

    def keyPressEvent(self, e):
        if e.key() == Qt.Key_Delete and self.placed_list.hasFocus():
            self.delete_sticker()
        else:
            super().keyPressEvent(e)

    # ------------------------------------------------------------------ mouse on the 3D view
    # A click (press + release without moving) is a tool action: select, draw, measure, paint or place.
    # Drag tools (Push/Pull, Move, Rotate, Move sticker) take the mouse when pressed on the model and
    # hold the camera still until release; a press anywhere else orbits the view as usual.
    def _abort(self, name):
        self.plotter.iren.interactor.GetCommand(self._obs[name]).SetAbortFlag(1)

    def _on_left_press(self, obj, _event):
        x, y = obj.GetEventPosition()
        self._press_pos = (x, y)
        if self.click_mode in DRAG_TOOLS and self._begin_drag(x, y):
            self._abort("press")

    def _on_mouse_move(self, obj, _event):
        x, y = obj.GetEventPosition()
        if self._drag is not None:
            self._drag_update(x, y)
            self._abort("move")
        elif self._draw_pts or self._tape_start is not None:
            self._update_preview(x, y)

    def _on_left_release(self, obj, _event):
        """Release seen by the interactor: ends drags (the camera never had the mouse then)."""
        if self._drag is not None:
            self._end_drag()
            self._abort("release")
            return
        self._release_click()

    def _on_style_release(self, *_):
        """Release seen by the camera control, which captures the mouse while rotating."""
        if self._drag is None:
            self._release_click()

    def _release_click(self):
        if self._press_pos is None:
            return
        iren = self.plotter.iren.interactor
        x, y = iren.GetEventPosition()
        px, py = self._press_pos
        self._press_pos = None
        if abs(x - px) + abs(y - py) > 4:  # it was a drag (rotating the view)
            return
        ctrl = bool(iren.GetControlKey())
        QtCore.QTimer.singleShot(0, lambda: self.click_at(x, y, ctrl))

    # ---- what is under the mouse
    def _pick(self, x, y, actors):
        """(actor, cell id, position, unit normal) under display point (x, y), or None."""
        actors = [a for a in actors if a is not None]
        if not actors:
            return None
        self.picker.InitializePickList()
        for a in actors:
            self.picker.AddPickList(a)
        if not self.picker.Pick(x, y, 0, self._renderer_at(x, y)):
            return None
        n = np.array(self.picker.GetPickNormal())
        length = np.linalg.norm(n)
        if not length:
            return None
        return self.picker.GetActor(), self.picker.GetCellId(), np.array(self.picker.GetPickPosition()), n / length

    def _surface_hit(self, x, y):
        """(position, normal facing the camera, two_sided) on the model, or None."""
        hit = self._pick(x, y, self.model_actors)
        if hit is None:
            return None
        _actor, _cell, pos, n = hit
        two_sided = False
        cam_pos = np.array(self._renderer_at(x, y).GetActiveCamera().GetPosition())
        if np.dot(n, cam_pos - pos) < 0:  # inside-out face
            n, two_sided = -n, True
        return pos, n, two_sided

    def _sticker_at(self, x, y):
        by_actor = {_addr(a): st for st in self.project.stickers if (a := self.sticker_actors.get(id(st)))}
        hit = self._pick(x, y, list(self.sticker_actors.values()))
        return None if hit is None else by_actor.get(_addr(hit[0]))

    def _model_hit(self, x, y):
        """{"bid", "pos", "normal"} for the model under the mouse (bid is None for plain meshes)."""
        hit = self._pick(x, y, self.model_actors)
        if hit is None:
            return None
        actor, cell, pos, n = hit
        bid, addr = None, _addr(actor)
        for a, obj in zip(self.model_actors, self.model_objs):
            if _addr(a) == addr and obj.building_ids is not None and 0 <= cell < len(obj.building_ids):
                bid = int(obj.building_ids[cell])
        return {"bid": bid, "pos": pos, "normal": n}

    def _building_at(self, x, y):
        hit = self._model_hit(x, y)
        return None if hit is None else hit["bid"]

    def _display_ray(self, x, y):
        ren = self._renderer_at(x, y)
        pts = []
        for depth in (0.0, 1.0):
            ren.SetDisplayPoint(x, y, depth)
            ren.DisplayToWorld()
            w = ren.GetWorldPoint()
            pts.append(np.array(w[:3]) / w[3])
        d = pts[1] - pts[0]
        return pts[0], d / np.linalg.norm(d)

    def _ground_point(self, x, y):
        o, d = self._display_ray(x, y)
        return ray_plane_z(o, d, self.project.ground_z())

    def _snap_step(self) -> float:
        return float(self.snap.currentData() or 0.0)

    def _snap_xy(self, xy):
        step = self._snap_step()
        if not step:
            return np.asarray(xy, float)[:2]
        rings = [np.asarray(r.coords)[:, :2] for b in self.project.buildings
                 for r in [b.polygon.exterior, *b.polygon.interiors]]
        verts = np.vstack(rings) if rings else None
        return np.array(snap_point(xy, grid=step, vertices=verts, radius=max(0.3, step)))

    # ---- clicks
    def click_at(self, x, y, ctrl=False):
        """A click at display coordinates (x, y), handled by the current tool."""
        mode = self.click_mode
        if mode == "rect":
            return self._rect_click(x, y)
        if mode == "poly":
            return self._poly_click(x, y)
        if mode == "tape":
            return self._tape_click(x, y)
        if mode in MODEL_TOOLS and not self.model_actors:
            self._hint("This tool works on 3D buildings: draw one, or Buildings step → Build 3D blocks")
            return False
        if mode == "place":
            hit = self._surface_hit(x, y)
            return hit is not None and self._place_sticker(*hit)
        if mode == "paint":
            return self._paint_click(x, y)
        st = self._sticker_at(x, y)
        if st is not None:
            self._select_sticker(st)
            return True
        bid = self._building_at(x, y)
        if bid is not None:
            self._select_building(bid, toggle=ctrl)
            return True
        if mode == "select" and not ctrl:
            self.bld_list.clearSelection()
        return False

    def _select_sticker(self, st):
        if st in self.project.stickers:
            self.placed_list.setCurrentRow(self.project.stickers.index(st))
            self.statusBar().showMessage(f"Selected sticker '{st.name}'")

    def _select_building(self, bid, toggle=False):
        for i in range(self.bld_list.count()):
            item = self.bld_list.item(i)
            if item.data(Qt.UserRole) == bid:
                if not toggle:
                    self.bld_list.clearSelection()
                item.setSelected(not item.isSelected() if toggle else True)
                self.bld_list.scrollToItem(item)
        n = len(self._selected_building_ids())
        self.statusBar().showMessage(f"{n} building(s) selected · Ctrl+click to add or remove")

    # ---- drawing new buildings
    def _rect_click(self, x, y):
        p = self._ground_point(x, y)
        if p is None:
            return False
        xy = self._snap_xy(p[:2])
        if not self._draw_pts:
            self._draw_pts = [xy]
            self._hint("Click the opposite corner · Esc cancels")
            return True
        poly = rectangle(self._draw_pts[0], xy)
        self._cancel_drawing()
        return poly.area >= 0.01 and self._create_building(poly)

    def _poly_click(self, x, y):
        p = self._ground_point(x, y)
        if p is None:
            return False
        xy = self._snap_xy(p[:2])
        pts = self._draw_pts
        if len(pts) >= 3 and np.linalg.norm(xy - pts[0]) <= max(0.3, self._snap_step()):
            return self.finish_polygon()
        if pts and np.linalg.norm(xy - pts[-1]) < 1e-6:
            return False
        pts.append(xy)
        self._update_preview(x, y)
        self._hint(f"{len(pts)} corner(s) · click the first corner or press Enter to finish · Esc cancels")
        return True

    def finish_polygon(self):
        if self.click_mode != "poly" or len(self._draw_pts) < 3:
            return False
        poly = Polygon(self._draw_pts).buffer(0)
        self._cancel_drawing()
        if not isinstance(poly, Polygon) or poly.area < 0.01:
            self._hint("That shape crosses itself · try again")
            return False
        return self._create_building(poly)

    def _create_building(self, poly):
        try:
            b = self.project.add_building(poly, self.new_h.value())
        except ValueError as e:
            self._hint(str(e))
            return False
        self._after_model_change(select=[b.id])
        self._hint(f"Building #{b.id} added ({poly.area:,.1f} m²) · Push/Pull (U) its roof to change the height")
        return True

    def _after_model_change(self, select=None):
        self.render_model()
        self.render_stickers()
        self._refresh_building_list(select=select)
        row = self.placed_list.currentRow()
        self._refresh_placed_list(select=row if 0 <= row < len(self.project.stickers) else None)
        self.render_outlines()
        self._sync_enabled()

    def _cancel_drawing(self):
        self._draw_pts, self._tape_start = [], None
        for name in ("preview", "preview_label"):
            self.plotter.remove_actor(name, render=False)
        self.plotter.render()

    def _show_preview(self, lines, label_pts, labels):
        self.plotter.add_mesh(lines_mesh(lines), color="#00e5ff", line_width=3, pickable=False, name="preview",
                              reset_camera=False, lighting=False)
        self.plotter.add_point_labels(np.asarray(label_pts, float), labels, name="preview_label", font_size=13,
                                      text_color="white", shape_color="#00718a", shape_opacity=0.85,
                                      show_points=False, always_visible=True, reset_camera=False)
        self.plotter.render()

    def _update_preview(self, x, y):
        if self._tape_start is not None:
            b = self._tape_point(x, y)
            if b is not None:
                a = self._tape_start
                self._show_preview([np.vstack([a, b])], [(a + b) / 2], [f"{np.linalg.norm(b - a):.2f} m"])
            return
        p = self._ground_point(x, y)
        if p is None or not self._draw_pts:
            return
        z = p[2] + 0.05
        cur = self._snap_xy(p[:2])
        first = self._draw_pts[0]
        if self.click_mode == "rect":
            r = np.asarray(rectangle(first, cur).exterior.coords)[:, :2]
            w, h = np.abs(cur - first)
            self._show_preview([np.column_stack([r, np.full(len(r), z)])], [[*(cur + first) / 2, z]],
                               [f"{w:.2f} × {h:.2f} m"])
        else:
            pts = np.vstack([*self._draw_pts, cur])
            seg = np.linalg.norm(cur - self._draw_pts[-1])
            self._show_preview([np.column_stack([pts, np.full(len(pts), z)])], [[*cur, z]], [f"{seg:.2f} m"])

    # ---- tape measure
    def _tape_point(self, x, y):
        hit = self._pick(x, y, self.model_actors + list(self.sticker_actors.values()))
        return hit[2] if hit is not None else self._ground_point(x, y)

    def _tape_click(self, x, y):
        p = self._tape_point(x, y)
        if p is None:
            return False
        if self._tape_start is None:
            self._tape_start = p
            self._hint("Click the second point · Esc cancels")
            return True
        a = self._tape_start
        self._cancel_drawing()
        self._add_measurement(a, p)
        self._hint("tape")
        return True

    def _add_measurement(self, a, b):
        dist = float(np.linalg.norm(b - a))
        i = len(self._measure_names)
        line_name, label_name = f"measure_{i}", f"measure_label_{i}"
        self.measurements.append((a, b, dist))
        self.plotter.add_mesh(lines_mesh([np.vstack([a, b])]), color="#ffe14d", line_width=3, pickable=False,
                              name=line_name, reset_camera=False, lighting=False)
        self.plotter.add_point_labels(np.array([(a + b) / 2]), [f"{dist:.2f} m"], name=label_name, font_size=14,
                                      text_color="black", shape_color="#ffe14d", shape_opacity=0.9,
                                      show_points=False, always_visible=True, reset_camera=False)
        self._measure_names += [line_name, label_name]
        d = np.abs(b - a)
        self.statusBar().showMessage(f"Distance {dist:.3f} m   (across {d[0]:.2f} · {d[1]:.2f} m, up {d[2]:.2f} m)")
        self.plotter.render()

    def clear_measurements(self, render=True):
        for name in self._measure_names:
            self.plotter.remove_actor(name, render=False)
        self._measure_names, self.measurements = [], []
        if render:
            self.plotter.render()

    # ---- paint bucket
    def _current_material(self):
        name = self.t_source.currentText()
        if name in PRESETS:
            return name, preset_texture(name)[0]
        return self._custom_texture

    def _paint_click(self, x, y):
        hit = self._model_hit(x, y)
        if hit is None or hit["bid"] is None:
            self._hint("Click a wall or roof of a 3D building")
            return False
        mat = self._current_material()
        if mat is None:
            self.error("Choose a material first (Stickers step → Surface material).")
            return False
        name, img = mat
        nz = hit["normal"][2]
        kind = "roof" if nz > 0.5 else ("floor" if nz < -0.5 else "walls")
        self.project.set_surface_texture(kind, img, self.t_w.value(), self.t_h.value(), name,
                                         building_ids=[hit["bid"]])
        self.render_model()
        self.statusBar().showMessage(f"Painted the {kind} of building #{hit['bid']} with {name} (Ctrl+Z to undo)")
        return True

    # ---- drag tools
    def _begin_drag(self, x, y):
        if self.click_mode == "move":
            return self._begin_sticker_drag(x, y)
        hit = self._model_hit(x, y)
        if hit is None or hit["bid"] is None:
            return False
        bid, pos, n = hit["bid"], hit["pos"], hit["normal"]
        b = self.project.building(bid)
        if b is None:
            return False
        if self.click_mode == "pushpull":
            if n[2] > 0.7:
                drag = {"kind": "roof", "ids": [bid], "pos": pos, "dir": np.array([0.0, 0.0, 1.0]), "h0": b.height}
            elif abs(n[2]) < 0.3:
                ring, edge = nearest_edge(b.polygon, pos[:2])
                en = edge_geometry(b.polygon, ring, edge)[2]
                drag = {"kind": "wall", "ids": [bid], "pos": pos, "dir": np.array([en[0], en[1], 0.0]),
                        "ring": ring, "edge": edge}
            else:
                return False
            self._select_building(bid)
        else:
            ids = self._selected_building_ids()
            if bid not in ids:
                ids = [bid]
                self._select_building(bid)
            ctr = shapely.union_all([self.project.building(i).polygon for i in ids]).centroid
            drag = {"kind": "move" if self.click_mode == "movebld" else "rotate", "ids": ids, "pos": pos,
                    "origin": np.array([ctr.x, ctr.y]), "a0": math.atan2(pos[1] - ctr.y, pos[0] - ctr.x)}
        self.project.checkpoint()
        drag["base"] = self.project.building_pose(drag["ids"])
        self._drag = drag
        return True

    def _drag_update(self, x, y):
        d = self._drag
        if d["kind"] == "sticker":
            return self._drag_sticker_to(x, y)
        o, ray = self._display_ray(x, y)
        step = self._snap_step()

        def snap(v):
            return round(v / step) * step if step else v

        prj = self.project
        try:
            if d["kind"] == "roof":
                h = max(0.5, snap(d["h0"] + line_ray_param(d["pos"], d["dir"], o, ray)))
                prj.set_building_height(d["ids"][0], h, checkpoint=False)
                msg = f"Height {h:.2f} m"
            elif d["kind"] == "wall":
                t = snap(line_ray_param(d["pos"], d["dir"], o, ray))
                prj.push_pull_wall(d["ids"][0], d["ring"], d["edge"], t, checkpoint=False, base=d["base"])
                msg = f"Wall {'pushed out' if t >= 0 else 'pulled in'} {abs(t):.2f} m"
            else:
                p = ray_plane_z(o, ray, d["pos"][2])
                if p is None:
                    return
                if d["kind"] == "move":
                    dx, dy = snap(p[0] - d["pos"][0]), snap(p[1] - d["pos"][1])
                    prj.move_buildings(d["ids"], dx, dy, checkpoint=False, base=d["base"])
                    msg = f"Moved {math.hypot(dx, dy):.2f} m"
                else:
                    a = math.degrees(math.atan2(p[1] - d["origin"][1], p[0] - d["origin"][0]) - d["a0"])
                    a = (a + 180.0) % 360.0 - 180.0
                    if step:
                        a = round(a / 15.0) * 15.0
                    prj.rotate_buildings(d["ids"], a, origin=d["origin"], checkpoint=False, base=d["base"])
                    msg = f"Turned {a:.0f}°"
        except ValueError as e:
            self.statusBar().showMessage(str(e))
            return
        self.render_model()
        self.render_stickers()
        self.render_outlines()
        self.statusBar().showMessage(msg)

    def _end_drag(self):
        d, self._drag = self._drag, None
        self._press_pos = None
        if d["kind"] == "sticker":
            self.statusBar().showMessage("Sticker moved (Ctrl+Z to undo)")
            return
        self._after_model_change()

    def _begin_sticker_drag(self, x, y):
        st = self._sticker_at(x, y)
        if st is not None:
            self._select_sticker(st)
        else:
            st = self.current_sticker()
            if st is None or self._surface_hit(x, y) is None:
                return False
        self.project.checkpoint()
        self._drag = {"kind": "sticker", "st": st}
        self._drag_sticker_to(x, y)
        return True

    def _drag_sticker_to(self, x, y):
        st, hit = self._drag["st"], self._surface_hit(x, y)
        if hit is None:
            return
        pos, n, two_sided = hit
        old = (st.center, st.normal, st.two_sided)
        try:
            self.project.update_sticker(st, checkpoint=False, center=pos, normal=n, two_sided=two_sided)
            if len(st.decal.faces) == 0:  # nothing to stick to here: stay where it was
                self.project.update_sticker(st, checkpoint=False, center=old[0], normal=old[1], two_sided=old[2])
        except Exception:
            return
        self._render_sticker(st)

    def delete_selection(self):
        """Delete key: the sticker selected in its list, else the selected buildings, else the sticker."""
        if self.placed_list.hasFocus() and self.current_sticker() is not None:
            self.delete_sticker()
        elif self._selected_building_ids():
            self.delete_buildings()
        elif self.current_sticker() is not None:
            self.delete_sticker()

    # ---- new scene and sun
    def new_scene(self):
        self.project.new_scene()
        self.top_bar.set_file_name("Empty scene")
        self._clear_scene()
        self._refresh_building_list(select=[])
        self._refresh_placed_list()
        self.info.setText("<b>Empty scene</b><br>Draw buildings with Rectangle or Polygon in the tool rail.")
        self._sync_enabled()
        self.render_model()
        cam = self.plotter.camera
        cam.focal_point, cam.position, cam.up = (0, 0, 0), (40, -60, 45), (0, 0, 1)
        self.plotter.reset_camera_clipping_range()
        self.plotter.render()
        self.set_mode("rect")

    def _sun_params(self):
        return self.sun_lat.value(), self.sun_date.date().dayOfYear(), self.sun_time.value() / 4.0

    def _update_sun_labels(self):
        lat, doy, hour = self._sun_params()
        self.sun_time_label.setText(f"{int(hour):02d}:{int(round((hour % 1) * 60)):02d} solar time")
        _vec, el, az = sun_direction(lat, doy, hour)
        names = ["north", "north-east", "east", "south-east", "south", "south-west", "west", "north-west"]
        side = names[int(((az + 22.5) % 360) // 45)]
        self.sun_info.setText(f"Sun {el:.0f}° above the horizon, in the {side} ({az:.0f}°)." if el > 0
                              else "The sun is below the horizon at this time.")

    def apply_sun(self):
        """Light the scene from the sun and draw the buildings' shadows on the ground."""
        self._update_sun_labels()
        p = self.plotter
        if not self.sun_on.isChecked():
            if self._shadows_on:
                p.remove_actor("shadows", render=False)
                p.remove_all_lights()
                p.enable_lightkit()
                self._shadows_on = False
                p.render()
            return
        lat, doy, hour = self._sun_params()
        vec, el, _az = sun_direction(lat, doy, hour)
        b = np.array(p.bounds)
        center = (b[::2] + b[1::2]) / 2
        size = max(10.0, float(np.max(b[1::2] - b[::2])))
        p.remove_all_lights()
        if el > 0:
            p.add_light(pv.Light(position=tuple(center + vec * size * 3), focal_point=tuple(center), color="white",
                                 intensity=0.85, light_type="scene light"))
        p.add_light(pv.Light(light_type="headlight", intensity=0.35 if el > 0 else 0.6))  # soft fill
        self._shadows_on = True
        self._sun_vec = vec if el > 0 else None
        self.render_shadows()

    def render_shadows(self, render=True):
        """Shadows of the 3D blocks on the ground (exact for flat-roofed blocks)."""
        self.plotter.remove_actor("shadows", render=False)
        vec = getattr(self, "_sun_vec", None)
        prj = self.project
        if self._shadows_on and vec is not None and prj.buildings and prj.building_mesh is not None:
            by_level = {}
            for b in prj.buildings:
                if b.id in self.hidden_ids:
                    continue
                by_level.setdefault(round(b.base_z, 1), []).append(shadow_polygon(b.polygon, b.height, vec))
            verts, faces, n0 = [], [], 0
            for z, polys in by_level.items():
                for poly in shapely.get_parts(shapely.union_all(polys)):
                    if not isinstance(poly, Polygon) or poly.is_empty:
                        continue
                    tri = triangulate_polygon(poly)
                    k = len(tri) * 3
                    verts.append(np.column_stack([tri.reshape(-1, 2), np.full(k, z + 0.015)]))
                    faces.append(np.arange(k).reshape(-1, 3) + n0)
                    n0 += k
            if verts:
                self.plotter.add_mesh(poly_mesh(np.vstack(verts), np.vstack(faces)), color="black", opacity=0.45,
                                      lighting=False, pickable=False, name="shadows", reset_camera=False)
        if render:
            self.plotter.render()

    def _place_sticker(self, pos, n, two_sided):
        row = self.lib_list.currentRow()
        if row < 0:
            self._hint("Pick a sticker in the library first (Stickers step)")
            return False
        item = self.library[row]
        width = self.s_w.value()
        height = self.s_h.value() if not self.s_lock.isChecked() else None
        try:
            st = self.project.add_sticker(item["image"], pos, n, width, height, rotation=self.s_rot.value(),
                                          opacity=self.s_op.value() / 100, name=item["name"], two_sided=two_sided)
        except ValueError as e:
            self._hint(str(e))
            return False
        self._render_sticker(st)
        self._refresh_placed_list(select=len(self.project.stickers) - 1)
        self.statusBar().showMessage(f"Placed '{st.name}' ({st.width:.2f} × {st.height:.2f} m)")
        return True

    # ------------------------------------------------------------------ undo / redo
    def undo(self):
        self._undo_redo(self.project.undo, "Undone", "Nothing to undo")

    def redo(self):
        self._undo_redo(self.project.redo, "Redone", "Nothing to redo")

    def _undo_redo(self, fn, done, nothing):
        if self._drag is not None:
            return
        row = self.placed_list.currentRow()
        if not fn():
            self.statusBar().showMessage(nothing)
            return
        self._sync_color_buttons()
        self.render_model()
        self.render_stickers()
        self._refresh_building_list()
        self.render_outlines()
        self._refresh_placed_list(select=row if 0 <= row < len(self.project.stickers) else None)
        self._sync_enabled()
        self.statusBar().showMessage(done)

    # ------------------------------------------------------------------ surface materials
    def _texture_source_changed(self, *_):
        name = self.t_source.currentText()
        if name in PRESETS:
            _img, tw, th = preset_texture(name)
            self.t_w.setValue(tw)
            self.t_h.setValue(th)
        elif self.isVisible():
            path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Texture image", "", IMAGE_FILTER)
            if path:
                self._custom_texture = (Path(path).stem, load_image(path))

    def apply_surface(self, kind, image, tile_w, tile_h, name="", building_ids=None):
        self.project.set_surface_texture(kind, image, tile_w, tile_h, name, building_ids=building_ids)
        self.render_model()

    def _material_targets(self):
        """None for all buildings, a list of ids for the selected ones; False if that is not possible."""
        if self.t_scope.currentData() == "all":
            return None
        if self.project.building_mesh is None:
            self.error("Materials per building need 3D blocks (Buildings step → Build 3D blocks).")
            return False
        ids = self._selected_building_ids()
        if not ids:
            self.error("Select buildings first: click them in the 3D view with 'Rotate view' on "
                       "(Ctrl+click for more), or pick them in the Scene list.")
            return False
        return ids

    def apply_surface_from_ui(self):
        if self.project.target_mesh() is None:
            return self.error("Build the 3D model first (Buildings step → Build 3D blocks).")
        name = self.t_source.currentText()
        if name in PRESETS:
            img = preset_texture(name)[0]
        elif self._custom_texture is not None:
            name, img = self._custom_texture
        else:
            return self.error("Choose a texture image first.")
        ids = self._material_targets()
        if ids is not False:
            self.apply_surface(self.t_target.currentData(), img, self.t_w.value(), self.t_h.value(), name, ids)

    def clear_surface_from_ui(self):
        ids = self._material_targets()
        if ids is not False:
            self.project.clear_surface_texture(self.t_target.currentData(), building_ids=ids)
            self.render_model()

    def _set_color(self, kind, rgb):
        self.project.set_color(kind, rgb)
        self.render_model()

    def _sync_color_buttons(self):
        for btn, kind in ((self.wall_color, WALL), (self.roof_color, ROOF)):
            btn.rgb = tuple(self.project.colors[kind])
            btn._paint()

    # ------------------------------------------------------------------ export / project
    def _save_path(self, title, suffix, filt):
        base = Path(self.project.source).stem if self.project.source else "vynl"
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, title, base + suffix, filt)
        if path and not path.lower().endswith(suffix):
            path += suffix
        return path

    def export_outlines(self, suffix):
        if not self.project.buildings:
            return self.error("Extract outlines first.")
        filt = "GeoJSON (*.geojson)" if suffix == ".geojson" else "DXF (*.dxf)"
        path = self._save_path("Export outlines", suffix, filt)
        if path:
            self._guard(self.project.export_outlines, path)
            self.statusBar().showMessage(f"Saved {path}")

    def export_3d(self, suffix):
        filt = "glTF binary (*.glb)" if suffix == ".glb" else "Wavefront OBJ (*.obj)"
        path = self._save_path("Export 3D model", suffix, filt)
        if path:
            georef = self.georef.isChecked()
            self.run_task("Exporting…", lambda: self.project.export_3d(path, georeferenced=georef),
                          lambda _r: self.statusBar().showMessage(f"Saved {path}"))

    def save_screenshot(self):
        path = self._save_path("Save screenshot", ".png", "PNG image (*.png)")
        if path:
            self.plotter.screenshot(path)
            self.statusBar().showMessage(f"Saved {path}")

    def save_project(self):
        path = self._save_path("Save project", ".vynl", "Vynl 3D project (*.vynl)")
        if path:
            self._guard(self.project.save, path)
            self.statusBar().showMessage(f"Saved {path}")

    def open_project(self, path=None):
        if path is None:
            path = self._ask_open_path("Open project or data file")
            if not path:
                return
        if Path(path).suffix.lower() != ".vynl":  # a LAS / BIN / OBJ … picked from the same dialog
            return self.open_data(path)
        self.run_task("Opening project…", lambda: Project.open(path), lambda prj: self._project_opened(prj, path))

    def _project_opened(self, prj, path=None):
        self.project = prj
        if path:
            self.top_bar.set_file_name(Path(path).name)
            self._remember_file(path)
        self._sync_color_buttons()
        self.render_all()
        self._refresh_building_list()
        self._refresh_placed_list()
        self._update_info()
        self._sync_enabled()
        self.reset_view()
        if prj.data is None and prj.source:
            self.statusBar().showMessage(f"Source file not found: {prj.source} (outlines and stickers kept)")

    # ------------------------------------------------------------------ misc
    def show_guide(self):
        QtWidgets.QMessageBox.information(self, "Quick guide", (
            "1. Data: open a LAS/LAZ point cloud, a .bin scan (KITTI-style float32) or an OBJ/PLY/GLB mesh.\n"
            "   A CloudCompare / Cloud Mapper .bin with saved building outlines opens straight as 3D blocks\n"
            "   (with its scan and mesh, if saved in the same file). Big coordinates are recentred.\n\n"
            "2. Outlines: Extract outlines. Select wrong ones and delete them; fix heights if needed.\n"
            "   Build 3D blocks turns the outlines into a solid model (meshes can be decorated directly).\n\n"
            "3. Stickers: add an image or a text sticker, choose 'Place sticker' and click a wall.\n"
            "   With 'Select' on, click a sticker to select it (then resize/rotate it) or click a building\n"
            "   to select it (Ctrl+click for more). With 'Move sticker' on, drag a sticker along the walls.\n"
            "   Surface material tiles a texture over walls or roofs (sizes in metres), on all buildings or\n"
            "   only the selected ones.\n\n"
            "4. Export: outlines to GeoJSON/DXF, the decorated model to GLB/OBJ, or a screenshot.\n\n"
            "Modelling toolbar (File > New empty scene starts from nothing):\n"
            "   Rectangle (R) / Polygon (L): click corners on the ground to draw a building.\n"
            "   Push/Pull (U): drag a roof up/down, or a wall in/out.   Move (M) / Rotate (Q): drag a building.\n"
            "   Measure (T): click two points.   Paint (B): click a wall or roof to give it the chosen material.\n"
            "   Snap rounds to the grid and to existing corners (15° steps when rotating).\n"
            "   5 · Sun: date, time and latitude for sunlight and shadows.\n\n"
            "Scene tree (left): select, tick to hide, double-click to rename, right-click to zoom to / delete.\n"
            "Split view (View menu, Ctrl+1/2/3): up to three views; each has 3D/Top/Front/... and ◀ ▶ to move it.\n"
            "Panels: drag by the title or View > Panels to put them on the left or right.\n\n"
            "Mouse: left-drag orbit · right-drag / wheel zoom · middle-drag or Shift+left-drag pan.\n"
            "Keys: Esc select / cancel · Enter finish polygon · Delete remove selection · Ctrl+Z / Ctrl+Y undo / redo\n"
            "      Home reset view · V top view · P points · O outlines."))

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls() or e.source() is self.lib_list:
            e.acceptProposedAction()

    def dropEvent(self, e):
        if e.source() is self.lib_list:  # a library tile dropped on the 3D view
            self._drop_sticker_at(e.position().toPoint())
            return
        for url in e.mimeData().urls():
            p = Path(url.toLocalFile())
            ext = p.suffix.lower()
            if ext in SUPPORTED_EXTS:
                self.open_data(str(p))
            elif ext in IMAGE_EXTS:
                self._guard(lambda p=p: self.add_library_image(p.stem, load_image(p)))
            elif ext == ".vynl":
                self.open_project(str(p))

    def _drop_sticker_at(self, pos):
        """Place the chosen library sticker where its tile was dropped (*pos* in window coordinates)."""
        widget = self.plotter.interactor
        local = widget.mapFrom(self, pos)
        if not widget.rect().contains(local) or self.library_panel.current() is None:
            return False
        s = widget.devicePixelRatioF()
        self.set_mode("place")
        hit = self._surface_hit(local.x() * s, (widget.height() - 1 - local.y()) * s)
        if hit is None:
            self._hint("Drop the sticker on a wall or a roof")
            return False
        return self._place_sticker(*hit)

    def closeEvent(self, e):
        self.plotter.close()
        super().closeEvent(e)


# =========================================================================== entry points
def _world_to_display(plotter, point, renderer=None):
    ren = renderer or plotter.renderer
    ren.SetWorldPoint(*point, 1.0)
    ren.WorldToDisplay()
    x, y, _ = ren.GetDisplayPoint()
    return int(round(x)), int(round(y))


def selftest(screenshot: str) -> int:
    """Drive the whole workflow on demo data and save a screenshot (used for verification)."""
    os.environ["VYNL3D_HOME"] = str(Path(tempfile.mkdtemp(prefix="vynl_home_")))  # keep the user's settings
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    th.apply_theme(app, store.theme())
    win = MainWindow()
    win.synchronous = True
    win.show()
    app.processEvents()
    tmp = Path(tempfile.mkdtemp(prefix="vynl_selftest_"))
    files = demo_data.write_demo_files(tmp)

    # dropping a LAS file must open it: the 3D view must not swallow the drop with its own mesh reader
    assert not win.plotter.interactor.acceptDrops(), "the 3D view would grab dropped files"
    mime = QtCore.QMimeData()
    mime.setUrls([QtCore.QUrl.fromLocalFile(str(files["las"]))])
    drop = QtGui.QDropEvent(QtCore.QPointF(10, 10), Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier)
    win.dropEvent(drop)
    assert isinstance(win.project.data, PointCloud) and Path(win.project.source).name == "demo.las"
    assert win.find_btn.isVisibleTo(win), "Find outlines should be offered for a point cloud"
    print("drag and drop: LAS file opened")

    shot = Path(screenshot)
    for key in ("bin", "obj"):
        win.open_data(str(files[key]))
        win.extract_outlines()
        print(f"{key}: {len(win.project.buildings)} buildings")
        assert len(win.project.buildings) == 3, (key, win.project.buildings)

    # a CloudCompare BIN with saved outlines opens straight as 3D blocks, ready for stickers
    win.open_project(str(files["outlines"]))  # data files open from the project dialog too
    prj = win.project
    assert prj.is_outline_file and prj.building_mesh is not None and len(prj.buildings) == 4, prj.buildings
    assert win.tabs.currentIndex() == 2 and win.outline_actor is not None
    assert win.tabs.tabBar().isHidden() and win.top_bar.step_bar.step_state(2) == "current"
    assert [win.top_bar.step_bar.step_state(i) for i in (0, 1)] == ["done", "done"]
    assert win.top_bar.file_label.toolTip() == "demo_outlines.bin"
    assert not win.find_btn.isVisibleTo(win), "Find outlines is only for point clouds and meshes"
    assert win.summary_card.text().startswith("4 buildings"), win.summary_card.text()
    assert win.recent_list.count() >= 1 and win.recent_list.item(0).toolTip() == str(files["outlines"])
    # the Buildings page renames and hides the selected building
    first = prj.buildings[0].id
    old_name = prj.building(first).name
    win._select_building(first)
    win.bld_name.setText("Main hall")
    win.rename_selected_building()
    assert prj.building(first).name == "Main hall" and win.sel_title.text() == "Main hall"
    win.toggle_selected_hidden()
    assert first in win.hidden_ids and win.hide_bld.text() == "Show"
    win.toggle_selected_hidden()
    assert not win.hidden_ids and win.hide_bld.text() == "Hide"
    win.undo()  # the rename
    assert prj.building(first).name == old_name
    win.bld_list.clearSelection()
    print("step pages: Find outlines, summary, recent files, rename and hide OK")
    print(f"outlines: {len(prj.buildings)} blocks from {prj.data.layout} outlines")

    # the new frame: one rail button per tool plus Sun, and the light / dark switch recolours the 3D view
    assert len(win.rail.buttons()) == len(TOOLS) + 1
    win.set_theme("dark")
    bg = QtGui.QColor.fromRgbF(*win.plotter.renderer.GetBackground()).name()
    assert bg == "#1d2127", bg
    assert store.theme() == "dark"
    win.set_theme("light")
    bg = QtGui.QColor.fromRgbF(*win.plotter.renderer.GetBackground()).name()
    assert bg == th.view_style("light").bg, bg
    print("frame: top bar steps, tool rail and light / dark theme OK")

    win.open_data(str(files["las"]))
    win.extract_outlines()
    assert len(win.project.buildings) == 3, win.project.buildings
    win.bld_list.setCurrentRow(0)
    app.processEvents()
    win.grab().save(str(shot.with_name(shot.stem + "_outlines.png")))
    win.build_3d()
    win.apply_surface("walls", *preset_texture("Facade windows"), "Facade windows")
    win.apply_surface("roof", *preset_texture("Roof tiles"), "Roof tiles")

    # look at the longest wall of the smallest (rotated) building and click on it
    b = min(win.project.buildings, key=lambda b: b.area)
    ring = np.asarray(b.polygon.exterior.coords)
    edges = [(np.linalg.norm(ring[i + 1] - ring[i]), i) for i in range(len(ring) - 1)]
    _, i = max(edges)
    a, c = ring[i], ring[i + 1]
    d = (c - a) / np.linalg.norm(c - a)
    normal = np.array([d[1], -d[0], 0.0])
    target = np.array([*(a + c) / 2, b.base_z + 0.55 * b.height])
    cam = win.plotter.camera
    cam.focal_point = target
    cam.position = target + normal * 45 + np.array([0, 0, 14])
    cam.up = (0, 0, 1)
    win.plotter.render()
    app.processEvents()

    from PySide6.QtTest import QTest

    widget = win.plotter.interactor

    def qt_point(world):
        x, y = _world_to_display(win.plotter, world)
        s = widget.devicePixelRatioF()
        return QtCore.QPoint(int(round(x / s)), int(round(widget.height() - 1 - y / s)))

    def settle():
        QTest.qWait(60)  # simulated input goes through the OS event queue; give it time to arrive

    # 1) real mouse click in "Place sticker" mode
    assert win.lib_list.count() >= 6, "the starter stickers are missing from the library"
    win.add_library_image("OPEN", text_image("OPEN 24/7", color=(255, 255, 255), background=(200, 30, 45)))
    assert win.library[win.lib_list.currentRow()]["name"] == "OPEN" and win.click_mode == "place"
    assert win.library_panel.current().category == "Logos", "an upload under All belongs in Logos"
    win.s_w.setValue(8.0)
    QTest.mouseClick(widget, Qt.LeftButton, Qt.NoModifier, qt_point(target))
    settle()
    assert len(win.project.stickers) == 1, "a mouse click did not place the sticker"
    assert win.sticker_box.isVisibleTo(win), "the Selected sticker section should open for the new sticker"
    # the panel edits the placed sticker: the rotation slider and its number box move together
    win.s_rot_slider.setValue(30)
    assert win.s_rot.value() == 30
    QTest.qWait(400)
    assert abs(win.project.stickers[0].rotation - 30) < 1e-6, "the rotation did not reach the sticker"
    win.s_rot.setValue(0)
    assert win.s_rot_slider.value() == 0
    QTest.qWait(400)
    assert abs(win.project.stickers[0].rotation) < 1e-6
    print("selected sticker panel: rotation slider edits the sticker")
    st = win.project.stickers[0]
    print(f"click placed sticker {st.width:.2f} x {st.height:.2f} m, {len(st.decal.faces)} faces")

    # 2) real mouse drag in "Move sticker" mode: sticker follows, camera stays put
    win.set_mode("move")
    cam_before = np.array(cam.position)
    goal = target + np.array([*d, 0.0]) * 4.0
    QTest.mousePress(widget, Qt.LeftButton, Qt.NoModifier, qt_point(target))
    for t in np.linspace(0.25, 1.0, 4):
        QTest.mouseMove(widget, qt_point(target + (goal - target) * t))
        settle()
    QTest.mouseRelease(widget, Qt.LeftButton, Qt.NoModifier, qt_point(goal))
    settle()
    moved = np.linalg.norm(win.project.stickers[0].center - target)
    assert 3.0 < moved < 5.0, f"drag moved the sticker {moved:.2f} m instead of ~4 m"
    assert np.allclose(cam.position, cam_before), "the camera rotated during a sticker drag"
    print(f"drag moved sticker {moved:.2f} m, camera unchanged")
    win.undo()
    assert np.allclose(win.project.stickers[0].center, target, atol=0.5), "undo did not revert the drag"
    win.redo()
    print("undo/redo of the drag OK")
    # a library tile dropped on the wall places a second sticker there
    assert win._drop_sticker_at(widget.mapTo(win, qt_point(target))), "dropping a tile did not place it"
    assert len(win.project.stickers) == 2
    win.undo()
    assert len(win.project.stickers) == 1
    print("library tile dropped on the 3D view places the sticker")

    # 3) real mouse click in "Rotate view" mode selects the building, then a per-building material
    win.set_mode("select")
    QTest.mouseClick(widget, Qt.LeftButton, Qt.NoModifier, qt_point(target - np.array([*d, 0.0]) * 6.0))
    settle()
    assert win._selected_building_ids() == [b.id], f"click selected {win._selected_building_ids()}, not {b.id}"
    win.t_scope.setCurrentIndex(1)
    win.t_target.setCurrentIndex(0)
    win.t_source.setCurrentText("Brick")
    win.apply_surface_from_ui()
    names = [o.name for o in win.project.model_objects()]
    assert "walls_Brick" in names, names
    print(f"click selected building #{b.id}; per-building material applied: {names}")
    win.undo()  # back to the window facade for the screenshot
    win.bld_list.clearSelection()

    # 4) rotating with the mouse still works and stops when the button is released
    centre = QtCore.QPoint(widget.width() // 2, widget.height() // 2)
    before = np.array(cam.position)
    QTest.mousePress(widget, Qt.LeftButton, Qt.NoModifier, centre)
    for k in range(1, 6):
        QTest.mouseMove(widget, centre + QtCore.QPoint(20 * k, 0))
        settle()
    QTest.mouseRelease(widget, Qt.LeftButton, Qt.NoModifier, centre + QtCore.QPoint(100, 0))
    settle()
    after_drag = np.array(cam.position)
    QTest.mouseMove(widget, centre + QtCore.QPoint(-150, 40))  # no button held
    settle()
    assert not np.allclose(after_drag, before), "dragging did not rotate the view"
    assert np.allclose(np.array(cam.position), after_drag), "the view kept rotating after the button was released"
    print("view rotation by mouse OK and stops on release")
    cam.focal_point, cam.position, cam.up = target, target + normal * 45 + np.array([0, 0, 14]), (0, 0, 1)
    win.plotter.render()

    win.show_outlines.setChecked(False)
    win.plotter.render()
    app.processEvents()
    win.plotter.screenshot(screenshot)
    win.reset_view()
    app.processEvents()
    win.grab().save(str(shot.with_name(shot.stem + "_window.png")))
    win.project.export_3d(tmp / "selftest.glb")
    win.project.save(tmp / "selftest.vynl")
    print(f"buildings: {[round(b.area) for b in win.project.buildings]}")

    # 5) modelling tools in an empty scene, all driven by real mouse clicks and drags
    def look(focal, offset=(30, -45, 35)):
        cam.focal_point, cam.position, cam.up = focal, tuple(np.add(focal, offset)), (0, 0, 1)
        win.plotter.reset_camera_clipping_range()
        win.plotter.render()
        settle()

    def click(world):
        QTest.mouseClick(widget, Qt.LeftButton, Qt.NoModifier, qt_point(np.asarray(world, float)))
        settle()

    def drag(a, b, steps=5):
        a, b = np.asarray(a, float), np.asarray(b, float)
        QTest.mousePress(widget, Qt.LeftButton, Qt.NoModifier, qt_point(a))
        settle()
        for t in np.linspace(0, 1, steps + 1)[1:]:
            QTest.mouseMove(widget, qt_point(a + (b - a) * t))
            settle()
        QTest.mouseRelease(widget, Qt.LeftButton, Qt.NoModifier, qt_point(b))
        settle()

    def bounds():
        return np.round(win.project.buildings[0].polygon.bounds, 2)

    win.new_scene()
    win.snap.setCurrentIndex(3)  # 1 m
    look((6, 4, 0))
    win.set_mode("rect")
    assert win.drawing_box.isVisibleTo(win), "Snap / New height should show while drawing"
    click((0.2, -0.1, 0))
    click((11.8, 8.1, 0))
    assert len(win.project.buildings) == 1 and np.allclose(bounds(), (0, 0, 12, 8)), bounds()
    assert abs(win.project.buildings[0].height - 6) < 1e-6
    print("rectangle: 12 x 8 m building drawn by two clicks")

    win.set_mode("pushpull")
    drag((6, 4, 6), (6, 4, 10))
    assert abs(win.project.buildings[0].height - 10) < 1e-6, win.project.buildings[0].height
    drag((6, 0, 3), (6, -3, 3))
    assert np.allclose(bounds(), (0, -3, 12, 8)), bounds()
    print("push/pull: roof dragged to 10 m, south wall pushed out 3 m")

    win.set_mode("movebld")
    drag((6, 2.5, 10), (16, 2.5, 10))
    assert np.allclose(bounds(), (10, -3, 22, 8)), bounds()
    win.set_mode("rotatebld")
    drag((20, 2.5, 10), (16, 6.5, 10))
    assert np.allclose(bounds(), (10.5, -3.5, 21.5, 8.5)), bounds()
    print("move 10 m east and rotate 90 degrees by dragging")

    win.set_mode("tape")
    click((0, -15, 0))
    click((10, -15, 0))
    dist = win.measurements[-1][2]
    assert abs(dist - 10) < 0.25, dist
    print(f"tape measure: {dist:.2f} m")

    win.t_source.setCurrentText("Brick")
    win.set_mode("paint")
    click((16, 2.5, 10))
    bid = win.project.buildings[0].id
    assert win.project.building_textures[bid]["roof"].name == "Brick"
    print("paint bucket: roof painted with Brick")

    look((-15, 6, 0))
    win.set_mode("poly")
    for xy in [(-20, 0), (-10, 0), (-10, 6), (-14, 6), (-14, 12), (-20, 12), (-20, 0)]:
        click((*xy, 0))
    assert len(win.project.buildings) == 2 and abs(win.project.buildings[1].area - 96) < 1e-6
    win.undo()
    assert len(win.project.buildings) == 1
    win.redo()
    print("polygon: L-shaped 96 m² building drawn; undo/redo OK")

    # Undo / Redo in the top bar, Delete on the window: Delete the selected building, Undo brings it back,
    # Redo removes it again
    win.set_mode("select")
    assert win.top_bar.undo_btn.defaultAction() is win.undo_act, "Undo button missing"
    assert win.top_bar.redo_btn.defaultAction() is win.redo_act, "Redo button missing"
    assert all(a in win.actions() for a in (win.undo_act, win.redo_act, win.delete_act)), "edit shortcuts missing"
    n = len(win.project.buildings)
    win.bld_list.clearSelection()
    QTest.qWait(300)
    assert not win.delete_act.isEnabled(), "Delete should be greyed out with nothing selected"
    win._select_building(win.project.buildings[-1].id)
    QTest.qWait(300)
    assert win.delete_act.isEnabled() and win.undo_act.isEnabled()
    win.delete_act.trigger()
    QTest.qWait(300)
    assert len(win.project.buildings) == n - 1 and win.redo_act.isEnabled() is False
    win.undo_act.trigger()
    QTest.qWait(300)
    assert len(win.project.buildings) == n and win.redo_act.isEnabled()
    win.redo_act.trigger()
    QTest.qWait(300)
    assert len(win.project.buildings) == n - 1
    win.undo_act.trigger()
    QTest.qWait(300)
    print("toolbar Undo / Redo / Delete buttons OK")

    # scene tree: lists the buildings; select, hide and rename from it; panels move left / right
    def tree_row(bid):
        return next(it for it in win._tree_items() if win._tree_key(it) == ("building", bid))

    win._refresh_scene_tree()
    rows = [it for it in win._tree_items() if win._tree_key(it)[0] == "building"]
    assert len(rows) == len(win.project.buildings), (len(rows), len(win.project.buildings))
    first = win.project.buildings[0].id
    win.scene_tree.clearSelection()
    tree_row(first).setSelected(True)
    QTest.qWait(200)
    assert win._selected_building_ids() == [first], win._selected_building_ids()
    tree_row(first).setCheckState(0, Qt.Unchecked)
    QTest.qWait(200)
    drawn = set(np.concatenate([o.building_ids for o in win.model_objs]).tolist()) if win.model_objs else set()
    assert first not in drawn, "a hidden building is still drawn"
    tree_row(first).setCheckState(0, Qt.Checked)
    QTest.qWait(200)
    tree_row(first).setText(0, "Tower")
    QTest.qWait(200)
    assert win.project.building(first).name == "Tower"
    win.set_panel_side(win.scene_dock, "right")
    assert win.dockWidgetArea(win.scene_dock) == Qt.RightDockWidgetArea
    win.swap_panels()
    assert win.dockWidgetArea(win.scene_dock) == Qt.LeftDockWidgetArea
    assert win.dockWidgetArea(win.dock) == Qt.RightDockWidgetArea
    print("scene tree: select, hide/show and rename OK; panels move left and right")

    # split view: three views share the model, can be reordered, and the tools work in each of them
    win.set_view_count(3)
    QTest.qWait(200)
    assert len(win.order) == 3 and all(win.plotter.ren_win.HasRenderer(v.renderer) for v in win.order)
    assert win.order[1].renderer.GetViewProps().IsItemPresent(win.model_actors[0]), "views do not share the model"
    kinds = [v.kind for v in win.order]
    win.move_view(0, +1)
    assert [v.kind for v in win.order] == [kinds[1], kinds[0], kinds[2]]
    win.move_view(1, -1)
    win.reset_view()
    QTest.qWait(200)
    top = next(v for v in win.order if v.kind == "Top")

    def qt_point_in(view, world):
        x, y = _world_to_display(win.plotter, world, view.renderer)
        s = widget.devicePixelRatioF()
        return QtCore.QPoint(int(round(x / s)), int(round(widget.height() - 1 - y / s)))

    win.set_mode("rect")
    n = len(win.project.buildings)
    for corner in ((0.2, -12.1, 0.0), (5.9, -7.8, 0.0)):
        QTest.mouseClick(widget, Qt.LeftButton, Qt.NoModifier, qt_point_in(top, np.array(corner)))
        settle()
    assert len(win.project.buildings) == n + 1, "drawing in the Top view did not add a building"
    assert np.allclose(np.round(win.project.buildings[-1].polygon.bounds, 2), (0, -12, 6, -8)), \
        win.project.buildings[-1].polygon.bounds
    win.set_mode("select")
    win.grab().save(str(shot.with_name(shot.stem + "_views.png")))
    print("split view: three views share the model, move left/right, rectangle drawn in the Top view")

    win.sun_act.trigger()  # the Sun button on the rail opens the Sun section and switches the sun on
    assert win.sun_on.isChecked() and win.sun_box.isVisibleTo(win)
    win.sun_time.setValue(15 * 4)
    win.reset_view()
    settle()
    assert win._shadows_on
    win.grab().save(str(shot.with_name(shot.stem + "_modelling.png")))
    print(f"sun: {win.sun_info.text()}")
    print(f"outputs in {tmp}")
    win.close()
    return 0


def main(argv=None) -> int:
    argv = list(sys.argv if argv is None else argv)
    if "--selftest" in argv:
        i = argv.index("--selftest")
        return selftest(argv[i + 1] if i + 1 < len(argv) else "vynl_selftest.png")
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(argv)
    app.setApplicationName(APP_NAME)
    th.apply_theme(app, store.theme())
    win = MainWindow()
    win.show()
    for arg in argv[1:]:
        p = Path(arg)
        if p.suffix.lower() == ".vynl":
            win.open_project(str(p))
        elif p.suffix.lower() in SUPPORTED_EXTS:
            win.open_data(str(p))
    return app.exec()
