"""Vynl 3D desktop app: PySide6 window with a PyVista 3D view."""
from __future__ import annotations

import os

os.environ.setdefault("QT_API", "pyside6")

import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np
import pyvista as pv
import vtk
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt
from pyvistaqt import QtInteractor

from . import demo_data
from .loaders import SUPPORTED_EXTS, PointCloud, load_file
from .outlines import ROOF, WALL, OutlineParams
from .project import Project
from .texturing import PRESETS, load_image, preset_texture, text_image

APP_NAME = "Vynl 3D"
MAX_DISPLAY_POINTS = 3_000_000
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp", ".gif"}
DATA_FILTER = "3D data (*.las *.laz *.bin *.obj *.ply *.stl *.glb *.gltf *.off *.xyz *.pts);;All files (*)"
IMAGE_FILTER = "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp *.gif)"

CLASS_COLORS = np.full((256, 3), 170, np.uint8)
CLASS_COLORS[2] = (160, 125, 85)  # ground
CLASS_COLORS[3] = (150, 200, 120)
CLASS_COLORS[4] = (90, 170, 80)
CLASS_COLORS[5] = (40, 120, 40)  # vegetation
CLASS_COLORS[6] = (230, 80, 60)  # building
CLASS_COLORS[9] = (60, 120, 220)  # water

STEP_HINTS = {
    "start": "Step 1 · Open a LAS / BIN / OBJ file (or File → Generate demo files)",
    "loaded": "Step 2 · Outlines tab → Extract outlines",
    "outlines": "Step 3 · Check the outlines, delete the wrong ones, then Build 3D blocks",
    "model": "Step 4 · Stickers & Textures tab → add a sticker · or use the modelling tools in the toolbar",
    "empty": "Empty scene · Rectangle (R) or Polygon (L) to draw a building, then Push/Pull (U) its roof",
}

# (mode, toolbar label, shortcut, what it does). The same list drives the toolbar, the hints and the
# buttons on the Stickers tab. Drag tools take the mouse when pressed on the model; elsewhere it orbits.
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
    m = pv.PolyData(np.vstack(pts))
    m.lines = np.concatenate(cells)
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
        self.library = []  # [{"name", "image"}]
        self.model_actors = []
        self.model_objs = []  # SceneObjects behind model_actors (for picking buildings)
        self.sticker_actors = {}
        self.points_actor = None
        self.outline_actor = None
        self.highlight_actor = None
        self._custom_texture = None
        self._sticker_timer = QtCore.QTimer(self, singleShot=True, interval=150, timeout=self._apply_sticker_edits)

        central = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(central)
        lay.setContentsMargins(0, 0, 0, 0)
        self.plotter = QtInteractor(central)
        lay.addWidget(self.plotter.interactor)
        self.setCentralWidget(central)

        self._setup_plotter()
        self._build_panel()
        self._build_toolbar()
        self._build_menu()
        self.progress = QtWidgets.QProgressBar(maximumWidth=160)
        self.progress.setRange(0, 0)
        self.progress.hide()
        self.statusBar().addPermanentWidget(self.progress)
        self._hint("start")
        self._sync_enabled()

    # ------------------------------------------------------------------ setup
    def _setup_plotter(self):
        p = self.plotter
        p.set_background("#1d2127", top="#465061")
        p.add_axes()
        p.enable_depth_peeling(number_of_peels=6)
        vtk.vtkMapper.SetResolveCoincidentTopologyToPolygonOffset()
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
        self.tabs.addTab(self._scroll(self._sticker_tab()), "3 · Stickers && Textures")
        self.tabs.addTab(self._scroll(self._export_tab()), "4 · Export")
        self.tabs.addTab(self._scroll(self._sun_tab()), "5 · Sun")
        dock = QtWidgets.QDockWidget("Workflow", self)
        dock.setFeatures(QtWidgets.QDockWidget.DockWidgetMovable | QtWidgets.QDockWidget.DockWidgetFloatable)
        dock.setWidget(self.tabs)
        dock.setMinimumWidth(410)
        self.addDockWidget(Qt.RightDockWidgetArea, dock)
        self.dock = dock

    def _data_tab(self):
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        b = QtWidgets.QPushButton("Open LAS / BIN / OBJ…")
        b.setMinimumHeight(36)
        b.clicked.connect(lambda: self.open_data())
        v.addWidget(b)
        demo = QtWidgets.QPushButton("Generate demo files…")
        demo.clicked.connect(self.generate_demo)
        v.addWidget(demo)

        g = QtWidgets.QGroupBox("Import options")
        f = QtWidgets.QFormLayout(g)
        self.up_axis = QtWidgets.QComboBox()
        self.up_axis.addItems(["Auto (OBJ/GLB: Y up, others: Z up)", "Z up", "Y up"])
        self.up_axis.setToolTip("Which axis points to the sky in the mesh file.")
        self.bin_layout = QtWidgets.QComboBox()
        for label, key in [("Auto detect", "auto"), ("float32 X Y Z I (KITTI / Velodyne)", "xyzi_f4"),
                           ("float32 X Y Z", "xyz_f4"), ("float64 X Y Z", "xyz_f8"), ("float64 X Y Z I", "xyzi_f8")]:
            self.bin_layout.addItem(label, key)
        f.addRow("Up axis", self.up_axis)
        f.addRow(".bin layout", self.bin_layout)
        v.addWidget(g)

        self.info = QtWidgets.QLabel("No data loaded.")
        self.info.setWordWrap(True)
        self.info.setTextFormat(Qt.RichText)
        self.info.setStyleSheet("padding: 6px; background: rgba(127,127,127,0.12); border-radius: 4px;")
        v.addWidget(self.info)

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
        v.addWidget(g)
        v.addStretch(1)
        return w

    def _outline_tab(self):
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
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
        v.addWidget(g)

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
        v.addWidget(g)

        self.extract_btn = QtWidgets.QPushButton("Extract outlines")
        self.extract_btn.setMinimumHeight(36)
        self.extract_btn.clicked.connect(self.extract_outlines)
        v.addWidget(self.extract_btn)

        g = QtWidgets.QGroupBox("Buildings")
        gv = QtWidgets.QVBoxLayout(g)
        self.bld_list = QtWidgets.QListWidget()
        self.bld_list.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        self.bld_list.setMinimumHeight(150)
        self.bld_list.itemSelectionChanged.connect(self._building_selection_changed)
        gv.addWidget(self.bld_list)
        row = QtWidgets.QHBoxLayout()
        self.del_bld = QtWidgets.QPushButton("Delete selected")
        self.del_bld.clicked.connect(self.delete_buildings)
        self.bld_height = spin(1, 500, 10, 0.5, 1, " m")
        self.set_h = QtWidgets.QPushButton("Set height")
        self.set_h.clicked.connect(self.set_building_height)
        row.addWidget(self.del_bld)
        row.addStretch(1)
        row.addWidget(self.bld_height)
        row.addWidget(self.set_h)
        gv.addLayout(row)
        v.addWidget(g)

        row = QtWidgets.QHBoxLayout()
        self.build_btn = QtWidgets.QPushButton("Build 3D blocks")
        self.build_btn.setMinimumHeight(36)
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
        v.addStretch(1)
        return w

    def _sticker_tab(self):
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)

        g = QtWidgets.QGroupBox("Sticker library")
        gv = QtWidgets.QVBoxLayout(g)
        self.lib_list = QtWidgets.QListWidget()
        self.lib_list.setViewMode(QtWidgets.QListView.IconMode)
        self.lib_list.setIconSize(QtCore.QSize(64, 64))
        self.lib_list.setResizeMode(QtWidgets.QListView.Adjust)
        self.lib_list.setMovement(QtWidgets.QListView.Static)
        self.lib_list.setFixedHeight(110)
        self.lib_list.currentRowChanged.connect(self._library_changed)
        gv.addWidget(self.lib_list)
        row = QtWidgets.QHBoxLayout()
        for text, fn in [("Add image…", self.add_library_images), ("Add text…", self.add_text_sticker),
                         ("Remove", self.remove_library_item)]:
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(fn)
            row.addWidget(b)
        gv.addLayout(row)
        v.addWidget(g)

        g = QtWidgets.QGroupBox("Mouse click on the model")
        g.setStyleSheet("QPushButton:checked { background: #2f7de1; color: white; font-weight: bold; }")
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

        g = QtWidgets.QGroupBox("Sticker size")
        f = QtWidgets.QFormLayout(g)
        self.s_w = spin(0.05, 500, 4.0, 0.25, 2, " m")
        self.s_h = spin(0.05, 500, 2.0, 0.25, 2, " m")
        self.s_lock = QtWidgets.QCheckBox("Keep image proportions")
        self.s_lock.setChecked(True)
        self.s_rot = spin(-180, 180, 0, 5, 0, "°")
        self.s_op = QtWidgets.QSlider(Qt.Horizontal)
        self.s_op.setRange(5, 100)
        self.s_op.setValue(100)
        f.addRow("Width", self.s_w)
        f.addRow("Height", self.s_h)
        f.addRow(self.s_lock)
        f.addRow("Rotation", self.s_rot)
        f.addRow("Opacity", self.s_op)
        self.s_w.valueChanged.connect(self._width_changed)
        self.s_h.valueChanged.connect(self._height_changed)
        self.s_lock.toggled.connect(lambda *_: self._width_changed())
        self.s_rot.valueChanged.connect(self._sticker_edit)
        self.s_op.valueChanged.connect(self._sticker_edit)
        v.addWidget(g)

        g = QtWidgets.QGroupBox("Placed stickers")
        gv = QtWidgets.QVBoxLayout(g)
        self.placed_list = QtWidgets.QListWidget()
        self.placed_list.setMinimumHeight(90)
        self.placed_list.currentRowChanged.connect(self._placed_changed)
        gv.addWidget(self.placed_list)
        b = QtWidgets.QPushButton("Delete sticker")
        b.clicked.connect(self.delete_sticker)
        gv.addWidget(b)
        v.addWidget(g)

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
        v.addWidget(g)
        self._texture_source_changed()
        v.addStretch(1)
        return w

    def _export_tab(self):
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)

        def group(title, buttons, extra=None):
            g = QtWidgets.QGroupBox(title)
            gv = QtWidgets.QVBoxLayout(g)
            if extra is not None:
                gv.addWidget(extra)
            for text, fn in buttons:
                b = QtWidgets.QPushButton(text)
                b.clicked.connect(fn)
                gv.addWidget(b)
            v.addWidget(g)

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

    def _build_menu(self):
        mb = self.menuBar()
        m = mb.addMenu("&File")
        m.addAction("Open data…", lambda: self.open_data(), QtGui.QKeySequence.Open)
        m.addAction("Open project…", self.open_project)
        m.addAction("Save project…", self.save_project, QtGui.QKeySequence.Save)
        m.addSeparator()
        m.addAction("Generate demo files…", self.generate_demo)
        m.addAction("Save screenshot…", self.save_screenshot)
        m.addSeparator()
        m.addAction("Quit", self.close, QtGui.QKeySequence.Quit)
        m = mb.addMenu("&Edit")
        m.addAction("Undo", self.undo, QtGui.QKeySequence.Undo)
        m.addAction("Redo", self.redo, QtGui.QKeySequence("Ctrl+Y"))
        m = mb.addMenu("&View")
        m.addAction("Reset view", self.reset_view, "R")
        m.addAction("Top view", lambda: (self.plotter.view_xy(), self.plotter.render()), "T")
        m.addAction("Toggle points", lambda: self.show_points.toggle(), "P")
        m.addAction("Toggle outlines", lambda: self.show_outlines.toggle(), "O")
        m = mb.addMenu("&Help")
        m.addAction("Quick guide", self.show_guide, QtGui.QKeySequence.HelpContents)

    # ------------------------------------------------------------------ status / tasks
    def _hint(self, key_or_text):
        text = STEP_HINTS.get(key_or_text, key_or_text)
        overlay = text.replace("→", ">")  # the 3D view's font has no arrow glyph
        self.plotter.add_text(overlay, position="upper_left", font_size=10, color="#f0f0f0", name="hint")
        self.statusBar().showMessage(text)

    def _busy(self, on, label=""):
        self.dock.setEnabled(not on)
        self.menuBar().setEnabled(not on)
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

    def _guard(self, fn, *args):
        try:
            return fn(*args)
        except Exception as e:
            self.error(str(e), traceback.format_exc())

    def _sync_enabled(self):
        prj = self.project
        self.pc_group.setEnabled(prj.is_point_cloud)
        self.mesh_group.setEnabled(prj.is_mesh)
        self.extract_btn.setEnabled(prj.data is not None)
        self.build_btn.setEnabled(bool(prj.buildings))
        self.unbuild_btn.setEnabled(prj.building_mesh is not None)

    # ------------------------------------------------------------------ data
    def open_data(self, path=None):
        if path is None:
            path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open 3D data", "", DATA_FILTER)
            if not path:
                return
        up = {0: "auto", 1: "z", 2: "y"}[self.up_axis.currentIndex()]
        layout = self.bin_layout.currentData()
        self.run_task(f"Loading {Path(path).name}…", lambda: load_file(path, up_axis=up, bin_layout=layout),
                      lambda data: self._data_loaded(data, path, up, layout))

    def _data_loaded(self, data, path, up, layout):
        self.project.set_data(data, path, up, layout)
        self._clear_scene()
        if self.project.is_point_cloud:
            self.color_mode.blockSignals(True)
            self.color_mode.setCurrentIndex(0 if data.colors is not None else 1)
            self.color_mode.blockSignals(False)
            self.show_points.setChecked(True)
            self.render_points()
        else:
            self.render_model()
        self.render_outlines()
        self._refresh_building_list()
        self._refresh_placed_list()
        self._update_info()
        self._sync_enabled()
        self.reset_view()
        self.tabs.setCurrentIndex(1)
        self._hint("loaded")

    def _update_info(self):
        prj = self.project
        d = prj.data
        if d is None:
            self.info.setText("No data loaded.")
            return
        name = Path(prj.source).name
        if isinstance(d, PointCloud):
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
        self.points_actor = self.outline_actor = self.highlight_actor = None
        self.model_actors = []
        self.sticker_actors = {}

    def render_points(self):
        if self.points_actor is not None:
            self.plotter.remove_actor(self.points_actor, render=False)
            self.points_actor = None
        pc = self.project.data
        if not isinstance(pc, PointCloud):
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
            self.plotter.render()

    def _point_size_changed(self, size):
        if self.points_actor is not None:
            self.points_actor.GetProperty().SetPointSize(size)
            self.plotter.render()

    def render_model(self):
        for a in self.model_actors:
            self.plotter.remove_actor(a, render=False)
        self.model_actors = []
        self.model_objs = self.project.model_objects()
        for i, o in enumerate(self.model_objs):
            mesh = poly_mesh(o.vertices, o.faces, o.uv if o.image is not None else None)
            common = dict(name=f"model_{i}", reset_camera=False, smooth_shading=False, ambient=0.25, diffuse=0.85)
            if o.uv is not None and o.image is not None:
                actor = self.plotter.add_mesh(mesh, texture=make_texture(o.image, True), color="white", **common)
            else:
                rgb = np.array(o.color if o.color is not None else (200, 200, 200)) / 255
                actor = self.plotter.add_mesh(mesh, color=rgb, **common)
            self.model_actors.append(actor)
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
        if blds and self.show_outlines.isChecked():
            self.outline_actor = self.plotter.add_mesh(lines_mesh(self._outline_polylines(blds)), color="#ffd21f",
                                                       line_width=2, pickable=False, name="outlines",
                                                       reset_camera=False, lighting=False)
        sel = set(self._selected_building_ids())
        hb = [b for b in blds if b.id in sel]
        if hb:  # selected buildings are always shown, even with outlines hidden
            self.highlight_actor = self.plotter.add_mesh(lines_mesh(self._outline_polylines(hb)), color="#ff3df2",
                                                         line_width=5, pickable=False, name="highlight",
                                                         reset_camera=False, lighting=False)
        self.plotter.render()

    def _render_sticker(self, st, render=True):
        key = id(st)
        if key in self.sticker_actors:
            self.plotter.remove_actor(self.sticker_actors.pop(key), render=False)
        if st.decal is None or len(st.decal.faces) == 0:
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
        self.plotter.reset_camera()
        self.plotter.view_isometric()
        self.plotter.render()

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

    def _refresh_building_list(self):
        self.bld_list.blockSignals(True)
        self.bld_list.clear()
        for b in self.project.buildings:
            holes = f" · {len(b.polygon.interiors)} courtyard(s)" if len(b.polygon.interiors) else ""
            item = QtWidgets.QListWidgetItem(
                f"#{b.id}   {b.area:,.0f} m²   height {b.height:.1f} m   {len(b.polygon.exterior.coords) - 1} corners{holes}")
            item.setData(Qt.UserRole, b.id)
            self.bld_list.addItem(item)
        self.bld_list.blockSignals(False)

    def _selected_building_ids(self):
        return [it.data(Qt.UserRole) for it in self.bld_list.selectedItems()]

    def _building_selection_changed(self):
        ids = self._selected_building_ids()
        if ids:
            b = next(b for b in self.project.buildings if b.id == ids[0])
            self.bld_height.setValue(b.height)
        self.render_outlines()

    def delete_buildings(self):
        ids = self._selected_building_ids()
        if not ids:
            return
        self.project.remove_buildings(ids)
        self._refresh_building_list()
        self.render_outlines()
        if self.project.building_mesh is not None:
            self.render_model()
            self.render_stickers()
        self._sync_enabled()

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
        if self.project.is_point_cloud:
            self.show_points.setChecked(False)
        self._sync_enabled()
        self.tabs.setCurrentIndex(2)
        self._hint("model")

    def clear_3d(self):
        self.project.clear_3d()
        self.render_model()
        self.render_stickers()
        if self.project.is_point_cloud:
            self.show_points.setChecked(True)
        self._sync_enabled()

    # ------------------------------------------------------------------ sticker library
    def add_library_image(self, name, image):
        self.library.append({"name": name, "image": image})
        item = QtWidgets.QListWidgetItem(thumb_icon(image), name[:14])
        item.setToolTip(name)
        self.lib_list.addItem(item)
        self.lib_list.setCurrentRow(self.lib_list.count() - 1)
        self.placed_list.setCurrentRow(-1)
        self.mode_group.button(1).setChecked(True)

    def add_library_images(self):
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(self, "Sticker images", "", IMAGE_FILTER)
        for p in paths:
            self._guard(lambda p=p: self.add_library_image(Path(p).stem, load_image(p)))

    def add_text_sticker(self):
        dlg = TextStickerDialog(self)
        if dlg.exec() == QtWidgets.QDialog.Accepted:
            self.add_library_image(dlg.name(), dlg.image())

    def remove_library_item(self):
        row = self.lib_list.currentRow()
        if row >= 0:
            self.library.pop(row)
            self.lib_list.takeItem(row)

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

    def _mode_changed(self, *_):
        btn = self.mode_group.checkedButton()
        self.click_mode = btn.property("mode") if btn else "rotate"
        self._hint({"rotate": "model" if self.project.target_mesh() is not None else "start",
                    "place": "place", "move": "move"}[self.click_mode])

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

    def _placed_changed(self, row):
        st = self.current_sticker()
        if st is None:
            return
        for wdg, val in ((self.s_w, st.width), (self.s_h, st.height), (self.s_rot, st.rotation)):
            wdg.blockSignals(True)
            wdg.setValue(val)
            wdg.blockSignals(False)
        self.s_op.blockSignals(True)
        self.s_op.setValue(int(round(st.opacity * 100)))
        self.s_op.blockSignals(False)

    def _refresh_placed_list(self, select=None):
        self.placed_list.blockSignals(True)
        self.placed_list.clear()
        for i, st in enumerate(self.project.stickers):
            item = QtWidgets.QListWidgetItem(thumb_icon(st.image, 32), f"{st.name}  ·  {st.width:.2f} × {st.height:.2f} m")
            self.placed_list.addItem(item)
        self.placed_list.blockSignals(False)
        if select is not None:
            self.placed_list.setCurrentRow(select)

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
    # Clicks (press + release without moving) select or place; in "Move sticker" mode a press on the
    # model starts dragging the sticker and the camera is held still until the button is released.
    def _abort(self, name):
        self.plotter.iren.interactor.GetCommand(self._obs[name]).SetAbortFlag(1)

    def _on_left_press(self, obj, _event):
        x, y = obj.GetEventPosition()
        self._press_pos = (x, y)
        if self.click_mode == "move" and self._begin_drag(x, y):
            self._abort("press")

    def _on_mouse_move(self, obj, _event):
        if self._dragging is None:
            return
        self._drag_to(*obj.GetEventPosition())
        self._abort("move")

    def _on_left_release(self, obj, _event):
        """Release seen by the interactor: ends sticker drags (the camera never had the mouse then)."""
        if self._dragging is not None:
            self._dragging = None
            self._press_pos = None
            self._abort("release")
            self.statusBar().showMessage("Sticker moved (Ctrl+Z to undo)")
            return
        self._release_click()

    def _on_style_release(self, *_):
        """Release seen by the camera control, which captures the mouse while rotating."""
        if self._dragging is None:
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

    def _pick(self, x, y, actors):
        """(actor, cell id, position, unit normal) under display point (x, y), or None."""
        actors = [a for a in actors if a is not None]
        if not actors:
            return None
        self.picker.InitializePickList()
        for a in actors:
            self.picker.AddPickList(a)
        if not self.picker.Pick(x, y, 0, self.plotter.renderer):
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
        if np.dot(n, np.array(self.plotter.camera.position) - pos) < 0:  # inside-out face
            n, two_sided = -n, True
        return pos, n, two_sided

    def _sticker_at(self, x, y):
        by_actor = {_addr(a): st for st in self.project.stickers if (a := self.sticker_actors.get(id(st)))}
        hit = self._pick(x, y, list(self.sticker_actors.values()))
        return None if hit is None else by_actor.get(_addr(hit[0]))

    def _building_at(self, x, y):
        hit = self._pick(x, y, self.model_actors)
        if hit is None:
            return None
        addr, cell = _addr(hit[0]), hit[1]
        for actor, obj in zip(self.model_actors, self.model_objs):
            if _addr(actor) == addr and obj.building_ids is not None and 0 <= cell < len(obj.building_ids):
                return int(obj.building_ids[cell])
        return None

    def click_at(self, x, y, ctrl=False):
        """A click at display coordinates (x, y): place a sticker, or select a sticker / building."""
        if not self.model_actors and self.click_mode != "rotate":
            self._hint("Build the 3D model first (Outlines tab → Build 3D blocks)")
            return False
        if self.click_mode == "place":
            hit = self._surface_hit(x, y)
            return hit is not None and self._place_sticker(*hit)
        st = self._sticker_at(x, y)
        if st is not None:
            self._select_sticker(st)
            return True
        bid = self._building_at(x, y)
        if bid is not None:
            self._select_building(bid, toggle=ctrl)
            return True
        return False

    def _begin_drag(self, x, y):
        st = self._sticker_at(x, y)
        if st is not None:
            self._select_sticker(st)
        else:
            st = self.current_sticker()
            if st is None or self._surface_hit(x, y) is None:
                return False
        self.project.checkpoint()
        self._dragging = st
        self._drag_to(x, y)
        return True

    def _drag_to(self, x, y):
        st, hit = self._dragging, self._surface_hit(x, y)
        if st is None or hit is None:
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

    def _place_sticker(self, pos, n, two_sided):
        row = self.lib_list.currentRow()
        if row < 0:
            self._hint("Add a sticker image or text first")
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
        if self._dragging is not None:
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
            self.error("Materials per building need 3D blocks (Outlines tab → Build 3D blocks).")
            return False
        ids = self._selected_building_ids()
        if not ids:
            self.error("Select buildings first: click them in the 3D view with 'Rotate view' on "
                       "(Ctrl+click for more), or pick them in the Outlines tab.")
            return False
        return ids

    def apply_surface_from_ui(self):
        if self.project.target_mesh() is None:
            return self.error("Build the 3D model first (Outlines tab → Build 3D blocks).")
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
            path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open project", "", "Vynl 3D project (*.vynl)")
            if not path:
                return
        self.run_task("Opening project…", lambda: Project.open(path), self._project_opened)

    def _project_opened(self, prj):
        self.project = prj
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
            "   Big projected coordinates are recentred automatically.\n\n"
            "2. Outlines: Extract outlines. Select wrong ones and delete them; fix heights if needed.\n"
            "   Build 3D blocks turns the outlines into a solid model (meshes can be decorated directly).\n\n"
            "3. Stickers & Textures: add an image or a text sticker, choose 'Place sticker' and click a wall.\n"
            "   With 'Rotate view' on, click a sticker to select it (then resize/rotate it) or click a building\n"
            "   to select it (Ctrl+click for more). With 'Move sticker' on, drag a sticker along the walls.\n"
            "   Surface material tiles a texture over walls or roofs (sizes in metres), on all buildings or\n"
            "   only the selected ones.\n\n"
            "4. Export: outlines to GeoJSON/DXF, the decorated model to GLB/OBJ, or a screenshot.\n\n"
            "Mouse: left-drag rotate · right-drag / wheel zoom · middle-drag or Shift+left-drag pan.\n"
            "Keys: Ctrl+Z / Ctrl+Y undo / redo · R reset view · T top view · P points · O outlines."))

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        for url in e.mimeData().urls():
            p = Path(url.toLocalFile())
            ext = p.suffix.lower()
            if ext in SUPPORTED_EXTS:
                self.open_data(str(p))
            elif ext in IMAGE_EXTS:
                self._guard(lambda p=p: self.add_library_image(p.stem, load_image(p)))
            elif ext == ".vynl":
                self.open_project(str(p))

    def closeEvent(self, e):
        self.plotter.close()
        super().closeEvent(e)


# =========================================================================== entry points
def _world_to_display(plotter, point):
    ren = plotter.renderer
    ren.SetWorldPoint(*point, 1.0)
    ren.WorldToDisplay()
    x, y, _ = ren.GetDisplayPoint()
    return int(round(x)), int(round(y))


def selftest(screenshot: str) -> int:
    """Drive the whole workflow on demo data and save a screenshot (used for verification)."""
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    app.setStyle("Fusion")
    win = MainWindow()
    win.synchronous = True
    win.show()
    app.processEvents()
    tmp = Path(tempfile.mkdtemp(prefix="vynl_selftest_"))
    files = demo_data.write_demo_files(tmp)

    shot = Path(screenshot)
    for key in ("bin", "obj"):
        win.open_data(str(files[key]))
        win.extract_outlines()
        print(f"{key}: {len(win.project.buildings)} buildings")
        assert len(win.project.buildings) == 3, (key, win.project.buildings)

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
    win.add_library_image("OPEN", text_image("OPEN 24/7", color=(255, 255, 255), background=(200, 30, 45)))
    win.s_w.setValue(8.0)
    QTest.mouseClick(widget, Qt.LeftButton, Qt.NoModifier, qt_point(target))
    settle()
    assert len(win.project.stickers) == 1, "a mouse click did not place the sticker"
    st = win.project.stickers[0]
    print(f"click placed sticker {st.width:.2f} x {st.height:.2f} m, {len(st.decal.faces)} faces")

    # 2) real mouse drag in "Move sticker" mode: sticker follows, camera stays put
    win.mode_group.button(2).setChecked(True)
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

    # 3) real mouse click in "Rotate view" mode selects the building, then a per-building material
    win.mode_group.button(0).setChecked(True)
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
    app.setStyle("Fusion")
    win = MainWindow()
    win.show()
    for arg in argv[1:]:
        p = Path(arg)
        if p.suffix.lower() == ".vynl":
            win.open_project(str(p))
        elif p.suffix.lower() in SUPPORTED_EXTS:
            win.open_data(str(p))
    return app.exec()
