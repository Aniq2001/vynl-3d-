"""PostTerra SketchMapper desktop app: PySide6 window with a PyVista 3D view."""
from __future__ import annotations

import os

os.environ.setdefault("QT_API", "pyside6")

import datetime as _dt
import gc
import html
import math
import sys
import tempfile
import textwrap
import time
import traceback
from pathlib import Path

import numpy as np
import pyvista as pv
import shapely
import shapely.affinity
import shiboken6
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt
from pyvistaqt import QtInteractor
from shapely.geometry import Polygon

from . import _vtk as vtk
from . import demo_data
from . import depth_order
from . import group_tags  # a group's own tag
from . import present_explore
from . import opening_fit  # doors stay on their wall when they are scaled
from . import handoff  # files from a second start (dropped on the icon) come to this window
from .qt_env import set_windows_app_id
from . import warehouse as wh
from . import wide_lines  # lines that pass the eye stay thin
from .cad import OutlineCorners  # the snap grid's corners, kept until an outline changes
from .line_align import LineAlignment, classify_line_alignment
from .loaders import POINT_EXTS, SUPPORTED_EXTS, OutlineFile, PointCloud, load_file
from .loose_faces import can_explode
from .modeling import (edge_geometry, edge_runs, hard_corners, line_ray_param, nearest_edge, ray_plane_z, rectangle,
                       shadow_polygon, snap_point, sun_direction)
from .outlines import ROOF, WALL, OutlineParams, triangulate_polygon
from .sky_lighting import apply_neutral_lightkit
from .sun_study import sun_turned
from .pbr_materials import apply_pbr_to_vtk_property, reset_vtk_property_default
from .project import Project
from .handles import resize_from_point, rotation_from_point, sticker_handles
from .library import StickerLibrary
from .plan import hatch_lines, north_arrow, plan_geometry, scale_bar_blocks, scale_bar_length
from .steps import STEPS, buildings_summary, done_steps
from .texturing import PRESETS, load_image, preset_texture, text_image
from .ui import appearance, festive, floatpanel, graphics, motion, splash, store
from .ui import theme as th
from .ui import welcome_tour
from .ui import feedback_dialog  # Help › Send feedback…
from .ui import help_dialog  # Help › User Manual & Keyboard Shortcuts
from .ui import toolfinder  # the top bar's "Find a tool…" box
from .ui.library_panel import LibraryPanel
from .ui.framemeter import FrameMeter  # View › Frame rate
from .ui.redraw import one_redraw, piece_digest, set_point_labels
from .gdb_import import is_gdb_path
from .ui.shapes import SHAPE_MIME
from .ui.rightpanel import RightPanel, visible_sections
from .ui.toolrail import RailBar, ToolRail
from .ui.toolbar_customize import ToolbarCustomizeTools
from .ui.topbar import TopBar
from .ui.viewbar import ViewBar
from .ui.wallbar import WallBar
from .ui.cadtools import CadTools, export_formats, model_exts, model_filter
from .ui.compact import CompactTools
from .ui.components import FADED_OPACITY, ComponentTools
from .ui.tray import TrayPanels
from .ui.large_toolset import LargeToolSet  # SketchUp's Large Tool Set, ☰ View › Toolbars
from .ui.default_tray import DefaultTray  # SketchUp's Default Tray, ☰ Window › Default Tray
from .ui.labelpick import LabelPick  # measurement, dimension and text labels: picked, shown, erased, undone
from .ui.maplayer import MAP_NAME, MapLayer
from .ui.maptools import MAP_FORMATS, MapTools
from .ui.skyline_tools import SkylineTools  # Skyline 3DML import (through TerraExplorer Pro's converter)
from .ui.mappaint import MAP_MATERIALS, MapPaintTools
from .ui.guide_look import LABEL_SIZE, RULER_WIDTH  # the Tape Measure's lines, as SketchUp's
from .ui.sketchup_extras import SketchUpExtras, parse_array
from .ui.sketchup_tools import CLICK_TOOLS as SU_CLICK_TOOLS, SketchUpTools
from .ui.extension_tools import EXT_CLICK_TOOLS, ExtensionTools
from .ui.extension_manager import ExtensionManagerTools
from .ui.survey_tools import SurveyTools
from .ui.roomtool import RoomTools
from .ui.scalegrips import ScaleGrips
from .ui.photo_grips import PhotoGrips, is_only_photo_grounds, is_photo_ground
from .ui.inference_tools import InferenceTools
from .ui.pinpoint_tools import PinpointTools
from .ui.level_snap_tools import LevelSnapTools
from .level_snap import with_level_note
from .ui.turntools import TurnTools
from .ui.su_keys import SuKeys  # SketchUp's Quick Reference Card keys the other tools don't cover
from .ui.arc3 import ThreePointArc  # SketchUp's 3 Point Arc
from .ui.sketchup_draw_tools import SU_DRAW_MODES, SketchUpDrawTools  # Freehand, Arc (from its centre), Pie
from .ui.sketchup_pro_panels import SketchUpProPanels  # Outliner, Fog, Two-Point Perspective, Hidden Objects
from .edge_looks import lines_changed
from .ui.edge_blocks import EdgeBlocks, joined
from .ui.facetools import FaceTools
from .ui.freerect import SHAPE_KINDS, FreeRectangles
from .ui.clipboard_tools import ClipboardTools
from .ui.model_texture_tools import ModelTextureTools
from .ui.protractor_gizmo import ProtractorGizmoTools
from .ui.tool_cursors import ToolCursors
from .ui.texture_position import TexturePositionTools
from .ui.image_place_tools import ImagePlaceTools
from .ui.escalator_anim_tools import EscalatorAnimTools
from .ui.animation_tools import AnimationTools
from .ui.present_explore_tools import PresentExploreTools
from .ui.lighting_tools import LightingTools
from .ui.freemove_tools import FreeMoveTools
from .ui.rectaxes import RectAxes
from .ui.scene_axes import REACH_NAME, reach_mesh  # the axis lines, and the hidden ground's reach
from . import rectdraw
from .ui.selectmove import SelectMove
from .ui.face_editing import FaceEditing  # before MoreTools: clicks on faces, Push/Pull on models
from .ui.face_select import FaceSelect
from .ui.shape_tools import ShapeTools
from .ui.more_drawing import MoreDrawing  # before MoreTools: clicks, typed points, and drawing the free lines
from .ui.more_editing import MoreEditing  # first: it hands on with super() (clicks, typed sizes, Repeat)
from .ui.more_looks import MoreLooks  # looks, colour by tag, sun study, own shortcut keys, command scripts
from .ui.more_tools import MoreTools
from .ui.sketch_controls import SketchControls  # before MoreTools: clicks, arrow keys and typed values
from .ui.safe_save import SafeSave  # Ctrl+S, Save as, the backup and the automatic copies
from .ui.stickertools import StickerTools  # placed stickers: select again, move, grips, Stickers in scene
from .ui.sizeboxes import SizeBox, SizeBoxes
from .ui.cuttools import CutTools
from .ui.roofdots import RoofDots  # the selected roof's corners and lines, dragged
from .ui.roofsel import RoofSelect
from .ui.roofobject import RoofObject  # a roof of its own: free unless locked to its walls
from .ui.rooftools import RoofTools
from .ui.facadetools import FacadeTools
from .ui.ornamenttools import OrnamentTools
from .ui.designtools import DesignTools
from .ui.communitytools import CommunityTools
from .ui.warehousetools import WarehouseTools
from .ui.khubaibtools import KhubaibTools, greets_new_designs
from .ui.sketchtools import EDGE_STYLES, SketchTools
from .ui.navigation import CAMERA_MODES, FRAME_RATES, NavigationTools
from .ui.smooth_drag import (
    GpuDragSession,
    InputPacer,
    can_use_gpu_proxy,
    drag_transform_matrix,
)
from .ui.glass import GlassBackdrop, ViewCorners
from .ui.floatpanel import RADIUS as PANEL_RADIUS, FloatPanel, place_panels
from .ui.viewchip import ViewChip
from .ui.sounds import Sounds
from .ui.compare import CompareHandle, CompareSplit
from .ui.batch import MovingBatch
from .ui import instancing
from .ui.lod import LIGHT_POINTS, LevelOfDetail, light_points
from .ui import memorymeter
from .ui import updatechip
from .ui.present import PresentOverlay, present_subtitle
from .ui.showcase_overlay import ShowcaseTools
from .ui.automation_dialog import SmartAutomationTools
from .ui.manual_framing_dialog import ManualFramingTools
from .ui.widgets import Fold, HintCard, OkCard, card, elide
from .photo_ground import GEOTIFF_EXTS as PHOTO_GEOTIFF_EXTS, has_place as photo_has_place
from .walls import ROOF as ON_ROOF
from .walls import building_walls, nearest_wall, sticker_wall, wall_counts

APP_NAME = "PostTerra SketchMapper"
MAX_DISPLAY_POINTS = 3_000_000
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp", ".gif"}
_POINT_GLOBS = "*.las *.laz *.bin *.xyz *.pts"
_MESH_GLOBS = "*.obj *.ply *.stl *.glb *.gltf *.off"
PROJECT_EXTS = (".ptsm", ".vynl")  # .vynl: projects saved before the rename still open
MODEL_EXTS = set(model_exts())
SCAN_EXTS = set(POINT_EXTS)  # point clouds (and CloudCompare / Cloud Mapper .bin) always open as a scan
_SCAN_GLOBS = " ".join(f"*{e}" for e in sorted(SCAN_EXTS))
DRAWING_EXTS = {".dxf", ".dwg"}  # AutoCAD drawings: their closed outlines are imported as buildings
EARTH_EXTS = {".kmz", ".kml"}  # Google Earth: models at their place, outlines as buildings, a pin as the place
SLPK_EXTS = {".slpk"}  # ArcGIS scene layer packages: textured 3D models at their place
SKYLINE_EXTS = {".3dml"}  # Skyline TerraExplorer 3D mesh layers: read through Skyline's converter (skyline3dml.py)
PRESET_EXTS = {".ptpreset"}  # community presets: a door, a building, a material or a theme someone shared
GEOTIFF_EXTS = set(PHOTO_GEOTIFF_EXTS)  # maps (GeoTIFF orthophotos): on the ground where they say
_ALL_GLOBS = " ".join(["*.ptsm", "*.vynl", _SCAN_GLOBS, "*.dxf", "*.dwg", "*.kmz", "*.kml", "*.slpk", "*.3dml", "*.gdbtable", "gdb",
                       "*.ptpreset", "*.tif", "*.tiff"]
                      + [f"*{e}" for e in sorted(MODEL_EXTS)])
# the Open dialog: projects, scans, drawings and 3D models (both imported into the scene)
OPEN_FILTER = (f"Everything it opens ({_ALL_GLOBS});;PostTerra SketchMapper project (*.ptsm *.vynl);;"
               f"Scans: LAS, LAZ, BIN, XYZ, PTS ({_SCAN_GLOBS});;AutoCAD drawings (*.dxf *.dwg);;"
               "Google Earth (*.kmz *.kml);;ArcGIS scene layer package (*.slpk);;Skyline 3D mesh layer (*.3dml);;"
               "Esri File Geodatabase: any file in the .gdb folder, or a .zip (*.gdbtable *.gdbtablx gdb *.zip);;"
               "SketchMapper preset (*.ptpreset);;GeoTIFF maps (*.tif *.tiff);;" + model_filter())
SCAN_FILTER = (f"Scans and meshes ({_SCAN_GLOBS} {' '.join(f'*{e}' for e in sorted(MODEL_EXTS))});;"
               f"Point clouds ({_SCAN_GLOBS});;Meshes ({' '.join(f'*{e}' for e in sorted(MODEL_EXTS))});;All files (*)")
IMAGE_FILTER = "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp *.gif)"

CLASS_COLORS = np.full((256, 3), 170, np.uint8)
CLASS_COLORS[2] = (160, 125, 85)  # ground
CLASS_COLORS[3] = (150, 200, 120)
CLASS_COLORS[4] = (90, 170, 80)
CLASS_COLORS[5] = (40, 120, 40)  # vegetation
CLASS_COLORS[6] = (230, 80, 60)  # building
CLASS_COLORS[9] = (60, 120, 220)  # water

STEP_HINTS = {
    "start": "Start · draw with Rectangle (R) or Line (L), open a scan, import a 3D model (Ctrl+I), or type a "
             "command below",
    "loaded": "Scan open · ☰ Tools › Auto 3D model does it all, or Find outlines and then Build 3D blocks",
    "outline_file": "Outlines loaded from the file as 3D blocks · Stickers step → add a sticker, "
                    "then click a wall",
    "outline_file_mesh": "Outlines + mesh loaded · put stickers straight on the mesh, or Model step → "
                         "Build 3D blocks to sticker the outlines",
    "outline_file_empty": "No buildings could be made from the lines in this file",
    "outlines": "Check the outlines, delete the wrong ones, then ☰ Tools › Build 3D blocks",
    "built": "Check the heights and names, delete the wrong ones, then go on to Stickers",
    "model": "Click a building, model, guide or measurement to select it · edit with the tool rail or type commands below (HELP)",
    "empty": "Empty scene · draw with Rectangle (R) or Line (L), import a 3D model (Ctrl+I), or type HELP below",
}

# (mode, tool rail label, shortcut, what it does). The same list drives the tool rail, the ☰ Tools menu and
# the hints. Drag tools take the mouse when pressed on the model; elsewhere it orbits. The keys are SketchUp's
# defaults (Space Select, L Line, P Push/Pull, ...); tools SketchUp has no key for keep keys it does not use.
TOOLS = [
    ("select", "Select", "Space", "Click a building or sticker to select it (Ctrl+click adds, Shift+click adds or "
                                  "takes out, Ctrl+Shift+click takes out) · drag a box: left to right takes what "
                                  "is wholly inside, right to left whatever it touches"),
    ("rect", "Rectangle", "R", "Click two corners on the ground to draw a flat face, or on a face to draw on it · then "
                               "Push/Pull (P) pulls it up · "
                               "type width,height after the first corner · Alt at the first click: from the centre · "
                               "Tab: turned, at any angle · Esc cancels"),
    ("poly", "Polygon", "Shift+L", "Click the corners of a flat face on the ground · click the first corner or press Enter to "
                                "finish · then Push/Pull (P) pulls it up into a block"),
    ("circle", "Circle", "C", "Click the centre, then click or type the radius: a round flat face · then Push/Pull (P) "
                              "pulls it up"),
    ("curve", "Curve", "A", "Press on a wall and drag out or in to bend it into a curve · then type the exact bulge · "
                            "while drawing a Polygon, A makes the next side curved and L straight again"),
    ("line", "Line", "L", "Click an edge of a face, then another edge: the line splits the face (clicks between "
                          "bend it) · on a wall, R runs a level line round every wall · then Push/Pull (P) a part "
                          "in or out · click on open ground to draw the outline of a new face"),
    ("offset", "Offset", "F", "Click a face, move inwards or outwards and click (or type the distance): a copy of its "
                              "outline · click a 3D line: parallel lines"),
    ("cut", "Cut", "U", "Draw a square, circle, curve or free shape on a wall, then push it in, pull it out or right "
                        "through · Tab: next shape"),
    ("roof", "Roof", "Shift+R", "Pick a roof type in the chips, then click a building · drag the ridge up or down, or "
                                "across · drag an eaves edge out for the overhang · Tab: next type · then type an "
                                "exact value"),
    ("pushpull", "Push/Pull", "P", "Drag a roof up or down, a wall in or out, or any face of a shaped building · "
                                   "near a flat roof's side, drag sideways to pull that side out or in · then type "
                                   "an exact value · or click, move the mouse and click again"),
    ("movebld", "Move", "M", "Drag a building or model to move it, or an edge or point of a building to move "
                             "just that (roofs by hand), or a shape drawn on a face to move just it there · then type the "
                             "exact distance · or click, move the mouse and click again"),
    ("rotatebld", "Rotate", "Q", "Drag around a building or model to turn it (15° steps while snapping is on) · "
                                 "on a shape drawn on a face: turn just it there · click a corner or a place beside "
                                 "it: the centre to turn round"),
    ("scalebld", "Scale", "S", "Drag a grip to resize · type 2 or -1 to mirror"),
    ("eraser", "Eraser", "E", "Click an edge, a line or a label to erase it, or drag over them · Shift: hide · "
                              "Ctrl: soften · Ctrl+Shift (or Alt): unsoften"),
    ("tape", "Measure", "T", "Measure: click two points · tap Ctrl for Wall & Ground Ruler Guides (click any wall edge and drag along the wall)"),
    ("text", "Text", "X", "Click a wall, roof or the ground, then type the label"),
    ("section", "Section", "Y", "Click a wall or roof to cut the model open there · drag to move the cut"),
    ("paint", "Paint", "B", "Click a wall or roof to give that building the material set under Surface material "
                            "· Alt+click takes a face's material (Sample Paint) · Satellite photo: a roof takes the "
                            "map's photo of its place"),
    ("place", "Place sticker", "D", "Click on a wall or roof to place the selected sticker · drag to orbit"),
    ("move", "Move sticker", "J", "Drag a sticker along the walls · or click where the selected sticker should go"),
]
# SketchUp's camera tools: in View > Camera (not on the rail); the left button does their move.
CAMERA_TOOLS = [
    ("orbit", "Orbit", "O", "Drag to orbit about the point you press on · Shift+drag pans · the middle button orbits "
                            "in any tool"),
    ("pan", "Pan", "H", "Drag to slide the view · right-drag or Shift+middle-drag pans in any tool"),
    ("zoom", "Zoom", "Z", "Drag up to zoom in, down to zoom out, towards where you press · the wheel zooms in any "
                          "tool"),
    ("zoomwin", "Zoom Window", "Ctrl+Shift+W", "Drag a box round what you want to fill the view"),
]
STEP_HINTS.update({mode: tip for mode, _label, _key, tip in TOOLS + CAMERA_TOOLS})
VIEW_KINDS = {  # direction from the model to the camera, and the screen's up direction
    "3D": ((1.0, 1.0, 1.0), (0, 0, 1)),
    "Top": ((0.0, 0.0, 1.0), (0, 1, 0)),
    "Front": ((0.0, -1.0, 0.0), (0, 0, 1)),
    "Back": ((0.0, 1.0, 0.0), (0, 0, 1)),
    "Left": ((-1.0, 0.0, 0.0), (0, 0, 1)),
    "Right": ((1.0, 0.0, 0.0), (0, 0, 1)),
}
DEFAULT_EXTRA_VIEWS = ["Top", "Front", "Right"]
RAIL_AREAS = {"left": Qt.LeftToolBarArea, "top": Qt.TopToolBarArea, "right": Qt.RightToolBarArea,
              "bottom": Qt.BottomToolBarArea}  # the tool bar's edges (store.rail_place)


class _View:
    """One of the side-by-side views: a VTK renderer with its own camera and view direction."""

    def __init__(self, renderer, kind):
        self.renderer, self.kind, self.fitted = renderer, kind, False
        self.own_props = []  # drawn only in this view (the plan drawing); never copied from or to other views
        self.overlay = None  # the plan's north arrow and scale bar, kept up to date before every frame
        self.drawn_mpp = None  # metres per pixel when the architectural plan was last drawn (hatching follows zoom)


DRAG_TOOLS = {"move", "pushpull", "movebld", "rotatebld", "scalebld", "section", "curve"}
HANDLE_PICK_PX = 8  # how near (screen pixels) the mouse must be to grab a sticker handle
MODEL_TOOLS = {"pushpull", "movebld", "rotatebld", "scalebld", "section", "paint", "place", "move", "line", "offset",
               "curve", "cut", "roof"}  # need 3D blocks / a mesh


FACECAM_SHADOW_TRIANGLES = 20000  # bigger models in face-the-camera copies cast no shadow (too slow to work out)


# =========================================================================== small helpers
def model_shadow_polygon(V, F, sun_vec, ground_z, origin=None, angle=0.0):
    """The shadow a mesh casts on the level ground at *ground_z*: its triangles moved along the sun rays, joined.
    With *origin*, the mesh is first turned by *angle* (radians) about the vertical through it."""
    s = np.asarray(sun_vec, float)
    V = np.asarray(V, float)
    if s[2] <= 1e-6 or not len(F):
        return Polygon()
    if origin is not None and angle:
        c, sn = math.cos(angle), math.sin(angle)
        o = np.asarray(origin, float)[:2]
        xy = V[:, :2] - o
        V = np.column_stack([xy[:, 0] * c - xy[:, 1] * sn + o[0], xy[:, 0] * sn + xy[:, 1] * c + o[1], V[:, 2]])
    t = np.maximum(V[:, 2] - ground_z, 0.0) / s[2]
    xy = V[:, :2] - s[:2] * t[:, None]
    tri = xy[np.asarray(F, np.int64)]
    area = 0.5 * np.abs((tri[:, 1, 0] - tri[:, 0, 0]) * (tri[:, 2, 1] - tri[:, 0, 1])
                        - (tri[:, 2, 0] - tri[:, 0, 0]) * (tri[:, 1, 1] - tri[:, 0, 1]))
    tri = tri[area > 1e-9]
    if not len(tri):
        return Polygon()
    rings = np.concatenate([tri, tri[:, :1]], axis=1)
    return shapely.union_all(shapely.polygons(rings)).buffer(0)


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
    # no bigger than the graphics quality allows (ui/graphics.py): a 16k photo texture fills a small card's memory
    a = np.asarray(graphics.fit_texture(img))
    if a.ndim == 3 and a.dtype == np.uint8 and a[::-1].flags.c_contiguous:  # loaders.lowest_row_first
        from vtkmodules.util.numpy_support import numpy_to_vtk
        from vtkmodules.vtkCommonDataModel import vtkImageData

        image = vtkImageData()
        image.SetDimensions(a.shape[1], a.shape[0], 1)
        rows = numpy_to_vtk(a[::-1].reshape(-1, a.shape[2]), deep=False)  # the picture itself, not a second copy
        rows.SetName("Image")
        image.GetPointData().SetScalars(rows)
        tex = pv.Texture(image)
    else:
        tex = pv.Texture(np.ascontiguousarray(a))
    tex.repeat = repeat
    tex.interpolate = True
    if repeat:
        try:
            tex.mipmap = True
        except Exception:
            pass
    return tex


def send_pictures(plotter, new) -> None:
    """The big ones of the *new* textures go to the graphics card one by one. Sent all in one frame, the driver keeps an
    upload buffer for each of them (400 MB for 24 pictures of 2048 x 2048)."""
    big = [t for t in new if min(t.GetInput().GetDimensions()[:2]) >= 1024]
    window = plotter.render_window
    if not big or window is None or window.GetNeverRendered():
        return
    window.MakeCurrent()
    if window.IsCurrent():
        for t in big:
            t.Render(plotter.renderer)
            t.PostRender(plotter.renderer)
            window.WaitForCompletion()


def lines_mesh(polylines) -> pv.PolyData:
    pts, cells, base = [], [], 0
    for pl in polylines:
        n = len(pl)
        pts.append(pl)
        cells.append(np.concatenate([[n], np.arange(base, base + n)]))
        base += n
    # lines only: building PolyData from bare points would add a vertex cell per point as well
    return pv.PolyData(np.vstack(pts), lines=np.concatenate(cells))


def saved_lines_mesh(lines, theme: str = "dark", default=(0, 0, 0)) -> pv.PolyData:
    """Polylines from a CloudCompare file, closed ones closed, each in its saved colour
    (very light colours are darkened on a white scene so they stay visible)."""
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


class TileSpin(QtWidgets.QDoubleSpinBox):
    """A side of the Paint Bucket's tile, in metres. *exact* is the size of the picture it holds, which the box may only
    show rounded or limited (0.08 as 0.10): value() is that one, until a number in the boxes is changed."""

    exact = None

    def value(self) -> float:
        return self.shown() if self.exact is None else self.exact

    def shown(self) -> float:
        return super().value()


def spin(lo, hi, value, step=0.1, decimals=1, suffix="", tip="", box=QtWidgets.QDoubleSpinBox):
    s = box()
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
        self.font_box = QtWidgets.QComboBox()
        self.font_box.addItems(self.FONTS)
        self.size_box = QtWidgets.QSpinBox()
        self.size_box.setRange(24, 400)
        self.size_box.setValue(160)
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
        form.addRow("Font", self.font_box)
        form.addRow("Size (px)", self.size_box)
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
        for sig in (self.text.textChanged, self.font_box.currentIndexChanged, self.size_box.valueChanged,
                    self.fg.changed, self.bg.changed, self.use_bg.toggled):
            sig.connect(self._update)
        self._update()

    def image(self) -> np.ndarray:
        return text_image(self.text.toPlainText() or " ", color=self.fg.rgb,
                          background=self.bg.rgb if self.use_bg.isChecked() else None,
                          font_size=self.size_box.value(), font=self.FONTS[self.font_box.currentText()])

    def name(self) -> str:
        return (self.text.toPlainText().split("\n")[0] or "text")[:24]

    def _update(self, *_):
        pm = QtGui.QPixmap.fromImage(np_to_qimage(self.image()))
        self.preview.setPixmap(pm.scaled(320, 140, Qt.KeepAspectRatio, Qt.SmoothTransformation))


# =========================================================================== main window
class MainWindow(ToolCursors, MoreLooks, MoreEditing, MoreDrawing, ShapeTools, FaceSelect, FaceEditing, SketchControls, MoreTools, ToolbarCustomizeTools, PresentExploreTools, LightingTools, EscalatorAnimTools, AnimationTools, ModelTextureTools, ProtractorGizmoTools, TexturePositionTools, ImagePlaceTools, ManualFramingTools, SmartAutomationTools, ShowcaseTools, ClipboardTools, PhotoGrips, FreeMoveTools, ScaleGrips, RoomTools, SurveyTools, InferenceTools, PinpointTools, LevelSnapTools, SuKeys,RectAxes,ComponentTools, CompactTools, NavigationTools, SketchUpExtras, ExtensionTools, ExtensionManagerTools, TurnTools, SketchUpTools, LargeToolSet, DefaultTray, TrayPanels, SketchTools, CadTools, MapTools, MapLayer,
                 MapPaintTools, FaceTools, CutTools, FacadeTools, OrnamentTools, KhubaibTools, DesignTools, CommunityTools,
                 WarehouseTools, LabelPick, SelectMove, RoofSelect, RoofDots, RoofObject, RoofTools, SizeBoxes, FreeRectangles,
                 SafeSave, SkylineTools, ThreePointArc, SketchUpDrawTools, SketchUpProPanels, StickerTools,
                 QtWidgets.QMainWindow):
    def paintEvent(self, e):
        """The soft colour backdrop that the glass panels let through."""
        p = QtGui.QPainter(self)
        p.drawImage(QtCore.QPoint(0, 0), th.backdrop(getattr(self, "theme_name", "light"), self.size()))
        festive.paint_window(self, p)  # the theme's snow, behind the frame (never on the 3D view)
        p.end()
        super().paintEvent(e)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        festive.relayout(self)  # the festive stage follows the top band (no event filters: see ui/festive.py)
        welcome_tour.relayout(self)  # the welcome tour's card stays in its corner of the view
        if getattr(self, "_view_tools_added", False) and not getattr(self, "_laying_bars", False):
            if self._view_tools_share() != getattr(self, "_view_tools_shared", None):
                QtCore.QTimer.singleShot(0, self, self._relay_view_tools)  # into the tool row, or a row of their own

    @property
    def project(self) -> Project:
        return self._project

    @project.setter
    def project(self, prj):
        self._project = prj
        prj.hidden_in_view = self._hidden_now  # (door_holes.py: a hole goes in the wall that is seen)

    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP_NAME)
        if APP_ICON.exists():
            self.setWindowIcon(QtGui.QIcon(str(APP_ICON)))
        self.resize(1560, 940)  # the size when not maximized (main() opens the window maximized)
        self._maximized_before_full = True
        self.setAcceptDrops(True)
        self.project = Project()
        self._wear_block_colours()
        self.synchronous = False  # run "background" work inline (self-test)
        self.sounds = Sounds(self)  # off until View > Sounds is ticked
        self.arch_plan = store.arch_plan()  # the Plan view's architectural look (Show > Architectural plan)
        # zooming the plan far in or out draws the hatching and dimension lines again, at the new scale
        self._replan = QtCore.QTimer(self, singleShot=True, interval=150, timeout=self._redraw_plan)
        self._tasks = []
        self.click_mode = "select"
        self._press_pos = None
        self._drag = None  # what a drag tool is doing right now (dict), or None
        self._draw_pts = []  # corners clicked so far with Rectangle / Polygon
        self._tape_start = None
        self._preview_alignment: LineAlignment | None = None
        self._preview_color: str | None = None
        self._preview_label_color: tuple | None = None  # (its box, its text, the text's size)
        self._preview_active_kept = None
        self._preview_active_color: str | None = None
        self._measure_names = []  # the measurements' actors (the project keeps the measurements, ui/labelpick.py)
        self.ground_actor = None
        self.grid_actor = None
        self._shadows_on = False
        self.model_actors = []
        self.model_objs = []  # SceneObjects behind model_actors (for picking buildings)
        self._model_meta = []  # (key, full mesh, name, look) of each of model_actors: what a redraw may keep
        self._model_seq = 0  # model actors get names of their own (a kept actor keeps its name)
        self.sticker_actors = {}
        self._sticker_textures = {}  # id(picture) -> (picture, its texture)
        self.hidden_ids = set()  # buildings hidden with the scene tree's tick boxes
        self.hidden_roof_ids = set()  # roofs hidden independently with the scene tree's tick boxes
        self._tree_busy = False
        self.extra_views = []
        self.view_count_actions = {}
        self.points_actor = None
        self.outline_actor = None
        self.highlight_actor = None
        self._custom_texture = None
        self._sticker_timer = QtCore.QTimer(self, singleShot=True, interval=150, timeout=self._apply_sticker_edits)
        # the theme the app was left in, or this month's festival's (ui/appearance.py, ui/festive_calendar.py)
        self._start_theme, self._calendar_pid = appearance.theme_now()
        self.theme_name = "contrast" if th.is_contrast(self._start_theme) else self._start_theme.base
        self.view_style = th.view_style(self.theme_name)
        self._step_key = None  # what the step bar shows now (redrawn only when it changes)
        self.step_hints = {}  # step index -> HintCard on that step's page
        self.next_buttons = {}  # step index -> "Next: … →" button
        self.back_buttons = {}  # step index -> "← …" button (back to the step before)
        self.step_actions = []  # ☰ Workflow: one choice per step (Alt+1 … Alt+4)
        self.selected_wall = None  # (building id, wall index) picked in the plan or the wall bar
        self._plan_tri_cache = {}  # footprint WKB -> triangles, so redrawing the plan stays quick
        self._present_state = None  # what Present mode changed, to put back on leaving (None: not presenting)
        self._handles_key = None  # what the sticker handles show now (redrawn only when it changes)
        self._handle_props = []  # their 2D actors, drawn over the main 3D view
        self._before = False  # Present's Before: plain buildings, no stickers
        self._cad_state()
        self._sketch_state()
        self._init_lighting_tools()

        central = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(central)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self._central_layout = lay
        self.view_bar = QtWidgets.QWidget()
        self.view_bar.setObjectName("ViewBar")
        self.view_bar.setAttribute(Qt.WA_StyledBackground, True)
        self.view_bar.setFixedHeight(30)
        self.view_bar_layout = QtWidgets.QHBoxLayout(self.view_bar)
        self.view_bar_layout.setContentsMargins(0, 0, 0, 0)
        self.view_bar_layout.setSpacing(2)
        # the views' pickers end the tool row (with Fit and Show: _build_view_switch), not a row over the 3D view
        # no multisampling: FXAA smooths the edges (see _setup_plotter). 4x multisampling looked the same but took a
        # third more drawing time, and its big buffers are made again at every change of the view's size (Present, a
        # resized window), the graphics driver keeping the old ones: hundreds of MB after a few Present rounds.
        self.plotter = QtInteractor(central, multi_samples=0)
        apply_neutral_lightkit(self.plotter)
        # PyVista's 3D widget grabs dropped files and can only read plain meshes (a LAS drop silently failed);
        # let drops through to this window, which opens LAS/BIN/OBJ, images and projects.
        self.plotter.interactor.setAcceptDrops(False)
        lay.addWidget(self.plotter.interactor)
        self._wall_bar_bid = None  # the building whose walls the bar lists
        self._wall_bar_key = None
        self.wall_bar = WallBar()
        self.wall_bar.wallClicked.connect(
            lambda k: self.focus_wall(self._wall_bar_bid, k) if self._wall_bar_bid is not None else None)
        self.wall_bar.hide()
        lay.addWidget(self.wall_bar)
        self._flash_timer = QtCore.QTimer(self, singleShot=True, interval=700, timeout=self._end_wall_flash)
        self.setCentralWidget(central)

        self._tree_timer = QtCore.QTimer(self, singleShot=True, interval=60, timeout=self._refresh_scene_tree)
        self._setup_plotter()
        self._init_map_layer()
        self._build_panel()
        self._build_scene_dock()
        self._build_toolbar()
        self._build_menu()
        self._build_top_bar()
        self._build_view_switch()
        self._build_present()
        self._quiet_auto_render()
        self.view_corners = ViewCorners(self.plotter.interactor, 14, lambda: self.theme_name, self)
        self.frame_meter = FrameMeter(self.plotter, self.plotter.interactor)  # View › Frame rate (ui/framemeter.py)
        self.frame_meter_act.setChecked(os.environ.get("POSTTERRA_FPS") == "1")
        self.setContentsMargins(0, 0, 0, 2)
        self._balance_edges()  # a strip of backdrop at the window's left and right edges, the same on both
        self.progress = QtWidgets.QProgressBar(maximumWidth=160)
        self.progress.setRange(0, 0)
        self.progress.hide()
        self.statusBar().addPermanentWidget(self.progress)
        memorymeter.install(self)  # bottom left: "Memory 12.5 / 15.7 GB", the status messages beside it
        updatechip.install(self)  # the installed app updates itself: "Update ready · Restart" beside the meter
        self.pet = None  # the pet in the status row (Customize theme… › Extras), made when first switched on
        self._sync_pet()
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
        self._init_cad()
        self._init_inference_tools()  # SketchUp-style smart inference guides, hover-to-teach & Shift lock
        self._init_pinpoint_tools()  # Live 3D inference pinpoint dots & exact 3D snapping (ui/pinpoint_tools.py)
        self._init_sketch()
        self._init_animation_tools()  # SketchUp-style scene walkthrough player & export (ui/animation_tools.py)
        self._init_faces()
        self._init_free_rect()  # Move / Rotate a shape drawn on a face, Tab: a turned Rectangle (ui/freerect.py)
        self._init_select_move()  # Select: drag what is selected to move it, arrow keys nudge it (ui/selectmove.py)
        self._init_freemove_tools()  # Free 3D Move (X/Y/Z + 3D snap) & 3D Tilt/Elevation bar (ui/freemove_tools.py)
        self._init_components()
        self._init_navigation()  # the wheel, middle button and SketchUp's camera keys
        self._drag_hidden_bids = set()
        self._in_fast_drag = False
        _fps = FRAME_RATES[graphics.current().level]
        self._drag_pacer = InputPacer(self, self._drag_update_paced, fps=_fps)
        self._hover_pacer = InputPacer(self, self._hover_update_paced, fps=_fps)
        self._init_map_paint()  # the Paint Bucket's map materials and Roofs from the map
        self._init_sketchup_extras()  # Ctrl copies and arrays with Move / Rotate, and more of SketchUp's ways
        self._init_clipboard_tools()  # Copy (Ctrl+C), Paste (Ctrl+V), Duplicate (Ctrl+D) + Edit menu actions
        self._init_model_texture_tools()  # Copy texture (Ctrl+Shift+C), Paste texture (Ctrl+Shift+V) for models
        self._init_map_texture_actions()  # Unified Map/Face Copy & Paste Texture (Ctrl+Shift+C / Ctrl+Shift+V)
        self._init_protractor_gizmo()  # Live 3D On-Face Protractor & Rotate gizmo (ui/protractor_gizmo.py)
        self._init_texture_position()  # SketchUp 4-Pin Texture Positioner (ui/texture_position.py)
        self._init_image_place()  # Interactive 2-click On-Face Image Import (ui/image_place_tools.py)
        self._init_sketchup_tools()  # Follow Me, 3D Text, Walk / Look Around / Position Camera, Protractor ...
        self._init_extension_tools()  # Lasso, Dimension, Solid Tools, Extensions menu ... (ui/extension_tools.py)
        self._init_su_keys()  # Shift / Alt held: an axis lock; the Zoom and Orbit keys (ui/su_keys.py)
        self._init_ngon()  # the equal-sided Polygon, in Tools after Polygon (ui/ngon.py)
        self._init_arc3()  # 3 Point Arc, in Tools by Rotated Rectangle (ui/arc3.py)
        self._init_su_draw_tools()  # Freehand, Arc and Pie (ui/sketchup_draw_tools.py)
        self._init_su_pro_panels()  # Outliner, Fog, Two-Point Perspective, Hidden Objects
        self._wire_su_pro_menu_actions()  # Edit › Hide / Unhide (Selected/Last/All), View › Hidden Objects / 2PP
        self._init_cut_tools()  # Cut: a square, circle, curve or free shape pushed into a wall (ui/cuttools.py)
        self._init_rect_axes()  # Rectangle | Any angle | Turn axes chips, turned drawing axes (ui/rectaxes.py)
        self._init_roof_select()  # Select: a click on a roof piece picks just the roof (ui/roofsel.py)
        self._init_roof_tools()  # Roof: put a roof piece on a building and change it (ui/rooftools.py)
        self._init_warehouse()  # ☰ › 3D Warehouse: ready-made models (ui/warehousetools.py)
        self._init_survey_tools()  # ☰ Tools › Survey, File › Import survey points… (ui/survey_tools.py)
        self._init_tray()
        self.tray_bar.customizeWanted.connect(lambda: self.open_toolbar_customizer("tray"))
        self._init_compact()  # File › Make the model compact…
        self._init_find_box()  # the top bar's "Find a tool…" (ui/toolfinder.py): needs the menu, rail and tray
        # mirrored, card spacing, icon size (Theme studio › Layout): before the panels are folded as they were left,
        # since the saved open / folded state is per side of the mirrored window
        kept_places = {k: store.bar_place(k) for k in ("rail", "tray")}  # read first: mirroring may move the bars
        self.apply_ui_layout(store.ui_layout())
        for which, place in kept_places.items():
            if place is not None:
                self._place_bar(which, place)  # the edge the user dragged the tool bar / panel icons to last time
        self._init_panel_layout()
        self.arrange_tools_menu()  # ☰ Tools in SketchUp's order, the Extensions menu filled (ui/extension_tools.py)
        self._init_extension_manager()  # Extension Manager, built-in plugin pack & Python Console (ui/extension_manager.py)
        self._init_room_tool()  # Room tool (Shift+M) after Roof, behind features "rooms" (ui/roomtool.py)
        self._init_scale_grips()  # Scale's stretch grips, as SketchUp's (ui/scalegrips.py)
        self._init_photo_grips()  # Ground photo direct resize/rotate grips & 2-click placement (ui/photo_grips.py)
        self._init_flip_planes()  # Flip with Planes, in Tools › Flip Along (ui/flip_planes.py)
        self._init_arc2()  # 2 Point Arc, in Tools after 3 Point Arc (ui/arc_two.py)
        self._init_large_tool_set()  # SketchUp's Large Tool Set, ☰ View › Toolbars (ui/large_toolset.py)
        self._init_default_tray()  # SketchUp's Default Tray, ☰ Window › Default Tray (ui/default_tray.py)
        self._init_toolbar_customizer()  # Custom icon size (px) & icon arrangement (ui/toolbar_customize.py)
        self._init_more_tools()  # later groups of functions: files, editing, measuring, looks (ui/more_tools.py)
        self.apply_ui_theme(self._start_theme, by_calendar=self._calendar_pid is not None)
        # a window left open over the change of month follows the calendar (the festive themes)
        self._calendar_timer = QtCore.QTimer(self, interval=10 * 60 * 1000, timeout=self.follow_calendar)
        self._calendar_timer.start()

    def _quiet_auto_render(self):
        """PyVista redraws the 3D view five times a second, in case something changed without asking for a redraw.
        Keep that, but skip the redraw (and the glass panels' reading of it) when nothing changed at all."""
        timer = getattr(self.plotter, "render_timer", None)
        if timer is None:
            return
        try:
            timer.timeout.disconnect()
        except (RuntimeError, TypeError):
            pass
        timer.timeout.connect(self._auto_render)

    def _auto_render(self):
        p = self.plotter
        if (getattr(p, "_off_screen", False) or p.isVisible()) and self.glass.clock.changed():
            p.render()

    # ------------------------------------------------------------------ Present mode
    def _build_present(self):
        """Present mode: the floating title card and bar over the 3D view; F5 turns it on and off, Esc leaves."""
        it = self.plotter.interactor
        self.present_overlay = ov = PresentOverlay(it.parentWidget(), it,
                                                   (self.sun_time.minimum(), self.sun_time.maximum()))
        # real frosted glass: what the 3D view shows behind each control, blurred (see ui/glass.py)
        self.glass = GlassBackdrop(self.plotter, it, lambda: th.palette(self.theme_name), self)
        self.glass.set_mode(graphics.current().glass)  # live, waits for the view to stop, or solid (ui/graphics.py)
        self.glass.attach(ov.title_card, 18)
        self.glass.attach(ov.bar, 24)
        self.glass.attach(ov.full_btn, 14)
        # the hint chip in the 3D view's lower-left corner, on glass read from the strip it can grow into
        self.view_chip = ViewChip(it.parentWidget())
        self.glass.attach(self.view_chip, 13, blur_radius=10, area=self.view_chip.slot)
        ov.titleEdited.connect(self._present_title_edited)
        ov.turnToggled.connect(self._set_turning)
        ov.lookChanged.connect(self.set_look)
        # Compare: the plain design left of a line that can be dragged, the finished one right of it
        self.compare = CompareSplit(self.plotter, self._compare_actors)
        self.compare_handle = CompareHandle(it, it.parentWidget())
        self.compare_handle.hide()
        self.compare_handle.moved.connect(self._compare_moved)
        ov.sunChanged.connect(self._present_sun)
        ov.sunPlayToggled.connect(self._sc_set_sun_playing)
        ov.tourNextClicked.connect(lambda: self._sc_tour_step(1))
        ov.saveClicked.connect(self.save_picture)
        ov.fullClicked.connect(self.toggle_full_screen)
        self._sc_init()
        if hasattr(self, "_explore_init"):
            self._explore_init()
        self._turn_timer = QtCore.QTimer(self, interval=30, timeout=self._turn_step)
        self.present_act = QtGui.QAction("Present to a customer", self, shortcut=QtGui.QKeySequence(Qt.Key_F5),
                                         toolTip="Show the design big, without the editing panels (F5)")
        self.present_act.triggered.connect(lambda: self.leave_present() if self.is_presenting else self.enter_present())
        self.addAction(self.present_act)
        # Esc also cancels the tools (escape_act): that is switched off while presenting, so only this one fires
        self.present_esc_act = QtGui.QAction("Leave full screen / Present", self,
                                             shortcut=QtGui.QKeySequence(Qt.Key_Escape), enabled=False)
        self.present_esc_act.triggered.connect(self._present_escape)
        self.addAction(self.present_esc_act)
        self.top_bar.presentToggled.connect(lambda on: self.enter_present() if on else self.leave_present())

    @property
    def is_presenting(self) -> bool:
        return getattr(self, "_present_state", None) is not None

    def _present_widgets(self):
        """What Present hides: the rail, the right-side dock, the view bars, the wall bar, the step bar, the status bar
        and the top bar's "Find a tool" box and panel buttons."""
        return (self.scene_dock, self.rail_bar, self.view_bar_widget, self.view_bar, self.wall_bar,
                self.top_bar.step_bar, self.statusBar(), self.cmd_bar, self.top_bar.find_box,
                self.top_bar.auto_btn,
                *getattr(self.top_bar, "panel_btns", ()),
                *([self.view_tools_bar] if hasattr(self, "view_tools_bar") else []),
                *([self.tray_dock] if hasattr(self, "tray_dock") else []),
                *self._lts_present_widgets())  # the Large Tool Set and the Default Tray (ui/large_toolset.py)

    def enter_present(self):
        """Show the design to a customer: one big 3D view on a sky, a title card and a few controls; clicks don't
        edit anything, orbit and zoom work as usual."""
        if self.is_presenting:
            self.top_bar.set_present(True)
            return
        self._stop_nav_motion()
        self._cancel_active_drag()
        self._cancel_drawing()
        mv = self.main_view
        cam = mv.renderer.GetActiveCamera()
        self._present_state = {
            "shown": {w: w.isVisible() for w in self._present_widgets()},
            "order": list(self.order),
            "main_kind": mv.kind,
            "camera": (cam.GetPosition(), cam.GetFocalPoint(), cam.GetViewUp(), cam.GetViewAngle(),
                       cam.GetParallelProjection(), cam.GetParallelScale()),
            "sun_on": self.sun_on.isChecked(),
            "sun_time": self.sun_time.value(),
            "full": self.isFullScreen(),
            "maximized": self.isMaximized(),
            "mode": self.click_mode,
            "axes": bool(self.plotter.renderer.axes_enabled),
        }
        for w in self._present_widgets():
            w.hide()
        for act in self.tool_actions.values():
            act.setEnabled(False)
        self.escape_act.setEnabled(False)
        self.present_esc_act.setEnabled(True)
        self.click_mode = "present"
        self.cancel_photo_place(quiet=True)
        self._clear_photo_grips()
        self.render_handles(render=False)
        self.set_view_count(1)
        if mv.kind != "3D":  # Present is a 3D look
            mv.kind = "3D"
            cam.SetParallelProjection(False)
            self._fit_view(mv)
        self._flash_timer.stop()
        self.plotter.remove_actor("wallflash", render=False)
        self.render_outlines()  # without the outlines and the selection marks while presenting
        self.render_ground(render=False)  # no axis lines, and a ground under the design
        self.drop_label_pick(render=False)  # nor a picked label's colour (ui/labelpick.py)
        self.plotter.renderer.hide_axes()
        vs = self.view_style
        self.plotter.set_background(vs.sky_bottom, top=vs.sky_top)
        ov = self.present_overlay
        ov.set_title(self.project.display_title)
        ov.set_subtitle(present_subtitle(_dt.date.today()))
        ov.set_sun(self.sun_time.value())
        ov.set_look("after")
        ov.set_turning(False)
        ov.set_full_screen(self.isFullScreen())
        ov.show()
        ov.raise_()
        ov.float_in(done=lambda: self.plotter.render() if self.is_presenting else None)  # re-read the glass
        self.top_bar.set_present(True)
        self.plotter.render()
        festive.relayout(self)  # the festive stage: the top bar alone while presenting

    def leave_present(self):
        """Back to Design: the panels, the views and their kinds, the camera, the sun and the tool as they were."""
        st = self._present_state
        if st is None:
            self.top_bar.set_present(False)
            return
        self._turn_timer.stop()
        self._sc_stop_all()
        self._stop_nav_motion()
        self._drag_proxy_cleanup()
        if hasattr(self, "stop_present_explore"):
            self.stop_present_explore(restore_camera=False)
        present_explore.forget_colliders()
        ov = self.present_overlay
        ov.title_card.cancel_editing()
        ov.hide()
        self._stop_compare()
        if self._before:
            self._before = False
            self.render_model()
            self.render_stickers()
        if self.isFullScreen() and not st["full"]:
            self.showMaximized() if st["maximized"] else self.showNormal()
        self._present_state = None
        self.present_esc_act.setEnabled(False)
        self.escape_act.setEnabled(True)
        for act in self.tool_actions.values():
            act.setEnabled(True)
        for w, shown in st["shown"].items():
            w.setVisible(shown)
        mv = self.main_view
        mv.kind = st["main_kind"]
        order = st["order"]
        self.set_view_count(len(order))
        if [id(v) for v in self.order] != [id(v) for v in order]:  # the user had moved the views around
            self.order = list(order)
            self._apply_viewports()
            self._build_view_bar()
            self._sync_view_props()
        cam = mv.renderer.GetActiveCamera()
        pos, focal, up, angle, parallel, scale = st["camera"]
        cam.SetPosition(*pos)
        cam.SetFocalPoint(*focal)
        cam.SetViewUp(*up)
        cam.SetViewAngle(angle)
        cam.SetParallelProjection(parallel)
        cam.SetParallelScale(scale)
        mv.renderer.ResetCameraClippingRange()
        self.sun_time.setValue(st["sun_time"])
        self.sun_on.setChecked(st["sun_on"])
        vs = self.view_style
        self.plotter.set_background(vs.bg, top=vs.bg_top)
        self.render_outlines()  # the outlines and the selection marks come back
        self.render_ground(render=False)  # the axis lines too; the ground as View > Ground and grid says
        if st["axes"]:
            self.plotter.renderer.show_axes()
        self.status_chip.SetInput("")  # wrap the chip again: it was kept hidden
        self.set_mode(st["mode"])
        self._refresh_wall_bar()
        self.top_bar.set_present(False)
        self.render_plan()
        self.plotter.render()
        festive.relayout(self)  # the festive stage: the top bar and the rows again

    def set_before(self, on):
        """Present's Before | After: Before shows the buildings in their plain colours without the stickers (an
        imported mesh keeps its own textures); After shows everything."""
        self._before = bool(on)
        self.render_model()
        for a in self.sticker_actors.values():
            a.SetVisibility(not self._before)
        self.present_overlay.set_look("before" if self._before else "after")
        self.plotter.render()

    def set_look(self, look):
        """Present's Before | Compare | After. Compare puts the plain design (Before) left of a line that can be
        dragged and the finished one (After) right of it, in the same view."""
        if look == "compare":
            if self._before:
                self.set_before(False)
            vs = self.view_style
            self.compare.set_background(QtGui.QColor(vs.sky_bottom).getRgbF()[:3],
                                        QtGui.QColor(vs.sky_top).getRgbF()[:3])
            self.compare.start(self.compare.split)
            self.compare_handle.set_split(self.compare.split)
            self.compare_handle.show()
            self.compare_handle.raise_()
            self.present_overlay.raise_()  # the bar stays above the line where they cross
        else:
            self._stop_compare()
            self.set_before(look == "before")
        self.present_overlay.set_look(look)
        self.plotter.render()

    def _stop_compare(self):
        if hasattr(self, "compare"):
            self.compare.stop()
            self.compare_handle.hide()

    def _compare_moved(self, s):
        self.compare.set_split(s)
        self.plotter.render()

    def _compare_actors(self) -> list:
        """The left side of Compare: the plain copies of the design (as Before draws them, without stickers), with
        the 3D view's own ground, grid and scan points."""
        shared = [self.plotter.actors.get(n) for n in ("ground", "grid", MAP_NAME)]
        if self.points_actor is not None and self.points_actor.GetVisibility():
            shared.append(self.points_actor)
        out = [a for a in shared if a is not None]
        from . import khubaib as kb

        objs = kb.dressed(self.project.model_objects(hidden=set(self.hidden_ids), plain=True,
                                                     hidden_models=set(self.hidden_models),
                                                     hidden_roofs=set(self.hidden_roof_ids)), self.project, self._outfit())
        for o in objs:
            mesh = poly_mesh(o.vertices, o.faces, o.uv if o.image is not None else None)
            common = dict(name="compare_tmp", reset_camera=False, ambient=0.25, diffuse=0.85, render=False,
                          **self._shading_kw())
            # made as the 3D view makes its own (the same look), then taken out of the 3D view again
            if o.uv is not None and o.image is not None and self.face_style == "textured":
                actor = self.plotter.add_mesh(mesh, texture=make_texture(o.image, True), color="white", **common)
            else:
                actor = self.plotter.add_mesh(mesh, color=self._style_colour(o), **common)
            self.plotter.remove_actor(actor, render=False)
            self._style_actor(actor)
            actor.PickableOff()
            out.append(actor)
        return out

    def _set_turning(self, on):
        if on:
            self._turn_timer.start()
        else:
            self._turn_timer.stop()

    def _turn_step(self):
        if not self.is_presenting:
            self._turn_timer.stop()
            return
        self.main_view.renderer.GetActiveCamera().Azimuth(0.4)
        self.main_view.renderer.ResetCameraClippingRange()
        self.plotter.render()

    def _present_sun(self, value):
        """The bar's sun slider: the time of day, with sun, shadows and dynamic day–night sky (single render)."""
        self._suppress_sun_render = True
        try:
            self.sun_time.setValue(int(value))
            if not self.sun_on.isChecked():
                self.sun_on.setChecked(True)
        finally:
            self._suppress_sun_render = False
        self._sc_apply_dynamic_sky(int(value))

    def _present_title_edited(self, text):
        self.project.title = text
        self.present_overlay.set_title(self.project.display_title)

    def toggle_full_screen(self):
        if self.isFullScreen():
            st = self._present_state or {}
            self.showMaximized() if st.get("maximized", self._maximized_before_full) else self.showNormal()
        else:
            self._maximized_before_full = self.isMaximized()  # back to a full-screen-size window afterwards
            if self._present_state is not None:
                self._present_state["maximized"] = self.isMaximized()
            self.showFullScreen()
        self.present_overlay.set_full_screen(self.isFullScreen())

    def _present_escape(self):
        """Esc in Present: stop editing the title, else exit Explore, else leave full screen, else leave Present."""
        if self.present_overlay.title_card.is_editing():
            self.present_overlay.title_card.cancel_editing()
        elif getattr(self, "is_exploring", False):
            self.stop_present_explore(restore_camera=False)
        elif self.isFullScreen():
            self.toggle_full_screen()
        else:
            self.leave_present()

    def save_picture(self):
        """Present's Save picture: the 3D view at its size (the floating controls are not part of it)."""
        path = self._save_path("Save picture", ".png", "PNG image (*.png)")
        if path:
            self.plotter.screenshot(path)
            self._pet_react("export")

    def _update_edit_actions(self):
        idle = self._drag is None
        self.undo_act.setEnabled(idle and self.project.can_undo)
        self.redo_act.setEnabled(idle and self.project.can_redo)
        self.delete_act.setEnabled(not self.is_presenting and (self._has_selection() or self._fs_chosen()
                                                               or self.current_sticker() is not None
                                                               or self.selected_label_now() is not None
                                                               or bool(self.selected_measurements_now())
                                                               or any(self.selected_guides_now())))
        self.refresh_steps()  # stickers, undo and redo change which steps are done
        if hasattr(self, "make_group_act"):
            self._sync_group_actions()

    # ------------------------------------------------------------------ steps and theme
    def go_to_step(self, i):
        """Select step *i* (0 Open file, 1 Buildings, 2 Stickers, 3 Export). Stickers lives in the right Scene panel."""
        i = int(i)
        self.tabs.setCurrentIndex(i)
        if i == 2:
            self.show_sticker_workflow()
        elif hasattr(self, "right_panel") and self.right_panel.active_page() == "stickers":
            self.right_panel.set_page("scene")

    def show_sticker_workflow(self):
        """Show and focus the combined Sticker workflow in the right-side Scene panel (never the removed Workflow dock)."""
        if hasattr(self, "tabs") and self.tabs.currentIndex() != 2:
            self.tabs.setCurrentIndex(2)
        if not hasattr(self, "right_panel"):
            return
        self.right_panel.set_page("stickers")
        if not self.is_presenting and hasattr(self, "scene_dock"):
            key = self.current_panel() if hasattr(self, "current_panel") else None
            if key is not None and hasattr(self, "tray_dock") and self._same_column(self.scene_dock, self.tray_dock):
                self._scene_return = False
                self.tray_actions[key].setChecked(False)
            if self.scene_dock.isHidden():
                self.scene_dock.show()
            self.scene_dock.raise_()

    def _scene_panel_page_changed(self, page: str):
        """Keep the internal step index and Ctrl+V sticker paste in sync with the right panel's Scene | Stickers switch."""
        if not hasattr(self, "tabs"):
            return
        if page == "stickers":
            if self.tabs.currentIndex() != 2:
                self.tabs.setCurrentIndex(2)
        elif self.tabs.currentIndex() == 2:
            self.tabs.setCurrentIndex(1)

    def _export_clicked(self):
        """Top bar Export button: leave Present and open the Export dialog."""
        if self.is_presenting:
            self.leave_present()
        self.export_dialog()

    def _workflow_chosen(self, i):
        """☰ Workflow: each entry opens something to see (the steps' own pages went with the Workflow panel)."""
        self._show_step(i)
        if i == 0:
            self.open_project()
        elif i == 3:
            self._export_clicked()

    def _show_step(self, i):
        """A click on a workflow step: leave Present, then go to the step (never re-opening the removed Workflow dock)."""
        if self.is_presenting:
            self.leave_present()
        self.go_to_step(i)

    def refresh_steps(self):
        """Step bar ticks, the Buildings summary, Find outlines and the hint cards follow the project."""
        if not hasattr(self, "top_bar"):
            return
        prj = self.project
        i = self.tabs.currentIndex()
        key = (frozenset(done_steps(prj)), i if 0 <= i < len(STEPS) else None)
        if key != self._step_key:
            self._step_key = key
            self.top_bar.step_bar.set_state(*key)  # hidden, but it keeps following the steps
            if key[1] is not None and key[1] < len(self.step_actions):
                self.step_actions[key[1]].setChecked(True)
        self.summary_card.set_text(*buildings_summary(prj))
        scan = prj.points_data is not None or prj.mesh_data is not None
        self.find_btn.setVisible(scan)  # outlines are found in a scan; drawn and imported things are 3D already
        self.find_fold.setVisible(scan)
        self.build_btn.setVisible(prj.data is not None)
        self.unbuild_btn.setVisible(prj.data is not None)
        self.build_btn.setText("Rebuild 3D blocks" if prj.building_mesh is not None else "Build 3D blocks")
        if prj.data is not None and not getattr(prj, "models", []):
            step1 = ("built" if prj.building_mesh is not None else "outlines") if prj.buildings else "loaded"
        else:
            step1 = "model" if prj.buildings or getattr(prj, "models", []) else "empty"
        hints = {0: STEP_HINTS["start"], 1: STEP_HINTS[step1]}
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

    def _renderer_colours(self, r, plan=False):
        vs = self.view_style
        if plan:  # a plan is drawn on paper: one flat colour
            r.GradientBackgroundOff()
            r.SetBackground(*QtGui.QColor(vs.plan_bg).getRgbF()[:3])
            return
        r.GradientBackgroundOn()
        r.SetBackground(*QtGui.QColor(vs.bg).getRgbF()[:3])
        r.SetBackground2(*QtGui.QColor(vs.bg_top).getRgbF()[:3])

    def set_theme(self, name):
        """Switch the whole window, and the 3D views, to the Light, the Dark or the High contrast theme."""
        name = th._name(name)
        self.apply_ui_theme(th.contrast_theme() if name == "contrast" else appearance.preset(name))

    def _outfit(self) -> str:
        """What Khubaib wears in the 3D view: the active theme's festive outfit ("" = his PostTerra polo)."""
        from . import khubaib as kb

        return kb.outfit_or_everyday(th.active().outfit)

    def apply_ui_theme(self, theme, by_calendar=False):
        """Dress the window in *theme* (an appearance.Theme: a preset, an own theme or High contrast) and start with it
        next time; *by_calendar*: a festival's theme put on by the calendar, not kept as the person's own. The theme
        dresses the UI only: the 3D views follow its base, light or dark, as they always did (High contrast has its
        own)."""
        name = "contrast" if th.is_contrast(theme) else theme.base
        self.theme_name = name
        # high contrast is solid: no glass reading the 3D view behind the panels (back on for light and dark)
        if not th.is_glass(name) and self.glass.enabled:
            self.glass.enabled, self._glass_off_for_theme = False, True
        elif th.is_glass(name) and getattr(self, "_glass_off_for_theme", False):
            self.glass.enabled, self._glass_off_for_theme = True, False
        for key, act in getattr(self, "theme_actions", {}).items():
            act.setChecked(key == name)
        self.view_style = vs = th.view_style(name)
        app = QtWidgets.QApplication.instance()
        if app is not None:
            th.apply(app, theme)
        self.plotter.set_background(vs.bg, top=vs.bg_top)
        if self.is_presenting:
            self.plotter.set_background(vs.sky_bottom, top=vs.sky_top)
        elif getattr(self.project, "lighting_preset", "Daylight") != "Daylight":
            self.sync_scene_lighting(render=False)
        self.present_overlay.retint(name)
        if hasattr(self, "_explore_retint"):
            self._explore_retint(name)
        if hasattr(self, "_walkthrough_retint"):
            self._walkthrough_retint(name)
        if hasattr(self, "showcase_card"):
            self.showcase_card.retint(name)
        if getattr(self, "_help_dialog", None) is not None:
            try:
                self._help_dialog.apply_theme(name)
            except RuntimeError:
                self._help_dialog = None
        self.render_handles()
        self.render_photo_grips()
        for v in self.extra_views:
            self._renderer_colours(v.renderer)
        pal = th.palette(name)
        self.rail.retint(pal["text"], pal["accent_text"])
        if getattr(self, "customize_toolbar_act", None) is not None:
            self.customize_toolbar_act.setIcon(th.icon("adjustments", pal["text"]))
        if hasattr(self, "_em_retint"):
            self._em_retint(name)
        for bar in self._bars().values():
            bar.retint_grip(pal["muted"])
        if hasattr(self, "tray_rail"):
            self.retint_tray()
        self._retint_su_panels()  # the Large Tool Set and the Default Tray (ui/large_toolset.py)
        self.top_bar.retint(name)
        self.library_panel.retint(name)
        self.view_bar_widget.retint(name)
        self._style_chip()
        if getattr(self, "update_chip", None) is not None:
            self.update_chip.apply_theme(name)
        self.glass.restyle()  # the cards' glass: its style, blur and roundness may have changed
        festive.retheme(self)  # snow, lights, snow caps and the star, when the theme has them
        outfit, drawn = self._outfit(), getattr(self, "_drawn_outfit", "")
        if outfit != drawn:  # Khubaib changes into the theme's outfit
            from . import khubaib as kb

            if kb.outfit_changes(self.project, drawn, outfit):
                self.render_model()
                self.plotter.render()
                self._place_bubble()
            else:
                self._drawn_outfit = outfit  # nobody in the design wears it: nothing to redraw
        self._remember_theme(theme, by_calendar)
        studio = getattr(self, "_theme_studio", None)  # an open studio shows a theme picked elsewhere
        if studio is not None and studio.isVisible():
            studio.follow(theme)
        self.update()  # the backdrop behind the glass
        for patch in self.view_corners.patches:
            patch.update()
        self.render_ground(render=False)
        self.render_guides(render=False)  # black on a light sky, grey on a dark one (ui/guide_look.py)
        if hasattr(self, "map_credit"):
            self._colour_credit()  # the map's credit in the new theme's label colours
        if getattr(self, "compare", None) is not None and self.compare.active:  # Compare's left: new sky, ground
            self.compare.set_background(QtGui.QColor(vs.sky_bottom).getRgbF()[:3],
                                        QtGui.QColor(vs.sky_top).getRgbF()[:3])
            self.compare.rebuild()
        self._render_style_edges()
        self._render_back_edges()
        if getattr(self, "selected_models", None):
            self._render_model_highlight()
        self.render_outlines()

    # ------------------------------------------------------------------ festive themes follow the calendar
    def _remember_theme(self, theme, by_calendar=False):
        """Keep *theme* as the person's own, to start with next time, and keep it through this festival's month. Not
        a theme the calendar put on, nor this month's festival picked again or put back (the picker, the Theme
        studio's Undo changes, a shared theme only looked at): that is the calendar's, gone when the month ends."""
        from .ui.theme_picker import same_theme

        if by_calendar:
            return
        pid = appearance.festival_due()
        if pid is not None and same_theme(theme, appearance.preset(pid)):
            appearance.forget_kept_season()  # it shows again: the calendar takes it off after the month
            self._calendar_pid = pid
            return
        appearance.save_active(theme)
        store.set_theme("contrast" if th.is_contrast(theme) else theme.base)
        appearance.keep_own_this_season()
        self._calendar_pid = None

    def follow_calendar(self):
        """Wear the theme of the day: this month's festival's, or the person's own after it (start, every 10
        minutes, and when "Follow the festivals" is ticked on or off)."""
        theme, pid = appearance.theme_now()
        if pid == getattr(self, "_calendar_pid", None):
            return
        self._calendar_pid = pid
        self.apply_ui_theme(theme, by_calendar=True)

    def set_follow_festivals(self, on):
        """The theme picker's "Follow the festivals" tick: on shows this month's festival at once (even one picked
        away from); off brings the person's own theme back at once."""
        appearance.set_follows_festivals(on)
        self.follow_calendar()

    def show_theme_picker(self):
        """The theme picker under the top bar's theme button: every theme as a swatch, and Customize theme…."""
        from .ui.theme_picker import ThemePicker

        btn = self.top_bar.theme_btn
        old = getattr(self, "_theme_picker", None)
        if old is not None:
            # the last picker goes only now: a menu left waiting to be deleted while a theme change restyles the
            # whole app made the process fault on exit
            old.deleteLater()
        picker = ThemePicker(self, th.active(), following=appearance.follows_festivals())
        picker.chosen.connect(self.apply_ui_theme)
        picker.followToggled.connect(self.set_follow_festivals)
        picker.studioWanted.connect(self.open_theme_studio)
        self._theme_picker = picker
        picker.popup(btn.mapToGlobal(QtCore.QPoint(btn.width() - picker.sizeHint().width(), btn.height() + 4)))

    def ui_layout(self) -> dict:
        """The layout switches as they are now: mirror, spacing, icons (store.ui_layout), tool_names, icon_px and the
        pet in the status row (pet: on or off, pet_kind: cat, dog, penguin or waifu)."""
        layout = store.ui_layout()
        layout["tool_names"] = self.rail.labels()
        pet = store.pet()
        layout["pet"], layout["pet_kind"] = pet["on"], pet["kind"]
        layout["icon_px"] = store.icon_px()
        return layout

    def apply_ui_layout(self, layout: dict) -> None:
        """Set the layout switches given in *layout* (the others stay) and keep them for the next start: mirror puts
        the tray rail and its panels on the left (every panel changes side) and a tool bar on the left or right edge on
        the other side (one on the top or bottom stays); spacing is the room around the cards; icons the rail icons'
        size; icon_px an exact pixel size (12..36); tool_names the words under them."""
        now = store.ui_layout()
        mirror = bool(layout.get("mirror", now["mirror"]))
        spacing = layout.get("spacing", now["spacing"])
        icons = layout.get("icons", now["icons"])
        if mirror != getattr(self, "_mirrored", False):
            self._mirrored = mirror
            # a bar on the left or right edge changes side; one on the top or bottom stays
            flip = {"left": "right", "right": "left"}
            was = {k: self.bar_place(k) for k in self._bars()}
            now_at = {k: flip.get(p, p) for k, p in was.items()}
            self._lay_bars(now_at)
            for k, p in now_at.items():
                if p != was[k] and store.bar_place(k) is not None:  # mirroring alone doesn't pin an edge
                    store.set_bar_place(k, p)
            self._queue_place_panels()
            festive.relayout(self)
            for dock in (self.scene_dock, self.dock):
                dock.set_side("left" if dock.side == "right" else "right")
            self.tray_dock.set_side("left" if mirror else "right")
            self._sync_panel_actions()
        floatpanel.set_spacing(spacing)
        rails = [r for r in (self.rail, getattr(self, "tray_rail", None), getattr(self, "lts_rail", None))
                 if r is not None]
        store.set_ui_layout(mirror=mirror, spacing=spacing, icons=icons)
        if "icon_px" in layout:
            raw_px = layout["icon_px"]
            if raw_px is not None and int(raw_px) > 0:
                self.set_rail_icon_px(int(raw_px), persist=True)
            else:
                self.set_rail_icon_px(None, persist=True)
        else:
            icons_explicit = ("icons" in layout) and (layout["icons"] != now["icons"] or set(layout.keys()) == {"icons"})
            if icons_explicit:
                store.set_icon_px(None)
                for rail in rails:
                    rail.set_icon_size(icons)
                dlg = getattr(self, "_tbc_dialog", None)
                if dlg is not None and rails:
                    try:
                        dlg.sync_icon_px(rails[0].icon_px())
                    except RuntimeError:
                        pass
            else:
                saved_px = store.icon_px()
                for rail in rails:
                    if saved_px > 0:
                        rail.set_icon_px(saved_px)
                    else:
                        rail.set_icon_size(icons)
        if "tool_names" in layout and bool(layout["tool_names"]) != self.rail.labels():
            self.set_rail_labels(bool(layout["tool_names"]))
        if "pet" in layout or "pet_kind" in layout:
            store.set_pet(on=layout.get("pet"), kind=layout.get("pet_kind"))
            self._sync_pet()
        studio = getattr(self, "_theme_studio", None)
        if studio is not None and studio.isVisible() and rails and hasattr(studio, "_sync_icon_px_controls"):
            studio._sync_icon_px_controls(rails[0].icon_px())
        self._queue_place_panels()
        festive.relayout(self)  # the 3D view may have moved: the festive stage follows it

    def _pet_react(self, event: str) -> None:
        pet = getattr(self, "pet", None)
        if pet is not None and pet.is_on() and hasattr(pet, "react"):
            try:
                pet.react(event)
            except Exception:
                pass

    def _pet_sync(self) -> None:
        """Start or stop the pet's moving (animations or graphics quality changed)."""
        if getattr(self, "pet", None) is not None:
            self.pet.sync()

    def _sync_pet(self) -> None:
        """Show the pet as the setting says (store.pet): made the first time it is switched on."""
        want = store.pet()
        if self.pet is None and not want["on"]:
            return
        if self.pet is None:
            from .ui.pet import Pet

            self.pet = Pet(self.statusBar(), want["kind"])
        self.pet.set_kind(want["kind"])
        if hasattr(self.pet, "set_size") and want.get("size") is not None:
            self.pet.set_size(want["size"])
        if hasattr(self.pet, "set_hat") and want.get("hat") is not None:
            self.pet.set_hat(want["hat"])
        self.pet.set_on(want["on"])
        if want["on"]:
            self.pet.apply_saved_placement(want.get("dock", "status"), want.get("pos"))

    def _init_find_box(self) -> None:
        """What the top bar's "Find a tool…" box searches: every ☰ command (the drawing tools are in Tools, the camera
        tools in View › Camera), plus Shapes, Position Texture, the Sun and the side panels, which live only on the rails."""
        extras = [(self.shapes_act, "Tool"), (self.position_texture_act, "Tool"),
                  (self.sun_act, "Tool"), (self.scene_act, "Panel")]
        extras += [(act, "Panel") for act in self.tray_actions.values()]
        box = self.top_bar.find_box
        box.set_source(lambda: toolfinder.collect(self.main_menu, extras))
        box.set_leave_to(self.plotter.interactor)

    def focus_find_box(self) -> None:
        """Ctrl+K (and SketchUp's Shift+S): the keys go to the "Find a tool…" box, its words selected."""
        box = self.top_bar.find_box
        if not box.isVisible():  # presenting: nothing to find
            return
        box.setFocus(Qt.ShortcutFocusReason)
        box.selectAll()

    # the order of the movable bars on each edge: on the top and bottom the tools come first and the panel icons
    # straight after them in the same row; on a side the panel icons stand at the window's edge, the tools inside
    # (lts: SketchUp's Large Tool Set, ui/large_toolset.py)
    BAR_ORDER = {"top": ("lts", "rail", "tray"), "bottom": ("lts", "rail", "tray"),
                 "left": ("tray", "lts", "rail"), "right": ("tray", "lts", "rail")}

    def _bars(self) -> dict:
        """The movable bars: "rail" the tool bar, "tray" the panel icons (once they are built)."""
        bars = {"rail": self.rail_bar}
        if getattr(self, "tray_bar", None) is not None:
            bars["tray"] = self.tray_bar
        if getattr(self, "lts_bar", None) is not None:  # SketchUp's Large Tool Set (ui/large_toolset.py)
            bars["lts"] = self.lts_bar
        return bars

    def bar_place(self, which: str) -> str | None:
        """The edge a movable bar is on (a floating bar: the edge it last sat on)."""
        bar = self._bars().get(which)
        if bar is None:
            return None
        return next((k for k, a in RAIL_AREAS.items() if a == self.toolBarArea(bar)), None)

    def place_rail(self, place: str, keep: bool = True) -> None:
        """Put the tool bar on the left, top, right or bottom edge (View › Tool bar, or its right-click menu).
        *keep*: remember the edge for the next start."""
        self._place_bar("rail", place, keep)

    def place_tray(self, place: str, keep: bool = True) -> None:
        """Put the panel icons on the left, top, right or bottom edge (View › Panel icons, or their right-click menu);
        the panels themselves still open where they did."""
        self._place_bar("tray", place, keep)

    def _place_bar(self, which: str, place: str, keep: bool = True) -> None:
        if place not in RAIL_AREAS or which not in self._bars():
            return
        places = {k: self.bar_place(k) for k in self._bars()}
        places[which] = place
        self._lay_bars(places)
        if keep:
            store.set_bar_place(which, place)
        self._queue_place_panels()
        festive.relayout(self)

    def _lay_bars(self, places: dict) -> None:
        """Put the movable bars on their edges, always the same way (BAR_ORDER): on the top they share one row under
        the top bar, never squeezed beside it; on the bottom one row; on a side each stands in a column of its own.
        A bar lies down on the top and bottom and stands up on the sides. A hidden bar (Present) stays hidden."""
        bars = self._bars()
        hidden = {k: b.isHidden() for k, b in bars.items()}
        self._laying_bars = True  # the bars' own moved signals, queued meanwhile, must not lay them out again
        for bar in bars.values():
            self.removeToolBar(bar)
        tools = getattr(self, "view_tools_bar", None)  # laid again after them (see _add_view_tools)
        tools_hidden = tools.isHidden() if getattr(self, "_view_tools_added", False) else False
        if getattr(self, "_view_tools_added", False):
            self.removeToolBar(tools)
        for edge, order in self.BAR_ORDER.items():
            area = RAIL_AREAS[edge]
            for i, k in enumerate(k for k in order if k in bars and places.get(k) == edge):
                if edge == "top" and i == 0:
                    self.addToolBarBreak(area)  # a row of its own after the top bar's
                elif edge in ("left", "right") and i:
                    self.addToolBarBreak(area)  # a column each
                bar = bars[k]
                self.addToolBar(area, bar)
                bar.rail.set_orientation(Qt.Horizontal if edge in ("top", "bottom") else Qt.Vertical)
                bar.set_place(edge)
                bar.setHidden(hidden[k])
        if tools is not None:
            self._add_view_tools(tools_hidden)
        self._balance_edges()
        QtCore.QTimer.singleShot(0, self, self._bars_laid)

    EDGE = 8  # px of backdrop between the window's left / right edge and what stands there

    def _balance_edges(self, again: bool = True) -> None:
        """The same strip of backdrop at the left and the right edge of the window, whatever stands there: the 3D
        view, a glass panel or a tool bar (whose own padding counts: measured again once the bars are laid out)."""
        m = self.contentsMargins()
        side = {}
        for edge in ("left", "right"):
            own = 0
            bars = [b for k, b in self._bars().items()
                    if self.bar_place(k) == edge and not b.isFloating() and b.isVisibleTo(self)]
            if bars:  # the bar nearest the edge: how far in its icons start
                bar = min(bars, key=lambda b: b.x()) if edge == "left" else max(bars, key=lambda b: b.geometry().right())
                inner = bar.rail.geometry()
                own = inner.left() if edge == "left" else bar.width() - 1 - inner.right()
            side[edge] = max(0, self.EDGE - max(0, own))
        if (m.left(), m.right()) != (side["left"], side["right"]):
            self.setContentsMargins(side["left"], m.top(), side["right"], m.bottom())
            festive.relayout(self)
        if again:  # once more after the bars' own layout has run
            QtCore.QTimer.singleShot(0, self, lambda: self._balance_edges(again=False))

    def _view_tools_share(self) -> bool:
        """Whether the view pickers, Fit and Show fit at the end of the tool row on the top, beside the tools and the
        panel icons at their full width (they never squeeze those into a » menu)."""
        top = [b for k, b in self._bars().items() if self.bar_place(k) == "top" and not b.isFloating()]
        if not top:
            return False
        m = self.contentsMargins()
        room = self.width() - m.left() - m.right()
        return sum(b.sizeHint().width() for b in top) + self.view_tools_bar.sizeHint().width() <= room

    def _add_view_tools(self, hidden: bool = False) -> None:
        """The view pickers, Fit and Show end the row of tool bars on the top (last in the row, they take the rest
        and keep their buttons on the right); with no bar on the top, or no room left there, they have a row of their
        own under it. Called by _lay_bars, which takes them away first."""
        tb = self.view_tools_bar
        share = self._view_tools_share()
        if not share:
            self.addToolBarBreak(Qt.TopToolBarArea)
        self.addToolBar(Qt.TopToolBarArea, tb)
        tb.setHidden(hidden)
        self._view_tools_added, self._view_tools_shared = True, share

    def _relay_view_tools(self) -> None:
        """After a resize: into the tool row or out of it, when that changed."""
        if self._view_tools_share() == getattr(self, "_view_tools_shared", None):
            return
        if any(b.isFloating() for b in self._bars().values()):
            return  # a bar held in the air: leave the rows as they are
        self._lay_bars({k: self.bar_place(k) for k in self._bars()})
        festive.relayout(self)

    def _festive_rows(self) -> tuple:
        """The tool bars between the top bar and the 3D view: the festive decorations hang through them, clear of
        their buttons."""
        rows = [b for k, b in self._bars().items() if self.bar_place(k) == "top" and not b.isFloating()]
        tb = getattr(self, "view_tools_bar", None)
        return tuple(rows + ([tb] if tb is not None else []))

    def _bars_laid(self) -> None:
        self._laying_bars = False

    def _bar_moved(self, which: str) -> None:
        """After a bar was dragged and dropped on an edge (nothing while it floats): lay the bars out on that edge
        the usual way, lying down or standing up, and keep the edge for the next start."""
        bar = self._bars().get(which)
        if bar is None or getattr(self, "_laying_bars", False) or bar.isFloating() or not bar.isVisible():
            return
        place = self.bar_place(which)
        if place is not None:
            self._place_bar(which, place)

    def _rail_moved(self) -> None:
        self._bar_moved("rail")

    def _tray_moved(self) -> None:
        self._bar_moved("tray")

    def open_theme_studio(self):
        """The Theme studio: make and keep own themes (one window; shown again if it is open)."""
        from .ui.theme_studio import ThemeStudio

        studio = getattr(self, "_theme_studio", None)
        if studio is not None and studio.isVisible():
            studio.raise_()
            studio.activateWindow()
            return studio
        if studio is None:  # one window, kept: deleting a closed one before a restyle faults Qt at exit
            studio = ThemeStudio(self, self.apply_ui_theme, self.ui_layout, self.apply_ui_layout, th.active(),
                                 community=self.community, share=self.share_theme,
                                 customize_toolbar=lambda: self.open_toolbar_customizer("rail"),
                                 get_blocks=self.block_colours, set_blocks=self.set_block_colours)
            self._theme_studio = studio
        else:
            studio.restart(th.active())  # opened anew: Undo changes goes back to what shows now
        studio.show()
        return studio

    # ------------------------------------------------------------------ graphics quality (ui/graphics.py)
    def _draw_as_graphics(self, prof):
        """Depth peeling (see-through things sorted exactly) and FXAA (smooth edges in one cheap pass over the
        finished picture) as the graphics quality *prof* says."""
        p = self.plotter
        if prof.peels > 0:
            p.enable_depth_peeling(number_of_peels=prof.peels)
        else:
            p.disable_depth_peeling()
        p.renderer.SetUseFXAA(bool(prof.fxaa))

    def _build_graphics_menu(self, view_menu):
        """View › Graphics quality: Automatic (with what it picked for this computer, and why), High, Balanced or
        Low."""
        menu = view_menu.addMenu("Graphics quality")
        menu.setToolTipsVisible(True)
        group = QtGui.QActionGroup(self)
        group.setExclusive(True)
        tips = {"auto": "Picked from this computer's graphics, memory and screen at each start",
                "high": "Glass panels follow the view live, smooth edges, exact see-through, big textures",
                "balanced": "As High, but on slow graphics the glass waits until the view stops moving",
                "low": "For old or weak graphics, remote desktops and virtual machines: solid panels, no edge "
                       "smoothing, smaller textures, fewer scan points"}
        self.graphics_actions = {}
        saved = graphics.saved_level()
        for level in graphics.LEVELS:
            act = QtGui.QAction(graphics.LABELS[level], self, checkable=True, checked=level == saved,
                                toolTip=tips[level])
            act.triggered.connect(lambda _=False, lv=level: self.set_graphics_quality(lv))
            group.addAction(act)
            menu.addAction(act)
            self.graphics_actions[level] = act
        self._label_graphics_auto()

    def _label_graphics_auto(self):
        act = getattr(self, "graphics_actions", {}).get("auto")
        if act is not None:
            picked = graphics.choose("auto", graphics.facts()) if graphics.started() else None
            act.setText("Automatic" + (f" (now: {graphics.describe(picked)})" if picked else ""))

    def set_graphics_quality(self, level: str):
        """Use and keep graphics quality *level* ("auto", "high", "balanced" or "low") from now on."""
        prof = graphics.set_level(level)
        for key, act in getattr(self, "graphics_actions", {}).items():
            act.setChecked(key == level)
        self._label_graphics_auto()
        self._draw_as_graphics(prof)
        self.glass.set_mode(prof.glass)
        self._nav_pacer.set_fps(FRAME_RATES[prof.level])
        if hasattr(self, "_drag_pacer"):
            self._drag_pacer.set_fps(FRAME_RATES[prof.level])
        if hasattr(self, "_hover_pacer"):
            self._hover_pacer.set_fps(FRAME_RATES[prof.level])
        festive.clock().sync()
        self._pet_sync()
        self._model_textures = {}  # pictures again at the new size limit
        self._sticker_textures = {}
        with one_redraw(self):
            self.render_model()
            self.render_stickers()
            self.render_points()
        self.statusBar().showMessage(f"Graphics quality: {graphics.describe(prof)}", 8000)
        return prof

    # ------------------------------------------------------------------ setup
    def _setup_plotter(self):
        p = self.plotter
        p.set_background(self.view_style.bg, top=self.view_style.bg_top)
        p.add_axes(viewport=(0.86, 0.0, 1.0, 0.14))  # lower right: the lower left holds the status chip
        p.renderer.hide_axes()  # only the axis lines, as SketchUp; the Display tray's "Axes (corner)" shows it
        self._draw_as_graphics(graphics.current())  # depth peeling and FXAA, as the graphics quality says
        vtk.vtkMapper.SetResolveCoincidentTopologyToPolygonOffset()
        self.wide_lines = wide_lines.WideLines(p.ren_win)  # a line that passes the eye stays thin (wide_lines.py)
        self.main_view = _View(p.renderer, "3D")
        self.main_view.fitted = True
        self.order = [self.main_view]
        p.renderer.AddObserver("StartEvent", self._sync_view_props)
        p.renderer.AddObserver("StartEvent", self._wrap_chip)
        p.renderer.AddObserver("StartEvent", self._guide_dashes_follow)  # (ui/guide_look.py; the other views' too)
        p.renderer.AddObserver("StartEvent", self._axes_follow)  # the axis lines too (ui/scene_axes.py)
        p.renderer.AddObserver("StartEvent", self._roof_dots_follow)  # (ui/roofdots.py: none on a small roof)
        # the status chip: the active tool's hint, or what is selected, in the 3D view's lower-left corner. It is
        # shown by self.view_chip, a pill of frosted glass over the view; this text actor (not drawn) keeps what it
        # says, wrapped as the 3D view's own text would be.
        self.status_chip = vtk.vtkTextActor()
        self.status_chip.GetPositionCoordinate().SetCoordinateSystemToViewport()
        self.status_chip.SetPosition(12, 12)
        self.status_chip.PickableOff()
        self.picker = vtk.vtkCellPicker()
        self.picker.SetTolerance(0.0005)
        self.picker.PickFromListOn()
        iren = p.iren.interactor
        # a huge scan is drawn from a light copy while the camera moves (smooth orbiting); models always as they are
        self.lod = LevelOfDetail(iren, render=self.plotter.render, parent=self)
        # a design of many parts is drawn as a few merged surfaces while the camera is dragged (ui/batch.py)
        self.batch = MovingBatch(p.renderer)
        # priority above the camera controls, so a sticker drag can stop the view from rotating
        self._obs = {
            "press": iren.AddObserver("LeftButtonPressEvent", self._on_left_press, 10.0),
            "move": iren.AddObserver("MouseMoveEvent", self._on_mouse_move, 10.0),
            "release": iren.AddObserver("LeftButtonReleaseEvent", self._on_left_release, 10.0),
            "leave": iren.AddObserver("LeaveEvent", self._on_mouse_leave, 10.0),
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
        self.tabs.tabBar().hide()
        # Kept hidden in memory for internal state compatibility; the left floating Workflow window is removed and
        # the Sticker workflow lives in the right-side Scene panel (self.scene_dock).
        dock = FloatPanel("Workflow", self.plotter.interactor.parentWidget(), "left", "workflow")
        dock.setWidget(self.tabs)
        dock.setMinimumWidth(250)
        dock.hide()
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
        lbl = QtWidgets.QLabel(text, wordWrap=True)
        lbl.setStyleSheet("font-weight: 600; margin-top: 4px;")
        return lbl

    def _page_end(self, v, i, next_name=None):
        """Every step page ends with its hint card (unless placed earlier) and its page buttons."""
        if i not in self.step_hints:
            self.step_hints[i] = HintCard()
            v.addWidget(self.step_hints[i])
        self._page_nav(v, i, next_name)

    def _page_nav(self, v, i, next_name=None):
        """The page buttons: "← Start" (back to the step before) and "Next: … →". The top bar's step bar is hidden;
        ☰ Workflow and Alt+1 … Alt+4 also go to any step."""
        row = QtWidgets.QHBoxLayout()
        row.setSpacing(8)
        if i > 0:
            back = QtWidgets.QPushButton(f"← {STEPS[i - 1]}")
            back.setToolTip(f"Back to {STEPS[i - 1]} (Alt+{i})")
            back.setMinimumHeight(34)
            back.setCursor(Qt.PointingHandCursor)
            back.clicked.connect(lambda: self.go_to_step(i - 1))
            self.back_buttons[i] = back
            row.addWidget(back)
        if next_name:
            b = QtWidgets.QPushButton(f"Next: {next_name} →")
            b.setProperty("primary", True)
            b.setMinimumHeight(34)
            b.setCursor(Qt.PointingHandCursor)
            b.clicked.connect(lambda: self.go_to_step(i + 1))
            self.next_buttons[i] = b
            row.addWidget(b, 1)
        if row.count():
            v.addLayout(row)

    def _data_tab(self):
        """Step 1 · Start: a new scene, a 3D model to import, a saved project, recent files."""
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        v.addWidget(self._heading("Start a design", "Draw buildings, open a scan (LAS, LAZ, BIN, OBJ…) to find its "
                                                   "building outlines, import 3D models, and decorate them."))
        b = QtWidgets.QPushButton("Import 3D model…")
        b.setProperty("primary", True)
        b.setMinimumHeight(38)
        b.setCursor(Qt.PointingHandCursor)
        b.setToolTip("Add a 3D model to the scene (Ctrl+I) · you can import several")
        b.clicked.connect(lambda: self.import_model_dialog())
        v.addWidget(b)
        scan = QtWidgets.QPushButton("Open a scan… (LAS, LAZ, BIN, OBJ)")
        scan.setMinimumHeight(34)
        scan.setCursor(Qt.PointingHandCursor)
        scan.setToolTip("A point cloud, a CloudCompare / Cloud Mapper .bin, or a mesh to find building outlines in "
                        "(Ctrl+Shift+O)")
        scan.clicked.connect(lambda: self.open_scan())
        v.addWidget(scan)
        dxf = QtWidgets.QPushButton("Import a DXF / DWG drawing… (AutoCAD)")
        dxf.setMinimumHeight(34)
        dxf.setCursor(Qt.PointingHandCursor)
        dxf.setToolTip("The closed outlines in an AutoCAD drawing become buildings, on layers named after the "
                       "drawing's layers")
        dxf.clicked.connect(lambda: self.import_dxf_dialog())
        v.addWidget(dxf)
        geo = QtWidgets.QPushButton("Import an ArcGIS scene layer package (SLPK)…")
        geo.setMinimumHeight(34)
        geo.setCursor(Qt.PointingHandCursor)
        geo.setToolTip("A textured 3D mesh (an integrated mesh or 3D objects) from ArcGIS, at its real place")
        geo.clicked.connect(lambda: self.import_geo_dialog())
        v.addWidget(geo)
        row = QtWidgets.QHBoxLayout()
        empty = QtWidgets.QPushButton("New model…")
        empty.setToolTip("Name your model, then start drawing")
        empty.clicked.connect(lambda: self.new_model_dialog())
        proj = QtWidgets.QPushButton("Open project…")
        proj.clicked.connect(lambda: self.open_project())
        row.addWidget(empty)
        row.addWidget(proj)
        v.addLayout(row)
        sample = QtWidgets.QPushButton("Add a sample model")
        sample.setToolTip("Import a small block of sample buildings to try the tools on")
        sample.clicked.connect(self.add_sample_model)
        demo = QtWidgets.QPushButton("Try the demo scan")
        demo.setToolTip("A small LiDAR scan (.las) with three buildings and some trees, to try Find outlines")
        demo.clicked.connect(self.generate_demo)
        sample_row = QtWidgets.QHBoxLayout()
        sample_row.addWidget(sample)
        sample_row.addWidget(demo)
        v.addLayout(sample_row)

        v.addWidget(self._label("Recent files"))
        self.recent_list = QtWidgets.QListWidget()
        self.recent_list.setMaximumHeight(150)
        self.recent_list.setToolTip("Click a file to open it again")
        self.recent_list.itemClicked.connect(self._open_recent)
        self.recent_empty = QtWidgets.QLabel("Projects, scans and models you open appear here.", wordWrap=True)
        self.recent_empty.setProperty("muted", True)
        v.addWidget(self.recent_list)
        v.addWidget(self.recent_empty)
        self._refresh_recent()

        v.addWidget(Fold("Import options", self._build_import_options()))
        v.addWidget(Fold("Scan options", self._build_scan_options()))
        self.info = QtWidgets.QLabel()
        self.info.setWordWrap(True)
        self.info.setTextFormat(Qt.RichText)
        v.addWidget(self._label("This design"))
        v.addWidget(card(self.info))
        v.addStretch(1)
        self._page_end(v, 0, "Model")
        return w

    def _build_scan_options(self):
        """The .bin layout for raw scans, and how the points are drawn."""
        w = QtWidgets.QWidget()
        av = QtWidgets.QVBoxLayout(w)
        av.setContentsMargins(0, 0, 0, 0)
        g = QtWidgets.QGroupBox("Reading scans")
        f = QtWidgets.QFormLayout(g)
        self.bin_layout = QtWidgets.QComboBox()
        for label, key in [("Auto detect", "auto"), ("float32 X Y Z I (KITTI / Velodyne)", "xyzi_f4"),
                           ("float32 X Y Z", "xyz_f4"), ("float64 X Y Z", "xyz_f8"), ("float64 X Y Z I", "xyzi_f8")]:
            self.bin_layout.addItem(label, key)
        self.bin_layout.setToolTip("For raw .bin scans. CloudCompare / Cloud Mapper .bin files (outlines, meshes, "
                                   "clouds) are recognised automatically.")
        f.addRow(".bin layout", self.bin_layout)
        av.addWidget(g)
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
        return w

    def add_sample_model(self):
        """Import the sample block of buildings (written to the app's data folder the first time)."""
        path = store.app_data_dir() / "samples" / "sample_buildings.obj"
        if not path.exists():
            self._guard(demo_data.write_demo_obj, path)
        if path.exists():
            self.import_model_dialog(str(path))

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
        if path and (Path(path).suffix.lower() not in (*PROJECT_EXTS, *SCAN_EXTS) or self._may_close(Path(path).name)):
            self.open_data(path)

    def _remember_file(self, path):
        store.add_recent_file(path)
        self._refresh_recent()

    def _outline_tab(self):
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        v.addWidget(self._heading("Model", "Draw buildings with the tool rail or typed commands, import 3D "
                                           "models and keep them on layers. Click something to select it."))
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
        v.addWidget(self._build_model_box())

        row = QtWidgets.QHBoxLayout()
        self.build_btn = QtWidgets.QPushButton("Build 3D blocks")
        self.build_btn.setMinimumHeight(34)
        self.build_btn.clicked.connect(self.build_3d)
        self.unbuild_btn = QtWidgets.QPushButton("Remove 3D blocks")
        self.unbuild_btn.clicked.connect(self.clear_3d)
        row.addWidget(self.build_btn, 2)
        row.addWidget(self.unbuild_btn, 1)
        v.addLayout(row)
        self.show_outlines = QtWidgets.QCheckBox("Show edges")
        self.show_outlines.setChecked(True)
        self.show_outlines.toggled.connect(lambda *_: (self._render_style_edges(), self.render_outlines()))
        v.addWidget(self.show_outlines)

        self.auto_btn = QtWidgets.QPushButton("Auto 3D model (one click)")
        self.auto_btn.setProperty("primary", True)
        self.auto_btn.setMinimumHeight(34)
        self.auto_btn.setToolTip("From the scan to a 3D model by fixed rules (no AI): settings from the point "
                                 "spacing, outlines, roof levels, sloping roofs fitted to the points, colours from "
                                 "the scan, ground and trees. One undo step.")
        self.auto_btn.clicked.connect(lambda: self.auto_model())
        v.addWidget(self.auto_btn)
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

        v.addWidget(self._build_layers_box())

        # the selection list behind the Scene tree: kept for selection, not shown
        self.bld_list = QtWidgets.QListWidget()
        self.bld_list.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        self.bld_list.itemSelectionChanged.connect(self._building_selection_changed)
        self.bld_list.hide()
        v.addWidget(self.bld_list)
        v.addStretch(1)
        self._page_end(v, 1, "Stickers")
        return w

    def _build_sticker_workflow(self):
        """Combined Sticker workflow (library, upload, text, paste box, Done placing, Facade from photos, hint),
        hosted inside the right-side Scene panel window."""
        w = QtWidgets.QWidget()
        w.setObjectName("StickerWorkflow")
        v = QtWidgets.QVBoxLayout(w)
        v.setContentsMargins(8, 6, 8, 8)
        v.setSpacing(8)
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
        self._pasted_path = self._pasted_name = None  # the picture the paste box's preview shows
        self.library_panel.pasted.connect(self._add_pasted_picture)
        self.library_panel.paste_box.mime_source = lambda: self._clipboard_mime()
        self.library_panel.listChanged.connect(lambda: self.refresh_steps() if hasattr(self, "top_bar") else None)
        v.addWidget(self.library_panel)
        self._sticker_done_button(v)  # shown while placing: back to Select (ui/stickertools.py)
        self.facade_btn = QtWidgets.QPushButton("Facade from photos…")
        self.facade_btn.setObjectName("FacadeButton")
        self.facade_btn.setToolTip("A photo of the real building: its facade straightened and its windows, doors and "
                                   "signs put on the selected building's wall (FACADE)")
        self.facade_btn.clicked.connect(lambda: self.open_facade_dialog())
        v.addWidget(self.facade_btn)
        self.step_hints[2] = HintCard()
        v.addWidget(self.step_hints[2])
        v.addStretch(1)
        return w

    def _sticker_tab(self):
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        # Build the visible Sticker workflow container for self.scene_dock (right panel window)
        self.sticker_workflow = self._build_sticker_workflow()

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
        self.s_wrap = QtWidgets.QCheckBox("Wrap round corners")
        self.s_wrap.setChecked(True)
        self.s_wrap.setToolTip("Like vinyl: on a building wall the sticker goes on round its corners and over the "
                               "roof edge, instead of stopping at the edge")
        self.s_wrap.toggled.connect(self._wrap_toggled)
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
        # the paste box's preview: its Size is this width (the size the next click uses, or the selected sticker's)
        self.library_panel.paste_box.sizeChanged.connect(self.s_w.setValue)
        self.library_panel.listChanged.connect(self._sync_paste_preview)  # its tile removed, renamed or moved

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
        self.t_source.addItems(PRESETS + list(MAP_MATERIALS) + ["Custom image…"])
        self.t_source.currentIndexChanged.connect(self._texture_source_changed)
        self.t_w = spin(0.1, 100, 3.0, 0.1, 2, " m", "Real-world width of one repeat of the image.", TileSpin)
        self.t_h = spin(0.1, 100, 3.0, 0.1, 2, " m", "Real-world height of one repeat of the image.", TileSpin)
        for side in (self.t_w, self.t_h):
            side.valueChanged.connect(self._tile_as_shown)
            side.lineEdit().textEdited.connect(self._tile_as_shown)  # also the number it shows already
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
        v.addWidget(self._heading("Export", "Save the 3D model in the format you need, the footprints as a 2D "
                                            "plan, a picture or the project."))

        def group(title, buttons, extra=None):
            parts = [self._label(title)]
            if extra is not None:
                parts.append(extra)
            for text, fn in buttons:
                b = QtWidgets.QPushButton(text)
                b.clicked.connect(fn)
                parts.append(b)
            v.addWidget(card(*parts))

        group("Several formats at once", [("Export… (OBJ, DAE, KMZ, GDB, SLPK, 3DML in one go)", lambda: self.export_dialog())])
        self.georef = QtWidgets.QCheckBox("Use real-world coordinates (otherwise centred near 0,0)")
        self.georef.hide()  # only projects saved from scans have real-world coordinates
        group("3D model: buildings, models, stickers and textures",
              [(f"{label} (*{ext})…", lambda _=False, e=ext: self.export_model_dialog(e))
               for ext, label in export_formats().items()], extra=self.georef)
        group("Building outlines (real-world coordinates)",
              [("Footprints, DXF… (CAD programs)", lambda: self.export_outlines(".dxf")),
               ("Footprints, GeoJSON… (maps and GIS)", lambda: self.export_outlines(".geojson")),
               ("3D outlines, DXF… (roof, base and corners)", lambda: self.export_outlines(".dxf", three_d=True)),
               ("3D outlines, GeoJSON…", lambda: self.export_outlines(".geojson", three_d=True))])
        v.addWidget(card(*self._map_export_card()))
        group("Picture", [("Save screenshot…", self.save_screenshot),
                          ("Stickers on a photo…", lambda: self.stickers_on_photo_dialog())])
        group("Project (everything, to keep working later)",
              [("Save project…", self.save_project), ("Open project…", lambda: self.open_project())])
        self._page_nav(v, 3)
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
        self.sun_time.setRange(0, 24 * 4 - 1)  # full 24h in quarter hours (00:00..23:45)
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
        # Ctrl+V on the Stickers page pastes a copied picture as a sticker (text boxes keep their own Ctrl+V)
        self.paste_sticker_act = QtGui.QAction("Paste picture as sticker", self, shortcut=QtGui.QKeySequence.Paste,
                                               toolTip="Paste a copied picture as a sticker (Ctrl+V)")
        self.paste_sticker_act.triggered.connect(lambda: self.paste_sticker())
        self.addAction(self.paste_sticker_act)
        self.tabs.currentChanged.connect(lambda i: self.paste_sticker_act.setEnabled(i == 2))
        self.paste_sticker_act.setEnabled(self.tabs.currentIndex() == 2)
        group = QtGui.QActionGroup(self)
        group.setExclusive(True)
        self.tool_actions = {}
        rail_actions = []
        self.shapes_act = QtGui.QAction("Shapes", self, toolTip="Shapes · ready building shapes to drop in: circle, "
                                        "oval, L, U, star and more (like Canva's shapes)")
        self.shapes_act.setProperty("tablerIcon", "shapes")
        self.shapes_act.triggered.connect(lambda: self.open_panel("shapes", toggle=True))
        # Protractor (3D On-Face): created here so the rail, ☰ Tools and Large Tool Set share the exact same QAction
        protractor_act = QtGui.QAction(
            "Protractor", self, checkable=True,
            toolTip="Protractor · 3D On-Face angle compass & guide lines on walls and sloped roofs (Shift/Alt locks plane)",
        )
        protractor_act.setProperty("tablerIcon", th.TOOL_ICONS["protractor"])
        protractor_act.triggered.connect(lambda _=False: self._tool_chosen("protractor"))
        group.addAction(protractor_act)
        self.tool_actions["protractor"] = protractor_act
        # Position Texture (4 Pins)
        self.position_texture_act = QtGui.QAction(
            "Position Texture (4 Pins)", self,
            toolTip="Position Texture (4 Pins) · Move, scale, rotate, shear, or perspective-warp a face texture (Shift = Free Pins, Enter = Apply)",
        )
        self.position_texture_act.setProperty("tablerIcon", "pin-texture")
        self.position_texture_act.triggered.connect(lambda _=False: self.begin_texture_position())
        # Import Image on Face: shared by the rail and File › Import Image on Face…
        self.import_image_face_act = QtGui.QAction(
            "Import Image on Face…", self,
            toolTip="Import Image on Face · Click 1st point on any wall, roof, or ground and drag to live-scale an image",
        )
        self.import_image_face_act.setProperty("tablerIcon", "image-face")
        self.import_image_face_act.triggered.connect(lambda _=False: self.import_image_on_face())
        # Floor Plan from a Picture: shared by the rail and File › Floor plan from a picture… (to DXF)
        def _open_floorplan(*_):
            from .ui import floorplan_dialog
            floorplan_dialog.open_floorplan_dialog(self)
        self.floorplan_pic_act = QtGui.QAction(
            "Floor plan from a picture… (to DXF)", self,
            toolTip="Floor Plan from a Picture · Trace walls/rooms from an image, flip doors (F / Shift+F), and export to 3D or DXF",
        )
        self.floorplan_pic_act.setProperty("tablerIcon", "floorplan")
        self.floorplan_pic_act.triggered.connect(_open_floorplan)
        from . import features as _features
        for mode, label, key, tip in TOOLS + CAMERA_TOOLS:
            act = QtGui.QAction(label, self, checkable=True)
            act.setShortcut(QtGui.QKeySequence(key))
            act.setToolTip(f"{label} ({key}) · {tip}")
            if mode in th.TOOL_ICONS:
                act.setProperty("tablerIcon", th.TOOL_ICONS[mode])
            act.triggered.connect(lambda _=False, m=mode: self._tool_chosen(m))
            group.addAction(act)
            self.addAction(act)
            self.tool_actions[mode] = act
            if mode in CAMERA_MODES:  # View > Camera (ui/navigation.py)
                continue
            rail_actions.append(act)
            if mode == "curve":
                rail_actions.append(self.shapes_act)
            if mode == "tape":
                rail_actions.append(protractor_act)
            if mode == "paint":
                rail_actions.append(self.position_texture_act)
                rail_actions.append(self.import_image_face_act)
                if _features.enabled("floorplan"):
                    rail_actions.append(self.floorplan_pic_act)
            if mode in ("eraser", "section"):
                rail_actions.append(None)
        self.tool_actions["select"].setChecked(True)
        self.sun_act = QtGui.QAction("Sun", self, checkable=True, toolTip="Sun and shadows")
        self.sun_act.setProperty("tablerIcon", "su-sun")
        self.sun_act.triggered.connect(self._toggle_sun)
        self.rail = ToolRail(rail_actions, bottom=[self.sun_act])
        # movable: drag its grip to any edge or float it; right-click or View › Tool bar for the four edges
        tb = RailBar("Tools", self.rail, self)
        self.addToolBar(Qt.LeftToolBarArea, tb)
        tb.set_place("left")
        tb.placeWanted.connect(self.place_rail)
        tb.customizeWanted.connect(lambda: self.open_toolbar_customizer("rail"))
        tb.topLevelChanged.connect(lambda *_: QtCore.QTimer.singleShot(0, self, self._rail_moved))
        tb.orientationChanged.connect(lambda *_: QtCore.QTimer.singleShot(0, self, self._rail_moved))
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
        self.top_bar.step_bar.stepClicked.connect(self._show_step)
        self.top_bar.framingClicked.connect(self.open_manual_framing)
        self.top_bar.automationClicked.connect(self.open_smart_automations)
        self.top_bar.exportClicked.connect(self._export_clicked)
        self.top_bar.themeToggled.connect(self.show_theme_picker)
        self.tabs.currentChanged.connect(lambda *_: self.refresh_steps())
        self.tabs.currentChanged.connect(lambda *_: motion.fade_in(self.tabs.currentWidget(), rise=8))
        self.top_bar.set_file_name("No file open")

    def _build_drawing_box(self):
        """Snap and New height, for the Rectangle / Polygon / Push-Pull tools (bottom of the Scene panel)."""
        g = QtWidgets.QGroupBox("Drawing")
        f = QtWidgets.QFormLayout(g)
        self.snap = QtWidgets.QComboBox()
        for label, step in (
            ("Off", 0.0),
            ("0.01 m", 0.01),
            ("0.02 m", 0.02),
            ("0.05 m", 0.05),
            ("0.1 m", 0.1),
            ("0.25 m", 0.25),
            ("0.5 m", 0.5),
            ("1 m", 1.0),
        ):
            self.snap.addItem(label, step)
        self.snap.setCurrentIndex(self.snap.findData(0.05))
        self.snap.setToolTip("Round drawn corners and drag distances; also snaps to existing corners and 15° turns")
        self.new_h = spin(0.0, 500, 0.0, 0.5, 1, " m", "What you draw on the ground stays flat until you pull it up "
                          "with Push/Pull (P) · set a height here to get a block of that height at once")
        self.new_h.setSpecialValueText("Flat")  # 0, as in SketchUp
        f.addRow("Snap", self.snap)
        f.addRow("New height", self.new_h)
        self._sketch_drawing_rows(f)
        self.drawing_box = g
        return g

    def _build_menu(self):
        mb = self.main_menu = QtWidgets.QMenu("Menu", self)
        m = mb.addMenu("&File")
        m.addAction("New model…", lambda: self.new_model_dialog(), QtGui.QKeySequence.New)
        m.addAction("Open project…", lambda: self.open_project(), QtGui.QKeySequence.Open)
        m.addAction("Save project…", self.save_project, QtGui.QKeySequence.Save)  # ui/safe_save.py
        m.addAction("Save as…", self.save_project_as, QtGui.QKeySequence("Ctrl+Shift+S"))
        m.addSeparator()
        m.addAction("Open a scan… (LAS, LAZ, BIN, OBJ)", lambda: self.open_scan(), QtGui.QKeySequence("Ctrl+Shift+O"))
        m.addAction("Import 3D model…", lambda: self.import_model_dialog(), QtGui.QKeySequence("Ctrl+I"))
        m.addAction(self.import_image_face_act)
        m.addAction("Import DXF / DWG drawing… (AutoCAD outlines)", lambda: self.import_dxf_dialog())
        m.addAction("Import preset file… (a shared door, building, material or theme)",
                    lambda: self.import_preset_dialog())
        m.addSeparator()
        m.addAction("Export…", lambda: self.export_dialog(), QtGui.QKeySequence("Ctrl+E"))
        m.addAction("Export 3D model…", lambda: self.export_model_dialog(), QtGui.QKeySequence("Ctrl+Alt+E"))
        m.addAction("Export preset file… (the selection, to pass by hand)", lambda: self.export_preset_dialog())
        # Lazy-import optional dialog modules only when clicked (keeps startup fast & avoids loading scipy upfront)
        from . import features as _features

        if _features.enabled("sheets"):
            def _open_sheets(*_):
                from .ui import sheets_window
                sheets_window.open_sheets_window(self)
            m.addAction("Drawing sheets…", _open_sheets)
        if _features.enabled("floorplan"):
            m.addAction(self.floorplan_pic_act)
        m.addAction("Auto Floor Plan Generator…", lambda *_: self.open_smart_automations(initial_search="Floor Plan"))
        m.addAction("TIFF / GeoTIFF Photo Studio… (Cut && Enhance)", lambda *_: self.open_tiff_studio())
        def _open_bom(*_):
            from .ui import bom_dialog
            bom_dialog.open_bom_dialog(self)
        m.addAction("Framing && BOM Calculator…", _open_bom)
        def _open_stages(*_):
            from .ui import stages_dialog
            stages_dialog.open_stages_dialog(self)
        m.addAction("Build Stages && Guide…", _open_stages)
        try:  # 3D property showcase cards & offline photo/floorplan gallery
            from .ui import showcase_overlay
            showcase_overlay.add_menu_entry(m, self)
        except Exception as exc:
            print("Showcase cards menu:", exc, file=sys.stderr)
        try:  # 1-click offline Smart Automations hub (Ctrl+Shift+A)
            from .ui import automation_dialog
            self.smart_auto_act = automation_dialog.add_menu_entry(m, self)
            self.addAction(self.smart_auto_act)
        except Exception as exc:
            print("Smart Automations menu:", exc, file=sys.stderr)
        try:  # Manual 3D Framing Builder (Ctrl+Shift+F)
            from .ui import manual_framing_dialog
            self.manual_frame_act = manual_framing_dialog.add_menu_entry(m, self)
            self.addAction(self.manual_frame_act)
        except Exception as exc:
            print("Manual Framing menu:", exc, file=sys.stderr)
        m.addSeparator()
        m.addAction("SketchUp files (.skp)…", lambda: self.sketchup_setup_dialog().exec())
        m.addAction("Try the demo scan", self.generate_demo)
        m.addSeparator()
        m.addAction("Save screenshot…", self.save_screenshot)
        m.addAction("Stickers on a photo…", lambda: self.stickers_on_photo_dialog())
        m.addSeparator()
        m.addAction("Quit", self.close, QtGui.QKeySequence.Quit)
        # Map: the design's place on Earth, the map pictures under it and the map files (Google Earth, geodatabases,
        # ArcGIS scene layers), apart from File
        m = mb.addMenu("&Map")
        m.addAction("Location on Earth…", lambda: self.ask_location())
        m.addAction("Find location on the map… (LOCATE)", lambda: self.find_location())
        m.addSeparator()
        for act in self._map_actions():  # Map under the design (on/off), Put an aerial photo under the design…
            m.addAction(act)
        m.addSeparator()
        m.addAction("Import Google Earth (KMZ, KML)…", lambda: self.import_kmz_dialog())
        m.addAction("Import File Geodatabase (GDB)…", lambda: self.import_gdb_dialog())
        m.addAction("Import ArcGIS scene layer package (SLPK)…", lambda: self.import_geo_dialog())
        m.addAction("Import Skyline 3DML…", lambda: self.import_3dml_dialog())
        maps = m.addMenu("Export for maps")
        for ext, (text, _filt, _tip) in MAP_FORMATS.items():
            maps.addAction(text, lambda e=ext: self.export_map(e))
        # 3D Warehouse: ready-made models (ui/warehousetools.py puts its commands at the top)
        m = mb.addMenu("3D Wa&rehouse")
        m.addAction("Add a sample model", self.add_sample_model)
        m = mb.addMenu("&Edit")
        m.addAction(self.undo_act)
        m.addAction(self.redo_act)
        m.addSeparator()
        m.addAction(self.delete_act)
        m = mb.addMenu("&Workflow")  # the steps (the step bar used to sit in the top bar)
        steps = QtGui.QActionGroup(self)
        for i, name in enumerate(STEPS):
            act = QtGui.QAction(f"{i + 1} · {name}", self, checkable=True,
                                shortcut=QtGui.QKeySequence(f"Alt+{i + 1}"))
            act.triggered.connect(lambda _=False, i=i: self._workflow_chosen(i))
            steps.addAction(act)
            m.addAction(act)
            self.step_actions.append(act)
        self.step_actions[0].setChecked(True)
        m = mb.addMenu("&Tools")
        for mode, _label, _key, _tip in TOOLS:
            m.addAction(self.tool_actions[mode])
        m.addSeparator()
        m.addAction("Auto 3D model from the scan", lambda: self.auto_model())
        self.find_outlines_act = m.addAction("Find outlines in the scan", lambda: self.extract_outlines())
        self.build_blocks_act = m.addAction("Build 3D blocks", lambda: self.build_3d())
        self.build_blocks_act.setToolTip("Walls and roofs on the outlines found in the scan")
        self.remove_blocks_act = m.addAction("Remove 3D blocks", lambda: self.clear_3d())
        m.addAction("Roofs from the map (each roof takes the map's photo of its place)",
                    lambda: self.paint_roofs_from_map())
        def _open_manual_roof(*_):
            self.set_mode("roof")
            if hasattr(self, "choose_roof_kind"):
                self.choose_roof_kind("wing")
        self.manual_roof_act = m.addAction(
            "Manual Roof Sculpting (Wing / Profile / Split)…",
            _open_manual_roof,
        )
        self.manual_roof_act.setToolTip(
            "Draw independent multi-height roof wings, extrude 3D roof profiles, or split roof faces (Shift+R)"
        )
        m.addAction("Facade from photos… (the real design onto a wall)", lambda: self.open_facade_dialog())
        m.addAction("Ornament from a photo… (rose windows, grilles, carved panels, railings in 3D)",
                    lambda: self.open_ornament_dialog())
        m.addAction("Line round the walls… (a band to pull out or push in)", lambda: self.run_command("around"))
        m.addAction("Add Khubaib (a 1.77 m person, for scale)", lambda: self.add_khubaib())
        m.addAction("Designs… (ready buildings, stairs, doors, windows, balconies, roofs, walls, trees)",
                    lambda: self.open_designs())
        self.khubaib_greets_act = m.addAction("Khubaib says hi in new designs")
        self.khubaib_greets_act.setCheckable(True)
        self.khubaib_greets_act.setChecked(greets_new_designs())
        self.khubaib_greets_act.toggled.connect(self.toggle_khubaib_greeting)
        m.addSeparator()
        m.addAction("Command line (type HELP for the list)", lambda: self.focus_command_line(),
                    QtGui.QKeySequence("Ctrl+Space"))
        m.addAction("List the commands", lambda: self.run_command("help"))
        m = mb.addMenu("&View")
        m.addAction("Present to a customer (F5)", self.enter_present)
        m.addAction("Plan (top) view", lambda: self._set_view_kind(self.main_view, "Top"), "V")
        views = m.addMenu("Split view")
        vg = QtGui.QActionGroup(self)
        for n, label in ((1, "One view"), (2, "Two views side by side"), (3, "Three views side by side")):
            act = QtGui.QAction(label, self, checkable=True, shortcut=QtGui.QKeySequence(f"Ctrl+{n}"))
            act.triggered.connect(lambda _=False, n=n: self.choose_layout(n))
            vg.addAction(act)
            views.addAction(act)
            self.view_count_actions[n] = act
        self.view_count_actions[1].setChecked(True)
        m.addAction("Theme studio… (colours, glass, corners, font, Christmas)", self.open_theme_studio)
        self.frame_meter_act = QtGui.QAction("Frame rate (FPS meter)", self, checkable=True,
                                             toolTip="Frames per second and the time each frame of the 3D view takes")
        self.frame_meter_act.toggled.connect(lambda on: self.frame_meter.set_on(on))
        m.addAction(self.frame_meter_act)
        bar_menu = m.addMenu("Tool bar")  # or drag the tool bar's grip; right-click it for the same four edges
        for _text, key in RailBar.PLACES:
            act = bar_menu.addAction(f"Tool bar on the {key}", lambda k=key: self.place_rail(k))
            act.setToolTip(f"Put the drawing tools on the {key} edge of the window")
        bar_menu.addSeparator()
        self.customize_toolbar_act = QtGui.QAction(
            "Customize icons && size…",
            self,
            toolTip="Adjust icon size (px) and arrange or show/hide tools and panel icons",
        )
        self.customize_toolbar_act.setProperty("tablerIcon", "adjustments")
        self.customize_toolbar_act.triggered.connect(lambda _=False: self.open_toolbar_customizer("rail"))
        bar_menu.addAction(self.customize_toolbar_act)
        tray_menu = m.addMenu("Panel icons")  # or drag their grip; right-click them for the same four edges
        for _text, key in RailBar.PLACES:
            act = tray_menu.addAction(f"Panel icons on the {key}", lambda k=key: self.place_tray(k))
            act.setToolTip(f"Put the panel icons (Scene, Entity info, Designs…) on the {key} edge of the window")
        tray_menu.addSeparator()
        tray_cust_act = tray_menu.addAction(
            "Customize panel icons && size…",
            lambda _=False: self.open_toolbar_customizer("tray"),
        )
        tray_cust_act.setToolTip("Adjust icon size (px) and arrange or show/hide panel icons")
        panels = m.addMenu("Panels")
        self.scene_side_actions, self.workflow_side_actions = {}, {}
        for dock, title, acts, in_menu in ((self.scene_dock, "Scene tree", self.scene_side_actions, True),
                                           (self.dock, "Workflow panel", self.workflow_side_actions, False)):
            g = QtGui.QActionGroup(self)
            for side in ("left", "right"):
                act = QtGui.QAction(f"{title} on the {side}", self, checkable=True)
                act.triggered.connect(lambda _=False, d=dock, s=side: self.set_panel_side(d, s))
                g.addAction(act)
                if in_menu:
                    panels.addAction(act)
                acts[side] = act
            if in_menu:
                panels.addSeparator()
        panels.addAction("Swap left and right", self.swap_panels)
        panels.addSeparator()
        # fold the right-side Scene/Stickers panel away to give the 3D view the room (button before Undo in the top bar)
        self.side_panel_actions = {}
        for side, key, in_menu in (("left", "Ctrl+B", False), ("right", "Ctrl+Alt+B", True)):
            act = QtGui.QAction(f"Show the {side} panels", self, checkable=True, checked=in_menu,
                                shortcut=QtGui.QKeySequence(key) if in_menu else QtGui.QKeySequence(),
                                toolTip=f"Show or hide the {side} panels: more room for the 3D view ({key})")
            act.triggered.connect(
                lambda _=False, s=side: self.toggle_side_panels(self.scene_dock.side if s == "right" else s)
            )
            if in_menu:
                self.addAction(act)
                panels.addAction(act)
            self.side_panel_actions[side] = act
        panels.addSeparator()
        panels.addAction(self.scene_dock.toggleViewAction())
        m.addAction("Toggle points", lambda: self.show_points.toggle(), "Shift+P")  # P is Push/Pull
        m.addAction("Toggle edges", lambda: self.show_outlines.toggle(), "Shift+O")  # O is Orbit
        self.show_ground = QtGui.QAction("Ground and grid", self, checkable=True, checked=False)
        self.show_ground.toggled.connect(lambda *_: self.render_ground())
        m.addAction(self.show_ground)
        self.show_axes_act = QtGui.QAction("Axes", self, checkable=True, checked=True,
                                           toolTip="The red, green and blue axis lines through the origin")
        self.show_axes_act.toggled.connect(lambda *_: self.render_ground())
        m.addAction(self.show_axes_act)
        theme_menu = m.addMenu("Theme")
        group = QtGui.QActionGroup(self)
        group.setExclusive(True)
        self.theme_actions = {}
        for key, label, tip in (("light", "Light", "Light panels over soft colour"),
                                ("dark", "Dark", "Dark panels, easier on the eyes at night"),
                                ("contrast", "High contrast",
                                 "Black and white with a yellow accent, bold text and thick borders: the easiest "
                                 "to read")):
            act = QtGui.QAction(label, self, checkable=True, checked=self.theme_name == key, toolTip=tip)
            act.triggered.connect(lambda _=False, k=key: self.set_theme(k))
            group.addAction(act)
            theme_menu.addAction(act)
            self.theme_actions[key] = act
        self.motion_act = QtGui.QAction("Animations", self, checkable=True, checked=motion.enabled(),
                                        toolTip="Smooth glides and fades (off: everything changes at once)")
        self.motion_act.toggled.connect(motion.set_enabled)
        self.motion_act.toggled.connect(lambda *_: self._pet_sync())
        m.addAction(self.motion_act)
        self.sounds_act = QtGui.QAction("Sounds", self, checkable=True, checked=self.sounds.enabled,
                                        toolTip="A soft tick when the cursor snaps to a point, a chime when a long "
                                                "job finishes, a low tone on an error")
        self.sounds_act.toggled.connect(self.sounds.set_enabled)
        m.addAction(self.sounds_act)
        self._build_graphics_menu(m)
        m.addAction("Clear measurements", self.clear_measurements)
        m = mb.addMenu("&Community")  # presets other users shared (ui/communitytools.py)
        m.addAction("Browse shared presets (Designs › Community)", lambda: self.open_community())
        m.addAction("Share to the community… (the selection)", lambda: self.share_selection())
        m.addAction("My shared presets…", lambda: self.show_my_shared())
        m.addSeparator()
        m.addAction("Import preset file…", lambda: self.import_preset_dialog())
        m.addAction("Export preset file…", lambda: self.export_preset_dialog())
        m = mb.addMenu("&Help")
        self.user_manual_act = m.addAction(
            "User Manual && Shortcuts…",
            lambda *_: self.show_guide("manual"),
            QtGui.QKeySequence.HelpContents,
        )
        self.user_manual_act.setToolTip(
            "Searchable offline User Manual, SketchUp roof sculpting guide, and Keyboard Shortcuts (F1)"
        )
        self.shortcuts_act = m.addAction(
            "Keyboard Shortcuts…",
            lambda *_: self.open_keyboard_shortcuts(),
            QtGui.QKeySequence("Ctrl+/"),
        )
        self.shortcuts_act.setToolTip(
            "Keyboard shortcuts, mouse navigation, and CAD Command Bar reference (Ctrl+/)"
        )
        self.welcome_tour_act = m.addAction("Welcome tour…", lambda: welcome_tour.open_tour(self))
        self.welcome_tour_act.setToolTip("Khubaib shows you the basics, step by step (new users see it once at their first start)")
        self.feedback_act = m.addAction("Send feedback…", lambda: feedback_dialog.open_feedback(self))  # ui/feedback_dialog.py
        self.feedback_act.setToolTip("Tell the PostTerra team about a problem, an idea, or what you like or don't like")
        updatechip.add_help_items(self, m)  # Check for updates, Get updates automatically (ui/updatechip.py)
        search = m.addAction("Search commands…", lambda: self.focus_find_box())  # the top bar's "Find a tool…"
        search.setShortcuts([QtGui.QKeySequence("Ctrl+K"), QtGui.QKeySequence("Shift+S")])  # Shift+S: SketchUp's
        from .ui import about_dialog  # Help › About: the version and the open-source parts (ui/about_dialog.py)
        self.about_act = m.addAction("About SketchMapper…", lambda: about_dialog.open_about(self))
        th.round_menu(self.main_menu)  # rounded glass corners, should the plain menu ever be shown
        self.menuBar().hide()  # the ☰ button in the top bar opens a panel drawn from this menu (ui/menupanel.py)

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
        """Tool and step hints go to the status chip in the 3D view (other messages stay in the status bar)."""
        text = STEP_HINTS.get(key_or_text, key_or_text)
        self._last_hint = text
        self.set_status_chip(text)

    def set_status_chip(self, text):
        self._chip_text = text or ""  # the glass chip shows it as it is
        # the 3D view's fonts only have Latin-1 letters
        text = (text or "").replace("→", ">").replace("…", "...").replace("–", "-").replace("—", "-")
        self._chip_raw = text.encode("latin-1", "replace").decode("latin-1")
        if self._wrap_chip():
            self.plotter.render()

    def _wrap_chip(self, *_):
        """Fit the chip's text to the 3D view's width (re-checked before every frame, as views change size)."""
        if not getattr(self, "_chip_queued", False):  # the glass chip follows once this frame is drawn
            self._chip_queued = True
            QtCore.QTimer.singleShot(0, self, self._place_view_chip)
        if self.is_presenting:  # Present shows only the design
            if self.status_chip.GetVisibility():
                self.status_chip.SetVisibility(False)
                return True
            return False
        text = getattr(self, "_chip_raw", "")
        width = self.plotter.renderer.GetSize()[0]
        chars = max(24, int((width - 40) / 7.5)) if width > 0 else 120
        lines = textwrap.wrap(text, chars) if text else []
        shown = "\n".join(f"  {ln}  " for ln in lines)
        if self.status_chip.GetInput() == shown:
            return False
        self.status_chip.SetInput(shown)
        self.status_chip.SetVisibility(bool(lines))
        return True

    def _place_view_chip(self):
        """Keep the glass hint chip in the 3D view's lower-left corner (the middle view of three), saying what the
        status chip says; hidden in Present. Runs just after a frame is drawn."""
        self._chip_queued = False
        chip = getattr(self, "view_chip", None)
        if chip is None:
            return
        if self.is_presenting:
            if chip.isVisible():
                chip.show_text("")
            return
        g = self.plotter.interactor.geometry()
        vp = self.main_view.renderer.GetViewport()
        left, right = g.left() + round(vp[0] * g.width()), g.left() + round(vp[2] * g.width())
        free = self.free_view_rect()  # clear of the glass cards over the view
        left, right = max(left, free.left()), min(right, free.left() + free.width())
        area = QtCore.QRect(left, g.top(), max(1, right - left), g.height())
        axes = round(0.14 * g.width()) + 4 if right >= free.left() + free.width() - 1 else 4
        chip.set_area(area, reserve_right=axes)  # the axes in the lower-right corner of the free part
        chip.show_text(getattr(self, "_chip_text", ""))
        self._place_cut_chips()  # the Cut tool's shape chips, at the top of the free part of the view
        self._place_roof_chips()  # the Roof tool's type chips and value bar (ui/rooftools.py)
        self._place_rect_chips()  # Rectangle | Any angle | Turn axes (ui/rectaxes.py)
        self._place_freemove_bar()  # Free 3D Move & Tilt floating glass bar (ui/freemove_tools.py)
        if not chip.isVisible():
            return
        # a chip that just appeared or grew past the glass read behind it needs one more frame to read it again
        slot, covered = QtCore.QRectF(chip.slot()), self.glass.covered(chip)
        stale = covered is None or not covered.adjusted(-1, -1, 1, 1).contains(slot)
        if stale and getattr(self, "_chip_read_for", None) != slot:
            self._chip_read_for = slot
            self.plotter.render()

    def _style_chip(self):
        vs, pal = self.view_style, th.palette(self.theme_name)
        tp = self.status_chip.GetTextProperty()
        tp.SetFontSize(13)
        tp.SetColor(*QtGui.QColor(vs.label_text).getRgbF()[:3])
        tp.SetBackgroundColor(*QtGui.QColor(vs.label_bg).getRgbF()[:3])
        tp.SetBackgroundOpacity(0.72)
        tp.SetFrame(False)
        tp.SetFrameColor(*QtGui.QColor(pal["line"]).getRgbF()[:3])
        tp.SetFrameWidth(1)

    def _selection_chip_text(self):
        """What the status chip says about the selected sticker or buildings (None when nothing is selected)."""
        st = self.current_sticker()
        if st is not None:
            where = ""
            b = self.project.building(st.building_id) if st.building_id is not None else None
            if b is not None:
                walls = building_walls(b.polygon)
                k = sticker_wall(walls, st.center, st.normal)
                where = " on the roof" if k == ON_ROOF else (f" on the {walls[k].name.lower()}" if k is not None else "")
            tip = "drag corners to resize" if self.click_mode == "select" else "Select tool (Space) to resize or turn"
            return f"{st.name}{where} · {st.width:.1f} × {st.height:.1f} m · {tip}"
        blds = [b for b in self.project.buildings if b.id in set(self._selected_building_ids())]
        if len(blds) == 1:
            b = blds[0]
            return (f"{b.name or f'Building #{b.id}'} · {b.area:,.0f} m² · {b.height:.1f} m high · "
                    f"{len(building_walls(b.polygon))} walls")
        if blds:
            return f"{len(blds)} buildings · {sum(b.area for b in blds):,.0f} m²"
        return self._label_chip_text()  # a picked guide, measurement or label (ui/labelpick.py)

    def _refresh_wall_bar(self):
        """List the walls of the selected building (or of the selected sticker's building) under the views."""
        prj = self.project
        if not prj.buildings or self.is_presenting:
            self._wall_bar_bid = self._wall_bar_key = None
            self.wall_bar.hide()
            return
        st = self.current_sticker()
        ids = self._selected_building_ids()
        bid = st.building_id if st is not None and st.building_id is not None else (ids[0] if len(ids) == 1 else None)
        b = prj.building(bid) if bid is not None else None
        self._wall_bar_bid = None if b is None else b.id
        if b is None:
            key = ("tip",)
            if key != self._wall_bar_key:
                self.wall_bar.show_tip("Select a building to see its walls.")
        else:
            walls = building_walls(b.polygon)
            counts = wall_counts(walls, [s for s in prj.stickers if s.building_id == b.id])
            sel = self.selected_wall[1] if self.selected_wall is not None and self.selected_wall[0] == b.id else None
            name = b.name or f"Building #{b.id}"
            key = (b.id, name, tuple(w.name for w in walls), tuple(sorted(counts.items())), sel)
            if key != self._wall_bar_key:
                self.wall_bar.show_building(name, walls, counts, sel)
        self._wall_bar_key = key
        self.wall_bar.show()

    def focus_wall(self, bid, index):
        """Turn the main 3D view to face a wall from outside (or look down on the roof) and flash its outline.
        The current tool stays as it is."""
        b = self.project.building(bid)
        if b is None:
            return
        walls = building_walls(b.polygon)
        h = max(float(b.roof_z - b.base_z), 0.5)
        mv = self.main_view
        cam = mv.renderer.GetActiveCamera()
        if mv.kind != "3D":  # facing a wall is a 3D look
            mv.kind = "3D"
            cam.SetParallelProjection(False)
            self._build_view_bar()
        if not 0 <= index < len(walls):
            index = ON_ROOF
            c = b.polygon.centroid
            x0, y0, x1, y1 = b.polygon.bounds
            size = max(x1 - x0, y1 - y0, h)
            focal = np.array([c.x, c.y, b.roof_z])
            cam.SetFocalPoint(*focal)
            cam.SetPosition(*(focal + np.array([0.0, -0.01 * size, 2.2 * size])))
            cam.SetViewUp(0, 1, 0)
            flash = [np.column_stack([np.asarray(r.coords)[:, :2], np.full(len(r.coords), b.roof_z + 0.05)])
                     for r in [b.polygon.exterior, *b.polygon.interiors]]
        elif walls[index].courtyard:  # its edges face every way: look down into the courtyard instead
            w = walls[index]
            hole = max((Polygon(r) for r in b.polygon.interiors), key=lambda p: p.area)
            c = hole.centroid if hole.contains(hole.centroid) else hole.representative_point()
            x0, y0, x1, y1 = hole.bounds
            size = max(x1 - x0, y1 - y0, h)
            focal = np.array([c.x, c.y, b.base_z])
            cam.SetFocalPoint(*focal)
            cam.SetPosition(*(focal + np.array([0.0, -0.01 * size, h + 1.5 * size])))
            cam.SetViewUp(0, 1, 0)
            flash = [np.array([[*s0, z], [*s1, z]]) for s0, s1 in w.segments
                     for z in (b.base_z + 0.05, b.roof_z + 0.05)]
        else:
            w = walls[index]
            a, e = max(w.segments, key=lambda sg: float(np.hypot(*(sg[1] - sg[0]))))
            d = e - a
            n = np.array([d[1], -d[0]]) / (np.hypot(*d) or 1.0)
            mid = (a + e) / 2
            focal = np.array([mid[0], mid[1], b.base_z + h / 2])
            dist = max(w.length, h) * 1.6
            cam.SetFocalPoint(*focal)
            cam.SetPosition(*(focal + np.array([n[0] * dist, n[1] * dist, 0.25 * h])))
            cam.SetViewUp(0, 0, 1)
            flash = [np.array([[*s0, z], [*s1, z]]) for s0, s1 in w.segments
                     for z in (b.base_z + 0.05, b.roof_z + 0.05)]
        mv.renderer.ResetCameraClippingRange()
        self.plotter.add_mesh(lines_mesh(flash), color=th.palette(self.theme_name)["accent"], line_width=6,
                              pickable=False, name="wallflash", reset_camera=False, lighting=False)
        self._flash_timer.start()
        self.selected_wall = (b.id, index)
        self.wall_bar.set_selected(index)
        self._wall_bar_key = None
        self.render_plan()
        self.plotter.render()

    def _end_wall_flash(self):
        self.plotter.remove_actor("wallflash", render=False)
        self.plotter.render()

    def _refresh_chip(self):
        text = self._selection_chip_text()
        self.set_status_chip(text if text is not None else getattr(self, "_last_hint", ""))

    def _busy(self, on, label=""):
        on = bool(on)
        self.dock.setEnabled(not on)
        self.top_bar_holder.setEnabled(not on)
        self.rail_bar.setEnabled(not on)
        self.progress.setVisible(on)
        if on:
            QtWidgets.QApplication.setOverrideCursor(Qt.WaitCursor)
            self.statusBar().showMessage(label)
            self._busy_label = label
            if not getattr(self, "_pet_busy_active", False):
                self._pet_busy_active = True
                self._pet_react("busy_start")
        else:
            QtWidgets.QApplication.restoreOverrideCursor()
            if self.statusBar().currentMessage() == getattr(self, "_busy_label", None):
                self.statusBar().clearMessage()  # "Importing…" must not stay once the work is over
            if getattr(self, "_pet_busy_active", False) and not getattr(self, "_tasks", ()):
                self._pet_busy_active = False
                self._pet_react("busy_done")

    def _tidy_soon(self):
        """Free what a long job left behind. Python's own full collection goes by the number of objects, not by their
        size: a file reader's hundreds of MB, in a few objects that hold each other, could wait for it for hours."""
        QtCore.QTimer.singleShot(0, self, gc.collect)

    def run_task(self, label, fn, on_done):
        if self.synchronous:
            on_done(fn())
            self._tidy_soon()
            return
        self._busy(True, label)
        task = _Task(fn)
        self._tasks.append(task)
        started = time.monotonic()

        def finish(result):
            self._tasks.remove(task)
            self._busy(False)
            if time.monotonic() - started > 1.0:  # a long job: a chime says it is done
                self.sounds.play("chime")
            try:
                on_done(result)
            except Exception as e:
                self.error(str(e), traceback.format_exc())
            finally:
                self._tidy_soon()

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
        feedback_dialog.remember_error(msg, details)  # Send feedback… can add it (only if the user ticks it)
        self.sounds.play("error")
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
        if hasattr(self, "wall_bar"):
            self._refresh_wall_bar()
        self.pc_group.setEnabled(prj.is_point_cloud)
        self.mesh_group.setEnabled(prj.is_mesh)
        self.extract_btn.setEnabled(prj.data is not None)
        self.auto_btn.setEnabled(prj.is_point_cloud)
        self.build_btn.setEnabled(bool(prj.buildings))
        self.unbuild_btn.setEnabled(prj.building_mesh is not None)
        if hasattr(self, "find_outlines_act"):  # the same three in ☰ Tools
            self.find_outlines_act.setEnabled(self.extract_btn.isEnabled())
            self.build_blocks_act.setEnabled(prj.data is not None and self.build_btn.isEnabled())
            self.remove_blocks_act.setEnabled(prj.data is not None and self.unbuild_btn.isEnabled())
        self.refresh_steps()

    # ------------------------------------------------------------------ data
    def _ask_open_path(self, title):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, title, "", OPEN_FILTER)
        return path

    def open_dropped(self, path) -> None:
        """A file dropped on PostTerra's icon or window, or handed over by a second start: a small 3D model (a 3D
        Warehouse download) goes on the mouse in the open design and is kept under Downloaded; anything else opens
        as before (warehouse.goes_on_mouse decides). A project or a scan starts a new design: work that isn't saved
        gets the closing question first."""
        if wh.goes_on_mouse(path):
            if self.is_presenting:  # placing waits for Design (warehousetools.start_warehouse_placing)
                self.leave_present()
            self.bring_in_warehouse_file(path)
        elif Path(path).suffix.lower() not in (*PROJECT_EXTS, *SCAN_EXTS) or self._may_close(Path(path).name):
            self.open_data(str(path))

    def come_forward(self) -> None:
        """Up from the taskbar (keeping maximised) and to the front, for files handed over by a second start."""
        self.setWindowState((self.windowState() & ~Qt.WindowMinimized) | Qt.WindowActive)
        self.raise_()
        self.activateWindow()

    def take_handed_over(self, paths: list[str]) -> None:
        """Files a second start handed over (handoff.Listener): to the front, then each one in order."""
        self.come_forward()
        self.open_many(paths, self.open_dropped)

    def _ask_open_paths(self, title, file_filter) -> list[str]:
        """The files picked in an Open / Import window: one, several (Ctrl+click, Shift+click) or all (Ctrl+A)."""
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(self, title, "", file_filter)
        return [str(p) for p in paths]

    def open_many(self, paths, open_one=None) -> None:
        """Several files at once (picked together in an Open / Import window, dropped together, or handed over):
        each goes to *open_one* (default open_data) in turn, and the next waits until the one before is done (its
        reading, its windows, a model on the mouse being placed), so they never change the design at the same
        time. A project or a scan starts a new design, so only the first of those opens (first of all)."""
        open_one = open_one or self.open_data
        new_design = (*PROJECT_EXTS, *SCAN_EXTS)
        paths = [str(p) for p in paths]
        starts = [p for p in paths if Path(p).suffix.lower() in new_design]
        if len(starts) > 1:
            self.cmd_bar.log(f"Only {Path(starts[0]).name} opens: each project or scan starts a new design "
                             f"({', '.join(Path(p).name for p in starts[1:])} not opened)")
        paths = starts[:1] + [p for p in paths if p not in starts]
        if self.synchronous:
            for p in paths:
                open_one(p)
            return
        queue = self.__dict__.setdefault("_open_queue", [])
        queue.extend((open_one, p) for p in paths)
        timer = self.__dict__.get("_open_timer")
        if timer is None:
            timer = self._open_timer = QtCore.QTimer(self, interval=120)
            timer.timeout.connect(self._open_next)
        if not timer.isActive():
            timer.start()
            self._open_next()

    def _busy_opening(self) -> bool:
        """True while a file is still being read or asked about, so the next one of open_many waits."""
        placing = ((getattr(self, "click_mode", None) == "warehouse" and getattr(self, "_wh_place", None) is not None)
                   or getattr(self, "_photo_place", None) is not None)
        return bool(self._tasks or getattr(self, "_importing", False) or placing  # Esc or another tool: done
                    or QtWidgets.QApplication.activeModalWidget() is not None)

    def _open_next(self):
        queue = self.__dict__.get("_open_queue", [])
        if not queue:
            self._open_timer.stop()
            return
        if self._busy_opening():
            return
        open_one, p = queue.pop(0)
        if queue:
            self.statusBar().showMessage(f"Opening {Path(p).name} ({len(queue)} more after it)…")
        self._guard(open_one, p)

    def listen_for_handoff(self) -> bool:
        """Take the files of later starts (dropped on PostTerra's icon) here instead of a second copy starting."""
        self._handoff = handoff.Listener(handoff.server_name(), self.take_handed_over, self)
        return self._handoff.start()

    def open_data(self, path=None):
        if self.is_presenting:
            self.leave_present()
        if path is None:
            return self.open_project()
        ext = Path(path).suffix.lower()
        if is_gdb_path(path):  # an Esri File Geodatabase: the .gdb folder, a file in it, or a zip of it
            return self.import_gdb_dialog(path)
        if ext in PROJECT_EXTS:
            return self.open_project(path)
        if ext in SCAN_EXTS:
            return self.open_scan(path)
        if ext in MODEL_EXTS:
            return self.import_model_dialog(path)
        if ext in DRAWING_EXTS:
            return self.import_dxf_dialog(path)
        if ext in EARTH_EXTS:
            return self.import_kmz_dialog(path)
        if ext in SLPK_EXTS:
            return self.import_geo_file(path)
        if ext in SKYLINE_EXTS:
            return self.import_3dml_file(path)
        if ext in PRESET_EXTS:
            return self.import_preset_file(path)
        if ext in GEOTIFF_EXTS:  # a map (GeoTIFF orthophoto): on the ground where it says, else interactive placement
            return self.add_photo_ground_dialog(path, interactive=not getattr(self, "synchronous", False))
        return self.error(f"{APP_NAME} can't open {Path(path).name}. It opens projects (.ptsm), scans "
                          f"({', '.join(e[1:].upper() for e in sorted(SCAN_EXTS))}), AutoCAD drawings (DXF, DWG), "
                          "Google Earth files (KMZ, KML), File Geodatabases (GDB), ArcGIS scene layer packages (SLPK), "
                          "Skyline 3DML, GeoTIFF maps (TIF), community presets (.ptpreset) "
                          f"and 3D models ({', '.join(e[1:].upper() for e in sorted(MODEL_EXTS))}).")

    def open_scan(self, path=None):
        """Open a scan as the design's base: a point cloud, a CloudCompare / Cloud Mapper .bin, or a mesh to find
        building outlines in. It starts a new design (Import 3D model adds to the current one instead)."""
        if self.is_presenting:
            self.leave_present()
        if path is None:
            path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open a scan", "", SCAN_FILTER)
            if not path or not self._may_close(Path(path).name):
                return
        self.cancel_command(quiet=True)
        up = {0: "auto", 1: "z", 2: "y"}[self.up_axis.currentIndex()]
        layout = self.bin_layout.currentData()
        self.run_task(f"Loading {Path(path).name}…", lambda: load_file(path, up_axis=up, bin_layout=layout),
                      lambda data: self._data_loaded(data, path, up, layout))

    def _data_loaded(self, data, path, up, layout):
        prj = self.project
        prj.set_data(data, path, up, layout)
        if hasattr(self, "_infer_reset"):
            self._infer_reset(render=False)
        self.selected_models, self.hidden_models = set(), set()
        self._refresh_layers()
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
        """The "This design" card on the Start page (and where the design is, on the Export page)."""
        prj = self.project
        self._refresh_location_label()
        models = getattr(prj, "models", [])
        if not prj.buildings and not models and prj.data is None:
            self.info.setText("<b>Empty scene</b><br>Draw buildings with Rectangle or Polygon, open a scan, or "
                              "import a 3D model.")
            return
        lines = [f"<b>{html.escape(prj.display_title)}</b>"]
        if prj.data is not None:
            lines += [html.escape(s) for s in self._scan_lines()]
        lines.append(f"{len(prj.buildings)} building(s) · {len(models)} model(s) · {len(prj.stickers)} sticker(s)")
        if models:
            lines.append(f"{sum(len(p.faces) for m in models for p in m.parts):,} triangles in the models")
        layers = getattr(prj, "layers", [])
        if len(layers) > 1:
            lines.append(f"{len(layers)} layers · current: {html.escape(prj.current_layer)}")
        self.info.setText("<br>".join(lines))

    def _scan_lines(self) -> list:
        """What the open scan is: kind, size, points or triangles (plain text, one line each)."""
        d = self.project.data
        if isinstance(d, OutlineFile):
            pts = np.vstack([p.points for p in d.lines]) if d.lines else np.zeros((0, 3))
            out = [f"Saved outlines ({d.layout or 'not recognised'}) · {len(d.lines)} lines → "
                   f"{len(d.buildings)} building block(s)"]
            if d.cloud is not None:
                out.append(f"Scan: {len(d.cloud.points):,} points")
            if d.mesh is not None:
                out.append(f"Mesh: {sum(len(p.faces) for p in d.mesh.parts):,} triangles")
        elif isinstance(d, PointCloud):
            pts = d.points
            out = [f"Point cloud · {len(pts):,} points",
                   "Classified" if d.classification is not None else "No classes",
                   "Colours: yes" if d.colors is not None else "Colours: no"]
        else:
            pts, faces = d.combined()
            out = [f"Mesh scan · {len(faces):,} triangles · {len(d.parts)} part(s)"]
        ext = pts.max(0) - pts.min(0) if len(pts) else np.zeros(3)
        out.insert(0, f"Scan: {Path(self.project.source).name}")
        out.append(f"Size: {ext[0]:.1f} × {ext[1]:.1f} × {ext[2]:.1f} m")
        if np.any(d.offset):
            out.append(f"Recentred by ({d.offset[0]:,.0f}, {d.offset[1]:,.0f}); exports can restore it")
        return out

    def generate_demo(self):
        """Open the demo LiDAR scan (written to the app's data folder the first time)."""
        folder = store.app_data_dir() / "samples" / "demo_scan"
        if not (folder / "demo.las").exists():
            self._guard(demo_data.write_demo_files, folder)
        if (folder / "demo.las").exists():
            self.open_scan(str(folder / "demo.las"))

    # ------------------------------------------------------------------ rendering
    def _stop_nav_motion(self):
        """Stop any camera glide or smooth wheel zoom timers before a mode switch, layout change or close."""
        if getattr(self, "_nav_anim", None) is not None:
            self._nav_anim.cancel()
        if getattr(self, "_wheel_smooth", None) is not None:
            self._wheel_smooth.stop()

    def _cancel_active_drag(self):
        """Tear down any active GPU or regular drag cleanly and refresh deferred scene visuals."""
        if isinstance(getattr(self, "_drag", None), dict) and self._drag.get("room"):
            self._drag_pacer.cancel()
            return  # the Room tool puts its own pull back (ui/roomtool._room_mode_changed): it needs the drag
        if getattr(self, "_active_gpu_drag", None) is not None or getattr(self, "_drag", None) is not None:
            had_gpu = getattr(self, "_active_gpu_drag", None) is not None
            drag = self._drag
            drag_kind = drag.get("kind") if isinstance(drag, dict) else None
            self._drag_proxy_cleanup()
            if self._drag is not None:
                self._drag = None
                self._press_pos = None
                self._clear_lock_line()
                if hasattr(self, "_level_end"):
                    self._level_end()  # the level snap's dotted line and dot (ui/level_snap_tools.py)
            if hasattr(self, "_infer_clear"):
                self._infer_lock = None
                self._infer_result = None
                self._infer_clear(render=False)
            if self._er_drag_dropped(drag) or self._dragged_back(drag):  # put back (ui/erase_edges.py, click_drags.py)
                return
            if had_gpu or drag_kind in ("move", "rotate", "scale", "wall", "roof", "curve"):
                self._after_model_change()
        elif hasattr(self, "_hover_pacer"):
            self._hover_pacer.cancel()

    def _drag_proxy_cleanup(self):
        """Restore any GPU drag proxy transforms/actors and clear pending input-pacer callbacks."""
        if hasattr(self, "_drag_pacer"):
            self._drag_pacer.cancel()
        if hasattr(self, "_hover_pacer"):
            self._hover_pacer.cancel()
        d = getattr(self, "_drag", None)
        if isinstance(d, dict):
            band = d.pop("band", None)
            if band is not None:
                band.hide()
                band.deleteLater()
        sess = d.pop("_gpu_session", None) if isinstance(d, dict) else None
        if sess is None:
            sess = getattr(self, "_active_gpu_drag", None)
        self._active_gpu_drag = None
        if sess is not None:
            sess.cleanup()
        self._drag_hidden_bids = set()

    def _let_the_old_file_go(self):
        """What was made from the design that was open and is kept for speed: a big file's copies would stay in memory
        after it is closed."""
        self.lod.forget("points")
        if self.project.points_data is None:
            self.lod.drop_copies()
        self._scantool_follow()  # (it remembers which scan its box and checks are of)
        self._scantool_drop_pickers()
        self._edge_cache.clear()  # (and the next file's models have the same numbers)
        present_explore.forget_colliders()
        drawings = sys.modules.get("postterra_sketchmapper.sheets.scene")  # not loaded only to empty it
        if drawings is not None:
            drawings.forget()
        self._rl_sun_forget()
        if getattr(self, "_view_shade", None) is not None:
            self._view_shade.forget_gone()
        self._let_old_windows_go()

    def _let_old_windows_go(self):
        """Windows that are kept for the next time hold the design they were opened for."""
        def there(name):
            w = getattr(self, name, None)
            return w if w is not None and shiboken6.isValid(w) else None

        def drop(name):
            getattr(self, name).deleteLater()  # (not closed first: that would do things to the design of now)
            setattr(self, name, None)

        sheets, bom = there("_sheets_window"), there("_bom_dialog")
        stages, studio = there("_stages_dialog"), there("_tiff_studio_dlg")
        if sheets is not None and sheets.prj is not self.project and not sheets.isVisible():
            drop("_sheets_window")  # (one that shows loads the new design itself)
        if bom is not None and bom.project is not self.project:
            bom.set_project(self.project)
            if bom.isVisible():
                bom.refresh_project_takeoff()
        if stages is not None and stages.project is not self.project:
            drop("_stages_dialog")  # it would go on showing and changing the old design
        if studio is not None and not studio.isVisible() and studio.of_a_closed_design(self.project):
            drop("_tiff_studio_dlg")

    def _clear_scene(self):
        self._stop_nav_motion()
        self._drag_proxy_cleanup()
        if hasattr(self, "stop_escalator_animations"):
            self.stop_escalator_animations()
        ren = self.plotter.renderer
        removed = False
        if hasattr(self, "_infer_clear"):
            self._infer_lock = None
            self._infer_result = None
            self._infer_clear(render=False)
        for a in [self.points_actor, self.outline_actor, self.highlight_actor, *self.model_actors,
                  *self.sticker_actors.values()]:
            if a is not None:
                ren.RemoveActor(a)
                removed = True
        if getattr(self, "_shadow_actor", None) is not None:
            ren.RemoveActor(self._shadow_actor)
            self._shadow_actor = None
            removed = True
        for name in ("ground", "grid", "dims", "preview", "preview_active", "preview_label", "preview_guide",
                     "preview_refs", "preview_angle", "preview_angle_label", "shadows"):
            self.plotter.remove_actor(name, render=False)
        self._preview_alignment = None
        self._preview_kept = None
        self._preview_color = None
        self._preview_label_color = None
        self._preview_active_kept = None
        self._preview_active_color = None
        if removed:
            ren.update_bounds_axes()
            ren.Modified()
        self._clear_handles()
        self._clear_photo_grips()
        self.cancel_photo_place(quiet=True)
        self._photo_grip_last = None
        if hasattr(self, "_infer_reset"):
            self._infer_reset(render=False)
        self.points_actor = self.outline_actor = self.highlight_actor = None
        self._let_the_old_file_go()
        self.hidden_ids = set()
        self.hidden_roof_ids = set()
        self.model_actors = []
        self.model_objs = []
        self._model_meta = []
        self._model_textures = {}
        self._sticker_textures = {}
        self._shadow_cache_key = None
        if hasattr(self, "_outline_cache"):
            self._outline_cache.clear()
        if hasattr(self, "_edge_blocks"):
            self._edge_blocks.clear()
        if hasattr(self, "_plan_tri_cache"):
            self._plan_tri_cache.clear()
        self.sticker_actors = {}
        self._draw_pts, self._tape_start = [], None
        self._guide = None
        if getattr(self, "_axis_lock", None) is not None:
            self._axis_lock = None
        if hasattr(self, "_clear_lock_line"):
            self._clear_lock_line()
        self.drop_label_pick(render=False)
        self.selected_wall = None  # a wall of the old scene
        self._wall_bar_key = None
        self.render_measurements(render=False)  # the old scene's go; the project's own (none when new) stay
        self.render_guides(render=False)  # so do its guides (ui/sketchup_extras.py)

    def render_points(self):
        self.lod.forget("points")
        if self.points_actor is not None:
            self.plotter.remove_actor(self.points_actor, render=False)
            self.points_actor = None
        pc = self.project.points_data
        if pc is None:
            return
        step = max(1, int(np.ceil(len(pc.points) / min(MAX_DISPLAY_POINTS, graphics.current().max_points))))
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
        if cloud.n_points > LIGHT_POINTS:
            self.lod.register("points", self.points_actor, light_points)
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
        # the maps hidden with the Scene's tick boxes: a roof never takes its photo from one (map_texture_copy)
        self.project.view_hidden_models = frozenset(getattr(self, "hidden_models", ()) or ())
        # every piece is put in the view first and the view drawn once at the end: each add_mesh drew a whole frame
        # (and the glass read it back), so a big design's redraw (hide, undo, face style…) took seconds
        with one_redraw(self):
            self._render_model_now()

    def _render_model_now(self):
        self.batch.forget()  # the merged copy of the parts goes; the next camera drag makes it from the new ones
        # last time's actors by what they show: a surface that comes again unchanged keeps its actor. After an edit
        # most of a big design is the same, and making ~500 actors anew took a second on St Peter's.
        old = {}
        for a, (key, full, name, drawn) in zip(self.model_actors, getattr(self, "_model_meta", [])):
            if key is not None and a.GetMapper().GetInput() is full:  # not showing a Cut preview's copy
                old.setdefault(key, []).append((a, full, name, drawn))
        for name in getattr(self, "_faded_names", []):
            self.plotter.remove_actor(name, render=False)
        before = self.model_actors
        self.model_actors, self._model_meta, self._faded_names = [], [], []
        self._model_mids = []  # the model each actor shows (None: a building): ground photos' layers (ui/photo_layers.py)
        prj = self.project
        out_b, out_m = self.outside_context()  # outside the open group: faded, not clickable
        split = self._facecam_split()  # copies that always face the camera: actors of their own
        cam_b = set().union(*[b for _g, b, _m in split]) if split else set()
        cam_m = set().union(*[m for _g, _b, m in split]) if split else set()
        hid_b = set(self.hidden_ids) | out_b | set(getattr(self, "_drag_hidden_bids", ()))
        hid_m = set(self.hidden_models) | out_m
        hid_r = set(self.hidden_roof_ids)
        from . import khubaib as kb

        outfit = self._drawn_outfit = self._outfit()  # a festive theme dresses Khubaib in the view, never the design
        self.model_objs = kb.dressed(prj.model_objects(hidden=hid_b | cam_b, plain=self._before,
                                                       hidden_models=hid_m | cam_m,
                                                       hidden_roofs=hid_r), prj, outfit)
        owners = [None] * len(self.model_objs)
        if split or out_b or out_m:
            all_b, all_m = {b.id for b in prj.buildings}, {m.id for m in prj.models}
        for g, gb, gm in split:
            objs = kb.dressed(prj.model_objects(hidden=hid_b | (all_b - gb), plain=self._before,
                                                hidden_models=hid_m | (all_m - gm), scan=False,
                                                hidden_roofs=hid_r), prj, outfit)
            self.model_objs += objs
            owners += [g.id] * len(objs)
        self._facecam, self._facecam_angles = {}, {}
        cutouts = {m.id for m in prj.models if m.source.startswith("figure:")}  # Khubaib: flat colours, as drawn
        # surfaces that show the same picture (copies of a design, its timber or glass) share one texture
        textures, kept = {}, getattr(self, "_model_textures", {})
        shading = self._shading_kw()
        smooth = tuple(sorted(shading.items()))  # (smoothing changes the mesh itself; a face style only its look)
        shared = instancing.Instancer(self)  # copies drawn with one mapper (switch "speed")
        for i, o in enumerate(self.model_objs):
            textured = o.uv is not None and o.image is not None and self.face_style == "textured"
            if textured:
                tex = textures.get(id(o.image)) or kept.get(id(o.image))
                if tex is None or tex[0] is not o.image:
                    tex = (o.image, make_texture(o.image, True))
                textures[id(o.image)] = tex
                look = ("texture", id(tex[1]))  # (the old actor holds that texture: its id is not reused)
            else:
                look = ("colour", self._style_colour(o))
            cutout = getattr(o, "model_id", None) in cutouts
            pbr = getattr(o, "pbr", None)
            pbr_key = pbr.key_tuple() if pbr is not None else None
            drawn = (look, self.face_style, pbr_key)
            # copies that turn to face the camera always get actors of their own
            inst = o.instance if owners[i] is None else None
            key = None if owners[i] is not None else (
                piece_digest(o), cutout, smooth, None if inst is None else inst[1].tobytes())
            same = old.get(key) if key is not None else None
            if same:  # the same surface: one already drawn this way if there is one, else recoloured
                k = next((k for k in range(len(same) - 1, -1, -1) if same[k][3] == drawn), len(same) - 1)
                actor, full, name, was = same.pop(k)
                if was != drawn:  # another face style or PBR finish
                    actor.texture = tex[1] if textured else None
                    actor.prop.color = "white" if textured else look[1]
                    if not cutout:
                        if pbr is not None and self.face_style in ("textured", "shaded"):
                            apply_pbr_to_vtk_property(actor.GetProperty(), pbr)
                        else:
                            reset_vtk_property_default(actor.GetProperty())
                            actor.prop.color = "white" if textured else look[1]
                    self._style_actor(actor)
                if inst is not None:
                    shared.keep(o, actor, smooth)
                    full = actor.GetMapper().GetInput()
            else:
                name = f"model_{self._model_seq}"
                self._model_seq += 1
                actor = None if inst is None else shared.actor_for(
                    o, tex[1] if textured else None, look[1], smooth, name)
                made = actor is None
                if made:
                    mesh = (shared.local_mesh(o) if inst is not None
                            else poly_mesh(o.vertices, o.faces, o.uv if o.image is not None else None))
                # a name of its own: no need for pyvista to look it up among every actor in the view first (that
                # look-up made a redraw of hundreds of models take seconds)
                common = dict(name=name, reset_camera=False, ambient=0.25, diffuse=0.85,
                              remove_existing_actor=False, **shading)
                if made:
                    if textured:
                        actor = self.plotter.add_mesh(mesh, texture=tex[1], color="white", **common)
                    else:
                        actor = self.plotter.add_mesh(mesh, color=look[1], **common)
                    if inst is not None:
                        shared.first(o, actor, textured, smooth)
                if cutout:
                    prop = actor.GetProperty()
                    prop.SetAmbient(1.0), prop.SetDiffuse(0.0), prop.SetSpecular(0.0)
                elif pbr is not None and self.face_style in ("textured", "shaded"):
                    apply_pbr_to_vtk_property(actor.GetProperty(), pbr)
                self._style_actor(actor)
                full = actor.GetMapper().GetInput()
            if inst is None:  # (copies with one mapper are models: never drawn back)
                depth_order.place(actor, o.back)  # paint in front of a plain wall in the same place: no flicker
            self.model_actors.append(actor)
            self._model_meta.append((key, full, name, drawn))
            self._model_mids.append(o.model_id)
            if owners[i] is not None:
                self._facecam[_addr(actor)] = (actor, owners[i])
        kept_actors = {id(a) for a in self.model_actors}
        gone = [a for a in before if id(a) not in kept_actors]  # surfaces that are gone or changed
        if gone:  # VTK's own removal: pyvista's works out the view's bounds again after each one (0.13 s for 500)
            ren = self.plotter.renderer
            for a in gone:
                ren.RemoveActor(a)
            ren.update_bounds_axes()
            ren.Modified()
        fade_b, fade_m = self.faded_context() if hasattr(self, "faded_context") else (out_b, out_m)
        if fade_b or fade_m:
            faded = kb.dressed(prj.model_objects(hidden=set(self.hidden_ids) | (all_b - fade_b), plain=True,
                                                 hidden_models=set(self.hidden_models) | (all_m - fade_m), scan=False,
                                                 hidden_roofs=hid_r),
                               prj, outfit)
            for i, o in enumerate(faded):
                name = f"faded_{i}"
                actor = self.plotter.add_mesh(poly_mesh(o.vertices, o.faces), color=self._style_colour(o), name=name,
                                              reset_camera=False, pickable=False, ambient=0.3, diffuse=0.7)
                actor.GetProperty().SetOpacity(FADED_OPACITY)
                self._faded_names.append(name)
        self._model_textures = textures
        shared.done()
        send_pictures(self.plotter, [tex for k, (_img, tex) in textures.items()
                                     if k not in kept or kept[k][1] is not tex])
        self._turn_facecam()
        if hasattr(self, "sync_escalator_animations"):
            self.sync_escalator_animations()
        self.render_group_marks()
        self._sketch_after_render()
        if not getattr(self, "_in_fast_drag", False):
            self.render_measurements(render=False)  # after an undo: as the project has them (ui/labelpick.py)
            self.render_guides(render=False)  # the Measure tool's guides too (ui/sketchup_extras.py)
            self.render_survey(render=False)  # survey points and contours (ui/survey_tools.py)
            self.render_rooms(render=False)  # rooms and their labels (ui/roomtool.py)
            self.render_ground(render=False)
            self.render_shadows(render=False)
        if getattr(self, "compare", None) is not None and self.compare.active:  # the left side follows the edit
            self.compare.rebuild()
        self.plotter.render()
        if not getattr(self, "_in_fast_drag", False):
            self._tree_timer.start()
            self._cad_model_changed()
            self.map_follow()  # the satellite map under a design that has a Location, by itself

    def render_ground(self, render=True):
        """The axes, and with View > Ground and grid the ground plane + 5 m grid under the model (hidden while scan
        points are shown). Rebuilt only when its size, place or colours change: most edits leave it as it is."""
        prj = self.project
        points_visible = self.points_actor is not None and self.show_points.isChecked()
        self._render_draw_axes()  # red, green and blue lines through the axes' origin (ui/scene_axes.py)
        # a customer's view (Present) has a ground to stand on, whatever the drawing view shows
        shown = self.show_ground.isChecked() or self.is_presenting
        if points_visible:
            for name in ("ground", "grid", REACH_NAME):
                self.plotter.remove_actor(name, render=False)
            self._ground_key = None
            if render:
                self.plotter.render()
            return
        pts = [np.asarray(b.polygon.exterior.coords) for b in prj.buildings]
        if prj.is_mesh:
            pts.append(prj.data.combined()[0][:, :2])
        for m in getattr(prj, "models", []):
            lo, hi = m.bounds()
            pts.append(np.array([lo[:2], hi[:2]]))
        xy = np.vstack([p[:, :2] for p in pts]) if pts else np.zeros((1, 2))
        lo, hi = xy.min(axis=0), xy.max(axis=0)
        size = max(60.0, float((hi - lo).max()) * 2.5)
        cx, cy = (lo + hi) / 2
        step = 5.0
        cx, cy = round(cx / step) * step, round(cy / step) * step
        size = np.ceil(size / (2 * step)) * 2 * step
        z = prj.base_ground_z() - GROUND_UNDER  # right under the buildings' feet: no gap to see from low down
        vs = self.view_style
        mapped = self.map_on_ground()  # the map's photo lies on the ground: the grid's lines would show through it
        axes = getattr(prj, "axes", None)  # turned drawing axes turn the grid (ui/rectaxes.py)
        axes_key = None if not axes else (
            float(axes.get("angle", 0.0)),
            tuple(float(c) for c in axes.get("origin", (0.0, 0.0))),
            tuple(float(c) for c in axes.get("x_axis", ())),
            tuple(float(c) for c in axes.get("y_axis", ())),
            tuple(float(c) for c in axes.get("z_axis", ())),
        )
        key = (cx, cy, size, z, vs.ground, vs.grid, mapped, axes_key, shown)
        same = key == getattr(self, "_ground_key", None)
        have = self.plotter.actors
        if same and (("ground" in have and (mapped or "grid" in have)) if shown else REACH_NAME in have):
            if render:
                self.plotter.render()
            return
        for name in ("ground", "grid", REACH_NAME):
            self.plotter.remove_actor(name, render=False)
        self._ground_key = key
        if not shown:  # what is drawn or dragged round the design stays in the camera's depth range all the same
            self.plotter.add_mesh(reach_mesh(cx, cy, z, size), name=REACH_NAME, pickable=False, reset_camera=False,
                                  lighting=False, render=False)
            if render:
                self.plotter.render()
            return
        plane = pv.Plane(center=(cx, cy, z), direction=(0, 0, 1), i_size=size, j_size=size)
        ground = self.plotter.add_mesh(plane, color=vs.ground, ambient=0.35, diffuse=0.7, pickable=False,
                                       name="ground", reset_camera=False)
        # drawn behind what lies on it (floors, photos, flat faces, the grid), so nothing flickers through it
        ground.mapper.SetRelativeCoincidentTopologyPolygonOffsetParameters(2.0, 12.0)
        if mapped:  # the map gives the scale
            if render:
                self.plotter.render()
            return
        if axes:  # square to the turned drawing axes, through their origin (ui/rectaxes.py)
            _mid, flat = self._grid_lines(cx, cy, size, step)
            lines = [np.column_stack([ln, np.full(2, z)]) for ln in flat]
        else:
            ticks = np.arange(-size / 2, size / 2 + step / 2, step)
            lines = [np.array([[cx + t, cy - size / 2, z], [cx + t, cy + size / 2, z]]) for t in ticks]
            lines += [np.array([[cx - size / 2, cy + t, z], [cx + size / 2, cy + t, z]]) for t in ticks]
        grid = self.plotter.add_mesh(lines_mesh(lines), color=vs.grid, line_width=1, pickable=False, name="grid",
                                     reset_camera=False, lighting=False, opacity=0.6)
        # drawn with the solid things, just after the ground it lies on, still blended at 60 %: a see-through actor
        # would make VTK peel the whole scene in layers every frame (about half of each frame's time)
        grid.ForceOpaqueOn()
        # behind a model's face lying on the ground (a SketchUp model's site photo, a floor), still in front of the
        # ground: VTK's usual pull of lines toward the eye drew the grid over those faces. 10 to 14 units hide it under
        # them and keep it over the ground (20 hides it under the ground too); no slope factor: on lines it hid the
        # grid under the ground from some angles. A camera far off and low can still see a few lines through those
        # faces (the GPU pushes faces seen edge-on back more than lines).
        grid.mapper.SetRelativeCoincidentTopologyLineOffsetParameters(0.0, 12.0)
        if getattr(self, "_map_drawn", None) is not None and self.map_showing():
            grid.SetVisibility(False)  # the street map shows the ground instead
            self._ground_under_map()
        if render:
            self.plotter.render()

    def _outline_polylines(self, buildings):
        """Roof and base rings and the corner lines of each building; kept per shape and height, so a drag only
        works out the lines of the building that moves. The soft folds of a curved wall (less than the Soften angle)
        get no corner line, as in SketchUp."""
        cache = self.__dict__.setdefault("_outline_cache", {})
        soft = float(getattr(self, "soften_angle", 20.0))
        polys = []
        for b in buildings:
            solid = self._live_solid(b)  # while a Push/Pull drag draws it live: that shape (ui/cuttools.py)
            if solid is not None:  # faces: its folds and drawn lines (ui/facetools.py)
                polys += self._solid_outline(solid, soft)
                continue
            key = (b.polygon.wkb, b.base_z, b.roof_z, soft)
            lines = cache.get(key)
            if lines is None:
                lines = []
                for ring in [b.polygon.exterior, *b.polygon.interiors]:
                    xy = np.asarray(ring.coords)[:, :2]
                    n = len(xy)
                    # on the edges, 1:1 (a line is drawn in front of the face it lies on: vtkMapper's coincident
                    # topology pulls lines 4 units nearer); 8 cm up, they floated over the roof edge
                    top = np.column_stack([xy, np.full(n, b.roof_z)])
                    bottom = np.column_stack([xy, np.full(n, b.base_z)])
                    lines += [top, bottom]
                    hard = hard_corners(xy, soft)
                    lines += [np.vstack([bottom[k], top[k]]) for k in range(n - 1) if hard[k]]
                if len(cache) > 5000:
                    cache.clear()
                cache[key] = lines
            polys += lines
        return polys

    def render_outlines(self):
        # the outlines, the selection's highlight and its dimensions go in first, then the view is drawn once (each
        # line and label drew a frame of its own)
        with one_redraw(self):
            self._render_outlines_now()

    def _render_outlines_now(self):
        for a in (self.outline_actor, self.highlight_actor):
            if a is not None:
                self.plotter.remove_actor(a, render=False)
        self.outline_actor = self.highlight_actor = None
        blds = self.project.buildings
        vs = self.view_style
        saved = self.project.data.lines if self.project.is_outline_file else []
        presenting = self.is_presenting  # Present shows the buildings only, no editing marks
        self._back_edges_sync()  # Present hides them (ui/back_edges.py)
        show = (self.show_outlines.isChecked() or self.face_style in EDGE_STYLES or self.back_edges) \
            and not presenting
        dashed = []
        if saved and show:  # the lines exactly as saved, in their own colours
            default = QtGui.QColor(vs.outline).getRgb()[:3]
            self.outline_actor = self.plotter.add_mesh(saved_lines_mesh(saved, self.theme_name, default),
                                                       scalars="rgb", rgb=True,
                                                       line_width=2, pickable=False, name="outlines",
                                                       reset_camera=False, lighting=False)
        elif blds and show:
            on_hidden_layers = self._hidden_now()[0] | set(getattr(self, "_drag_hidden_bids", ()))
            default = np.array(QtGui.QColor(self._edge_colour_hex(vs.outline)).getRgbF()[:3])
            blocks, cols, dashed = self._outline_blocks(blds, on_hidden_layers, default)
            mesh = joined(blocks, cols)
            if mesh is not None:
                self.outline_actor = self.plotter.add_mesh(mesh, scalars="rgb", rgb=True, line_width=2,
                                                           pickable=False, name="outlines", reset_camera=False,
                                                           lighting=False)
                self._keep_line_on_its_face(self.outline_actor)
        self._draw_tag_dashes(dashed if show else None)
        sel = set(self._selected_building_ids())
        hb = [b for b in blds if b.id in sel]
        rb = self.selected_roof_building()  # a roof piece selected on its own (ui/roofsel.py): just its lines
        rb_visible = rb is not None and rb.id not in self.hidden_roof_ids
        if hb and not presenting:  # selected buildings are always shown, even with outlines hidden
            if rb is not None:
                lines = self._solid_outline(rb.roof.solid, float(getattr(self, "soften_angle", 20.0))) if rb_visible else []
            else:
                lines = self._outline_polylines(hb)
            if lines:
                self.highlight_actor = self.plotter.add_mesh(lines_mesh(lines), color=vs.highlight,
                                                             line_width=2.5, pickable=False, name="highlight",  # thin, as SketchUp
                                                             reset_camera=False, lighting=False)
                self._keep_line_on_its_face(self.highlight_actor, chosen=True)
        if getattr(self, "_in_fast_drag", False):
            if "dims" in self.plotter.actors:
                self.plotter.remove_actor("dims", render=False)
        elif rb is not None and not presenting:
            if rb_visible:
                self._render_roof_labels(rb)
            else:
                self.plotter.remove_actor("dims", render=False)
                if hasattr(self, "_close_size_box"):
                    self._close_size_box()
                self._size_boxes = []
        else:
            self._render_dimensions(hb[0] if len(hb) == 1 and not presenting else None)
        self._roof_dots_draw()  # the corners of the selected roof (ui/roofdots.py)
        self._roof_bar_update()  # the value bar of the roof selected or being edited (ui/rooftools.py)
        self.render_group_marks()
        self._apply_section()
        self.render_plan()
        self.plotter.render()

    def _outline_blocks(self, blds, off, default) -> tuple:
        """(the lines of each building, their colours, those of dashed tags) of *blds*, without the ones in *off*."""
        kept = self.__dict__.setdefault("_edge_blocks", EdgeBlocks())  # each building's lines (ui/edge_blocks.py)
        kept.keep_only({b.id for b in blds})
        soft = float(getattr(self, "soften_angle", 20.0))
        blocks, cols, by_layer, dashed = [], [], {}, []
        dashes = self._dashed_tags()  # tags with a dash style: their edges apart (ui/tag_dashes.py)
        for b in blds:
            if b.id in off:
                continue
            block = kept.get(b, self._live_solid(b), soft, lambda b=b: self._outline_polylines([b]))
            layer = group_tags.tag_of(self.project, "building", b.id)  # Untagged in a tagged group: the group's
            if layer not in by_layer:
                c = self._layer_outline_colour(layer)
                by_layer[layer] = default if c is None else c
            if layer in dashes:
                dashed.append((dashes[layer], *block, by_layer[layer]))
                continue
            blocks.append(block)
            cols.append(by_layer[layer])
        return blocks, cols, dashed

    def _live_lines_key(self):
        """What the lines drawn now depend on besides the shape of the live building; None when they can't just follow."""
        live = getattr(self, "_live", None)
        if live is None or self.outline_actor is None or self.is_presenting:
            return None
        box = self.section_box() if hasattr(self, "section_box") else None
        if (self.section_on and self.project.active_section_planes()) or (box is not None and box["on"]):
            return None  # (the filled cut follows the building)
        sel = frozenset(self._selected_building_ids())
        look = self.edge_look() if hasattr(self, "edge_look") else None
        if (self.back_edges or self.selected_roof_building() is not None or self.project.is_outline_file
                or (sel and self.highlight_actor is None) or self._dashed_tags()
                or (look is not None and lines_changed(look))):
            return None
        off = self._hidden_now()[0] | set(getattr(self, "_drag_hidden_bids", ()))
        vs = self.view_style
        return (id(self.outline_actor), id(self.highlight_actor), sel, frozenset(off), self.face_style, vs.outline,
                vs.highlight, self.show_outlines.isChecked(), float(getattr(self, "soften_angle", 20.0)),
                live["drawn"], self.theme_name)

    def _move_live_lines(self) -> bool:
        """While one building is drawn live (ui/cuttools.LiveBuilding), its lines and highlight follow in the actors that
        are there; nothing else that render_outlines draws changes meanwhile. False: draw them all again."""
        live, now = self._live, self._live_lines_key()
        if now is None or now != live.get("lines"):
            return False
        sel, off = now[2], now[3]
        vs = self.view_style
        blds = self.project.buildings
        default = np.array(QtGui.QColor(self._edge_colour_hex(vs.outline)).getRgbF()[:3])
        mesh = joined(*self._outline_blocks(blds, off, default)[:2])
        lines = self._outline_polylines([b for b in blds if b.id in sel]) if sel else []
        if mesh is None or sel and not lines:
            return False
        self.outline_actor.GetMapper().SetInputData(mesh)
        if sel:
            self.highlight_actor.GetMapper().SetInputData(lines_mesh(lines))
        self.plotter.render()
        return True

    def _render_dimensions(self, b):
        """Wall lengths and height of the one selected building (typed into with a click: ui/sizeboxes.py)."""
        self.plotter.remove_actor("dims", render=False)
        self._close_size_box()
        self._size_boxes = []
        if b is None:
            return
        from . import units as _units

        ring = np.asarray(b.polygon.exterior.coords)[:, :2]
        unit = getattr(self.project, "display_unit", "m")
        pts, labels = [], []
        side = np.linalg.norm(ring[1:] - ring[:-1], axis=1)
        for run in edge_runs(ring, float(getattr(self, "soften_angle", 20.0))):  # a curve: one label, not one a side
            mid = run[len(run) // 2]
            p, q = ring[mid], ring[mid + 1]
            at = (p + q) / 2 if len(run) % 2 else p
            pts.append([*at, b.roof_z + 0.4])
            length = float(side[run].sum())
            fl = _units.format_length(length, unit=unit)
            labels.append(fl if len(run) == 1 else
                          f"around {fl}" if len(run) == len(side) else f"curve {fl}")
            self._size_boxes.append(SizeBox(np.array(pts[-1]), "side" if len(run) == 1 else "curve", int(run[0]),
                                            length, labels[-1]))
        pts.append([*ring[0], (b.base_z + b.roof_z) / 2])
        labels.append(f"height {_units.format_length(b.height, unit=unit)}")
        self._size_boxes.append(SizeBox(np.array(pts[-1]), "height", -1, float(b.height), labels[-1]))
        vs = self.view_style
        self.plotter.add_point_labels(np.array(pts), labels, name="dims", font_size=13, text_color=vs.label_text,
                                      shape_color=vs.label_bg, shape_opacity=0.85, show_points=False,
                                      always_visible=True, reset_camera=False)

    def _render_sticker(self, st, render=True):
        key = id(st)
        if key in self.sticker_actors:
            self.plotter.remove_actor(self.sticker_actors.pop(key), render=False)
        hid_b, hid_m = self.project.hidden_items()
        iso_b, iso_m = self.edit_hidden_context() if hasattr(self, "edit_hidden_context") else (set(), set())
        if (st.decal is None or len(st.decal.faces) == 0 or st.building_id in self.hidden_ids
                or st.building_id in hid_b or st.building_id in iso_b
                or st.model_id in self.hidden_models or st.model_id in hid_m or st.model_id in iso_m):
            return
        mesh = poly_mesh(st.decal.vertices, st.decal.faces, st.decal.uv)
        kept = self._sticker_textures  # one texture for all stickers of the same picture
        if id(st.image) not in kept:
            kept[id(st.image)] = (st.image, make_texture(st.image, False))  # (it is held: its id is not used again)
        actor = self.plotter.add_mesh(mesh, texture=kept[id(st.image)][1], color="white",
                                      opacity=st.opacity, pickable=True, name=f"sticker_{key}",
                                      reset_camera=False, ambient=0.3, diffuse=0.8, smooth_shading=False)
        # a facade picture (backdrop) sits a little behind the other stickers on its wall, so they show on top
        actor.mapper.SetRelativeCoincidentTopologyPolygonOffsetParameters(
            *((-1.0, -4.0) if getattr(st, "backdrop", False) else (-2.0, -8.0)))
        self.sticker_actors[key] = actor
        if st is self.current_sticker():
            self.render_handles(render=False)
        if render:
            self.plotter.render()

    def render_stickers(self):
        for a in self.sticker_actors.values():
            self.plotter.remove_actor(a, render=False)
        self.sticker_actors = {}
        shown = {id(st.image) for st in self.project.stickers}
        self._sticker_textures = {k: t for k, t in self._sticker_textures.items() if k in shown}
        for st in self.project.stickers:
            self._render_sticker(st, render=False)
        if self._before:  # Present's Before: the buildings without the stickers
            for a in self.sticker_actors.values():
                a.SetVisibility(False)
        self._apply_section()
        self.render_plan()
        self.plotter.render()

    def render_all(self):
        self._clear_scene()
        self.render_points()
        self.render_model()
        self.render_outlines()
        self.render_stickers()

    def reset_view(self, animate: bool = False):
        """Fit every visible view to the model (keeping each view's direction)."""
        if animate and len(self.order) == 1 and hasattr(self, "_animate_main_camera"):
            self._animate_main_camera(lambda: self._fit_view(self.main_view), animate=True)
            return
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
        r.SetUseFXAA(True)  # smooth edges, as the 3D view's
        r.AddObserver("StartEvent", self._guide_dashes_follow)  # guides dashed for this view (ui/guide_look.py)
        r.AddObserver("StartEvent", self._axes_follow)  # the axis lines too (ui/scene_axes.py)
        r.AddObserver("StartEvent", self._roof_dots_follow)  # the dots of a roof big enough in it (ui/roofdots.py)
        return r

    def choose_layout(self, n):
        """3D | Plan + 3D | 3 views (the view bar, Ctrl+1/2/3): the extra views start as Plan, then Front, whatever
        kind they were last given in their headers."""
        for v, kind in zip(self.extra_views, DEFAULT_EXTRA_VIEWS[: max(0, int(n) - 1)]):
            if v.kind != kind:
                v.kind, v.fitted = kind, False
        self.set_view_count(n)
        festive.relayout(self)  # the views' bar changed: the festive stage follows it

    def set_view_count(self, n):
        """Show 1, 2 or 3 views side by side."""
        self._stop_nav_motion()
        n = max(1, min(3, int(n)))
        while len(self.extra_views) < n - 1:
            self.extra_views.append(_View(self._new_view_renderer(), DEFAULT_EXTRA_VIEWS[len(self.extra_views)]))
        keep = self.extra_views[: n - 1]
        order = [keep[0], self.main_view, *keep[1:]] if keep else [self.main_view]  # Plan | 3D | Front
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
        if hasattr(self, "view_bar_widget"):
            self.view_bar_widget.set_index(n - 1)
        self.render_plan()
        self._hint(getattr(self, "_last_hint", "start"))
        self.plotter.render()

    def _apply_viewports(self):
        n, gap = len(self.order), 0.0  # no gap: nothing draws there, so it showed stale pixels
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
        self.render_plan()
        self.plotter.render()

    def _build_view_bar(self):
        while self.view_bar_layout.count():
            w = self.view_bar_layout.takeAt(0).widget()
            if w is not None:
                w.hide()  # gone from sight now (deleteLater waits for the event loop): the festive stage skips it
                w.deleteLater()
        n = len(self.order)
        later = lambda f: QtCore.QTimer.singleShot(0, self, f)  # after the menu has closed: the bar is rebuilt
        for i, v in enumerate(self.order):
            # one small button per view, in the views' order: "3D ▾" opens what it looks at, and with more views
            # than one, moving it and fitting it
            b = QtWidgets.QToolButton(text=("Plan" if v.kind == "Top" else v.kind) + " ▾")
            b.setObjectName("ViewPicker")
            b.setPopupMode(QtWidgets.QToolButton.InstantPopup)
            b.setStyleSheet("QToolButton { padding: 2px 8px; } QToolButton::menu-indicator { image: none; width: 0; }")
            b.setToolTip("What this view looks at" + (", and moving or fitting it" if n > 1 else ""))
            menu = QtWidgets.QMenu(b)
            kinds = QtGui.QActionGroup(menu)
            for kind in VIEW_KINDS:
                act = menu.addAction("Plan (top)" if kind == "Top" else kind)
                act.setCheckable(True)
                act.setChecked(kind == v.kind)
                kinds.addAction(act)
                act.triggered.connect(lambda _=False, v=v, k=kind: later(lambda: self._set_view_kind(v, k)))
            if n > 1:  # one view: Fit beside it fits it, and there is nowhere to move it
                menu.addSeparator()
                for text, step in (("◀ Move left", -1), ("Move right ▶", 1)):
                    act = menu.addAction(text)
                    act.setEnabled(0 <= i + step < n)
                    act.triggered.connect(lambda _=False, i=i, s=step: later(lambda: self.move_view(i, s)))
                menu.addAction("Fit this view", lambda v=v: (self._fit_view(v), self.plotter.render()))
            b.setMenu(th.round_menu(menu))
            self.view_bar_layout.addWidget(b)
        festive.relayout(self)  # the festive decorations move off the new controls (once they show)

    # ------------------------------------------------------------------ the plan (top) view
    def _is_plan(self, view):
        """An extra view looking from the top shows the flat plan; the main view always shows the 3D model."""
        return view is not self.main_view and view.kind == "Top"

    def _view_at(self, x, y):
        a = _addr(self._renderer_at(x, y))
        return next((v for v in self.order if _addr(v.renderer) == a), self.main_view)

    def _in_plan(self, x, y):
        return len(self.order) > 1 and self._is_plan(self._view_at(x, y))

    def _plan_triangles(self, b):
        key = b.polygon.wkb
        tris = self._plan_tri_cache.get(key)
        if tris is None:
            if len(self._plan_tri_cache) > 5000:
                self._plan_tri_cache.clear()
            tris = self._plan_tri_cache[key] = triangulate_polygon(b.polygon)
        return tris

    @staticmethod
    def _plan_actor(mesh, colour=None, width=1.0, cell_rgb=None):
        if cell_rgb is not None:
            mesh.cell_data["rgb"] = np.asarray(cell_rgb, np.uint8)
            mesh.set_active_scalars("rgb", preference="cell")
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputData(mesh)
        if cell_rgb is not None:
            mapper.SetScalarModeToUseCellData()
            mapper.SetColorModeToDirectScalars()
            mapper.ScalarVisibilityOn()
        else:
            mapper.ScalarVisibilityOff()
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        actor.PickableOff()
        prop = actor.GetProperty()
        prop.LightingOff()
        prop.SetLineWidth(width)
        if colour is not None:
            prop.SetColor(*colour)
        return actor

    @staticmethod
    def _plan_lines_mesh(lines, z):
        pts, cells, k = [], [], 0
        for line in lines:
            line = np.asarray(line, float)[:, :2]
            n = len(line)
            pts.append(np.column_stack([line, np.full(n, float(z))]))
            cells.append(np.concatenate([[n], np.arange(k, k + n)]))
            k += n
        return pv.PolyData(np.vstack(pts), lines=np.concatenate(cells).astype(np.int64))

    @staticmethod
    def _plan_tris_mesh(tri_sets):
        """[(triangles (n, 3, 2), z)] -> one triangle mesh."""
        pts = [np.column_stack([t.reshape(-1, 2), np.full(len(t) * 3, float(z))]) for t, z in tri_sets if len(t)]
        if not pts:
            return None
        pts = np.vstack(pts)
        faces = np.column_stack([np.full(len(pts) // 3, 3), np.arange(len(pts)).reshape(-1, 3)])
        return pv.PolyData(pts, faces=faces.ravel().astype(np.int64))

    def set_arch_plan(self, on):
        """Show > Architectural plan: the Plan view with hatching and dimension lines, or plain as before."""
        self.arch_plan = bool(on)
        store.set_arch_plan(self.arch_plan)
        self._redraw_plan()

    def _redraw_plan(self):
        self.render_plan()
        self.plotter.render()

    def _plan_mpp(self, v) -> float | None:
        """Metres per screen pixel in plan view *v* (None before it has a size and its top-down camera)."""
        if v is None:
            return None
        h = v.renderer.GetSize()[1]
        cam = v.renderer.GetActiveCamera()
        if h <= 0 or not cam.GetParallelProjection():
            return None
        return 2 * cam.GetParallelScale() / h

    def _plan_props(self, g, blds, v=None):
        """VTK actors for one plan view (*v*, whose zoom sets the hatching's spacing), from the plan geometry."""
        vs, pal = self.view_style, th.palette(self.theme_name)
        arch = self.arch_plan

        def rgb(c):
            return QtGui.QColor(c).getRgbF()[:3]

        props = []
        ground = float(self.project.base_ground_z())
        z0 = max([b.base_z for b in blds] + [ground])
        zlow = min([b.base_z for b in blds] + [ground])
        # the light grid, 1 / 5 / 10 m apart depending on how big the scene is
        if g.footprints:
            xy = np.vstack([f[1] for f in g.footprints])
            lo, hi = xy.min(axis=0), xy.max(axis=0)
        else:
            bb = self._content_bounds()
            lo, hi = np.array([bb[0], bb[2]]), np.array([bb[1], bb[3]])
        extent = max(float(np.max(hi - lo)), 1.0)
        step = 1.0 if extent <= 60 else 5.0 if extent <= 300 else 10.0
        margin = max(extent * 2.0, 60.0) + step  # wide enough to fill the view when zoomed out
        gx = np.arange(math.floor((lo[0] - margin) / step) * step, hi[0] + margin + step, step)
        gy = np.arange(math.floor((lo[1] - margin) / step) * step, hi[1] + margin + step, step)
        grid = [((x, gy[0]), (x, gy[-1])) for x in gx] + [((gx[0], y), (gx[-1], y)) for y in gy]
        props.append(self._plan_actor(self._plan_lines_mesh(grid, zlow - 0.05), rgb(vs.plan_grid), 1.0))
        # footprints: towers and higher buildings on top
        order = sorted(blds, key=lambda b: (b.base_z, -b.polygon.area))
        plain, chosen = [], []
        for i, b in enumerate(order):
            (chosen if b.id in g.selected else plain).append((self._plan_triangles(b), z0 + 0.02 + i * 0.001))
        for sets, colour in ((plain, vs.plan_fill), (chosen, pal["accent_soft"])):
            mesh = self._plan_tris_mesh(sets)
            if mesh is not None:
                props.append(self._plan_actor(mesh, rgb(colour)))
        ztop = z0 + 0.03 + len(order) * 0.001
        if arch and g.footprints:  # 45° hatching: above the fills, below the outlines
            spacing = max(12 * (self._plan_mpp(v) or extent / 600.0), 0.2)
            line = np.array(rgb(vs.plan_line))
            for picked, fill in ((False, vs.plan_fill), (True, pal["accent_soft"])):
                segs = hatch_lines([(ext, holes) for bid, ext, holes in g.footprints
                                    if (bid in g.selected) == picked], spacing)
                if segs:  # the line colour at 45% over the fill, drawn solid: see-through lines are lost here
                    mixed = tuple(0.45 * line + 0.55 * np.array(rgb(fill)))
                    props.append(self._plan_actor(self._plan_lines_mesh(segs, ztop - 0.0005), mixed, 1.0))
        rings = {False: [], True: []}
        for bid, ext, holes in g.footprints:
            rings[bid in g.selected] += [ext, *holes]
        thick = 1.0 if arch else 0.0
        if rings[False]:
            props.append(self._plan_actor(self._plan_lines_mesh(rings[False], ztop), rgb(vs.plan_line), 2.0 + thick))
        if rings[True]:
            props.append(self._plan_actor(self._plan_lines_mesh(rings[True], ztop + 0.002), rgb(pal["accent"]),
                                          3.0 + thick))
        if self.selected_wall is not None:  # the wall picked in the plan or the wall bar: thicker
            b = self.project.building(self.selected_wall[0])
            walls = building_walls(b.polygon) if b is not None else []
            if 0 <= self.selected_wall[1] < len(walls):
                segs = walls[self.selected_wall[1]].segments
                props.append(self._plan_actor(self._plan_lines_mesh(segs, ztop + 0.004), rgb(pal["accent"]), 6.0))
        if g.marks:  # each sticker as a short bar on its wall, in the sticker's main colour
            mesh = self._plan_lines_mesh([(p0, p1) for _i, p0, p1, _c in g.marks], ztop + 0.006)
            props.append(self._plan_actor(mesh, width=6.0, cell_rgb=[m[3] for m in g.marks]))
        if g.roof_marks:
            squares = []
            for _i, c, size, _rgb in g.roof_marks:
                h = size / 2
                a, b2, c2, d = c + (-h, -h), c + (h, -h), c + (h, h), c + (-h, h)
                squares.append((np.array([[a, b2, c2], [a, c2, d]]), ztop + 0.008))
            mesh = self._plan_tris_mesh(squares)
            props.append(self._plan_actor(mesh, cell_rgb=[m[3] for m in g.roof_marks for _ in range(2)]))
        labels = g.labels
        if arch:  # dimension lines with ticks and extension lines take the place of the plain wall lengths
            labels = [(d.label_pos, d.text) for _bid, d in g.dimensions]
            strokes = [stroke for _bid, d in g.dimensions for stroke in (d.line, *d.extensions, *d.ticks)]
            if strokes:
                props.append(self._plan_actor(self._plan_lines_mesh(strokes, ztop + 0.01), rgb(vs.label_text),
                                              1.0))
        for pos, text in labels:  # wall lengths round the selected building
            t = vtk.vtkTextActor()
            t.SetInput(f" {text} ")
            t.GetPositionCoordinate().SetCoordinateSystemToWorld()
            t.GetPositionCoordinate().SetValue(float(pos[0]), float(pos[1]), ztop + 0.01)
            tp = t.GetTextProperty()
            tp.SetFontSize(12)
            tp.SetJustificationToCentered()
            tp.SetVerticalJustificationToCentered()
            tp.SetColor(*rgb(vs.label_text))
            tp.SetBackgroundColor(*rgb(vs.label_bg))
            tp.SetBackgroundOpacity(0.85)
            t.PickableOff()
            props.append(t)
        return props

    def _plan_overlay(self, v):
        """The north arrow and scale bar of a plan view (made once, recoloured here, moved before each frame)."""
        colour = QtGui.QColor(self.view_style.label_text).getRgbF()[:3]
        if v.overlay is None:
            ov = {}
            for key in ("bar", "north", "zero"):  # "zero": the 0 under the striped scale bar's left end
                pd = vtk.vtkPolyData()
                pd.SetPoints(vtk.vtkPoints())
                pd.SetLines(vtk.vtkCellArray())
                pd.SetPolys(vtk.vtkCellArray())
                coord = vtk.vtkCoordinate()
                coord.SetCoordinateSystemToViewport()
                mapper = vtk.vtkPolyDataMapper2D()
                mapper.SetInputData(pd)
                mapper.SetTransformCoordinate(coord)
                actor = vtk.vtkActor2D()
                actor.SetMapper(mapper)
                actor.GetProperty().SetLineWidth(2)
                text = vtk.vtkTextActor()
                text.GetPositionCoordinate().SetCoordinateSystemToViewport()
                text.GetTextProperty().SetFontSize(12)
                ov[key] = (pd, actor, text)
            ov["north"][2].SetInput("N")
            ov["north"][2].GetTextProperty().SetJustificationToCentered()
            ov["north"][2].GetTextProperty().BoldOn()
            v.overlay = ov
            v.renderer.AddObserver("StartEvent", lambda *_a, v=v: self._update_plan_overlay(v))
        items = []
        for _pd, actor, text in v.overlay.values():
            actor.GetProperty().SetColor(*colour)
            text.GetTextProperty().SetColor(*colour)
            items += [actor, text]
        self._update_plan_overlay(v)
        return items

    def _update_plan_overlay(self, v):
        """Scale bar (a round length that fits the zoom) in the lower left, north arrow in the upper right."""
        if v.overlay is None or not self._is_plan(v):
            return
        w, h = v.renderer.GetSize()
        cam = v.renderer.GetActiveCamera()
        if w <= 0 or h <= 0 or not cam.GetParallelProjection():
            return
        mpp = 2 * cam.GetParallelScale() / h
        length = scale_bar_length(mpp * w)
        px = length / mpp
        arch = self.arch_plan
        if arch and v.drawn_mpp is not None and not 0.67 < mpp / v.drawn_mpp < 1.5:
            self._replan.start()  # zoomed far: hatch again at the new scale (after the frame, never inside it)

        def shape(pd, outline, fills=()):
            """*outline*: one polyline; *fills*: filled polygons. All in viewport pixels."""
            pts = vtk.vtkPoints()
            lines, polys = vtk.vtkCellArray(), vtk.vtkCellArray()
            for cells, rings in ((lines, [outline] if len(outline) else []), (polys, fills)):
                for ring in rings:
                    cells.InsertNextCell(len(ring))
                    for x, y in ring:
                        cells.InsertCellPoint(pts.InsertNextPoint(float(x), float(y), 0.0))
            pd.SetPoints(pts)
            pd.SetLines(lines)
            pd.SetPolys(polys)
            pd.Modified()

        pd, _a, text = v.overlay["bar"]
        zero = v.overlay["zero"][2]
        nx = w - 30
        if arch:  # a striped bar: filled and empty blocks in a frame, 0 under its left end and the length under the right
            x0, y0, bh = 18, 30, 6
            fills = [[(x0 + a, y0), (x0 + b, y0), (x0 + b, y0 + bh), (x0 + a, y0 + bh)]
                     for a, b, filled in scale_bar_blocks(px, 4) if filled]
            shape(pd, [(x0, y0), (x0 + px, y0), (x0 + px, y0 + bh), (x0, y0 + bh), (x0, y0)], fills)
            for t, x, label in ((zero, x0, "0"), (text, x0 + px, f"{length:g} m")):
                t.SetInput(label)
                t.GetTextProperty().SetJustificationToCentered()
                t.SetPosition(x, y0 - 17)
            filled, other = north_arrow(nx, h - 56, 26)
            tip, left, notch, right = filled[0], filled[1], filled[2], other[2]
            shape(v.overlay["north"][0], [tip, left, notch, right, tip], [filled])
            v.overlay["north"][2].SetPosition(nx, h - 38)
        else:
            x0, y0 = 18, 18
            shape(pd, [(x0, y0 + 6), (x0, y0), (x0 + px, y0), (x0 + px, y0 + 6)])
            text.SetInput(f"{length:g} m")
            text.GetTextProperty().SetJustificationToLeft()
            text.SetPosition(x0 + px + 8, y0 - 5)
            zero.SetInput("")
            shape(v.overlay["north"][0], [(nx, h - 70), (nx, h - 44)])
            v.overlay["north"][2].SetPosition(nx, h - 40)

    def render_plan(self):
        """Redraw every Plan (top) view: footprints, sticker bars, wall lengths, grid, north arrow, scale bar."""
        if not hasattr(self, "extra_views") or not hasattr(self, "bld_list"):
            return
        for v in self.extra_views:
            for p in v.own_props:
                v.renderer.RemoveViewProp(p)
            v.own_props = []
            if not self._is_plan(v):
                self._renderer_colours(v.renderer)
        plans = [v for v in self.order if self._is_plan(v)]
        if not plans:
            return
        prj = self.project
        hid_b = set(self.hidden_ids) | set(prj.hidden_items()[0])
        blds = [b for b in prj.buildings if b.id not in hid_b]
        stickers = [s for s in prj.stickers if s.building_id not in hid_b]
        selected = set(self._selected_building_ids())
        for v in plans:
            mpp = self._plan_mpp(v)
            v.drawn_mpp = mpp
            # the dimension lines stand 18 pixels off the walls at this zoom
            g = plan_geometry(blds, stickers, selected, self.selected_wall, dim_offset=18 * (mpp or 0.05))
            self._renderer_colours(v.renderer, plan=True)
            v.own_props = self._plan_props(g, blds, v) + self._plan_overlay(v)
            for p in v.own_props:
                v.renderer.AddViewProp(p)
            v.renderer.ResetCameraClippingRange()

    def _build_view_switch(self):
        """[3D | Plan + 3D | 3 views], Fit and Show ▾ above the views."""
        def mirror(text, box):
            act = QtGui.QAction(text, self, checkable=True, checked=box.isChecked())
            act.toggled.connect(box.setChecked)
            box.toggled.connect(act.setChecked)
            return act

        self.show_points_act = mirror("Scan points", self.show_points)
        self.show_outlines_act = mirror("Outlines", self.show_outlines)
        self.show_measures_act = QtGui.QAction("Measurements", self, checkable=True, checked=True)
        self.show_measures_act.toggled.connect(self._show_measurements)
        clear = QtGui.QAction("Clear measurements", self)
        clear.triggered.connect(lambda *_: self.clear_measurements())
        self.arch_plan_act = QtGui.QAction("Architectural plan", self, checkable=True, checked=self.arch_plan,
                                           toolTip="The Plan view drawn like an architect's plan: hatched "
                                                   "buildings, dimension lines, a striped scale bar and a north "
                                                   "arrow")
        self.arch_plan_act.toggled.connect(self.set_arch_plan)
        self.view_bar_widget = ViewBar([self.show_points_act, self.show_outlines_act, self.show_ground,
                                        self.show_measures_act, self.arch_plan_act, *self._map_actions(), None,
                                        clear])
        self.view_bar_widget.layoutChanged.connect(lambda i: self.choose_layout(i + 1))
        self.view_bar_widget.fitClicked.connect(lambda: self.reset_view(animate=True))
        # compact (2026-12-11): the switch goes in the top bar; the views' pickers, Fit and Show end the tool row
        self.top_bar.add_view_switch(self.view_bar_widget)
        self.view_bar_widget.add_view_pickers(self.view_bar)
        tb = QtWidgets.QToolBar("View tools", self)
        tb.setObjectName("ViewToolsHolder")
        tb.setMovable(False)
        tb.setFloatable(False)
        tb.toggleViewAction().setVisible(False)
        tb.addWidget(self.view_bar_widget.tools)
        self.view_tools_bar = tb
        self._add_view_tools()  # under the top bar for now: _lay_bars puts it in the tool row once a bar is there

    def _content_bounds(self):
        actors = [*self.model_actors, *self.sticker_actors.values()]
        if self.points_actor is not None and self.points_actor.GetVisibility():
            actors.append(self.points_actor)
        boxes = [np.array(instancing.bounds(a)) for a in actors]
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
        cam.SetParallelProjection(view.kind != "3D" or (view is self.main_view and getattr(self, "parallel_3d", False)))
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
        handles = {_addr(a) for a in self._handle_props}
        wanted = {k: p for k, p in wanted.items() if k not in handles}  # the handles belong to the main view
        # a plan view shows its own drawing, plus the scan points (when shown), drawing previews and measurements
        plan_names = {"preview", "preview_active", "preview_label", "preview_guide", "preview_refs", "preview_angle",
                      "preview_angle_label-labels", *self._measure_names}
        plan_ok = {_addr(a) for name, a in self.plotter.actors.items() if name in plan_names}
        if self.points_actor is not None and self.points_actor.GetVisibility():
            plan_ok.add(_addr(self.points_actor))
        for v in extras:
            own = {_addr(p) for p in v.own_props}
            show = {k: p for k, p in wanted.items() if k in plan_ok} if self._is_plan(v) else wanted
            have = {}
            hp = v.renderer.GetViewProps()
            hp.InitTraversal()
            for _ in range(hp.GetNumberOfItems()):
                p = hp.GetNextProp()
                have[_addr(p)] = p
            changed = False
            for key, p in have.items():
                if key not in show and key not in own:
                    v.renderer.RemoveViewProp(p)
                    changed = True
            for key, p in show.items():
                if key not in have:
                    v.renderer.AddViewProp(p)
                    changed = True
            if changed:
                v.renderer.ResetCameraClippingRange()

    # ------------------------------------------------------------------ panels left / right
    def set_panel_side(self, dock, side):
        dock.set_side(side)
        dock.show()
        self._sync_panel_actions()

    def swap_panels(self):
        left = self.scene_dock.side == "left"
        self.set_panel_side(self.scene_dock, "right" if left else "left")
        self.dock.set_side("left" if left else "right")
        self._sync_panel_actions()

    def _sync_panel_actions(self, *_):
        for dock, acts in ((self.scene_dock, self.scene_side_actions), (self.dock, self.workflow_side_actions)):
            acts[dock.side].setChecked(True)
        self._sync_side_buttons()

    # ------------------------------------------------------------------ the glass cards over the 3D view
    def _queue_place_panels(self, *_):
        if not getattr(self, "_place_queued", False):
            self._place_queued = True
            QtCore.QTimer.singleShot(0, self, self._place_float_panels)

    def _place_float_panels(self):
        """Put the shown cards over the 3D view, move the axes and the hint chip into the free part between them,
        and draw once more so the glass reads what is now behind each card."""
        self._place_queued = False
        if not hasattr(self, "tray_dock"):
            return
        it = self.plotter.interactor
        cover = place_panels(self._panel_docks(), it.geometry())
        changed = cover != getattr(self, "_panel_cover", None)
        self._panel_cover = cover
        if changed:
            self._place_axes()
        if getattr(self, "pet", None) is not None:
            self.pet.on_window_layout_changed()
        self.plotter.render()

    def free_view_rect(self) -> QtCore.QRect:
        """The part of the 3D view between the cards (in the view's parent's coordinates)."""
        g = self.plotter.interactor.geometry()
        cover = getattr(self, "_panel_cover", None) or {"left": 0, "right": 0}
        if self.is_presenting:
            return g
        left = g.left() + cover["left"]
        right = g.left() + g.width() - cover["right"]
        return QtCore.QRect(left, g.top(), max(1, right - left), g.height())

    def _place_axes(self):
        """The orientation axes sit in the lower-right corner of the free part of the view, clear of the cards."""
        widget = getattr(self.plotter.renderer, "axes_widget", None)
        w = self.plotter.interactor.width()
        if widget is None or w <= 0:
            return
        cover = getattr(self, "_panel_cover", None) or {"left": 0, "right": 0}
        right = 1.0 - (0 if self.is_presenting else cover["right"]) / w
        right = max(0.3, min(1.0, right))
        widget.SetViewport(max(0.0, right - 0.14), 0.0, right, 0.14)

    def eventFilter(self, obj, e):
        if e.type() in (QtCore.QEvent.Resize, QtCore.QEvent.Move, QtCore.QEvent.Show) \
                and obj is self.plotter.interactor:
            self._queue_place_panels()
        return super().eventFilter(obj, e)

    # ------------------------------------------------------------------ fold the side panels away
    PANEL_WIDTHS = {"left": 0, "right": 256}  # left: as narrow as its pages allow; both can be dragged wider

    def _panel_docks(self):
        return [d for d in (self.scene_dock, getattr(self, "tray_dock", None),
                            getattr(self, "default_tray", None)) if d is not None]  # + ui/default_tray.py

    def _side_docks(self, side):
        """The panels on one side of the 3D view."""
        return [d for d in self._panel_docks() if d.side == side]

    def side_shown(self, side) -> bool:
        return any(d.isVisibleTo(self) for d in self._side_docks(side))

    def toggle_side_panels(self, side):
        """Fold one side's panels away (the 3D view takes the room) or bring back what was there."""
        if self.is_presenting:
            self._sync_side_buttons()
            return
        if self.side_shown(side):
            self._fold_side(side)
        else:
            self._unfold_side(side)
        self._sync_side_buttons()

    def _fold_side(self, side):
        shown = [d for d in self._side_docks(side) if d.isVisibleTo(self)]
        tray = getattr(self, "tray_dock", None)
        key = self.current_panel() if tray in shown else None
        if self.isVisible():  # before the window first shows, the panels have no real width yet
            self._panel_widths[side] = max(d.width() for d in shown)
        self._folded[side] = ([d for d in shown if d is not tray], key, self._scene_return)
        self._scene_return = False  # folding is not closing the panel: Scene must not pop back in its place
        if key is not None:
            self.tray_actions[key].setChecked(False)
        for d in shown:
            d.hide()

    def _unfold_side(self, side):
        docks, key, scene_return = self._folded.pop(side, None) or (None, None, False)
        if docks is None:  # nothing folded on this side yet: bring its usual panels
            docks = [d for d in (self.scene_dock,) if d in self._side_docks(side)]
        docks = [d for d in docks if d in self._side_docks(side)]  # still on this side
        for d in docks:
            d.show()
        if key is not None:
            self.open_panel(key)
            self._scene_return = self._scene_return or scene_return
        for d in self._side_docks(side):
            if d.isVisibleTo(self):
                d.set_width(self._panel_widths[side])

    def _sync_side_buttons(self, *_):
        """The top bar's panel toggle button (and its ☰ View › Panels entry) follows the right-side Scene/tray panel."""
        acts = getattr(self, "side_panel_actions", None)
        if not acts or not hasattr(self, "tray_dock"):
            return
        for side, act in acts.items():
            target = self.scene_dock.side if side == "right" else side
            act.setChecked(self.side_shown(target))

    def _init_panel_layout(self):
        """Narrow right-side Scene panel, kept as it was left: open or folded, and its width."""
        self._folded = {}
        self._panel_widths = dict(self.PANEL_WIDTHS)
        need = self._scene_need()
        self.scene_dock.setMinimumWidth(need)  # the Scene tree and combined Stickers workflow fit without sideways scrolling
        self._panel_widths["right"] = max(self._panel_widths["right"], need)
        saved = store.panel_layout()
        for side in ("left", "right"):
            w = saved[f"{side}_width"]
            if w:
                self._panel_widths[side] = min(max(w, need), 640)
        for side in ("left", "right"):
            for d in self._side_docks(side):
                d.set_width(self._panel_widths[side])
        for d in self._panel_docks():
            # with the window as context: a window deleted before the next turn takes the waiting call with it
            d.visibilityChanged.connect(lambda *_: QtCore.QTimer.singleShot(0, self, self._sync_side_buttons))
            d.geometryWanted.connect(self._queue_place_panels)
            d.widthDragged.connect(lambda w, d=d: self._panel_widths.__setitem__(d.side, w))
            # real liquid glass: what the 3D view shows behind the card, blurred (see ui/glass.py)
            self.glass.attach(d, PANEL_RADIUS, blur_radius=26, style="liquid")
        self.tray_dock.dockLocationChanged.connect(self._sync_side_buttons)
        self.plotter.interactor.installEventFilter(self)
        for side in ("left", "right"):
            if not saved[side] and self.side_shown(side):
                self._fold_side(side)
        self.top_bar.add_panel_toggles(None, self.side_panel_actions["right"])
        self._sync_side_buttons()

    def _scene_need(self) -> int:
        """The narrowest the Scene panel can be with the top bar and Stickers workflow still fitting cleanly."""
        top_bar = getattr(self.right_panel, "_top_bar", None)
        bar_need = (top_bar.minimumSizeHint().width() + 22) if top_bar is not None else 220
        wf = getattr(self, "sticker_workflow", None)
        if wf is None:
            return max(220, bar_need)
        scroll = getattr(self.right_panel, "_sticker_scroll", None)
        bar = scroll.verticalScrollBar().sizeHint().width() if scroll is not None else 12
        return max(220, bar_need, wf.minimumSizeHint().width() + bar + 22)

    def _workflow_need(self) -> int:
        """Legacy helper: width needed for the hidden Workflow tabs."""
        widest = max(self.tabs.widget(i).widget().minimumSizeHint().width() for i in range(self.tabs.count()))
        bar = self.tabs.widget(0).verticalScrollBar().sizeHint().width()
        return widest + bar + 22  # + the card's margins and edge

    def _save_panel_layout(self):
        if self.is_presenting:  # Present hides the panels for a while; keep what the design view had
            shown = self._present_state["shown"]
            left = any(shown.get(d) for d in self._side_docks("left"))
            right = any(shown.get(d) for d in self._side_docks("right"))
        else:
            left, right = self.side_shown("left"), self.side_shown("right")
        widths = {}
        for side, on in (("left", left), ("right", right)):
            docks = [d for d in self._side_docks(side) if d.isVisibleTo(self)]
            widths[side] = max(d.width() for d in docks) if docks else self._panel_widths[side]
        store.set_panel_layout(left, right, widths["left"], widths["right"])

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
                                          "roof": self._build_roof_box(),
                                          "building": self._build_building_box(),
                                          "drawing": self._build_drawing_box(),
                                          "sun": self._build_sun_box()},
                                      sticker_workflow=self.sticker_workflow,
                                      show_outlines=self.show_outlines.isChecked())
        self.scene_outline_check = self.right_panel.outline_check
        self.outline_checkbox = self.right_panel.outline_check
        self.scene_outline_check.toggled.connect(
            lambda on: self.show_outlines.setChecked(on) if self.show_outlines.isChecked() != on else None
        )
        self.show_outlines.toggled.connect(
            lambda on: self.scene_outline_check.setChecked(on) if self.scene_outline_check.isChecked() != on else None
        )
        self.right_panel.pageChanged.connect(self._scene_panel_page_changed)
        dock = FloatPanel("Scene", self.plotter.interactor.parentWidget(), "right", "scene")  # glass card, right side
        dock.setWidget(self.right_panel)
        dock.setMinimumWidth(220)
        dock.show()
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
        self.st_name.setWordWrap(True)
        self.st_where = QtWidgets.QLabel()
        self.st_where.setProperty("muted", True)
        self.st_where.setWordWrap(True)  # building names from files run long: wrap, never widen the panel
        names = QtWidgets.QVBoxLayout()
        names.addWidget(self.st_name)
        names.addWidget(self.st_where)
        head.addWidget(self.st_thumb)
        head.addLayout(names, 1)
        v.addLayout(head)
        size = QtWidgets.QHBoxLayout()
        for label, box in (("W", self.s_w), ("H", self.s_h)):
            box.setMinimumWidth(68)  # sticker sizes are short ("4.00 m"); lets the Scene panel stay narrow
            size.addWidget(QtWidgets.QLabel(label))
            size.addWidget(box, 1)
        v.addLayout(size)
        v.addWidget(self.s_lock)
        v.addWidget(self.s_wrap)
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
            self.bi[key].setWordWrap(True)  # several materials, long names: wrap, never widen the panel
            f.addRow(label, self.bi[key])
        b = QtWidgets.QPushButton("Delete")
        b.setToolTip("Delete the selected buildings (Delete)")
        b.clicked.connect(self.delete_buildings)
        f.addRow(b)
        self.building_box = g
        return g

    def _build_roof_box(self):
        """Selected roof: type, width × length, height, pitch / overhang, lock to walls and Delete roof."""
        g = QtWidgets.QGroupBox("Selected roof")
        f = QtWidgets.QFormLayout(g)
        self.ri = {}
        for key, label in (("type", "Type"), ("size", "Width × length"), ("height", "Height"),
                           ("pitch", "Pitch"), ("overhang", "Overhang")):
            self.ri[key] = QtWidgets.QLabel()
            self.ri[key].setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            self.ri[key].setWordWrap(True)
            f.addRow(label, self.ri[key])
        self.ri_lock = QtWidgets.QCheckBox("Locked / Aligned to walls")
        self.ri_lock.setToolTip("Locked: fitted on its walls and following them. Free: stays independent when walls change")
        self.ri_lock.clicked.connect(self._roof_box_lock_toggled)
        f.addRow(self.ri_lock)
        b = QtWidgets.QPushButton("Delete roof")
        b.setToolTip("Delete only the selected roof; keep the building's walls (Delete)")
        b.clicked.connect(self.delete_selected_roof)
        f.addRow(b)
        self.roof_box = g
        return g

    def _roof_box_lock_toggled(self, checked):
        rb = self.selected_roof_building()
        if rb is not None:
            self.set_roof_lock(rb.id, bool(checked))

    def _fill_roof_box(self, b):
        from . import roof_alone, roofs

        r = getattr(b, "roof", None)
        if r is None:
            return
        roof_label = roofs.LABELS.get(r.spec.kind, r.spec.kind)
        bld_name = b.name or f"Building #{b.id}"
        title = f"{roof_label} roof · {bld_name}"
        self.roof_box.setTitle(elide(title, 30))
        self.roof_box.setToolTip(title)
        size = roof_alone.size_of(r)
        self.ri["type"].setText(f"{roof_label} roof")
        self.ri["size"].setText(f"{size['width']:.2f} × {size['length']:.2f} m")
        self.ri["height"].setText(f"{size['height']:.2f} m")
        pitch = r.pitch_deg()
        self.ri["pitch"].setText(f"{pitch:.0f}°" if pitch is not None else "Flat / custom")
        overhang = r.spec.overhang if r.parametric else None
        self.ri["overhang"].setText(f"{float(overhang):.2f} m" if overhang is not None else "–")
        self.ri_lock.blockSignals(True)
        self.ri_lock.setChecked(bool(r.spec.locked))
        self.ri_lock.blockSignals(False)

    def _refresh_sections(self):
        """Show the right panel's sections for what is selected / active, and fill them in."""
        if not hasattr(self, "right_panel"):
            return
        ids = self._selected_building_ids()
        rb = self.selected_roof_building() if hasattr(self, "selected_roof_building") else None
        st = self.current_sticker()
        sun = getattr(self, "sun_act", None)
        names = visible_sections(st is not None, len(ids), self.click_mode, sun is not None and sun.isChecked(),
                                 roof_selected=rb is not None)
        if st is not None:
            self.s_wrap.blockSignals(True)
            self.s_wrap.setChecked(st.wrap)
            self.s_wrap.setEnabled(st.building_id is not None)  # wrapping follows a building's walls
            self.s_wrap.blockSignals(False)
            self.st_thumb.setPixmap(thumb_icon(st.image, 48).pixmap(48, 48))
            self.st_name.setText(st.name)
            b = self.project.building(st.building_id) if st.building_id is not None else None
            where = (b.name or f"Building #{b.id}") if b is not None else "On the scan / mesh"
            if b is not None:
                walls = building_walls(b.polygon)
                k = sticker_wall(walls, st.center, st.normal)
                where += " · roof" if k == ON_ROOF else (f" · {walls[k].name.lower()}" if k is not None else "")
            self.st_where.setText(where)
        if rb is not None:
            self._fill_roof_box(rb)
        elif ids:
            self._fill_building_box(ids)
        if names != self.right_panel.shown():
            self.right_panel.show_sections(names)
        self.render_handles()
        self.render_photo_grips()
        n = len(self.project.buildings)
        nr = sum(1 for b in self.project.buildings if getattr(b, "roof", None) is not None)
        roof_note = f" · {nr} roof{'s' if nr != 1 else ''}" if nr else ""
        self.scene_note.setText(f"{n} building{'s' if n != 1 else ''}{roof_note} · tick = visible · double-click a name to "
                                "rename · right-click for more")

    def _fill_building_box(self, ids):
        blds = [b for b in self.project.buildings if b.id in set(ids)]
        if not blds:
            return
        rows = {r["id"]: r for r in self.project.scene_outline()["buildings"]}
        z0 = float(self.project.offset[2]) if self.project.offset is not None else 0.0
        if len(blds) == 1:
            b = blds[0]
            name = b.name or f"Building #{b.id}"
            self.building_box.setTitle(elide(name, 30))  # names from files run long
            self.building_box.setToolTip(name)
            height = f"{b.height:.1f} m"
            ground = f"{b.base_z + z0:.1f} m"
        else:
            self.building_box.setTitle(f"{len(blds)} buildings selected")
            self.building_box.setToolTip("")
            hs = [b.height for b in blds]
            gs = [b.base_z + z0 for b in blds]
            height = f"{min(hs):.1f} – {max(hs):.1f} m"
            ground = f"{min(gs):.1f} – {max(gs):.1f} m"
        mats = lambda key: ", ".join(sorted({str(rows[b.id][key]) for b in blds if b.id in rows})) or "–"
        self.bi["area"].setText(f"{sum(b.area for b in blds):,.0f} m²")
        self.bi["height"].setText(height)
        self.bi["walls"].setText(str(sum(len(building_walls(b.polygon)) for b in blds)))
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
        if hasattr(self, "_tree_timer"):
            self._tree_timer.stop()
        if hasattr(self, "_map_timer"):  # a photo locked, unlocked or hidden: the map under it looks again
            self.map_follow()
        if getattr(self, "_show_hidden_objects", False):  # View > Hidden Objects follows every change
            self._supro_render_hidden_ghosts()
            self.plotter.render()
        tree = self.scene_tree
        out = self.project.scene_outline()
        expanded = {self._tree_key(it)[1] for it in self._tree_items()
                    if self._tree_key(it)[0] == "building" and it.isExpanded()}
        open_groups = {self._tree_key(it)[1] for it in self._tree_items()
                       if self._tree_key(it)[0] == "grp" and it.isExpanded()}
        selected = set(self._selected_building_ids())
        sel_roof = self.selected_roof_building() if hasattr(self, "selected_roof_building") else None
        sel_roof_id = sel_roof.id if sel_roof is not None else None
        current_sticker = self.placed_list.currentRow()
        tree.blockSignals(True)
        tree.clear()

        def sticker_item(s):
            c = QtWidgets.QTreeWidgetItem([f"Sticker: {s['name']}", ""])
            c.setData(0, Qt.UserRole, ("sticker", s["index"]))
            c.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            return c

        for row in out["buildings"]:
            bld_label = row["name"] or f"Building #{row['id']}"
            it = QtWidgets.QTreeWidgetItem([bld_label,
                                            f"{row['area']:,.0f} m² · {row['height']:.1f} m"])
            it.setData(0, Qt.UserRole, ("building", row["id"]))
            it.setFlags(it.flags() | Qt.ItemIsEditable | Qt.ItemIsUserCheckable)
            it.setCheckState(0, Qt.Unchecked if row["id"] in self.hidden_ids else Qt.Checked)
            it.setToolTip(0, f"{bld_label}\n#{row['id']} · double-click to rename · untick to hide")
            parts = (("Walls", row["walls"]),) if row.get("has_roof") else (("Walls", row["walls"]), ("Roof", row["roof"]))
            for part_label, value in parts:
                c = QtWidgets.QTreeWidgetItem([f"{part_label}: {value}", ""])
                c.setData(0, Qt.UserRole, ("part", row["id"]))
                c.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                it.addChild(c)
            for s in row["stickers"]:
                c = sticker_item(s)
                it.addChild(c)
            tree.addTopLevelItem(it)
            it.setExpanded(row["id"] in expanded)
            it.setSelected(row["id"] in selected and row["id"] != sel_roof_id)
            if row.get("has_roof"):
                roof_label = row.get("roof_label") or "Roof"
                sz = row.get("roof_size") or {}
                detail = f"{sz['width']:.1f} × {sz['length']:.1f} m · {sz['height']:.1f} m" if sz else roof_label
                if row.get("roof_locked"):
                    detail += " · locked"
                rit = QtWidgets.QTreeWidgetItem([f"{roof_label} roof ({bld_label})", detail])
                rit.setData(0, Qt.UserRole, ("roof", row["id"]))
                rit.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsUserCheckable)
                rit.setCheckState(0, Qt.Unchecked if row["id"] in self.hidden_roof_ids else Qt.Checked)
                lock_tip = "locked to walls" if row.get("roof_locked") else "free of walls"
                rit.setToolTip(0, f"{roof_label} roof of {bld_label}\n{lock_tip} · untick to hide roof · right-click for more")
                tree.addTopLevelItem(rit)
                rit.setSelected(row["id"] == sel_roof_id)
        self._add_model_tree_items(tree, out)
        if hasattr(self, "_add_map_tree_item"):  # the satellite map under the design: a tick to show or hide it
            self._add_map_tree_item(tree)
        if out["other_stickers"]:
            g = QtWidgets.QTreeWidgetItem(["Other stickers", ""])
            g.setData(0, Qt.UserRole, ("group", None))
            g.setFlags(Qt.ItemIsEnabled)
            for s in out["other_stickers"]:
                g.addChild(sticker_item(s))
            tree.addTopLevelItem(g)
            g.setExpanded(True)
        self._nest_tree_groups(tree, open_groups)  # rows of grouped things go under their group's row
        for it in self._tree_items():
            kind, key = self._tree_key(it)
            if kind == "sticker" and key == current_sticker:
                it.setSelected(True)
        tree.blockSignals(False)
        if hasattr(self, "_outliner_follow"):
            self._outliner_follow()

    def _tree_selection_changed(self):
        if self._tree_busy:
            return
        keys = [self._tree_key(it) for it in self.scene_tree.selectedItems()]
        bids = [k for kind, k in keys if kind == "building"]
        rids = [k for kind, k in keys if kind == "roof"]
        mids = [k for kind, k in keys if kind == "model"]
        stickers = [k for kind, k in keys if kind == "sticker"]
        gids = [k for kind, k in keys if kind == "grp"]
        self._tree_busy = True
        try:
            if gids:  # a group's row selects all of it
                for gid in gids:
                    b, m = self.project.group_items(gid)
                    bids += sorted(b)
                    mids += sorted(m)
            if stickers:
                self.placed_list.setCurrentRow(stickers[-1])
            if rids and not bids and not mids and not gids and len(rids) == 1:
                self.selected_models = set()
                self._model_selection_changed()
                self.select_roof(rids[0])
                return
            if getattr(self, "selected_roof", None) is not None:
                self.selected_roof = None
            if rids:
                bids = list(dict.fromkeys(bids + rids))
            if bids or mids or not stickers:
                self.bld_list.clearSelection()
                for i in range(self.bld_list.count()):
                    item = self.bld_list.item(i)
                    if item.data(Qt.UserRole) in bids:
                        item.setSelected(True)
                self.selected_models = set(mids)
                self._model_selection_changed()
                self._sync_selected_building_box()
                self.render_outlines()
        finally:
            self._tree_busy = False

    def _select_tree_from_lists(self, *_):
        if self._tree_busy:
            return
        self._tree_busy = True
        try:
            selected, current = set(self._selected_building_ids()), self.placed_list.currentRow()
            rb = self.selected_roof_building() if hasattr(self, "selected_roof_building") else None
            sel_roof_id = rb.id if rb is not None else None
            self.scene_tree.blockSignals(True)
            for it in self._tree_items():
                kind, key = self._tree_key(it)
                if kind == "grp":
                    gb, gm = self.project.group_items(key)
                    it.setSelected(bool(gb or gm) and gb <= selected and gm <= self.selected_models
                                   and sel_roof_id is None)
                    continue
                if kind == "roof":
                    it.setSelected(key == sel_roof_id)
                elif kind == "building":
                    it.setSelected(key in selected and key != sel_roof_id)
                else:
                    it.setSelected((kind == "sticker" and key == current)
                                   or (kind == "model" and key in self.selected_models))
            self.scene_tree.blockSignals(False)
            self.scene_tree.viewport().update()
        finally:
            self._tree_busy = False

    def _tree_item_changed(self, item, _column):
        kind, bid = self._tree_key(item)
        if kind == "map":
            return self._map_tree_item_changed(item)
        if kind == "model":
            return self._model_tree_item_changed(item, bid)
        if kind == "grp":
            return self._group_tree_changed(item, bid)
        if kind == "roof":
            b = self.project.building(bid)
            if b is None or b.roof is None:
                return
            visible = item.checkState(0) == Qt.Checked
            if visible == (bid in self.hidden_roof_ids):  # the tick box changed
                self.set_roof_hidden(bid, not visible)
            return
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

    def set_roof_hidden(self, bid, hidden=True):
        bid = int(bid)
        (self.hidden_roof_ids.add if hidden else self.hidden_roof_ids.discard)(bid)
        self.render_model()
        self.render_outlines()
        self.render_stickers()
        self.statusBar().showMessage(f"Roof of Building #{bid} {'hidden' if hidden else 'shown'}")
        self._sync_selected_building_box()
        if hasattr(self, "_tree_timer"):
            self._tree_timer.start()

    def show_all_buildings(self):
        self.hidden_ids.clear()
        self.hidden_roof_ids.clear()
        self.render_model()
        self.render_outlines()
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

    def zoom_to_roof(self, bid):
        b = self.project.building(bid)
        if b is None or b.roof is None:
            return
        V = np.asarray(b.roof.solid.vertices, float)
        if not len(V):
            return self.zoom_to_building(bid)
        lo, hi = V.min(axis=0), V.max(axis=0)
        pad = 0.2 * max(float(hi[0] - lo[0]), float(hi[1] - lo[1]), float(hi[2] - lo[2]), 1.0)
        bounds = (lo[0] - pad, hi[0] + pad, lo[1] - pad, hi[1] + pad, lo[2] - pad * 0.5, hi[2] + pad)
        for v in self.order:
            self._fit_view(v, bounds)
        self.plotter.render()

    def _tree_menu(self, pos):
        item = self.scene_tree.itemAt(pos)
        if item is None:
            return
        kind, key = self._tree_key(item)
        menu = QtWidgets.QMenu(self)
        rows = self.scene_tree.selectedItems()
        if item in rows and len(rows) > 1:  # several rows picked: merge them into one
            merge = menu.addAction(f"Merge {len(rows)} into one", self.merge_selected)
            merge.setToolTip("Their models become one model (Ctrl+J); Ctrl+Z undoes it")
            merge.setEnabled(self._can_merge())
            menu.addSeparator()
        if kind == "grp":
            self._group_tree_menu(menu, key)
        if kind in ("building", "part"):
            bid = key
            menu.addAction("Zoom to", lambda: self.zoom_to_building(bid))
            menu.addAction("Show" if bid in self.hidden_ids else "Hide",
                           lambda: (self.set_building_hidden(bid, bid not in self.hidden_ids), self._tree_timer.start()))
            if kind == "building":
                menu.addAction("Rename", lambda: self.scene_tree.editItem(item, 0))
                b = self.project.building(bid)
                if self._loose(bid) and bid not in self.project.locked_items()[0]:
                    if can_explode(b):
                        menu.addAction("Explode", lambda: (self._set_selection({bid}, set()), self.explode_selected()))
                    if b is not None and b.exploded:
                        menu.addAction("Make Whole",
                                       lambda: (self._set_selection({bid}, set()), self.make_whole_selected()))
            menu.addSeparator()
            menu.addAction("Delete building", lambda: (self._select_building(bid), self.delete_buildings()))
        elif kind == "roof":
            bid = key
            b = self.project.building(bid)
            if b is not None and b.roof is not None:
                menu.addAction("Zoom to roof", lambda: self.zoom_to_roof(bid))
                menu.addAction("Show roof" if bid in self.hidden_roof_ids else "Hide roof",
                               lambda: (self.set_roof_hidden(bid, bid not in self.hidden_roof_ids),
                                        self._tree_timer.start()))
                self._roof_lock_menu_item(menu, b)
                menu.addSeparator()
                menu.addAction("Delete roof", lambda: (self.select_roof(bid), self.delete_selected_roof()))
        elif kind == "model":
            mid = key
            menu.addAction("Zoom to", lambda: (self._select_model(mid), self.zoom_to_selection()))
            menu.addAction("Show" if mid in self.hidden_models else "Hide",
                           lambda: (self.set_model_hidden(mid, mid not in self.hidden_models), self._tree_timer.start()))
            menu.addAction("Rename", lambda: self.scene_tree.editItem(item, 0))
            self._model_lock_action(menu, [mid])  # Lock / Unlock (ui/cadtools.py)
            self._map_round_photo_action(menu, [mid])  # a photo locked in its place: its map (ui/maplayer.py)
            m = self.project.model(mid)
            if (m is not None and sum(1 for p in m.parts if len(p.faces)) > 1
                    and self.project.owner_of("model", mid) == self.edit_context):
                menu.addAction("Explode into parts",
                               lambda: (self._set_selection(set(), {mid}), self.explode_selected()))
            menu.addSeparator()
            menu.addAction("Delete model", lambda: self.delete_items([], [mid]))
        elif kind == "sticker":
            if 0 <= key < len(self.project.stickers):
                menu.addAction("Zoom to", lambda: self.zoom_to_items(stickers=[self.project.stickers[key]]))
            menu.addAction("Delete sticker", lambda: (self.placed_list.setCurrentRow(key), self.delete_sticker()))
        if self.hidden_ids or self.hidden_roof_ids:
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
            self._pet_react("build")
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
        st = self.current_sticker()
        keep = set(ids) | ({st.building_id} if st is not None else set())
        if self.selected_wall is not None and self.selected_wall[0] not in keep:
            self.selected_wall = None
        self._sync_selected_building_box(ids)
        self.render_outlines()
        if hasattr(self, "render_photo_grips"):
            self.render_photo_grips()

    def _sync_selected_building_box(self, ids=None):
        """The "Selected building" part of the Buildings page: name, height, Delete and Hide / Show."""
        ids = self._selected_building_ids() if ids is None else ids
        one = self.project.building(ids[0]) if len(ids) == 1 else None
        self.sel_box.setEnabled(bool(ids))
        if one is not None:
            name = one.name or f"Building #{one.id}"
            self.sel_title.setText(elide(name, 30))  # a long name must not widen the panel
            self.sel_title.setToolTip(name)
        else:
            self.sel_title.setText(f"{len(ids)} buildings selected" if ids else "Selected building")
            self.sel_title.setToolTip("")
        self.bld_name.setEnabled(one is not None)
        self.bld_name.setText(one.name if one is not None else "")
        self.bld_name.setPlaceholderText(f"Building #{one.id}" if one is not None else "Click a building first")
        hidden = bool(ids) and all(bid in self.hidden_ids for bid in ids)
        self.hide_bld.setText("Show" if hidden else "Hide")
        self._refresh_sections()
        self._refresh_chip()
        self._refresh_wall_bar()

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
        for bid in ids:
            self.hidden_roof_ids.discard(bid)
        self.project.remove_buildings(ids)  # their stickers go too
        self.placed_list.setCurrentRow(-1)
        self._after_model_change(select=[])

    def set_building_height(self):
        from . import overlap

        ids = self._selected_building_ids()
        if not ids:
            return
        want_h = float(self.bld_height.value())
        clamped_note = None
        for i, bid in enumerate(ids):  # one undo step for the whole selection
            h = want_h
            b = self.project.building(bid)
            if b is not None:
                h, blocker = self._overlap_clamp_height(b, h, ignore_buildings=ids)
                if blocker is not None:
                    clamped_note = overlap.stopped_msg(blocker)
            self.project.set_building_height(bid, h, checkpoint=(i == 0))
        if clamped_note:
            self._hint(clamped_note)
            self.statusBar().showMessage(clamped_note)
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
        self._pet_react("build")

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
            return self.library_panel.add_image(name, image, category)
        except OSError as e:
            self._hint(f"Could not save '{name}' in the sticker library: {e}")
            return None

    def _library_picked(self, item):
        """A tile was chosen: the next click on a wall places it."""
        if self.library_panel.paste_box.in_preview() and item.path != self._pasted_path:
            self.library_panel.paste_box.close_preview()  # the preview's Size is for the pasted picture only
        self.placed_list.setCurrentRow(-1)
        self._library_changed(self.lib_list.currentRow())
        self.set_mode("place")
        self.refresh_steps()

    def add_library_images(self):
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(self, "Sticker images", "", IMAGE_FILTER)
        for p in paths:
            self._guard(lambda p=p: self.add_library_image(Path(p).stem, load_image(p)))

    def _clipboard_mime(self):
        """What was copied (tests hand in their own instead of the real clipboard)."""
        return QtWidgets.QApplication.clipboard().mimeData()

    def _add_pasted_picture(self, pic):
        """A pasted picture goes in the library like an uploaded one, picked so the next click on a wall or roof
        places it; the paste box then shows it with the size it will have on the wall."""
        item = self.add_library_image(pic.name, pic.image)
        if item is None:  # it couldn't be saved (the hint says why)
            return
        self._pasted_path, self._pasted_name = item.path, item.name
        self.library_panel.paste_box.show_preview(item.image, item.name)
        self._sync_paste_preview()

    def _sync_paste_preview(self, *_):
        """The paste box's preview shows the size the next click uses (or the selected sticker's, when that one is
        of the pasted picture); selecting a sticker of another picture closes it, so its Size never resizes that."""
        box = self.library_panel.paste_box
        if not box.in_preview():
            return
        if self._pasted_path is None or not Path(self._pasted_path).exists():  # its tile is gone from the library
            box.close_preview()
            return
        st = self.current_sticker()
        if st is not None and st.name != self._pasted_name:
            box.close_preview()
            return
        box.set_size(self.s_w.value(), self.s_h.value())

    def paste_sticker(self) -> bool:
        """Ctrl+V on the Stickers page: the copied picture becomes a sticker ready to place; when nothing copied is a
        picture, the view says how to copy one. Other steps and Present leave Ctrl+V alone."""
        if self.is_presenting or self.tabs.currentIndex() != 2:
            return False
        box = self.library_panel.paste_box
        if box.paste():
            return True
        self._hint(box.message.text())
        return False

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
        item = self.library_panel.current() if st is None else None  # one picture, not the whole library
        img = st.image if st is not None else (item.image if item is not None else None)
        return img.shape[0] / img.shape[1] if img is not None else None

    # ------------------------------------------------------------------ sticker editing
    def current_sticker(self):
        row = self.placed_list.currentRow()
        return self.project.stickers[row] if 0 <= row < len(self.project.stickers) else None

    def set_mode(self, mode):
        """Switch the tool used by the left mouse button (tool rail, ☰ Tools menu and shortcuts)."""
        if self.is_presenting:
            return
        if getattr(self, "click_mode", None) == "frame_draw" and mode != "frame_draw" and hasattr(self, "_mf_stop_draw"):
            self._mf_p0 = None
            self._mf_clear_preview()
            dlg = getattr(self, "_manual_framing_dialog", None)
            if dlg is not None and dlg.draw_toggle_btn.isChecked():
                dlg.draw_toggle_btn.blockSignals(True)
                dlg.draw_toggle_btn.setChecked(False)
                dlg.draw_toggle_btn.setText("Draw Beam / Rafter in 3D View (Click A → B)")
                dlg.draw_toggle_btn.blockSignals(False)
        self._cancel_active_drag()
        self._cancel_drawing()
        self._circle_center = None
        self._last_drag = None
        self._placing = None
        self.cancel_photo_place(quiet=True)
        if self.is_texture_positioning():
            self.cancel_texture_position()
        if self._axes_pick is not None:  # Esc while setting component axes: back to the box
            dlg, self._axes_pick = self._axes_pick["dialog"], None
            dlg.show()
        if self.command_running:  # picking another tool stops a typed command
            self.cancel_command()
        if mode != "paint" and getattr(self, "_sample_pick_mode", False):
            self.set_sample_pick_mode(False, quiet=True)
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
            self._hint("This tool works on buildings and models: draw a building, import a model, or Find "
                       "outlines and Build 3D blocks in a scan")
        else:
            self._hint(mode)
        self._refresh_sections()
        self._su_tools_mode_changed(mode)  # ui/sketchup_tools.py
        self._su_freehand_pts = None  # a Freehand stroke under way goes with it (ui/sketchup_draw_tools.py)
        self._cut_mode_changed(mode)  # ui/cuttools.py
        self._room_mode_changed(mode)  # ui/roomtool.py
        self._roof_mode_changed(mode)  # ui/rooftools.py
        self._nav_mode_changed(mode)
        self._sticker_mode_changed(mode)  # the Stickers page's Done button (ui/stickertools.py)
        self._grips_mode_changed(mode)  # Scale's grips (ui/scalegrips.py)
        self._photo_grips_mode_changed(mode)  # Ground photo direct resize/rotate grips (ui/photo_grips.py)
        self._roof_dots_draw()  # the selected roof's corners, in Select and Move (ui/roofdots.py)
        self._freemove_mode_changed(mode)  # Free 3D Move & Tilt bar (ui/freemove_tools.py)
        self._imgplace_mode_changed(mode)  # Interactive 2-click On-Face Image Import (ui/image_place_tools.py)
        self._pg_mode_changed(mode)  # Live 3D On-Face Protractor gizmo (ui/protractor_gizmo.py)
        self._tool_cursor_apply(mode)  # the tool's own mouse pointer over the 3D view (ui/tool_cursors.py)
        if hasattr(self, "_pp_clear"):
            self._pp_clear()
        if hasattr(self, "_clear_label_hover"):
            self._clear_label_hover(render=False)

    def view_menu_at(self, x, y):
        """Right-click menu: adds SketchUp Texture -> Position (4 Pins) & Reset Position on buildings and models."""
        menu = super().view_menu_at(x, y)
        hit = self._model_hit(x, y)
        bids, mids = self._selection()
        has_target = (
            (hit is not None and (hit.get("bid") is not None or hit.get("mid") is not None))
            or bool(bids)
            or bool(mids)
        )
        if has_target and hasattr(self, "begin_texture_position"):
            tex_menu = None
            for act in menu.actions():
                sub = act.menu()
                if sub is not None and sub.title().replace("&", "") == "Texture":
                    tex_menu = sub
                    break
            if tex_menu is None:
                tex_menu = QtWidgets.QMenu("Texture", menu)
                first_sep = next((a for a in menu.actions() if a.isSeparator()), None)
                if first_sep is not None:
                    menu.insertMenu(first_sep, tex_menu)
                else:
                    menu.addMenu(tex_menu)
            pos_act = tex_menu.addAction(
                "Position (4 Pins)",
                lambda _=False, h=hit: self.begin_texture_position(h),
            )
            pos_act.setToolTip("SketchUp 4-Pin Texture Positioner: Move, Scale/Rotate, Shear, Distort (POSTEX)")

            def _reset_tex(h=hit):
                if self.is_texture_positioning():
                    self.reset_texture_position()
                elif self.begin_texture_position(h):
                    self.reset_texture_position()
                    self.finish_texture_position()

            reset_act = tex_menu.addAction("Reset Position", _reset_tex)
            reset_act.setToolTip("Reset texture alignment back to 1:1 face fit")
        return menu

    def escape_pressed(self):
        if self.is_texture_positioning():
            self.cancel_texture_position()
            return
        if self.is_placing_image():
            self._imgplace_cancel()
            return
        super().escape_pressed()

    def _tool_chosen(self, mode):
        if mode == "rect" and self.is_texture_positioning():
            if self._texpos_key("R"):
                act = self.tool_actions.get(self.click_mode)
                if act is not None:
                    act.setChecked(True)
                return
        if hasattr(self, "_pp_clear"):
            self._pp_clear()
        super()._tool_chosen(mode)

    def _hold_lock_on(self, key) -> bool:
        if self.is_texture_positioning() and key == Qt.Key_Shift:
            return self._texpos_key(key)
        if self.click_mode in ("protractor", "rotatebld", "rrect") and key in (Qt.Key_Shift, Qt.Key_Alt):
            return self._pg_toggle_plane_lock(True)
        return super()._hold_lock_on(key)

    def _hold_lock_off(self, key) -> bool:
        if self.click_mode in ("protractor", "rotatebld", "rrect") and key in (Qt.Key_Shift, Qt.Key_Alt):
            return self._pg_toggle_plane_lock(False)
        return super()._hold_lock_off(key)

    def _width_changed(self, *_):
        aspect = self._current_aspect()
        if self.s_lock.isChecked() and aspect:
            self.s_h.blockSignals(True)
            self.s_h.setValue(self.s_w.value() * aspect)
            self.s_h.blockSignals(False)
        self._sticker_edit()
        self._sync_paste_preview()

    def _height_changed(self, *_):
        aspect = self._current_aspect()
        if self.s_lock.isChecked() and aspect:
            self.s_w.blockSignals(True)
            self.s_w.setValue(self.s_h.value() / aspect)
            self.s_w.blockSignals(False)
        self._sticker_edit()
        self._sync_paste_preview()

    def _sticker_edit(self, *_):
        if self.current_sticker() is not None:
            self._sticker_timer.start()

    def _wrap_toggled(self, on):
        st = self.current_sticker()
        if st is None or st.wrap == bool(on):
            return
        self._guard(self.project.update_sticker, st, wrap=bool(on))
        self._render_sticker(st)
        self._stickers_changed()
        self.statusBar().showMessage(("Sticker wraps round corners" if on else "Sticker stops at the edges")
                                     + " (Ctrl+Z to undo)")

    def _apply_sticker_edits(self):
        st = self.current_sticker()
        if st is None:
            return
        self._guard(self.project.update_sticker, st, width=self.s_w.value(), height=self.s_h.value(),
                    rotation=self.s_rot.value(), opacity=self.s_op.value() / 100)
        self._render_sticker(st)
        self._stickers_changed()

    def _stickers_changed(self):
        """A sticker was resized, moved or removed: the plan, the status chip and the wall bar follow."""
        self._refresh_chip()
        self._refresh_wall_bar()
        self.render_plan()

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
        b = self.project.building(st.building_id) if st is not None and st.building_id is not None else None
        if b is not None:
            k = sticker_wall(building_walls(b.polygon), st.center, st.normal)
            self.selected_wall = (b.id, k) if k is not None else None
        elif self.selected_wall is not None and self.selected_wall[0] not in self._selected_building_ids():
            self.selected_wall = None
        self._refresh_sections()
        self._refresh_chip()
        self._refresh_wall_bar()
        if any(self._is_plan(v) for v in self.order):
            self.render_plan()
            self.plotter.render()
        self._sync_paste_preview()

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
        self._stickers_changed()
        self.plotter.render()

    def keyPressEvent(self, e):
        if self.is_texture_positioning() and self._texpos_key(e):
            e.accept()
            return
        if self.click_mode in ("protractor", "rotatebld", "rrect") and e.key() in (Qt.Key_Shift, Qt.Key_Alt) and not e.isAutoRepeat():
            self._pg_toggle_plane_lock(True)
        if self.click_mode in ("protractor", "rrect") and self._pg_arrow_key(e.key()):
            e.accept()
            return
        if e.key() == Qt.Key_Delete and self.placed_list.hasFocus():
            self.delete_sticker()
        else:
            super().keyPressEvent(e)

    def keyReleaseEvent(self, e):
        if self.click_mode in ("protractor", "rotatebld", "rrect") and e.key() in (Qt.Key_Shift, Qt.Key_Alt) and not e.isAutoRepeat():
            self._pg_toggle_plane_lock(False)
        super().keyReleaseEvent(e)

    # ------------------------------------------------------------------ mouse on the 3D view
    # A click (press + release without moving) is a tool action: select, draw, measure, paint or place.
    # Drag tools (Push/Pull, Move, Rotate, Move sticker) take the mouse when pressed on the model and
    # hold the camera still until release; a press anywhere else orbits the view as usual.
    def _abort(self, name):
        self.plotter.iren.interactor.GetCommand(self._obs[name]).SetAbortFlag(1)

    def _on_left_press(self, obj, _event):
        if hasattr(self, "_hover_pacer"):
            self._hover_pacer.cancel()
        if hasattr(self, "_drag_pacer"):
            self._drag_pacer.cancel()
        x, y = obj.GetEventPosition()
        self._press_pos = (x, y)
        if self._held_press(x, y):  # the second click puts down what follows the mouse (ui/click_drags.py)
            self._abort("press")
            return
        if self.is_texture_positioning() and self._texpos_press(x, y):
            self._abort("press")
        elif self._photo_place_press(x, y):
            self._abort("press")
        elif self.click_mode in ("select", "movebld") and self._begin_photo_grip_drag(x, y):
            self._abort("press")
        elif self.click_mode == "select" and self._begin_select_drag(x, y):
            self._abort("press")
        elif self.click_mode == "select" and self._begin_select_move(x, y):  # on what is selected: a drag moves it
            self._abort("press")
        elif self.click_mode == "select" and self._begin_box_select(x, y):  # SketchUp: a drag draws a selection box
            self._abort("press")
        elif self.click_mode == "lasso" and self._begin_box_select(x, y, lasso=True):  # a free loop (extension_tools)
            self._abort("press")
        elif self.click_mode == "room" and self._room_press(x, y):  # a room's box or a Wall pull (ui/roomtool.py)
            self._abort("press")
        elif self.click_mode == "eraser" and self._begin_eraser_drag(x, y):  # click or drag-erase guides/labels
            self._abort("press")
        elif self.click_mode == "freehand" and self._su_draw_press(x, y):  # the stroke under way
            self._abort("press")
        elif self._size_box_press(x, y):  # Move / Rotate / Scale: a size label, typed into (ui/sizeboxes.py)
            self._abort("press")
        elif self.click_mode in DRAG_TOOLS and self._begin_drag(x, y):
            self._abort("press")
        if self._drag is not None and hasattr(self, "_pp_clear"):
            self._pp_clear()
        if self._drag is not None and hasattr(self, "_clear_label_hover"):
            self._clear_label_hover(render=False)

    def _on_mouse_leave(self, _obj, _event):
        if hasattr(self, "_pp_clear"):
            self._pp_clear()
        need_render = self._roof_dot_mark(None)
        if hasattr(self, "_clear_label_hover"):
            if getattr(self, "_hover_label", None) is not None or "label_hover_box" in getattr(getattr(self, "plotter", None), "actors", {}):
                self._clear_label_hover(render=False)
                need_render = True
            else:
                self._clear_label_hover(render=False)
        actors = getattr(getattr(self, "plotter", None), "actors", {})
        if hasattr(self, "_infer_clear"):
            if getattr(self, "_infer_render_key", None) is not None or "infer_label-labels" in actors:
                self._infer_clear(render=False)
                need_render = True
        if hasattr(self, "_clear_marker"):
            if (getattr(self, "_marker_key", None) is not None
                    or "osnap_marker" in actors
                    or "osnap_label-labels" in actors):
                self._clear_marker()
                need_render = True
        if hasattr(self, "_clear_axis_guide"):
            if (getattr(self, "_axis_key", None) is not None
                    or "axis_guide" in actors
                    or "axis_label-labels" in actors):
                self._clear_axis_guide()
                need_render = True
        if need_render:
            self.plotter.render()

    def _drag_update_paced(self, x, y):
        if self._drag is not None:
            self._drag_update(x, y)

    def _hover_update_paced(self, x, y):
        if self._drag is not None or getattr(self, "is_presenting", False):
            return
        if self.is_placing_image():
            with self.glass.held(), one_redraw(self):
                self._imgplace_move(x, y)
            self._pp_hover(x, y)
            return
        # the preview, axis guide, snap marker and ghosts below each drew a frame of their own (up to four a move):
        # one at the end is enough. The glass panels read that frame once the mouse rests (a preview changes nothing
        # they show, and each read waits for the graphics card).
        with self.glass.held(), one_redraw(self):
            if self._draw_pts or self._tape_start is not None or self._face_draw is not None:
                self._update_preview(x, y)  # (a Line, Rectangle or Offset on a wall follows the mouse too)
            elif getattr(self, "_photo_grip_key", None) is not None and self._photo_grip_cursor(x, y):
                pass
            elif self._handles_key is not None:
                self._handle_cursor(x, y)
            self._cad_mouse_move(x, y)
            self._sketch_mouse_move(x, y)
            self._design_mouse_move(x, y)
            self._preset_mouse_move(x, y)
            self._warehouse_mouse_move(x, y)
            self._ornament_mouse_move(x, y)
            self._su_tools_move(x, y)
            self._arc3_move(x, y)  # 3 Point Arc (ui/arc3.py)
            self._su_draw_move(x, y)  # Freehand, Arc and Pie (ui/sketchup_draw_tools.py)
            self._cut_move(x, y)
            self._room_move(x, y)  # the Room tool's second corner (ui/roomtool.py)
            self._mf_mouse_move(x, y)  # Manual 3D Framing stick preview (ui/manual_framing_dialog.py)
            if self.click_mode in ("select", "eraser") and hasattr(self, "_hover_label_update"):
                self._hover_label_update(x, y)
            self._roof_dot_hover(x, y)
        # Live 3D inference pinpoint dot overlay (zero extra VTK redraws; _tape_point already updated it mid-measure)
        if not (self.click_mode == "tape" and self._tape_start is not None and getattr(self, "_guide", None) is None):
            self._pp_hover(x, y)

    def _on_mouse_move(self, obj, _event):
        x, y = obj.GetEventPosition()
        if self._drag is not None and self._held_move(x, y):  # a shaky click, or the view turned on the way
            return
        if self._drag is not None:
            self._drag_pacer.push(x, y)
            if self.synchronous:  # a scripted run or a test reads the result right after the move
                self._drag_pacer.flush()
            self._abort("move")
            return
        if self._photo_place_move(x, y):
            self._abort("move")
            return
        if self.is_texture_positioning():
            self._last_mouse = (x, y)
            if self._texpos_move(x, y):
                self._abort("move")
            return
        if self.is_placing_image():
            self._last_mouse = (x, y)
            if self.synchronous:
                self._hover_update_paced(x, y)
            else:
                self._hover_pacer.push(x, y)
            return
        self._last_mouse = (x, y)
        # Fast path when moving the cursor idly in passive modes with no active drawing/handles/CAD prompt:
        # avoids context-manager and glass-hold churn at 60-120 Hz.
        _label_hover_needed = (
            self.click_mode in ("select", "eraser")
            and (
                bool(getattr(self.project, "measurements", ()))
                or bool(getattr(self.project, "guides", ()))
                or bool(getattr(self.project, "guide_points", ()))
                or getattr(self, "_hover_label", None) is not None
            )
        )
        if (
            self.click_mode in ("select", "present", "orbit", "pan", "zoom", "look", "walk",
                                "paint", "place", "eraser", "roof")
            and not _label_hover_needed
            and not self._draw_pts
            and self._tape_start is None
            and self._face_draw is None
            and self._handles_key is None
            and getattr(self, "_photo_grip_key", None) is None
            and getattr(self, "_photo_place", None) is None
            and getattr(self, "_ask", None) is None
            and getattr(self, "_cut", None) is None
            and getattr(self, "_su_state", None) is None
            and getattr(self, "_axes_pick", None) is None
            and getattr(self, "_placing", None) is None
        ):
            if self.click_mode == "paint" and hasattr(self, "_paint_hover"):
                self._paint_hover(x, y)  # the face a click would paint (ui/inge_paint.py)
            self._roof_dot_hover(x, y)
            return
        if self.synchronous:
            self._hover_update_paced(x, y)
        else:
            self._hover_pacer.push(x, y)

    def _on_left_release(self, obj, _event):
        """Release seen by the interactor: ends drags (the camera never had the mouse then)."""
        if self.is_texture_positioning() and self._texpos_release(*obj.GetEventPosition()):
            self._press_pos = None
            self._abort("release")
            return
        if self._photo_place_release(*obj.GetEventPosition()):
            self._abort("release")
            return
        if self._drag is not None:
            if hasattr(self, "_drag_pacer"):
                self._drag_pacer.flush()
            if self._drag is not None and self._held_release(*obj.GetEventPosition()):
                pass  # a click: it follows the mouse until the next one (ui/click_drags.py)
            elif self._drag is not None:
                self._end_drag()
            else:
                self._drag_proxy_cleanup()
                self._press_pos = None
            self._abort("release")
            return
        if self.click_mode == "freehand" and self._su_draw_release(*obj.GetEventPosition()):
            self._press_pos = None  # the stroke's end, not a click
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
        QtCore.QTimer.singleShot(0, self, lambda: self.click_at(x, y, ctrl))

    # ---- what is under the mouse
    def _pick(self, x, y, actors):
        """(actor, cell id, position, unit normal) under display point (x, y), or None."""
        actors = [a for a in actors if a is not None]
        if not actors:
            return None
        self.picker.InitializePickList()
        for a in actors:
            self.picker.AddPickList(a)
        ren = self._renderer_at(x, y)
        if not self.picker.Pick(x, y, 0, ren):
            return None
        front = depth_order.seen_first(self.picker)
        if front is not None:  # two walls in the same place: the one seen (the painted one) is the one clicked
            self.picker.InitializePickList()
            self.picker.AddPickList(front)
            if not self.picker.Pick(x, y, 0, ren):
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
        """The sticker under the mouse; a sign in front of a facade picture (backdrop) wins over the picture."""
        by_actor = {_addr(a): st for st in self.project.stickers if (a := self.sticker_actors.get(id(st)))}
        fronts = [a for st in self.project.stickers if not getattr(st, "backdrop", False)
                  and (a := self.sticker_actors.get(id(st)))]
        hit = self._pick(x, y, fronts) if fronts and len(fronts) < len(by_actor) else None
        if hit is None:
            hit = self._pick(x, y, list(self.sticker_actors.values()))
        return None if hit is None else by_actor.get(_addr(hit[0]))

    def _model_hit(self, x, y):
        """{"bid", "pos", "normal"} for the model under the mouse (bid is None for plain meshes)."""
        if self._in_plan(x, y):  # the plan has no 3D blocks to pick: use the footprints on the ground
            p = self._ground_point(x, y)
            bid = self._footprint_at(None if p is None else p[:2])
            if bid is None:
                return None
            return {"bid": bid, "pos": np.array([p[0], p[1], self.project.building(bid).base_z]),
                    "normal": np.array([0.0, 0.0, 1.0])}
        hit = self._pick(x, y, self.model_actors)
        if hit is None:
            return None
        actor, cell, pos, n = hit
        bid, mid, addr, found, part, roof, face_key = None, None, _addr(actor), None, None, False, None
        for i, (a, obj) in enumerate(zip(self.model_actors, self.model_objs)):
            if _addr(a) != addr:
                continue
            found = obj
            if obj.building_ids is not None and 0 <= cell < len(obj.building_ids):
                bid = int(obj.building_ids[cell])
                rp = getattr(obj, "roof_part", None)  # a triangle of the building's roof piece (roofs.py)
                roof = rp is not None and 0 <= cell < len(rp) and bool(rp[cell])
                fks = getattr(obj, "face_keys", None)
                if fks is not None and 0 <= cell < len(fks) and fks[cell]:
                    face_key = str(fks[cell])
            if getattr(obj, "model_id", None) is not None:
                mid = int(obj.model_id)
                # which of its parts (a door's leaf, frame, glass ...): a model is drawn one surface per part
                part = sum(1 for o in self.model_objs[:i] if getattr(o, "model_id", None) == mid)
        # obj / cell: the surface and triangle clicked (Sample Paint copies the real picture there)
        return {"bid": bid, "mid": mid, "pos": pos, "normal": n, "obj": found, "cell": cell, "part": part,
                "roof": roof, "face_key": face_key}

    def _footprint_at(self, xy):
        """The visible building whose footprint holds the point (the smallest one, e.g. a tower on a roof)."""
        if xy is None:
            return None
        pt = shapely.Point(float(xy[0]), float(xy[1]))
        inside = [b for b in self.project.buildings if b.id not in self.hidden_ids and b.polygon.contains(pt)]
        return min(inside, key=lambda b: b.polygon.area).id if inside else None

    def _plan_select(self, x, y, ctrl=False):
        """Select in a plan view: near a wall edge picks that wall too; inside a footprint picks the building."""
        p = self._ground_point(x, y)
        if p is None:
            return False
        ren = self._view_at(x, y).renderer
        mpp = 2 * ren.GetActiveCamera().GetParallelScale() / max(ren.GetSize()[1], 1)
        xy = np.asarray(p[:2], float)
        hit = nearest_wall(self.project.buildings, xy, 8 * mpp, skip=self.hidden_ids)
        if hit is not None:
            if hit[0] not in self._selected_building_ids():
                self._select_building(hit[0], toggle=ctrl)
            self.focus_wall(*hit)  # as if the wall's chip were clicked: the 3D view turns to it
            return True
        bid = self._footprint_at(xy)
        if bid is not None:
            self._select_building(bid, toggle=ctrl)
            return True
        if not ctrl:
            self.bld_list.clearSelection()
            self.placed_list.setCurrentRow(-1)
        return False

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

    def _is_ground_model(self, m) -> bool:
        """True when *m* is a flat ground photo (GeoTIFF / image) or map ground plate."""
        if m is None:
            return False
        return is_photo_ground(m) or str(getattr(m, "source", "") or "").startswith("map-photo:")

    def _is_ground_model_hit(self, hit) -> bool:
        """True when *_model_hit* landed on a flat ground photo or map ground plate rather than a 3D solid."""
        if hit is None or hit.get("bid") is not None or hit.get("mid") is None:
            return False
        return self._is_ground_model(self.project.model(hit["mid"]))

    def _ground_surface_z(self) -> float:
        """Visible ground surface elevation (top of any visible ground photo, else ground_z)."""
        return self._ground_overlay_z(self.project.ground_z(), lift=0.0)

    def _ground_overlay_z(self, base_z=None, lift: float = 0.002) -> float:
        """Elevation for ground drawing previews and snap markers, kept above any visible ground photo."""
        z = float(self.project.ground_z() if base_z is None else base_z)
        hidden_m = self._hidden_now()[1] if hasattr(self, "_hidden_now") else set(getattr(self, "hidden_models", ()))
        for m in getattr(self.project, "models", ()) or ():
            if m.id in hidden_m or not self._is_ground_model(m):
                continue
            try:
                top = float(m.bounds()[1][2])
            except Exception:
                continue
            if np.isfinite(top) and top > z and (top - z) <= 5.0:
                z = top
        return z + float(lift)

    @staticmethod
    def _keep_line_on_its_face(actor, chosen: bool = False) -> None:
        """Building lines are drawn only a little nearer to the eye than their faces: VTK's usual 4 units are 40 cm at
        30 m from the eye, and the edges under a roof showed through its tiles (depth_order.py)."""
        depth_order.line_on_face(actor, chosen)

    @staticmethod
    def _pull_line_in_front(actor) -> None:
        """Give preview and snap line actors depth priority over coplanar ground photos and faces."""
        mapper = None if actor is None else getattr(actor, "mapper", None)
        if mapper is None and actor is not None and hasattr(actor, "GetMapper"):
            mapper = actor.GetMapper()
        if mapper is not None and hasattr(mapper, "SetRelativeCoincidentTopologyLineOffsetParameters"):
            mapper.SetRelativeCoincidentTopologyLineOffsetParameters(-2.0, -8.0)

    def _ground_point(self, x, y):
        o, d = self._display_ray(x, y)
        hit = ray_plane_z(o, d, self._ground_surface_z())
        if hit is None:
            return None
        return np.array([hit[0], hit[1], float(self.project.ground_z())], dtype=float)

    def _snap_step(self) -> float:
        return float(self.snap.currentData() or 0.0)

    def _snap_xy(self, xy):
        step = self._snap_step()
        if not step:
            return np.asarray(xy, float)[:2]
        if getattr(self, "_outline_corners", None) is None:
            self._outline_corners = OutlineCorners()  # read once until an outline changes
        verts = self._outline_corners(self.project.buildings)
        radius = min(0.20, max(0.05, step * 1.5))
        turned = self._turned_grid()  # turned drawing axes, or a Rectangle lined up with an edge (ui/rectaxes.py)
        if turned is not None:
            return rectdraw.grid_snap(xy, step, *turned, vertices=verts, radius=radius)
        return np.array(snap_point(xy, grid=step, vertices=verts, radius=radius))

    # ---- clicks
    def click_at(self, x, y, ctrl=False, shift=None, keys=True):
        """A click at display coordinates (x, y), handled by the current tool (*shift* None: as the mouse had it)."""
        mode = self.click_mode
        if mode == "select" and keys:  # SketchUp: Ctrl adds, Shift adds or takes out (su_keys.py)
            done = self._su_select_click(x, y, ctrl, shift)
            if done is not None:
                return done
        if mode == "present":
            if hasattr(self, "_sc_present_click"):
                self._sc_present_click(x, y)
            return False
        if self.is_texture_positioning():
            return False
        if self.is_placing_image():
            double = self._clicked_again(getattr(self, "_imgplace_click_stamp", None), x, y)
            self._imgplace_click_stamp = self._click_stamp(x, y)
            return self._imgplace_click(x, y, double=double)
        if mode == "frame_draw":
            return self._mf_click(x, y, ctrl)
        if self._cad_click(x, y, ctrl):  # a running command takes the click
            return True
        if self._axes_pick is not None:  # Set Component Axes: the origin, then the red axis
            return self._axes_click(x, y)
        if self._placing is not None:  # a copy of a component from the Components panel
            return self._place_click(x, y)
        if mode == "select" and self._size_box_click(x, y):  # a size box of the selected building: type its size
            return True
        if mode == "select" and self.select_label_at(x, y, toggle=ctrl):  # a measurement, dimension or text label (labelpick.py)
            return True
        if mode in CAMERA_MODES:  # Orbit, Pan, Zoom: the drag is the whole tool
            return False
        if mode == "drawaxes":  # Turn axes: the origin, then a point along the new red axis (ui/rectaxes.py)
            return self._draw_axes_click(x, y)
        if mode == "arc3":  # 3 Point Arc: start, a point it passes through, end (ui/arc3.py)
            return self._arc3_click(x, y)
        if mode in SU_DRAW_MODES:  # Freehand, Arc and Pie (ui/sketchup_draw_tools.py)
            return self._su_draw_click(x, y)
        if mode in SU_CLICK_TOOLS or mode in EXT_CLICK_TOOLS:  # Follow Me, 3D Text, Protractor ... (ui/sketchup_tools.py,
            # ui/extension_tools.py)
            return self._su_tools_click(mode, x, y, ctrl)
        if mode == "design":  # a design from the Designs panel: the ground, a wall or a building
            return self._design_click(x, y, ctrl)
        if mode == "preset":  # a community preset (ui/communitytools.py): as its design or component goes
            return self._preset_click(x, y, ctrl)
        if mode == "warehouse":  # a model from the 3D Warehouse (ui/warehousetools.py): the ground or a floor
            return self._warehouse_click(x, y, ctrl)
        if mode == "ornament":  # a piece traced from a photo (ui/ornamenttools.py): a wall or the ground
            return self._ornament_click(x, y, ctrl)
        if mode == "roof":  # a roof piece of the lit type on the building clicked (ui/rooftools.py)
            return self._roof_click(x, y, ctrl)
        if mode == "room":  # the Room tool works on press and release (ui/roomtool.py)
            return self._room_click(x, y, ctrl)
        if mode == "cut":  # a shape on a wall, then pushed in, pulled out or through (ui/cuttools.py)
            return self._cut_click(x, y, ctrl)
        if mode == "line" and self._face_draw is None:
            hit = None if (self._in_plan(x, y) or not self.model_actors) else self._model_hit(x, y)
            if hit is None or hit.get("bid") is None or self._is_ground_model_hit(hit):
                self.set_mode("poly")  # SketchUp's Line on open ground / GeoTIFF: closes into a new building
                self._hint("Line on the ground draws a new face · click the corners, then the first corner or Enter")
                return self._poly_click(x, y)
        if self._in_plan(x, y):
            if mode in ("pushpull", "paint", "place", "move", "section", "line", "offset"):
                self._hint("Use the 3D view for this tool")
                return False
            if mode == "select":
                return self._plan_select(x, y, ctrl)
        if mode in ("circle", "ngon", "eraser", "text", "shape"):
            return self._sketch_click(mode, x, y, ctrl, shift)
        if mode == "rect":
            return self._rect_click(x, y)
        if mode == "poly":
            return self._poly_click(x, y)
        if mode == "tape":
            return self._tape_click(x, y)
        if mode in MODEL_TOOLS and not self.model_actors:
            self._hint("This tool works on buildings and models: draw a building, import a model, or Find "
                       "outlines and Build 3D blocks in a scan")
            return False
        if mode in ("line", "offset"):
            return self._face_tool_click(mode, x, y)
        if mode == "place":
            hit = self._surface_hit(x, y)
            return hit is not None and self._place_sticker(*hit)
        if mode == "paint":
            return self._paint_click(x, y)
        st = self._sticker_at(x, y)
        if st is not None:
            self._select_sticker(st, only=(mode == "select" and not ctrl))
            return True
        if mode == "select" and not ctrl:
            self._unselect_sticker()  # a click on anything else lets the sticker go (ui/stickertools.py)
        hit = self._model_hit(x, y)
        if mode == "select":  # groups: one click selects the whole group, a double click opens it
            done = self._group_click(hit, ctrl, x, y)
            if done is not None:
                return done
        if hit is not None and hit.get("mid") is not None:
            self._select_model(hit["mid"], toggle=ctrl)
            return True
        bid = None if hit is None else hit["bid"]
        if bid is not None:
            if not ctrl:
                self._clear_model_selection()
            if mode == "select" and not ctrl and hit.get("roof"):  # a roof piece: just the roof (ui/roofsel.py)
                if self.select_roof(bid):
                    return True
            self.clear_roof_selection()
            self._select_building(bid, toggle=ctrl)
            return True
        if mode == "select" and not ctrl:
            self.selected_roof = None
            self.bld_list.clearSelection()
            self._clear_model_selection()
        return False

    def _select_sticker(self, st, only=False):
        """Make *st* the selected sticker (*only*: and let go of the buildings and models, so Delete, Move and
        the grips are for the sticker)."""
        i = next((k for k, s in enumerate(self.project.stickers) if s is st), -1)
        if i < 0:
            return
        self.placed_list.setCurrentRow(i)
        if only:
            if self._has_selection():
                self._set_selection(set(), set())
            if getattr(self, "selected_roof", None) is not None:
                self.clear_roof_selection()
        self.statusBar().showMessage(f"Selected sticker '{st.name}' · drag it to move it, pull its grips to resize "
                                     "it, Delete to delete it")

    def _select_building(self, bid, toggle=False):
        gid = self._group_target("building", bid) if self.project.groups else None
        if gid is not None:  # a building in a group: the whole group
            return self.select_group(gid, toggle)
        with one_redraw(self):
            for i in range(self.bld_list.count()):
                item = self.bld_list.item(i)
                if item.data(Qt.UserRole) == bid:
                    if toggle:
                        item.setSelected(not item.isSelected())
                    else:  # in one change: clearing first, then selecting, redrew everything twice
                        self.bld_list.selectionModel().select(self.bld_list.model().index(i, 0),
                                                              QtCore.QItemSelectionModel.ClearAndSelect)
                    self.bld_list.scrollToItem(item)
        n = len(self._selected_building_ids())
        self.statusBar().showMessage(f"{n} building(s) selected · Ctrl+click to add or remove")

    # ---- drawing new buildings
    def _rect_click(self, x, y):
        self._rect_follow(x, y)  # started on an edge: up the wall or over the ground, where the mouse is
        on_face = None if self._in_plan(x, y) else self._face_rect_click(x, y)  # started on a face: draw on it
        if on_face is not None:
            return on_face
        p = self._ground_point(x, y)
        if p is None:
            return False
        base = np.array([*self._draw_pts[0], p[2]]) if self._draw_pts else None
        return self._rect_xy(self._cad_xy(p[:2], base, (x, y))[0])

    def _rect_xy(self, xy):
        """A corner of the Rectangle tool, clicked or typed in the command line."""
        xy = np.asarray(xy, float)[:2]
        if hasattr(self, "_infer_teach_point"):
            self._infer_teach_point(xy)
        if not self._draw_pts:
            self._draw_pts = [xy]
            self._hint(self._rect_started(xy))  # Alt held: from the centre; "@" counts from here (ui/freerect.py)
            return True
        poly = self._rect_poly(xy)  # corner to corner, or from the centre
        self._cancel_drawing()
        return poly.area >= 0.01 and self._create_building(poly)

    def _poly_click(self, x, y):
        p = self._ground_point(x, y)
        if p is None:
            return False
        base = np.array([*self._draw_pts[-1], p[2]]) if self._draw_pts else None
        if not self._poly_xy(self._cad_xy(p[:2], base, (x, y))[0]):
            return False
        if self._draw_pts:
            self._update_preview(x, y)
        return True

    def _poly_xy(self, xy):
        """A corner of the Polygon tool, clicked or typed in the command line."""
        if hasattr(self, "_infer_teach_point"):
            self._infer_teach_point(xy)
        return self._poly_point(xy)  # a straight side, or a curved one after A (ui/sketchtools.py)

    def finish_polygon(self):
        if self.is_texture_positioning():
            return self.finish_texture_position()
        if self.command_running:  # Enter also answers a running command (e.g. ends a selection)
            self._cmd_submit("")
            return True
        if self.click_mode == "cut" and self._cut_typed(""):  # Enter closes a Cut curve or free shape
            return True
        if self.click_mode == "roof" and self._roof_typed(""):  # Enter ends a drawn ridge's points (ui/rooftools.py)
            return True
        if hasattr(self, "_ext_finish") and self._ext_finish():  # ends a Pipe / Copy Along Path path
            return True
        if self.click_mode == "text" and getattr(self, "_text_callout_pending", None) is not None:
            return self._text_callout_commit()
        if self.click_mode == "freehand" and self._su_draw_finish():  # closes a Freehand outline
            return True
        if self.click_mode != "poly" and not self._draw_pts and self._single_group() is not None:
            return self.open_selected_group()  # Enter opens the selected group, as in SketchUp
        if self.click_mode == "poly" and len(self._draw_pts) == 2 and not getattr(self, "_poly_arc", False):
            z = self._flat_z(self._draw_pts[0])
            return self._pd_finish([[*p, z] for p in self._draw_pts], False)  # two points and Enter: a line
        ring = self._poly_ring()  # the corners, with the closing side curved when A is on
        if self.click_mode != "poly" or len(ring) < 3:
            return False
        poly = Polygon(ring).buffer(0)
        self._cancel_drawing()
        if not isinstance(poly, Polygon) or poly.area < 0.01:
            self._hint("That shape crosses itself · try again")
            return False
        return self._create_building(poly)

    def _overlap_hidden(self) -> tuple[set[int], set[int]]:
        if hasattr(self, "_hidden_now"):
            return self._hidden_now()
        return self.project.hidden_items() if hasattr(self.project, "hidden_items") else (set(), set())

    def _overlap_colliders(self, ignore_buildings=(), ignore_models=(), *, include_drawn_faces: bool = True):
        from . import overlap

        hb, hm = self._overlap_hidden()
        return overlap.iter_colliders(
            self.project,
            ignore_buildings=ignore_buildings,
            ignore_models=ignore_models,
            hidden_buildings=hb,
            hidden_models=hm,
            include_drawn_faces=include_drawn_faces,
        )

    def _overlap_notify_blocked(self, blocker: str | None = None):
        from . import overlap

        msg = overlap.BLOCKED_MSG if not blocker else f"{overlap.BLOCKED_MSG} ({blocker})"
        if hasattr(self, "_hint"):
            self._hint(msg)
        if hasattr(self, "statusBar"):
            self.statusBar().showMessage(msg)

    def _overlap_drag_cache(self, d: dict, bids, mids):
        """Cache static and base-pose moving colliders once per drag for fast frame updates."""
        from . import overlap

        cache = d.get("_overlap_cache")
        if cache is None:
            static = self._overlap_colliders(ignore_buildings=bids, ignore_models=mids)
            base = d.get("base")
            moving = (
                overlap.colliders_from_pose(self.project, base, bids, mids)
                if base is not None
                else overlap.mark_on_walls(
                    self.project,
                    [overlap.collider_from_building(self.project.building(i)) for i in bids]
                    + [overlap.collider_from_model(self.project.model(i)) for i in mids
                       if overlap.is_collidable_model(self.project.model(i), self.project)])
            )
            cache = (moving, overlap.let_go(moving, static, d.get("copy")))
            d["_overlap_cache"] = cache
        return cache

    def _overlap_clamp_height(self, b, new_h: float, *, ignore_buildings=()) -> tuple[float, str | None]:
        """Clamp a building's new height *new_h* so its roof never penetrates a model stacked above it."""
        from . import overlap

        if isinstance(b, (int, np.integer)):
            b = self.project.building(int(b))
        if b is None:
            return float(new_h), None
        ign = set(int(i) for i in ignore_buildings) | {int(b.id)}
        static = self._overlap_colliders(ignore_buildings=ign)
        if not static:
            return float(new_h), None
        cur_z1 = max(float(b.roof_z), float(b.top_z) if b.top_z is not None else float(b.roof_z))
        old_h = max(float(b.roof_z) - float(b.base_z), 1e-6)
        if b.solid is not None:
            target_z1 = float(b.base_z) + (cur_z1 - float(b.base_z)) * (float(new_h) / old_h)
        else:
            target_z1 = float(b.base_z) + float(new_h)
        delta_z = target_z1 - cur_z1
        if delta_z <= 1e-9:
            return float(new_h), None
        clamped_dz, blocker = overlap.clamp_push_z(b.polygon, float(b.base_z), cur_z1, delta_z, static, moving_top=True)
        if blocker is None:
            return float(new_h), None
        max_z1 = cur_z1 + clamped_dz
        if b.solid is not None:
            ratio = max(0.05, (max_z1 - float(b.base_z)) / max(cur_z1 - float(b.base_z), 1e-6))
            return max(0.1, old_h * ratio), blocker
        return max(0.1, max_z1 - float(b.base_z)), blocker

    def _create_building(self, poly):
        if not self.new_h.value():
            return self._flat_face(poly)  # (ui/plane_draw.py)
        from . import overlap

        h = float(self.new_h.value())
        c = poly.representative_point()
        active = self.project.active_storey()
        base = float(self.project.ground_z((c.x, c.y)))
        if active is None:
            base = float(self.project._foot_z(poly, base))
        cand = overlap.collider_from_polygon(poly, base, base + h, name="New building")
        stacked_on = None
        base_override = None
        if cand is not None:
            ok, resolved_z, ref = overlap.resolve_placement(cand, self._overlap_colliders(), allow_stack=True)
            if not ok:
                self._overlap_notify_blocked(ref)
                return False
            if ref is not None:
                stacked_on = ref
                base_override = resolved_z
        try:
            b = self.project.add_building(poly, h, base_z=base_override)
        except ValueError as e:
            self._hint(str(e))
            return False
        self._after_model_change(select=[b.id])
        if stacked_on is not None:
            msg = f"{overlap.stacked_msg(stacked_on)} · Building #{b.id} ({poly.area:,.1f} m²)"
            self._hint(msg)
            self.statusBar().showMessage(msg)
        else:
            self._hint(f"Building #{b.id} added ({poly.area:,.1f} m²) · Push/Pull (P) its roof to change the height")
        self._pet_react("build")
        return True

    def _after_model_change(self, select=None):
        if hasattr(self, "_pp_invalidate"):
            self._pp_invalidate()
        self.hidden_models &= {m.id for m in self.project.models}  # (a new model gets the number of one that went)
        self._components_after_change()  # new things join the open group; other copies of it follow
        if hasattr(self.project, "_refresh_geotiff_textures"):
            self.project._refresh_geotiff_textures()
        with one_redraw(self):  # everything below draws the views; once at the end is enough
            self.render_model()
            self.render_stickers()
            self._refresh_building_list(select=select)
            row = self.placed_list.currentRow()
            self._refresh_placed_list(select=row if 0 <= row < len(self.project.stickers) else None)
            self.render_outlines()
            self._sync_enabled()
            self._update_info()
            self._refresh_layers()
            self._model_selection_changed()
            if self.synchronous and hasattr(self, "refresh_outliner"):  # else _refresh_scene_tree does it in a moment
                self.refresh_outliner()
        if hasattr(self, "_sync_copied_texture_ui"):
            self._sync_copied_texture_ui()
        self._show_roof_note()  # a roof that no longer fits its walls says so (ui/roofsel.py)

    def _cancel_drawing(self):
        if hasattr(self, "_photo_grip_cancel_active_drag"):
            self._photo_grip_cancel_active_drag()
        self._draw_pts, self._tape_start = [], None
        if getattr(self, "_guide", None) is not None:
            self._guide = None
        lock = getattr(self, "_axis_lock", None)
        if lock is not None and lock.get("mode") == "tape" and lock.get("base") is not None:
            self._axis_lock = None
        self._poly_arc, self._poly_tangent = False, None  # the next Polygon starts with straight sides
        self._poly_closing = False
        self._face_draw = None
        if hasattr(self, "_text_callout_pending"):
            self._text_callout_pending = None
        if hasattr(self, "_clear_poly_start_marker"):
            self._clear_poly_start_marker()
        if hasattr(self, "_clear_marker"):
            self._clear_marker()
        if hasattr(self, "_clear_axis_guide"):
            self._clear_axis_guide()
        if hasattr(self, "_infer_reset"):
            self._infer_reset(render=False)
        if hasattr(self, "_clear_axes_3d_preview"):
            self._clear_axes_3d_preview()
        if hasattr(self, "_fold_rot_cancel"):
            self._fold_rot_cancel(revert=True)
        if hasattr(self, "_pg_clear"):
            self._pg_clear(render=False)
        if hasattr(self, "_pp_clear"):
            self._pp_clear()
        # (pins: ui/line_pins.py, the Tape Measure's dragged guide: ui/guide_look.py, the pencil's: ui/line_refs.py)
        for name in ("preview", "preview_active", "preview_label", "preview_pins", "preview_guide", "preview_refs",
                     "preview_angle", "preview_angle_label"):
            self.plotter.remove_actor(name, render=False)
        self._preview_alignment = None
        self._preview_kept = None
        self._preview_color = None
        self._preview_label_color = None
        self._preview_active_kept = None
        self._preview_active_color = None
        self.plotter.render()

    def _ground_preview_z(self, base_z=None, offset: float = 0.002) -> float:
        """Z elevation for ground drawing previews so cyan lines stay cleanly above any visible GeoTIFF / photo ground."""
        return self._ground_overlay_z(base_z, lift=offset)

    def _show_preview(
        self,
        lines,
        label_pts,
        labels,
        *,
        color: str = "#00e5ff",
        label_color: str = "#00718a",
        active_line=None,
        active_color: str | None = None,
        line_width: float = 3,
        label_text: str = "white",
        label_size: int = 13,
    ):
        mesh = lines_mesh(lines)
        look = (label_color, label_text, label_size)
        kept_ren, line, label = getattr(self, "_preview_kept", None) or (None, None, None)
        ren = getattr(self.plotter, "renderer", None)
        # the line and label of the last move, if still shown, take the new points and text: taking them out and making
        # them again on every move cost a few ms
        if ren is not None and kept_ren is ren and ren.HasViewProp(line) and ren.HasViewProp(label):
            line.GetMapper().GetInput().ShallowCopy(mesh)
            if color != getattr(self, "_preview_color", None):
                line.GetProperty().SetColor(*pv.Color(color).float_rgb)
                self._preview_color = color
            line.GetProperty().SetLineWidth(line_width)
            if look != getattr(self, "_preview_label_color", None) or not set_point_labels(label, label_pts, labels):
                label = self.plotter.add_point_labels(np.asarray(label_pts, float), labels, name="preview_label",
                                                      font_size=label_size, text_color=label_text,
                                                      shape_color=label_color, shape_opacity=0.85, show_points=False,
                                                      always_visible=True, reset_camera=False, render=False)
                self._preview_kept = (ren, line, label)
                self._preview_label_color = look
        else:  # both pieces first, then one frame (each add would otherwise draw a whole frame of its own)
            line = self.plotter.add_mesh(mesh, color=color, line_width=line_width, pickable=False, name="preview",
                                         reset_camera=False, lighting=False, render=False)
            self._pull_line_in_front(line)
            label = self.plotter.add_point_labels(np.asarray(label_pts, float), labels, name="preview_label",
                                                  font_size=label_size, text_color=label_text, shape_color=label_color,
                                                  shape_opacity=0.85, show_points=False, always_visible=True,
                                                  reset_camera=False, render=False)
            self._preview_kept = (ren, line, label)
            self._preview_color = color
            self._preview_label_color = look

        if active_line:
            act_color = active_color or color
            act_mesh = lines_mesh(active_line)
            act_ren, act_line = getattr(self, "_preview_active_kept", None) or (None, None)
            if ren is not None and act_ren is ren and ren.HasViewProp(act_line):
                act_line.GetMapper().GetInput().ShallowCopy(act_mesh)
                if act_color != getattr(self, "_preview_active_color", None):
                    act_line.GetProperty().SetColor(*pv.Color(act_color).float_rgb)
                    self._preview_active_color = act_color
            else:
                act_line = self.plotter.add_mesh(act_mesh, color=act_color, line_width=3.5, pickable=False,
                                                 name="preview_active", reset_camera=False, lighting=False,
                                                 render=False)
                self._pull_line_in_front(act_line)
                self._preview_active_kept = (ren, act_line)
                self._preview_active_color = act_color
        elif getattr(self, "_preview_active_kept", None) is not None or "preview_active" in getattr(self.plotter, "actors", {}):
            self.plotter.remove_actor("preview_active", render=False)
            self._preview_active_kept = None
            self._preview_active_color = None
        self.plotter.render()

    def _update_preview(self, x, y):
        self._rect_follow(x, y)
        if self._face_draw is not None:
            return self._face_preview(x, y)
        if self._tape_start is not None:
            if self._guide is not None:
                return self._guide_preview(x, y)
            b = self._tape_locked(self._tape_point(x, y), x, y)  # an arrow key holds it on an axis
            if b is not None:
                a = np.asarray(self._tape_start, float)
                b_arr = np.asarray(b, float)
                axes_angle = self._infer_axes_angle() if hasattr(self, "_infer_axes_angle") else 0.0
                lock = getattr(self, "_axis_lock", None)
                infer_kind = None
                if lock is not None and lock.get("mode") == "tape" and lock.get("axis") in ("x", "y", "z"):
                    infer_kind = f"axis_{lock['axis']}"
                align = classify_line_alignment(a, b_arr, axes_angle=axes_angle, infer_kind=infer_kind)
                self._preview_alignment = align
                dist = float(np.linalg.norm(b_arr - a))
                lbl = f"{dist:.2f} m · {align.label}" if align.aligned and align.label else f"{dist:.2f} m"
                self._show_preview(
                    self._ruler_lines(a, b_arr),  # thin, with an arrow (ui/guide_look.py)
                    [(a + b_arr) / 2.0],
                    [lbl],
                    color=align.color if align.aligned else self._guide_ink(),
                    label_color=align.badge_color,
                    line_width=self._guide_wide(RULER_WIDTH),
                    label_size=LABEL_SIZE,
                )
            return
        p = self._ground_point(x, y)
        if p is None or not self._draw_pts:
            return
        z = self._ground_overlay_z(p[2], 0.002)
        anchor = self._draw_pts[0] if self.click_mode == "rect" else self._draw_pts[-1]
        cur = self._cad_xy(p[:2], np.array([*anchor, p[2]]), (x, y))[0]
        first = self._draw_pts[0]
        if self.click_mode == "rect":
            poly = self._rect_poly(cur)  # corner to corner, or from the centre (Alt at the start; ui/freerect.py)
            r = np.asarray(poly.exterior.coords)[:, :2]
            x0, y0, x1, y1 = poly.bounds
            self._preview_alignment = None
            self._show_preview([np.column_stack([r, np.full(len(r), z)])], [[(x0 + x1) / 2, (y0 + y1) / 2, z]],
                               [self._rect_label(cur)])  # its own sides, turned or not (ui/rectaxes.py)
        else:
            self._poly_preview(cur, z, screen=(x, y))  # the side to the cursor, straight or curved (ui/sketchtools.py)

    # ---- tape measure
    def _tape_point(self, x, y):
        hit = self._pick(x, y, self.model_actors + list(self.sticker_actors.values()))
        mesh_p = hit[2] if hit is not None else None
        p = mesh_p if mesh_p is not None else self._ground_point(x, y)
        if getattr(self, "osnap_on", True) and hasattr(self, "pinpoint_pick_3d"):
            pp = self.pinpoint_pick_3d(
                x, y,
                base=self._tape_start,
                hit=mesh_p,
                allow_face=True,
                show=True,
            )
            if pp is not None:
                p = pp.point
        elif hasattr(self, "_pp_clear"):
            self._pp_clear()
        return self._survey_snap(p, x, y)  # onto a survey point near the mouse (ui/survey_tools.py)

    def _tape_click(self, x, y):
        if self._guide_click(x, y):  # SketchUp's Tape Measure guides (ui/sketchup_extras.py)
            return True
        return self._tape_at(self._tape_locked(self._tape_point(x, y), x, y))

    def _tape_at(self, p):
        """A point of the Measure tool, clicked or typed in the command line."""
        if p is None:
            return False
        p = np.asarray(p, float)
        if self._tape_start is None:
            self._tape_start = p
            self._hint("Click the second point · Esc cancels")
            return True
        a = self._tape_start
        if getattr(self, "_axis_lock", None) is not None and self._axis_lock.get("mode") == "tape":
            self._axis_lock = None
        self._cancel_drawing()
        self._add_measurement(a, p)
        self._hint("tape")
        return True

    # the measurements themselves (kept in the project, drawn, picked, erased, undone): ui/labelpick.py

    # ---- paint bucket
    def _current_material(self):
        name = self.t_source.currentText()
        if name in PRESETS:
            return name, preset_texture(name)[0]
        if name in MAP_MATERIALS:
            from .mapphoto import thumbnail

            return name, thumbnail(MAP_MATERIALS[name])
        return self._custom_texture

    def _paint_click(self, x, y):
        if self._alt_held() or (getattr(self, "_sample_pick_mode", False)
                                and not self._ig_pastes_instead(x, y)):  # SketchUp's Sample Paint (Alt+click or Eyedropper)
            was_pick = bool(getattr(self, "_sample_pick_mode", False))
            ok = self.sample_at(x, y)
            if was_pick and ok:
                self.set_sample_pick_mode(False, quiet=True)
            return ok
        if hasattr(self, "_paint_map_piece") and self._paint_map_piece(x, y):  # a copied map piece (ui/map_piece_tool.py)
            return True
        clicked_st = self._sticker_at(x, y)
        hit = self._model_hit(x, y)
        if self.is_projected_map_paint_active():  # copied GeoTIFF/ground map or online map: projects onto roofs & 3D models
            return self._paint_map_click(hit)
        if hit is not None and hit.get("mid") is not None and self._paint_part_click(hit):
            return True  # a door's leaf, a window's glass ...: that part takes the picture (ui/designtools.py)
        if self._paint_with_keys(hit, clicked_sticker=clicked_st):
            return True  # SketchUp's Shift (the whole model), Ctrl (connected), Ctrl+Shift (this building)
        if hit is not None and self.project.groups:
            hb, hm = self._hit_items(hit.get("bid"), hit.get("mid"))
            if len(hb) + len(hm) > 1 or self._group_target(*(("model", hit["mid"]) if hit.get("mid") is not None
                                                             else ("building", hit.get("bid")))) is not None:
                return self._paint_group(hb, hm, hit)
        if hit is not None and hit.get("mid") is not None:  # fallback: paint the whole model with the real texture
            mat = self._current_material()
            if mat is None:
                self.error("Choose a material first (Materials panel, or Stickers step → Surface material).")
                return False
            from . import design_materials as dm

            name, img = mat
            dm.paint_models(self.project, [hit["mid"]], img, (self.t_w.value(), self.t_h.value()),
                            fit=self._paint_fits())
            self.render_model()
            self.statusBar().showMessage(f"Painted the model with {name} (Ctrl+Z to undo)")
            return True
        if hit is None or hit["bid"] is None:
            self._hint("Click a wall or roof of a building, or a model")
            return False
        mat = self._current_material()
        if mat is None:
            self.error("Choose a material first (Stickers step → Surface material).")
            return False
        name, img = mat
        bid = int(hit["bid"])
        roof_part = bool(hit.get("roof", False))
        extra_st = (clicked_st,) if clicked_st is not None else ()
        before_st = len(self.project.stickers)
        face_key = hit.get("face_key") or self.project.face_key_at(bid, hit["pos"], hit["normal"], roof_part=roof_part)
        if face_key:
            self.project.set_face_texture(bid, face_key, img, self.t_w.value(), self.t_h.value(), name,
                                          clear_stickers=True, extra_stickers=extra_st)
            kind = self.project._face_key_kind(bid, face_key)
            face_label = "wall face" if kind == "walls" else ("roof face" if kind == "roof" else "floor face")
            if getattr(self, "edit_path", None) and hasattr(self, "_components_after_change"):
                self._components_after_change()
            self.render_model()
            removed = before_st - len(self.project.stickers)
            if removed > 0:
                self.render_stickers()
                self._refresh_placed_list()
                self._stickers_changed()
                if hasattr(self, "render_handles"):
                    self.render_handles(render=False)
            note = f" · replaced {removed} sticker(s)" if removed > 0 else ""
            self.statusBar().showMessage(
                f"Painted {face_label} of building #{bid} with {name}{note} · "
                "Ctrl+click connected · Shift+click all matching (Ctrl+Z to undo)"
            )
            return True
        kind = self.project.surface_kind_at(bid, hit["pos"], hit["normal"])  # a spire is roof
        self.project.set_surface_texture(kind, img, self.t_w.value(), self.t_h.value(), name,
                                         building_ids=[bid], clear_stickers=True, extra_stickers=extra_st)
        if getattr(self, "edit_path", None) and hasattr(self, "_components_after_change"):
            self._components_after_change()
        self.render_model()
        removed = before_st - len(self.project.stickers)
        if removed > 0:
            self.render_stickers()
            self._refresh_placed_list()
            self._stickers_changed()
            if hasattr(self, "render_handles"):
                self.render_handles(render=False)
        note = f" · replaced {removed} sticker(s)" if removed > 0 else ""
        self.statusBar().showMessage(f"Painted the {kind} of building #{bid} with {name}{note} (Ctrl+Z to undo)")
        return True

    # ---- drag tools
    def _begin_drag(self, x, y):
        if self.click_mode in ("pushpull", "move", "section") and self._in_plan(x, y):
            return False  # these need the walls and roofs of the 3D view
        if self.click_mode == "pushpull" and self._room_wall_press(x, y):  # a room wall: Wall pull (ui/roomtool.py)
            return True
        if self.click_mode == "section":
            return self._begin_section_drag(x, y)
        if self.click_mode == "move":
            return self._begin_sticker_drag(x, y)
        if self.click_mode == "rotatebld" and self._ext_turn_begin(x, y):  # a dimension, guide, the selected
            return True  # sticker or the section plane's edge turns on its own (ui/turntools.py)
        if self._begin_roof_dot_drag(x, y):  # Move: a corner or a line of the selected roof (ui/roofdots.py)
            return True
        hit = self._model_hit(x, y)
        if hit is None:
            return False
        if self.click_mode in ("movebld", "rotatebld", "scalebld") and self._roof_item_drag(hit):
            return True  # the selected free roof alone (ui/roofobject.py)
        if (self.click_mode in ("movebld", "rotatebld") and hit.get("bid") is not None and hit.get("mid") is None
                and self._loose(hit["bid"])):
            drag = self._begin_edge_drag(x, y, hit) if self.click_mode == "movebld" else None  # near an edge of a
            # shaped building: move that edge; inside a shape drawn on a face: move or turn it there (ui/freerect.py)
            drag = drag if drag is not None else self._begin_shape_drag(x, y, hit)
            if drag is not None:
                self._select_building(hit["bid"])
                self.project.checkpoint()
                drag["base"] = self.project.building_pose(drag["ids"])
                self._drag = drag
                return True
        if self.click_mode in ("movebld", "rotatebld", "scalebld"):
            return self._begin_item_drag(hit)
        if hit["bid"] is None or not self._editable(hit["bid"]):
            return False
        bid, pos, n = hit["bid"], hit["pos"], hit["normal"]
        b = self.project.building(bid)
        if b is None:
            return False
        if self.click_mode == "curve":  # bend the wall nearest the press (ui/sketchtools.py)
            drag = self._curve_drag_start(hit, b)
            if drag is None:
                return False
            self._select_building(bid)
        elif self.click_mode == "pushpull":
            copy = self._pushpull_copy()  # SketchUp's Ctrl: a new part, a line where the face was (su_keys.py)
            if b.solid is not None or b.roof is not None or copy:  # shaped, or a roof piece: the face itself
                drag = self._begin_face_drag(hit, b)
                if drag is None:
                    return False
                drag["pushcopy"] = copy
            elif n[2] > 0.7:
                drag = {"kind": "roof", "ids": [bid], "pos": pos, "dir": np.array([0.0, 0.0, 1.0]), "h0": b.height}
            elif abs(n[2]) < 0.3:
                ring, edge = nearest_edge(b.polygon, pos[:2])
                en = edge_geometry(b.polygon, ring, edge)[2]
                drag = {"kind": "wall", "ids": [bid], "pos": pos, "dir": np.array([en[0], en[1], 0.0]),
                        "ring": ring, "edge": edge}
            else:
                return False
            self._offer_roof_edge(drag, hit, b, x, y)  # near a flat roof's side: a sideways drag pulls it out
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
        if hasattr(self, "_pp_clear"):
            self._pp_clear()
        return True

    def _drag_update(self, x, y):
        d = self._drag
        if d["kind"] == "photo_grip":  # direct corner/side/rotate handle on a ground photo (ui/photo_grips.py)
            return self._photo_grip_drag_to(x, y)
        if d.get("room"):  # a room's box or a Wall pull (ui/roomtool.py)
            return self._room_drag_to(x, y)
        if d.get("turn"):  # Rotate turning one dimension, guide, sticker or the section plane (ui/turntools.py)
            return self._ext_turn_to(x, y)
        if d["kind"] == "selmove":  # Select: a press on the selection, a move once the mouse goes (ui/selectmove.py)
            return self._select_move_to(x, y)
        if "edge_choice" in d:  # Push/Pull near a flat roof's side: sideways pulls that side out (ui/facetools.py)
            if self._choose_roof_edge(d, x, y):
                return
            d = self._drag
        if d["kind"] == "box":
            return self._box_drag_to(x, y)
        if d["kind"] == "eraser":
            return self._eraser_drag_to(x, y)
        if d["kind"] in ("handle", "sticker"):  # a sticker's grip, or the sticker moved (ui/stickertools.py)
            return self._sticker_drag_update(x, y)
        if d["kind"] == "section":
            return self._section_drag_to(x, y)
        d["_xy"] = (x, y)  # where the mouse is: what it points at gives a line drag its level (ui/level_snap_tools.py)
        if d.get("kind") == "move" and "_lvl_scene0" not in d and hasattr(self, "_level_start"):
            self._level_start(d)  # before anything moves (ui/level_snap_tools.py)
        o, ray = self._display_ray(x, y)
        step = self._snap_step()

        def snap(v):
            return round(v / step) * step if step else v

        prj = self.project
        gpu_sess = d.get("_gpu_session")
        if gpu_sess is None and d.get("_gpu_tried") is not True and d["kind"] in ("move", "rotate", "scale"):
            d["_gpu_tried"] = True
            if can_use_gpu_proxy(self, d):
                sess = GpuDragSession(self, d)
                if sess.activate():
                    d["_gpu_session"] = sess
                    self._active_gpu_drag = sess
                    gpu_sess = sess
        defer_active = gpu_sess is not None and gpu_sess.active
        if defer_active:
            prj._defer_rebuild = gpu_sess
        try:
            if d["kind"] == "roof":
                from . import overlap

                t = self._level_t(d, o, ray, lambda v: snap(d["h0"] + v) - d["h0"])  # level snap (level_snap_tools)
                h = max(0.5, d["h0"] + t)
                bid = d["ids"][0]
                b0 = (d.get("base") or {}).get("buildings", {}).get(bid) or prj.building(bid)
                blocker = None
                if b0 is not None:
                    static = d.get("_overlap_static")
                    if static is None:
                        static = self._overlap_colliders(ignore_buildings=[bid])
                        d["_overlap_static"] = static
                    cur_z1 = max(float(b0.roof_z), float(b0.top_z) if b0.top_z is not None else float(b0.roof_z))
                    old_h = max(float(b0.roof_z) - float(b0.base_z), 1e-6)
                    target_z1 = (float(b0.base_z) + (cur_z1 - float(b0.base_z)) * (h / old_h)
                                 if b0.solid is not None else float(b0.base_z) + h)
                    if target_z1 > cur_z1 + 1e-9:
                        cdz, blocker = overlap.clamp_push_z(b0.polygon, float(b0.base_z), cur_z1,
                                                            target_z1 - cur_z1, static, moving_top=True)
                        if blocker is not None:
                            max_z1 = cur_z1 + cdz
                            if b0.solid is not None:
                                h = max(0.5, old_h * ((max_z1 - float(b0.base_z)) / max(cur_z1 - float(b0.base_z), 1e-6)))
                            else:
                                h = max(0.5, max_z1 - float(b0.base_z))
                prj.set_building_height(bid, h, checkpoint=False)
                msg = f"Height {h:.2f} m" + (f" · {overlap.stopped_msg(blocker)}" if blocker else "")
            elif d["kind"] == "wall":
                from . import overlap
                from .modeling import push_pull_polygon

                t = self._level_t(d, o, ray, snap)  # what the cursor points at gives the level (level_snap_tools)
                bid = d["ids"][0]
                static = self._overlap_face_free(d, bid)
                blocker = None
                b0 = (d.get("base") or {}).get("buildings", {}).get(bid)
                if b0 is not None and static and abs(t) > 1e-9:
                    if b0.solid is None:
                        z0 = float(b0.base_z)
                        z1 = max(float(b0.roof_z), float(b0.top_z) if b0.top_z is not None else float(b0.roof_z))

                        def _wall_cand(val):
                            np_poly = push_pull_polygon(b0.polygon, d["ring"], d["edge"], val)
                            c = overlap.collider_from_polygon(np_poly, z0, z1, item_id=bid)
                            return [c] if c is not None else []

                        t, _cl, blocker = overlap.clamp_param(_wall_cand, t, static, zero=0.0)
                    else:
                        from .modeling import edge_geometry
                        from . import room_ops

                        p_e, q_e, n_e = edge_geometry(b0.polygon, d["ring"], d["edge"])
                        mid = (np.asarray(p_e) + np.asarray(q_e)) / 2.0
                        pt = (mid[0], mid[1], b0.base_z + 0.25 * max(b0.roof_z - b0.base_z, 0.1))
                        fi = b0.solid.face_at(pt, (n_e[0], n_e[1], 0.0), tol=0.05)
                        if fi is not None:
                            follow = ("wall_groups", bid, d["ring"], d["edge"])
                            recesses = d["base"].get(follow, ([], None))[0] if d.get("base") else []

                            def _wall_solid_cand(val):
                                ms = room_ops.push_wall_face(b0.solid, fi, val, recesses)
                                c = overlap.collider_from_solid(ms, item_id=bid)
                                return [c] if c is not None else []

                            t, _cl, blocker = overlap.clamp_param(_wall_solid_cand, t, static, zero=0.0)
                    t, name = self._things_clamp(d, t, static)  # nor the balcony on it (ui/push_things.py)
                    blocker = name or blocker
                    d["_lvl_last_t"] = t  # where the wall is drawn: the next move is not level with the wall itself
                prj.push_pull_wall(bid, d["ring"], d["edge"], t, checkpoint=False, base=d["base"])
                d["t"] = t  # how far: a double click on another face repeats it
                if t:
                    d["sign"] = 1.0 if t > 0 else -1.0  # a typed distance goes the way it was dragged
                msg = f"Wall {'pushed out' if t >= 0 else 'pulled in'} {abs(t):.2f} m" + (
                    f" · {overlap.stopped_msg(blocker)}" if blocker else "")
            elif d["kind"] == "curve":
                msg = self._curve_drag_update(d, snap(line_ray_param(d["pos"], d["dir"], o, ray)))
            elif d["kind"] in ("face", "edge"):
                msg = self._face_drag_update(d, o, ray, snap)
                if d["kind"] == "face":  # it drew that one building itself; the change is made at the release
                    self.statusBar().showMessage(with_level_note(msg, d.get("_lvl_note")))
                    return
            elif d["kind"] in SHAPE_KINDS:  # a shape drawn on a face, moved or turned there (ui/freerect.py): it
                self.statusBar().showMessage(self._shape_drag_update(d, o, ray, snap))  # drew that building itself
                return
            elif d["kind"] == "move" and hasattr(self, "_freemove_drag_update"):
                msg = self._freemove_drag_update(d, x, y, o, ray, snap)
                if msg is None:
                    return
            elif d["kind"] == "move" and self._move_lock(d):  # SketchUp's arrow keys: along one axis only
                msg = self._locked_move(d, o, ray, snap)
            elif d["kind"] == "rotate" and d.get("axis", "z") != "z":  # tilting models round red / green
                msg = self._ext_tilt_drag(d, o, ray, step)  # (ui/turntools.py)
                if msg is None:
                    return
            else:
                p = ray_plane_z(o, ray, d["pos"][2])
                if p is None:
                    return
                if d["kind"] == "move":
                    from . import overlap

                    infer_res = None
                    if hasattr(self, "_infer_move_snap"):
                        dx, dy, infer_res = self._infer_move_snap(
                            d, p[:2], float(d["pos"][2]), (x, y), allow_axis=not self.ortho_on
                        )
                    else:
                        dx, dy = p[0] - d["pos"][0], p[1] - d["pos"][1]
                    if infer_res is None:
                        dx, dy = snap(dx), snap(dy)
                        if self.ortho_on:  # only along X or along Y
                            dx, dy = (dx, 0.0) if abs(dx) >= abs(dy) else (0.0, dy)
                    blocker = None
                    if not is_only_photo_grounds(prj, d["ids"], d.get("mids", [])) and not (d.get("base") or {}).get("roofs"):
                        moving, static = self._overlap_drag_cache(d, d["ids"], d.get("mids", []))
                        dx, dy, _dz, _cl, blocker = overlap.clamp_move_delta(moving, dx, dy, 0.0, static)
                    prj.move_items(d["ids"], d.get("mids", []), dx, dy, checkpoint=False, base=d["base"])
                    d["last"] = (dx, dy)
                    hint = f" · {infer_res.label}" if infer_res is not None else ""
                    stop = f" · {overlap.stopped_msg(blocker)}" if blocker else ""
                    msg = f"Moved {math.hypot(dx, dy):.2f} m{hint}{stop} · type a distance to make it exact" + (
                        ", or 5x or /5 for more copies" if d.get("copy") else "")
                elif d["kind"] == "scale":
                    from . import overlap
                    from .project import _scaling

                    r = math.hypot(p[0] - d["origin"][0], p[1] - d["origin"][1])
                    f = max(0.05, r / d["r0"])
                    if step:
                        f = max(0.1, round(f * 10.0) / 10.0)
                    blocker = None
                    if not is_only_photo_grounds(prj, d["ids"], d.get("mids", [])) and not (d.get("base") or {}).get("roofs"):
                        moving, static = self._overlap_drag_cache(d, d["ids"], d.get("mids", []))
                        bounds = prj._pose_bounds(d["base"]) if d.get("base") else None
                        z_o = float(bounds[0][2]) if bounds is not None else 0.0
                        orig = (float(d["origin"][0]), float(d["origin"][1]), z_o)

                        def _scale_cands(val):
                            mat = _scaling(val, orig)
                            return [c for c in (overlap.transform_collider(m, mat) for m in moving) if c is not None]

                        f, _cl, blocker = overlap.clamp_param(_scale_cands, f, static, zero=1.0)
                    prj.scale_items(d["ids"], d.get("mids", []), f, origin=tuple(d["origin"]), checkpoint=False,
                                    base=d["base"])
                    d["scale_factor"] = f
                    stop = f" · {overlap.stopped_msg(blocker)}" if blocker else ""
                    msg = f"Scale × {f:.2f}{stop} · type a factor to make it exact"
                else:
                    from . import overlap
                    from .project import _rotation_z

                    a = math.degrees(math.atan2(p[1] - d["origin"][1], p[0] - d["origin"][0]) - d["a0"])
                    a = (a + 180.0) % 360.0 - 180.0
                    if step:
                        a = round(a / 15.0) * 15.0
                    blocker = None
                    if not is_only_photo_grounds(prj, d["ids"], d.get("mids", [])) and not (d.get("base") or {}).get("roofs"):
                        moving, static = self._overlap_drag_cache(d, d["ids"], d.get("mids", []))
                        orig = (float(d["origin"][0]), float(d["origin"][1]))

                        def _rot_cands(val):
                            mat = _rotation_z(val, orig)
                            return [c for c in (overlap.transform_collider(m, mat) for m in moving) if c is not None]

                        a, _cl, blocker = overlap.clamp_param(_rot_cands, a, static, zero=0.0)
                    prj.rotate_items(d["ids"], d.get("mids", []), a, origin=tuple(d["origin"]), checkpoint=False,
                                     base=d["base"])
                    d["angle"] = a
                    stop = f" · {overlap.stopped_msg(blocker)}" if blocker else ""
                    msg = f"Turned {a:.0f}°{stop}" + (" · type 6x or /6 for more copies" if d.get("copy") else "")
        except ValueError as e:
            self.statusBar().showMessage(str(e))
            return
        finally:
            if defer_active:
                prj._defer_rebuild = None
        msg = with_level_note(msg, d.get("_lvl_note"))  # "level with ..." / "flush with ..." (ui/level_snap_tools.py)
        if defer_active:
            mat = drag_transform_matrix(prj, d)
            prev_fast, self._in_fast_drag = self._in_fast_drag, True
            try:
                with self.glass.held(), one_redraw(self):
                    applied = mat is not None and gpu_sess.apply(mat)
                    if applied:
                        if hasattr(self, "render_photo_grips"):
                            self.render_photo_grips(render=False)
                        if self.click_mode == "scalebld" and d["kind"] == "move" and hasattr(self, "_grip_refresh"):
                            self._grip_refresh(force=True)
                        self.plotter.render()
            finally:
                self._in_fast_drag = prev_fast
            if applied:
                self.statusBar().showMessage(msg)
                return
            # Could not compute GPU matrix (unexpected state): tear down proxy cleanly and fall back
            gpu_sess.cleanup()
            d["_gpu_tried"] = not gpu_sess.again  # (a door that came to another house: one that starts from there)
            d.pop("_gpu_session", None)
            self._active_gpu_drag = None
        drag_bids = set(d.get("ids") or ())
        drag_mids = set(d.get("mids") or ())
        base_models = (d.get("base") or {}).get("models")  # with those that go along with the buildings; None: a wall
        # or a roof is pulled, and the doors stay with the house
        drag_mids |= set(prj._with_attached(drag_bids, drag_mids, doors=False) if base_models is None else base_models)
        if d["kind"] == "edge":  # the doors and windows on the walls that turn with it (edge_things.py)
            drag_mids |= self._push_models(d)
        holes = (d.get("base") or {}).get("holes")  # of doors that leave their wall: the pictures on it change
        drag_bids |= set() if holes is None else set(holes.before)
        stickers_affected = any(
            (st.building_id is not None and st.building_id in drag_bids)
            or (st.model_id is not None and st.model_id in drag_mids)
            for st in prj.stickers
        )
        prev_fast = self._in_fast_drag
        self._in_fast_drag = True
        try:
            with self.glass.held(), one_redraw(self):  # model, stickers and outlines, drawn once
                self.render_model()
                if stickers_affected:
                    self.render_stickers()
                self.render_outlines()
                if not drag_mids.isdisjoint(self.selected_models):
                    self._render_model_highlight()  # the frame round what is selected goes along
                if hasattr(self, "render_photo_grips"):
                    self.render_photo_grips(render=False)
                if self.click_mode == "scalebld" and d["kind"] == "move" and hasattr(self, "_grip_refresh"):
                    self._grip_refresh(force=True)
        finally:
            self._in_fast_drag = prev_fast
        self.statusBar().showMessage(msg)

    def _begin_item_drag(self, hit):
        """Move / Rotate tools: drag the selection (buildings and models together), or just what was pressed."""
        bids, mids = self._selection()
        bid, mid = hit.get("bid"), hit.get("mid")
        if mid is not None and mid not in mids:
            self._select_model(mid)
            bids, mids = self._selection()  # the model, or the whole group it is in
        elif mid is None and bid is not None and bid not in bids:
            self._clear_model_selection()
            self._select_building(bid)
            bids, mids = self._selection()
        if not bids and not mids:
            return False
        lo, hi = np.full(2, np.inf), np.full(2, -np.inf)
        for i in bids:
            x0, y0, x1, y1 = self.project.building(i).polygon.bounds
            lo, hi = np.minimum(lo, (x0, y0)), np.maximum(hi, (x1, y1))
        for i in mids:
            a, b = self.project.model(i).bounds()
            lo, hi = np.minimum(lo, a[:2]), np.maximum(hi, b[:2])
        ctr, pos = (lo + hi) / 2, hit["pos"]
        kind = {"movebld": "move", "rotatebld": "rotate", "scalebld": "scale"}[self.click_mode]
        photo_only = is_only_photo_grounds(self.project, bids, mids)
        if kind == "scale" and photo_only:
            # In Scale mode, pressing inside a flat ground photo away from its green grips moves it immediately
            kind = "move"
        if kind == "scale":  # SketchUp: a corner holds the opposite corner still, Ctrl the middle
            ctr = self._scale_origin(lo, hi, pos, ctr, self.project.item_pose(list(bids), list(mids), holes=False))
            ctr = opening_fit.on_its_wall(self.project, bids, mids, ctr)  # a door stays on its wall, and in its hole
        copy = None
        if self._copy_wanted():  # SketchUp's Ctrl: the drag moves (or turns) a copy, the originals stay
            copy = (list(bids), list(mids))
            bids, mids = self._copy_for_drag(bids, mids)
        else:
            self.project.checkpoint()
        self._drag = {"kind": kind, "ids": list(bids), "mids": list(mids), "pos": pos, "origin": ctr, "copy": copy,
                      "a0": math.atan2(pos[1] - ctr[1], pos[0] - ctr[0]),
                      "axis": self._turn_axis_now() if kind == "rotate" else "z",  # arrows tilt (ui/turntools.py)
                      "r0": max(0.1, math.hypot(pos[0] - ctr[0], pos[1] - ctr[1])),
                      "base": self.project.item_pose(list(bids), list(mids))}
        if photo_only:
            self._drag["free_3d"] = False
        return True

    def _end_drag(self):
        if hasattr(self, "_drag_pacer"):
            self._drag_pacer.cancel()
        d, self._drag = self._drag, None
        self._press_pos = None
        sess = d.pop("_gpu_session", None) if isinstance(d, dict) else None
        if sess is None:
            sess = getattr(self, "_active_gpu_drag", None)
        self._active_gpu_drag = None
        if sess is not None:
            sess.cleanup()
        self._drag_hidden_bids = set()
        self._clear_lock_line()  # an arrow key's axis lock lasts one drag
        if hasattr(self, "_ig_drag_done"):
            self._ig_drag_done(d)  # Ctrl copying lasts one move (ui/inge_move.py)
        if hasattr(self, "_infer_clear"):
            self._infer_lock = None
            self._infer_result = None
            self._infer_clear(render=True)
        if hasattr(self, "_level_end"):  # the level snap's dotted line and dot (ui/level_snap_tools.py)
            self._level_end()
        if d is None:
            return
        if d["kind"] == "photo_grip":  # direct corner/side/rotate handle on a ground photo (ui/photo_grips.py)
            return self._photo_grip_drag_end(d)
        if d.get("room"):  # a room's box or a Wall pull (ui/roomtool.py)
            return self._room_drag_end(d)
        if d.get("turn"):  # one dimension, guide, sticker or the section plane turned (ui/turntools.py)
            return self._ext_turn_end(d)
        if d["kind"] == "box":
            return self._end_box(d)
        if d["kind"] == "eraser":
            return self._end_eraser_drag(d)
        if d["kind"] == "selmove":  # pressed on the selection, never moved: a click
            return self._end_select_move(d)
        if d["kind"] == "section":
            self.statusBar().showMessage(f"Section {d['t']:.2f} m in · View → Section plane to remove or hide it")
            return
        if d["kind"] in ("sticker", "handle"):  # a sticker moved, resized or turned (ui/stickertools.py)
            return self._sticker_drag_end(d)
        if d["kind"] == "face":
            self._face_drag_commit(d)  # the drag only drew the building: one real Push/Pull now (facetools)
        if d["kind"] in SHAPE_KINDS:
            self._shape_drag_commit(d)  # the drag only drew the building: the shape moved or turned now (freerect)
        repeated = self._pushpull_end(d) if d["kind"] in ("roof", "wall", "face") else None  # double click: again
        self._after_model_change()
        self._roof_dot_done(d)
        self._photo_grip_last = None
        if self.click_mode == "scalebld" and d["kind"] == "move" and hasattr(self, "_grip_refresh"):
            self._grip_refresh(force=True)
        self._remember_drag(d)
        if repeated:
            self.statusBar().showMessage(repeated)

    # ---- the selected sticker's grips, moving and resizing it: ui/stickertools.py

    def delete_selection(self):
        """Delete key: the sticker selected in its list, else the selected buildings, else the sticker."""
        if self.placed_list.hasFocus() and self.current_sticker() is not None:
            self.delete_sticker()
        elif self.delete_chosen_faces():  # faces and edges chosen one by one (ui/face_select.py)
            pass
        elif self.delete_selected_label():  # a measurement, dimension or text label (ui/labelpick.py)
            pass
        elif self.delete_edited_roof() or self.delete_selected_roof():  # just the roof (ui/rooftools.py, roofsel.py)
            pass
        elif self._has_selection():
            self.delete_items(*self._selection())
        elif self.current_sticker() is not None:
            self.delete_sticker()

    # ---- new scene and sun
    def new_scene(self):
        if self.is_presenting:
            self.leave_present()
        self.cancel_command(quiet=True)
        if hasattr(self, "stop_walkthrough"):
            self.stop_walkthrough(restore_camera=False)
        self._roof_project_changed()  # no roof drag, drawing or roof being edited (ui/rooftools.py)
        self._forget_photos_on_their_way()  # (ui/mappaint.py)
        self.project.new_scene()
        self._wear_block_colours()
        self._sync_color_buttons()
        self.selected_models, self.hidden_models = set(), set()
        self.selected_roof = None
        self.edit_path, self._placing = [], None
        self.top_bar.set_file_name("Untitled design")
        self._clear_scene()
        self._refresh_building_list(select=[])
        self._refresh_placed_list()
        self._update_info()
        self._refresh_layers()
        self._sync_model_box()
        self._sync_enabled()
        self.render_model()
        self.sync_scene_lighting(render=False)
        self._sync_lighting_panel()
        self._sync_pbr_panel()
        self._stickers_changed()  # the plan, the chip and the wall bar of the empty scene
        cam = self.plotter.camera
        cam.focal_point, cam.position, cam.up = (0, 0, 0), (40, -60, 45), (0, 0, 1)
        self.plotter.reset_camera_clipping_range()
        self.plotter.render()
        self.set_mode("rect")
        self._tidy_soon()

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
        want_render = not getattr(self, "_suppress_sun_render", False)
        if not self.sun_on.isChecked():
            if self._shadows_on:
                if getattr(self, "_shadow_actor", None) is not None:
                    p.renderer.RemoveActor(self._shadow_actor)
                    self._shadow_actor = None
                else:
                    p.remove_actor("shadows", render=False)
                self._shadow_cache_key = None
                self._sun_scene_light = None
                self._sun_fill_light = None
                apply_neutral_lightkit(p)
                self._shadows_on = False
                self.sync_scene_lighting(render=False)
                if want_render:
                    p.render()
            return
        lat, doy, hour = self._sun_params()
        vec, el, _az = sun_direction(lat, doy, hour)
        vec = sun_turned(self.project, vec)  # a drawing turned on the map: true north, not the sheet's top
        b = np.array(p.bounds)
        center = (b[::2] + b[1::2]) / 2
        size = max(10.0, float(np.max(b[1::2] - b[::2])))
        sun_l = getattr(self, "_sun_scene_light", None)
        fill_l = getattr(self, "_sun_fill_light", None)
        lights_live = False
        if self._shadows_on and fill_l is not None and (el <= 0 or sun_l is not None):
            try:
                rl = p.renderer.GetLights()
                lights_live = bool(rl.IsItemPresent(fill_l)) and (el <= 0 or bool(rl.IsItemPresent(sun_l)))
            except Exception:
                lights_live = False
        # Reuse active VTK lights in place during sun scrubbing / 24h playback instead of tearing down lights each tick
        if lights_live:
            if el > 0 and sun_l is not None:
                sun_l.position = tuple(center + vec * size * 3)
                sun_l.focal_point = tuple(center)
                sun_l.intensity = 0.85
                sun_l.switch_on()
            elif sun_l is not None:
                sun_l.switch_off()
            fill_l.intensity = 0.35 if el > 0 else 0.6
        else:
            p.remove_all_lights()
            sun_l = None
            if el > 0:
                sun_l = pv.Light(position=tuple(center + vec * size * 3), focal_point=tuple(center), color="white",
                                 intensity=0.85, light_type="scene light")
                p.add_light(sun_l)
            fill_l = pv.Light(light_type="headlight", intensity=0.35 if el > 0 else 0.6)  # soft fill
            p.add_light(fill_l)
            self._sun_scene_light = sun_l
            self._sun_fill_light = fill_l
        self._shadows_on = True
        self._sun_vec = vec if el > 0 else None
        self.sync_scene_lighting(render=False)
        self.render_shadows(render=want_render)

    def render_shadows(self, render=True):
        """Shadows of the 3D blocks on the ground (exact for flat-roofed blocks)."""
        vec = getattr(self, "_sun_vec", None)
        prj = self.project
        facecam = self.facecam_groups() if prj.groups else []
        from . import khubaib as kb

        outfit = self._outfit()  # Khubaib's shadow is his costume's
        want_shadows = bool(
            self._shadows_on and vec is not None and ((prj.buildings and prj.building_mesh is not None) or facecam)
        )
        iso_b, iso_m = self.edit_hidden_context() if hasattr(self, "edit_hidden_context") else (set(), set())
        sh_hid_b = set(self.hidden_ids) | iso_b
        sh_hid_m = set(self.hidden_models) | iso_m
        cache_key = None
        if want_shadows:
            cache_key = (
                round(float(vec[0]), 4), round(float(vec[1]), 4), round(float(vec[2]), 4),
                getattr(prj, "_rev", 0), id(prj.building_mesh), len(prj.buildings),
                frozenset(sh_hid_b), frozenset(sh_hid_m), frozenset(self.hidden_roof_ids),
                outfit, len(facecam),
            )
            if cache_key == getattr(self, "_shadow_cache_key", None) and getattr(self, "_shadow_actor", None) is not None:
                if render:
                    self.plotter.render()
                return
        if getattr(self, "_shadow_actor", None) is not None:
            self.plotter.renderer.RemoveActor(self._shadow_actor)
            self._shadow_actor = None
        else:
            self.plotter.remove_actor("shadows", render=False)
        self._shadow_cache_key = None
        if want_shadows:
            by_level = {}
            turned = {}  # building id -> (origin, angle): copies that face the camera, or the sun
            for g in facecam:
                o, ang = g.matrix[:3, 3], self.facecam_shadow_angle(g, vec)
                gb, gm = prj.group_items(g.id)
                for bid in gb:
                    turned[bid] = (o, ang)
                for mid in gm:
                    m = prj.model(mid)
                    if m is None or mid in sh_hid_m or m.triangles > FACECAM_SHADOW_TRIANGLES:
                        continue
                    z0 = prj.ground_z((o[0], o[1]))
                    shade = model_shadow_polygon(*kb.view_mesh(m, outfit), vec, z0, origin=o, angle=ang)
                    if not shade.is_empty:
                        by_level.setdefault(round(z0, 1), []).append(shade)
            for b in prj.buildings:
                if b.id in sh_hid_b or prj.building_mesh is None:
                    continue
                poly = b.polygon
                if b.id in turned:
                    o, ang = turned[b.id]
                    poly = shapely.affinity.rotate(poly, ang, origin=(float(o[0]), float(o[1])), use_radians=True)
                by_level.setdefault(round(b.base_z, 1), []).append(shadow_polygon(poly, b.height, vec))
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
                self._shadow_actor = self.plotter.add_mesh(
                    poly_mesh(np.vstack(verts), np.vstack(faces)), color="black", opacity=0.45,
                    lighting=False, pickable=False, name="shadows", reset_camera=False,
                )
                # Flat ground shadow drawn with solid geometry (still alpha-blended at 45 %): prevents VTK from
                # running 4-6 full-scene depth-peeling passes on every orbit/pan/zoom/drag frame when shadows are on.
                self._shadow_actor.ForceOpaqueOn()
                self._shadow_cache_key = cache_key
        if render:
            self.plotter.render()

    def _place_sticker(self, pos, n, two_sided):
        item = self.library_panel.current()
        if item is None:
            self._hint("Pick a sticker in the library first (Stickers step)")
            return False
        width = self.s_w.value()
        height = self.s_h.value() if not self.s_lock.isChecked() else None
        try:
            st = self.project.add_sticker(item.image, pos, n, width, height, rotation=self.s_rot.value(),
                                          opacity=self.s_op.value() / 100, name=item.name, two_sided=two_sided)
        except ValueError as e:
            self._hint(str(e))
            return False
        self._render_sticker(st)
        self._refresh_placed_list(select=len(self.project.stickers) - 1)
        self.statusBar().showMessage(f"Placed '{st.name}' ({st.width:.2f} × {st.height:.2f} m)")
        return True

    # ------------------------------------------------------------------ undo / redo
    def undo(self):
        if self._undo_redo(self.project.undo, "Undone", "Nothing to undo"):
            self._pet_react("undo")

    def redo(self):
        self._undo_redo(self.project.redo, "Redone", "Nothing to redo")

    def _undo_redo(self, fn, done, nothing):
        if self._held_undone():  # something followed the mouse: that is put back (ui/click_drags.py)
            return False
        if self._drag is not None:
            return False
        if getattr(self, "_photo_place", None) is not None:
            self.cancel_photo_place()
            return False
        if self._cut_interrupted():  # Ctrl+Z while a Cut is under way cancels that shape only (ui/cuttools.py)
            self.statusBar().showMessage("The Cut under way was cancelled; nothing was undone")
            return False
        if self._roof_interrupted():  # Ctrl+Z during a roof handle drag cancels the drag only (ui/rooftools.py)
            self.statusBar().showMessage("The roof drag was cancelled; nothing was undone")
            return False
        row = self.placed_list.currentRow()
        scan = getattr(self.project.data, "turned", None)  # Turn the scan is undone too (turning.py)
        fog = dict(self.project.fog)  # so is a fog change (ui/sketchup_pro_panels.py)
        prev_preset = self.project.lighting_preset
        prev_lights = [lt.to_dict() for lt in self.project.scene_lights]
        scenes_before = repr(self.project.scenes)
        models = {m.id for m in self.project.models}
        if not fn():
            self.statusBar().showMessage(nothing)
            return False
        now = {m.id for m in self.project.models}  # a model that comes back is hidden if it was when it went
        self.hidden_models = self.hidden_models & now | self.project.view_hidden_models & (now - models)
        self._photo_grip_last = None
        if hasattr(self, "_infer_reset"):
            self._infer_reset(render=False)
        if getattr(self.project.data, "turned", None) is not scan:
            self._scan_moved()
        if hasattr(self, "_trim_context"):
            self._trim_context()
        self._sync_color_buttons()
        self.render_model()
        self.render_stickers()
        self._refresh_building_list()
        self.render_outlines()
        self._refresh_placed_list(select=row if 0 <= row < len(self.project.stickers) else None)
        self._sync_enabled()
        self._refresh_layers()
        self._model_selection_changed()
        self._update_info()
        if self.project.fog != fog:
            self.sync_fog_from_project()
        if self.project.lighting_preset != prev_preset or [lt.to_dict() for lt in self.project.scene_lights] != prev_lights:
            self.sync_scene_lighting(render=True)
        self._sync_lighting_panel()
        self._sync_pbr_panel()
        if repr(self.project.scenes) != scenes_before:
            if hasattr(self, "_refresh_scenes_bar"):
                self._refresh_scenes_bar(force=True)
            if hasattr(self, "_scenes_changed"):
                self._scenes_changed()
        if hasattr(self, "_sync_walkthrough_ui"):
            self._sync_walkthrough_ui()
        if hasattr(self, "_outliner_follow"):
            self._outliner_follow()
        self.statusBar().showMessage(done)
        return True

    # ------------------------------------------------------------------ surface materials
    def _tile_as_shown(self, *_):
        """The numbers in the tile boxes count, not the exact size of a picture (TileSpin)."""
        self.t_w.exact = self.t_h.exact = None

    def _set_tile(self, tile):
        """Paint with a tile of exactly *tile* (metres), also where the boxes can only show it rounded or limited."""
        self.t_w.setValue(float(tile[0]))
        self.t_h.setValue(float(tile[1]))
        self.t_w.exact, self.t_h.exact = float(tile[0]), float(tile[1])

    def _texture_source_changed(self, *_):
        self._tile_as_shown()
        self._paint_projected_active = False
        name = self.t_source.currentText()
        if name in PRESETS:
            _img, tw, th = preset_texture(name)
            self.t_w.setValue(tw)
            self.t_h.setValue(th)
        elif name in MAP_MATERIALS:  # no picture to choose: it comes from the map
            self.set_map_paint_source(MAP_MATERIALS[name])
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
        if name in MAP_MATERIALS:  # the map's photo: each roof its own place, each wall that of its building
            ids = self._material_targets()
            if ids is False:
                return
            prj, source, where = self.project, MAP_MATERIALS[name], self.t_target.currentData()
            ids = ids if ids is not None else [b.id for b in prj.buildings]
            walls = None if where == "roof" else {
                i: [fk for fk, kind in prj.building_face_keys(i) if kind == "walls"] for i in ids}
            if where == "walls":
                self.paint_walls_from_map(walls, source)
            else:
                self.paint_roofs_from_map(ids, source, ground=False, walls=walls)
            return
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
        studio = getattr(self, "_theme_studio", None)
        if studio is not None:
            studio.sync_blocks()

    def _wear_block_colours(self):
        """A new design's blocks start in the person's block colours (Theme studio > Colours; white until picked)."""
        mine = store.block_colours()
        self.project.colors.update({WALL: mine["walls"], ROOF: mine["roof"]})

    def block_colours(self) -> dict:
        """What the Theme studio's Blocks row shows ("walls", "roof": this design's) and puts back on Undo changes
        ("new_walls", "new_roof": the ones new designs start in)."""
        mine = store.block_colours()
        return {"walls": tuple(self.project.colors[WALL]), "roof": tuple(self.project.colors[ROOF]),
                "new_walls": mine["walls"], "new_roof": mine["roof"]}

    def set_block_colours(self, colours: dict):
        """Colour this design's blocks (one undo step) and remember the colours for new designs; keys as in
        :meth:`block_colours`. Painted faces keep their paint."""
        store.set_block_colours(**{k: colours[f"new_{k}"] for k in ("walls", "roof") if f"new_{k}" in colours})
        now = {kind: tuple(int(c) for c in colours[k]) for k, kind in (("walls", WALL), ("roof", ROOF))
               if k in colours}
        if any(tuple(self.project.colors[kind]) != rgb for kind, rgb in now.items()):
            self.project.checkpoint()
            self.project.colors.update(now)
            self.render_model()
        self._sync_color_buttons()

    # ------------------------------------------------------------------ export / project
    def _save_path(self, title, suffix, filt):
        base = Path(self.project.source).stem if self.project.source else "design"
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, title, base + suffix, filt)
        if path and not path.lower().endswith(suffix):
            path += suffix
        return path

    def project_saved(self, path) -> None:
        super().project_saved(path)
        self._pet_react("save")

    def export_outlines(self, suffix, three_d=False):
        """Footprints, or with *three_d* 3D outlines (roof and base rings, and the corner edges from roof to bottom)."""
        if not self.project.buildings:
            return self.error("There are no buildings yet: draw one, or Find outlines in a scan.")
        filt = "GeoJSON (*.geojson)" if suffix == ".geojson" else "DXF (*.dxf)"
        path = self._save_path("Export 3D outlines" if three_d else "Export footprints", suffix, filt)
        if path:
            ok = [False]

            def _run():
                self.project.export_outlines(path, three_d=three_d)
                ok[0] = True

            self._guard(_run)
            if ok[0]:
                self.statusBar().showMessage(f"Saved {path}")
                self._pet_react("export")

    def export_3d(self, suffix):
        filt = "glTF binary (*.glb)" if suffix == ".glb" else "Wavefront OBJ (*.obj)"
        path = self._save_path("Export 3D model", suffix, filt)
        if path:
            georef = self.georef.isChecked()

            def _done(_r):
                self.statusBar().showMessage(f"Saved {path}")
                self._pet_react("export")

            self.run_task("Exporting…", lambda: self.project.export_3d(path, georeferenced=georef), _done)

    def save_screenshot(self):
        path = self._save_path("Save screenshot", ".png", "PNG image (*.png)")
        if path:
            self.plotter.screenshot(path)
            self.statusBar().showMessage(f"Saved {path}")
            self._pet_react("export")

    def stickers_on_photo_dialog(self, path=None):
        """Stickers on a photo: the window opens beside this one, on the wall chosen in the plan (else the first wall
        with stickers), and asks for the photo unless *path* is given. Returns the window."""
        from .ui.photo_wrap_dialog import PhotoWrapDialog

        if not self.project.buildings or not any(st.decal is not None and len(st.decal.faces)
                                                 for st in self.project.stickers):
            QtWidgets.QMessageBox.information(
                self, "Stickers on a photo",
                "Put some stickers on a building's walls first (the Stickers step); then you can see them on a photo "
                "of the real building.")
            return None
        old = getattr(self, "_photo_wrap", None)
        if old is not None:
            old.close()
        bid, k = self.selected_wall if self.selected_wall is not None else (None, None)
        dlg = self._photo_wrap = PhotoWrapDialog(self.project, bid, k, self)
        dlg.setAttribute(Qt.WA_DeleteOnClose, True)
        dlg.destroyed.connect(lambda *_: setattr(self, "_photo_wrap", None))
        dlg.show()
        if path is not None:
            dlg.load_photo(path)
        elif not self.synchronous:
            QtCore.QTimer.singleShot(0, dlg.choose_photo)  # straight on to the photo
        return dlg

    def open_tiff_studio(self, path=None, model=None):
        """Open the TIFF / GeoTIFF Photo Studio dialog to cut and enhance TIFF or ground-photo imagery."""
        from .ui.tiff_studio_dialog import open_tiff_studio_dialog

        return open_tiff_studio_dialog(self, path=path, model=model)

    def open_project(self, path=None):
        if self.is_presenting:
            self.leave_present()
        if path is None:  # several files can be picked (Ctrl+A picks all): each opens in turn
            paths = self._ask_open_paths("Open project (or pick several files to open them all)", OPEN_FILTER)
            new = next((p for p in paths if Path(p).suffix.lower() in (*PROJECT_EXTS, *SCAN_EXTS)), None)
            if new and not self._may_close(Path(new).name):  # it takes the place of work that isn't saved
                return
            if len(paths) > 1:
                return self.open_many(paths)
            path = paths[0] if paths else ""
            if not path:
                return
        if Path(path).suffix.lower() not in PROJECT_EXTS:  # a 3D model picked from the same dialog
            return self.open_data(path)
        self.run_task("Opening project…", lambda: Project.open(path), lambda prj: self._project_opened(prj, path))

    def _project_opened(self, prj, path=None):
        self.cancel_command(quiet=True)
        if hasattr(self, "_infer_reset"):
            self._infer_reset(render=False)
        if hasattr(self, "_infer_reset"):
            self._infer_reset(render=False)
        self._cut_interrupted()  # a shape under way belongs to the old project's building
        self._roof_project_changed()  # so does a roof handle drag, and no roof is being edited (ui/rooftools.py)
        if hasattr(self, "stop_walkthrough"):
            self.stop_walkthrough(restore_camera=False)
        self._forget_photos_on_their_way()  # (ui/mappaint.py)
        self.project = prj
        self.selected_models, self.hidden_models = set(), set()
        self.selected_roof = None
        self.edit_path, self._placing = [], None
        if path:
            self.top_bar.set_file_name(Path(path).name)
            self._remember_file(path)
            self.project_file_is(path)
        self._sync_color_buttons()
        self.render_all()
        self._refresh_building_list()
        self._refresh_placed_list()
        self._update_info()
        self._refresh_layers()
        self._sync_model_box()
        self._sync_enabled()
        self.reset_view()
        self._hide_history.clear()  # it names the old project's things
        self.sync_fog_from_project()
        self.sync_scene_lighting(render=True)
        self._sync_lighting_panel()
        self._sync_pbr_panel()
        if hasattr(self, "_sync_walkthrough_ui"):
            self._sync_walkthrough_ui()
        if hasattr(self, "refresh_outliner"):
            self.refresh_outliner()
        self._suggest_compact()  # a heavy model: say how to make it lighter
        if prj.data is None and prj.source and Path(prj.source).suffix.lower() in MODEL_EXTS:
            self.statusBar().showMessage(f"Source file not found: {prj.source} (outlines and stickers kept)")

    # ------------------------------------------------------------------ misc
    def _wire_su_pro_menu_actions(self):
        """Ensure SketchUp Pro Hide/Unhide (Selected/Last/All), Hidden Objects, and Two-Point Perspective menu actions
        are wired cleanly without duplicating actions already added by SketchUpExtras."""
        menus = {a.menu().title().replace("&", ""): a.menu() for a in self.main_menu.actions() if a.menu()}
        edit = menus.get("Edit")
        if hasattr(self, "hide_act") and self.hide_act is not None:
            self.su_hide_act = self.hide_act
        else:
            self.su_hide_act = QtGui.QAction("Hide", self, toolTip="Hide selected objects")
            self.su_hide_act.triggered.connect(lambda *_: self.su_hide_selection())
            self.addAction(self.su_hide_act)
            if edit is not None:
                edit.addSeparator()
                edit.addAction(self.su_hide_act)
        if edit is not None:
            unhide = next(
                (a.menu() for a in edit.actions()
                 if a.menu() is not None and a.menu().title().replace("&", "") == "Unhide"),
                None,
            )
            if unhide is None:
                unhide = edit.addMenu("Unhide")
                self.unhide_selected_act = unhide.addAction("Selected", lambda *_: self.su_unhide_selected())
                unhide.addAction("Last", lambda *_: self.su_unhide_last())
                unhide.addAction("All", lambda *_: self.su_unhide_all())
            else:
                has_selected = any(a.text().replace("&", "").strip().lower() == "selected" for a in unhide.actions())
                if not has_selected:
                    self.unhide_selected_act = QtGui.QAction(
                        "Selected", self, toolTip="Unhide selected hidden objects (e.g. from Outliner)"
                    )
                    self.unhide_selected_act.triggered.connect(lambda *_: self.su_unhide_selected())
                    first = unhide.actions()[0] if unhide.actions() else None
                    if first is not None:
                        unhide.insertAction(first, self.unhide_selected_act)
                    else:
                        unhide.addAction(self.unhide_selected_act)
        view = menus.get("View")
        if not hasattr(self, "show_hidden_act") or self.show_hidden_act is None:
            self.show_hidden_act = QtGui.QAction(
                "Hidden Objects", self, checkable=True, toolTip="Show hidden objects as translucent ghosts"
            )
            self.show_hidden_act.triggered.connect(
                lambda *_: self.set_show_hidden_objects(self.show_hidden_act.isChecked())
            )
            self.addAction(self.show_hidden_act)
            if view is not None:
                view.addAction(self.show_hidden_act)
        if not hasattr(self, "two_point_act") or self.two_point_act is None:
            self.two_point_act = QtGui.QAction(
                "Two-Point Perspective", self, checkable=True,
                toolTip="Keep vertical edges strictly upright until you orbit",
            )
            self.two_point_act.triggered.connect(
                lambda *_: self.set_two_point_perspective(self.two_point_act.isChecked())
            )
            self.addAction(self.two_point_act)
            cam = next(
                (a.menu() for a in view.actions()
                 if a.menu() is not None and a.menu().title().replace("&", "") == "Camera"),
                None,
            ) if view is not None else None
            if cam is not None:
                cam.addAction(self.two_point_act)

    def show_guide(self, tab: str = "manual"):
        """Open the searchable offline User Manual & Keyboard Shortcuts dialog on *tab*."""
        target = tab if isinstance(tab, str) and tab.strip() else "manual"
        return help_dialog.open_help_dialog(self, tab=target)

    def open_help_manual(self):
        """Open the searchable offline User Manual dialog."""
        return self.show_guide("manual")

    def open_keyboard_shortcuts(self):
        """Open the searchable Help dialog directly on Keyboard Shortcuts & CAD Commands."""
        return self.show_guide("shortcuts")

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls() or e.source() is self.lib_list or e.mimeData().hasFormat(SHAPE_MIME):
            e.acceptProposedAction()

    def dropEvent(self, e):
        if e.source() is self.lib_list:  # a library tile dropped on the 3D view
            self._drop_sticker_at(e.position().toPoint())
            return
        if e.mimeData().hasFormat(SHAPE_MIME):  # a tile of the Shapes panel dropped on the 3D view
            self._drop_shape_at(e.position().toPoint(), bytes(e.mimeData().data(SHAPE_MIME)).decode("utf-8"))
            return
        files = []
        for url in e.mimeData().urls():
            local = url.toLocalFile()
            if not local:
                continue
            p = Path(local)
            ext = p.suffix.lower()
            if ext in IMAGE_EXTS and not (ext in GEOTIFF_EXTS and photo_has_place(p)):  # a GeoTIFF map: the ground
                self._guard(lambda p=p: self.add_library_image(p.stem, load_image(p)))
            else:
                files.append(str(p))
        if files:
            self.open_many(files, self.open_dropped)  # one after another, never two at once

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

    def _may_close(self, opening: str = "") -> bool:
        """False keeps the window open (with *opening*, a file about to replace the design: keeps the design and
        doesn't open it). Work that isn't saved gets a question first: save it, close without saving, or cancel.
        "Save first" closes only once the project really was saved (not when the Save as window was closed, saving
        failed, or it was saved as another kind of file)."""
        if self.synchronous or not self.project.has_unsaved_changes:  # the self-test: nobody to answer
            return True
        answer = self._ask_before_close(opening)
        if answer == "save":
            self.save_project()
            return not self.project.has_unsaved_changes
        return answer == "close"

    def _ask_before_close(self, opening: str = "") -> str:
        """The question before closing with unsaved work (or before *opening*, a file that replaces the design):
        "save", "close" (go on without saving) or "cancel"."""
        label = getattr(getattr(self, "top_bar", None), "file_label", None)
        shown = Path(label.toolTip()) if label is not None and label.toolTip() else None
        name = shown.name if shown is not None and shown.suffix else "this project"  # not "No file open"
        box = QtWidgets.QMessageBox(self)
        box.setIcon(QtWidgets.QMessageBox.Warning)
        box.setWindowTitle(f"Open {opening}?" if opening else "Close PostTerra SketchMapper?")
        box.setText(f"You're still working on {name}: some changes aren't saved yet.")
        box.setInformativeText(f"Do you want to save the project before opening {opening}?" if opening
                               else "Do you want to save the project before closing?")
        save = box.addButton("Save first…", QtWidgets.QMessageBox.AcceptRole)
        close = box.addButton("Open without saving" if opening else "Close without saving",
                              QtWidgets.QMessageBox.DestructiveRole)
        cancel = box.addButton("Cancel", QtWidgets.QMessageBox.RejectRole)
        box.setDefaultButton(save)
        box.setEscapeButton(cancel)
        box.exec()
        clicked = box.clickedButton()
        return "save" if clicked is save else "close" if clicked is close else "cancel"

    def closeEvent(self, e):
        if not self._may_close():
            e.ignore()  # the window stays, with the work in it
            return
        try:  # corrections in the floor plan window live there only
            if getattr(self, "_floorplan_dialog", None) is not None:
                from .ui import floorplan_dialog
                if not floorplan_dialog.may_close(self):
                    e.ignore()
                    return
        except Exception:  # a fault there never keeps the app open
            pass
        try:
            self._save_panel_layout()  # each side open or folded, and its width, for the next start
        except Exception:  # never let a settings problem stop the window from closing
            pass
        self.stop_autosave()  # closed on purpose: the automatic copy goes (ui/safe_save.py)
        self._stop_nav_motion()
        self._drag_proxy_cleanup()
        if hasattr(self, "stop_present_explore"):
            self.stop_present_explore(restore_camera=False)
        if hasattr(self, "stop_escalator_animations"):
            self.stop_escalator_animations()
        if hasattr(self, "stop_walkthrough"):
            self.stop_walkthrough(restore_camera=False)
        self.plotter.close()
        super().closeEvent(e)


# =========================================================================== entry points
GROUND_UNDER = 0.001  # m: how far under the lowest building's foot the ground is drawn


def _world_to_display(plotter, point, renderer=None):
    ren = renderer or plotter.renderer
    ren.SetWorldPoint(*point, 1.0)
    ren.WorldToDisplay()
    x, y, _ = ren.GetDisplayPoint()
    return int(round(x)), int(round(y))


APP_ICON = Path(__file__).resolve().parent / "icons" / "app.ico"


def setup_app_icon(app) -> None:
    """The app's own icon for its windows, and on Windows its own taskbar button (not Python's)."""
    set_windows_app_id()
    if APP_ICON.exists():
        app.setWindowIcon(QtGui.QIcon(str(APP_ICON)))


def apply_window_taskbar_icon(win: QtWidgets.QWidget) -> None:
    """Ensure *win* displays APP_ICON in both the title bar and Windows taskbar/Alt-Tab."""
    if not APP_ICON.exists():
        return
    icon = QtGui.QIcon(str(APP_ICON))
    if not icon.isNull():
        win.setWindowIcon(icon)
    if sys.platform != "win32":
        return
    # Skip native Win32 handle calls under offscreen/minimal test platforms
    app = QtWidgets.QApplication.instance()
    if app is not None and app.platformName().lower() in ("offscreen", "minimal"):
        return
    try:
        import ctypes
        from ctypes import wintypes

        hwnd = int(win.winId())
        if not hwnd:
            return
        user32 = ctypes.windll.user32
        user32.GetSystemMetrics.argtypes = [ctypes.c_int]
        user32.GetSystemMetrics.restype = ctypes.c_int
        user32.LoadImageW.argtypes = [
            wintypes.HINSTANCE, wintypes.LPCWSTR, wintypes.UINT,
            ctypes.c_int, ctypes.c_int, wintypes.UINT,
        ]
        user32.LoadImageW.restype = wintypes.HANDLE
        user32.SendMessageW.argtypes = [
            wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM,
        ]
        user32.SendMessageW.restype = ctypes.c_ssize_t
        user32.DestroyIcon.argtypes = [wintypes.HICON]
        user32.DestroyIcon.restype = wintypes.BOOL

        IMAGE_ICON = 1
        LR_LOADFROMFILE = 0x0010
        WM_SETICON = 0x0080
        ICON_SMALL = 0
        ICON_BIG = 1
        SM_CXICON, SM_CYICON = 11, 12
        SM_CXSMICON, SM_CYSMICON = 49, 50

        big_w = max(32, user32.GetSystemMetrics(SM_CXICON))
        big_h = max(32, user32.GetSystemMetrics(SM_CYICON))
        sm_w = max(16, user32.GetSystemMetrics(SM_CXSMICON))
        sm_h = max(16, user32.GetSystemMetrics(SM_CYSMICON))
        ico_path = str(APP_ICON)

        h_big = user32.LoadImageW(None, ico_path, IMAGE_ICON, big_w, big_h, LR_LOADFROMFILE)
        h_small = user32.LoadImageW(None, ico_path, IMAGE_ICON, sm_w, sm_h, LR_LOADFROMFILE)

        old_handles = getattr(win, "_win32_icon_handles", ())
        new_handles = []
        if h_big:
            user32.SendMessageW(hwnd, WM_SETICON, ICON_BIG, h_big)
            new_handles.append(h_big)
        if h_small:
            user32.SendMessageW(hwnd, WM_SETICON, ICON_SMALL, h_small)
            new_handles.append(h_small)
        win._win32_icon_handles = tuple(new_handles)
        for old in old_handles:
            try:
                user32.DestroyIcon(old)
            except OSError:
                pass
        if new_handles and not getattr(win, "_win32_icon_cleanup_wired", False):
            win._win32_icon_cleanup_wired = True
            handles_box = [tuple(new_handles)]
            win._win32_icon_handles_box = handles_box

            def _cleanup(_obj=None, _box=handles_box):
                for h in _box[0]:
                    try:
                        user32.DestroyIcon(h)
                    except OSError:
                        pass
                _box[0] = ()

            win.destroyed.connect(_cleanup)
        elif hasattr(win, "_win32_icon_handles_box"):
            win._win32_icon_handles_box[0] = tuple(new_handles)
    except (AttributeError, OSError, RuntimeError, ValueError):
        pass


def _selftest_themes(win) -> None:
    """Every preset theme dresses the window while the 3D view keeps its light / dark colours; the picker opens."""
    from .ui import appearance as ap

    for pid in ap.PRESET_ORDER:
        t = ap.preset(pid)
        win.apply_ui_theme(t)
        assert th.palette()["accent"] == t.accent and th.active() == t, pid
        bg = QtGui.QColor.fromRgbF(*win.plotter.renderer.GetBackground()).name()
        assert bg == th.view_style(t.base).bg, (pid, bg)
    win.show_theme_picker()
    QtWidgets.QApplication.processEvents()
    picker = win._theme_picker
    assert picker.isVisible() and picker.findChild(QtWidgets.QToolButton, "swatch:Christmas") is not None
    picker.findChild(QtWidgets.QToolButton, "swatch:Ocean").click()  # as a person picks one
    assert not picker.isVisible() and th.active() == ap.preset("ocean") and ap.load_active() == ap.preset("ocean")
    win.show_theme_picker()  # a second time: a fresh picker, the last one goes
    # what the running app's event loop does: the old picker is deleted before anything else can restyle the app
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
    QtWidgets.QApplication.processEvents()
    win._theme_picker.close()
    win.apply_ui_theme(ap.preset("light"))
    print(f"themes: {len(ap.PRESET_ORDER)} presets applied, picker OK")


def _selftest_layout(win) -> None:
    """Mirror puts the tool rail on the right and the tray and its panels on the left; spacing and icon size."""
    QtWidgets.QApplication.processEvents()
    start = {"mirror": False, "spacing": "normal", "icons": "normal", "tool_names": win.rail.labels()}
    scene_side, flow_side = win.scene_dock.side, win.dock.side
    win.apply_ui_layout({"mirror": True, "spacing": "roomy", "icons": "large"})
    QtWidgets.QApplication.processEvents()
    assert win.toolBarArea(win.rail_bar) == Qt.RightToolBarArea and win.toolBarArea(win.tray_bar) == Qt.LeftToolBarArea
    assert win.tray_dock.side == "left" and win.scene_dock.side != scene_side and win.dock.side != flow_side
    assert win.rail.buttons()[0].iconSize().width() == 24 and floatpanel.MARGIN == 20
    assert store.ui_layout() == {"mirror": True, "spacing": "roomy", "icons": "large"}
    win.apply_ui_layout(start)
    QtWidgets.QApplication.processEvents()
    assert win.toolBarArea(win.rail_bar) == Qt.LeftToolBarArea and win.tray_dock.side == "right"
    assert win.scene_dock.side == scene_side and win.dock.side == flow_side and floatpanel.MARGIN == 12
    print("layout: mirror, spacing, icons OK")


def _selftest_christmas(win) -> None:
    """Christmas: snow, lights, snow caps and the star show, the festive clock runs, and the 3D view never renders for
    them; back on Light the clock stops."""
    import time
    from dataclasses import replace

    from .ui import appearance as ap
    from .ui import graphics

    app = QtWidgets.QApplication.instance()
    c = festive.clock()
    patched = app.applicationState() != Qt.ApplicationActive  # a hidden desktop never puts the app in front
    if patched:
        c._active = lambda: True
    profile = graphics._current  # Balanced and Low keep the festive things still: this checks them moving, as High
    graphics._current = replace(graphics.current(), animations=True)

    def settle(seconds: float) -> None:
        end = time.perf_counter() + seconds
        while time.perf_counter() < end:
            app.processEvents()
            QtCore.QThread.msleep(10)

    try:
        win.apply_ui_theme(ap.preset("christmas"))
        settle(0.3)
        assert c.running(), "the festive clock is not running"
        lights = [w for w in win.top_bar.findChildren(QtWidgets.QWidget) if w.property("festive") == "lights"]
        assert lights and lights[0].isVisible(), "no lights on the top bar"
        assert win.top_bar.star.isVisible(), "no star"
        caps = [w for w in win.cmd_bar.findChildren(QtWidgets.QWidget) if w.property("festive") == "cap"]
        assert caps and caps[0].isVisible(), "no snow cap on the command bar"
        renders = [0]
        ren_win = win.plotter.ren_win
        tag = ren_win.AddObserver("EndEvent", lambda *_: renders.__setitem__(0, renders[0] + 1))
        try:
            settle(0.6)
        finally:
            ren_win.RemoveObserver(tag)
        assert renders[0] == 0, f"the 3D view rendered {renders[0]} times for the snow"
        win.apply_ui_theme(ap.preset("light"))
        settle(0.1)
        assert not c.running(), "the festive clock still runs on Light"
        assert not lights[0].isVisible() and not win.top_bar.star.isVisible()
    finally:
        if patched:
            del c._active
        graphics._current = profile
    print("christmas: snow, lights, caps, star; no 3D renders OK")


def _selftest_studio(win) -> None:
    """The Theme studio edits the real window live, Undo changes puts the start theme back, and closing keeps it."""
    from .ui import appearance as ap

    app = QtWidgets.QApplication.instance()
    start = th.active()
    studio = win.open_theme_studio()
    app.processEvents()
    assert studio.isVisible() and studio.current == start and win.open_theme_studio() is studio
    studio.set_value("accent", "#aa3366")
    app.processEvents()
    assert th.palette()["accent"] == "#aa3366" and not th.active().builtin, th.palette()["accent"]
    assert th.active().name == f"{start.name} (my copy)" or not start.builtin
    studio.findChild(QtWidgets.QPushButton, "undo_changes").click()
    app.processEvents()
    assert th.active() == start and th.palette()["accent"] == start.accent
    assert all(t.name != f"{start.name} (my copy)" for t in ap.own_themes())
    studio.close()
    app.processEvents()
    assert not studio.isVisible() and th.active() == start and ap.load_active() == start
    print("theme studio: live edit + undo OK")


def selftest(screenshot: str) -> int:
    """Drive the whole workflow on demo data and save a screenshot (used for verification)."""
    os.environ["POSTTERRA_HOME"] = str(Path(tempfile.mkdtemp(prefix="postterra_home_")))  # keep the user's settings
    os.environ.setdefault("POSTTERRA_TODAY", "2027-07-15")  # no festival's month: the checks start in the light theme
    set_windows_app_id()
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    setup_app_icon(app)
    assert not app.windowIcon().isNull(), "the app icon did not load"
    th.apply(app, appearance.theme_now()[0])
    win = MainWindow()
    win.synchronous = True
    win.new_h.setValue(6.0)  # the checks below draw blocks; a flat face first is check_drawing_stays_flat_until_pulled
    from .selftest_more import FakeTiles

    win._map_opener = FakeTiles()  # no check may fetch real map tiles
    win.show()
    app.processEvents()
    tmp = Path(tempfile.mkdtemp(prefix="postterra_selftest_"))
    sample = demo_data.write_demo_obj(tmp / "sample.obj")
    from PySide6.QtTest import QTest

    # dropping a 3D model puts it on the mouse in the design, as a 3D Warehouse download (open_dropped): the 3D view
    # must not swallow the drop with its own mesh reader
    assert not win.plotter.interactor.acceptDrops(), "the 3D view would grab dropped files"
    mime = QtCore.QMimeData()
    mime.setUrls([QtCore.QUrl.fromLocalFile(str(sample))])
    win.dropEvent(QtGui.QDropEvent(QtCore.QPointF(10, 10), Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier))
    end = time.monotonic() + 30
    while win.click_mode != "warehouse" and time.monotonic() < end:  # read on a helper thread
        win._wh_pool.waitForDone(100)
        app.processEvents()
    assert win.click_mode == "warehouse" and win._wh_place[0].name == "sample", "the dropped model is not on the mouse"
    win.set_mode("select")  # placed nowhere: Import 3D model brings it in as a model of its own below
    prj = win.project
    assert not prj.models and not prj.groups, "the dropped model was placed without a click"
    win.import_model_dialog(str(sample))
    assert len(prj.models) == 1 and prj.models[0].name == "sample", prj.models
    mid = prj.models[0].id
    assert win.selected_models == {mid} and not win.model_box.isHidden(), "the imported model is not selected"
    assert any(getattr(o, "model_id", None) == mid for o in win.model_objs), "the model is not drawn"
    assert win.tabs.currentIndex() == 1 and win.summary_card.text() == "1 model", win.summary_card.text()
    assert win.top_bar.step_bar.step_state(0) == "done"
    assert win.recent_list.count() >= 1 and win.recent_list.item(0).toolTip() == str(sample)
    win._refresh_scene_tree()
    assert any(win._tree_key(it) == ("model", mid) for it in win._tree_items()), "the model is not in the Scene"
    print("import: a dropped OBJ went on the mouse; Import 3D model made it a selected model in the scene")

    # typed commands, AutoCAD style: with the model already selected they ask for points straight away
    def low(i=mid):
        return np.asarray(prj.model(i).bounds()[0])

    def size(i=mid):
        a, b = prj.model(i).bounds()
        return np.asarray(b) - np.asarray(a)

    def typed(*answers):
        for a in answers:
            win._cmd_submit(a)

    lo0, e0 = low(), size()
    win.run_command("m")
    assert win.command_running and win._ask.kind == "point", "MOVE should ask for the base point"
    typed("0,0", "@10,5")
    assert not win.command_running and np.allclose(low() - lo0, [10, 5, 0]), low() - lo0
    win.undo()
    assert np.allclose(low(), lo0)
    win._select_model(mid)
    typed("rotate", "0,0", "90")
    assert np.allclose(size()[:2], e0[[1, 0]], atol=1e-6), (size(), e0)
    win.undo()
    win._select_model(mid)
    typed("sc", "0,0", "2")
    assert np.allclose(size(), 2 * e0), size()
    win.undo()
    win._select_model(mid)
    typed("co", "0,0", "@0,200", "")
    assert len(prj.models) == 2 and win.selected_models != {mid}, "COPY made no copy"
    win.undo()
    assert len(prj.models) == 1
    win._select_model(mid)
    typed("ar", "r", "1", "3", "150")
    assert len(prj.models) == 3, "a 1 x 3 ARRAY should make two copies"
    win.undo()
    win._select_model(mid)
    typed("mi", "-20,0", "-20,10", "")
    assert len(prj.models) == 2, "MIRROR keeps the original by default"
    win.undo()
    assert len(prj.models) == 1 and np.allclose(low(), lo0)
    print("commands: MOVE, ROTATE, SCALE, COPY, ARRAY, MIRROR on a model, each one Undo")

    # typing into the 3D view goes to the command line; the line edit runs commands with Enter
    win.plotter.interactor.setFocus()
    QTest.keyClick(win.plotter.interactor, Qt.Key_5)
    assert win.cmd_bar.edit.text() == "5" and win.cmd_bar.edit.hasFocus(), "digits should go to the command line"
    win.cmd_bar.edit.clear()
    QTest.keyClicks(win.cmd_bar.edit, "help")
    QTest.keyClick(win.cmd_bar.edit, Qt.Key_Return)
    assert "MIRROR (mi)" in win.cmd_bar.history.toPlainText(), "HELP did not list the commands"
    QTest.keyClick(win.cmd_bar.edit, Qt.Key_Escape)

    # drawing with typed points: a rectangle, a polygon from distances and angles, then its height
    win.set_mode("rect")
    typed("300,0", "@12,8")
    assert len(prj.buildings) == 1 and abs(prj.buildings[0].area - 96) < 1e-6, prj.buildings
    win.set_mode("poly")
    typed("400,0", "@10<0", "@10<90", "@10<180")
    win.finish_polygon()
    assert len(prj.buildings) == 2 and abs(prj.buildings[1].area - 100) < 1e-6, prj.buildings
    bid = prj.buildings[1].id
    win._clear_model_selection()
    win._select_building(bid)
    typed("h", "9")
    assert abs(prj.building(bid).height - 9) < 1e-9
    typed("o", "1")
    assert abs(prj.building(bid).area - 144) < 1e-6, prj.building(bid).area
    win.undo()
    # object snap finds the corner of the drawn rectangle; Ortho keeps a line straight
    xy, snap = win._cad_xy(np.array([300.2, 0.15]))
    assert snap is not None and snap.kind == "endpoint" and np.allclose(xy, (300, 0)), (xy, snap)
    win.osnap_on = False
    win._set_toggle("ORTHO", True)
    xy, _ = win._cad_xy(np.array([355.0, 52.0]), base=np.array([340.0, 50.0, 0.0]))
    assert abs(xy[1] - 50.0) < 0.51, xy
    win._set_toggle("ORTHO", False)
    win.osnap_on = True
    typed("di", "0,0", "3,4")
    assert "Distance = 5.000 m" in win.cmd_bar.history.toPlainText()
    print("drawing: typed rectangle and polygon, HEIGHT, OFFSET, object snap, Ortho, DISTANCE")

    # layers: move the model to a new layer, hide the layer, show it again
    prj.add_layer("Context")
    win._select_model(mid)
    win._move_selection_to_layer("Context")
    assert prj.model(mid).layer == "Context"
    win._refresh_layers()
    assert win.layer_tree.topLevelItemCount() == 2
    item = next(win.layer_tree.topLevelItem(i) for i in range(2)
                if win.layer_tree.topLevelItem(i).data(0, Qt.UserRole) == "Context")
    item.setCheckState(0, Qt.Unchecked)  # the tick box hides the layer
    assert not prj.layer("Context").visible
    assert not any(getattr(o, "model_id", None) == mid for o in win.model_objs), "a hidden layer still shows"
    item = next(win.layer_tree.topLevelItem(i) for i in range(2)
                if win.layer_tree.topLevelItem(i).data(0, Qt.UserRole) == "Context")
    item.setCheckState(0, Qt.Checked)
    assert any(getattr(o, "model_id", None) == mid for o in win.model_objs)
    print("layers: move to a layer, hide and show it from the Layers list")

    # every export format, then the project with models and layers round trip
    from . import features as _features
    from . import skp as _skp
    skp_ready = _skp.status()[0] or _features.enabled("skp_open")
    for ext in export_formats():
        if ext == ".skp" and not skp_ready:  # SketchUp files need the SketchUp SDK or the built-in writer
            continue
        out = tmp / f"scene{ext}"
        win.project.export_3d(out)
        assert out.exists() and out.stat().st_size > 0, out
    win.project.save(tmp / "models.ptsm")
    win.open_project(str(tmp / "models.ptsm"))
    prj = win.project
    assert len(prj.models) == 1 and len(prj.buildings) == 2 and prj.layer("Context") is not None
    print(f"export: {', '.join(export_formats())} · project with models and layers saved and opened again")

    # maps and GIS: place the design, then Google Earth, File Geodatabase and Scene Layer Package
    try:
        import pyproj  # noqa: F401
        has_pyproj = True
    except ImportError:
        has_pyproj = False
    if has_pyproj:
        dlg = win.location_dialog()
        dlg.by_lat_lon.setChecked(True)
        dlg.lat.setValue(52.37)
        dlg.lon.setValue(4.89)
        win.apply_location_dialog(dlg)
        dlg.deleteLater()
        assert "52.370000" in win.location_label.text()
        win.export_map(".kmz", str(tmp / "map.kmz"))
        win.export_map(".slpk", str(tmp / "map.slpk"))
        assert (tmp / "map.kmz").stat().st_size > 0 and (tmp / "map.slpk").stat().st_size > 0
        try:
            import pyogrio  # noqa: F401
            win.export_map(".gdb", str(tmp / "map.gdb"))
            assert (tmp / "map.gdb").is_dir()
        except ImportError:
            pass
        print("maps: location set, KMZ, SLPK and GDB written")

    # erase everything with the command (one Undo brings both kinds back)
    win._select_everything()
    typed("e")
    assert not prj.models and not prj.buildings
    win.undo()
    assert len(prj.models) == 1 and len(prj.buildings) == 2
    win.bld_list.clearSelection()
    win._clear_model_selection()
    print("erase: buildings and models together, one Undo")

    # SketchUp-style tools: Circle, Scale and Push/Pull with a typed exact value, axis inference, Text, Eraser,
    # Section plane, Face styles and Scenes
    from .modeling import regular_polygon
    from .ui.sketchtools import FACE_STYLES

    disc = regular_polygon((0, 0), 5, 24).area
    win.set_mode("circle")
    n0 = len(prj.buildings)
    typed("600,0", "5")
    circle = prj.buildings[-1]
    assert len(prj.buildings) == n0 + 1 and abs(circle.area - disc) < 1e-6, prj.buildings
    win.set_mode("scalebld")
    assert win._begin_item_drag({"bid": circle.id, "mid": None, "pos": np.array([605.0, 0.0, 3.0])})
    win._end_drag()
    typed("2")  # right after the drag: exactly twice as big
    assert abs(prj.building(circle.id).area - 4 * disc) < 1e-3, prj.building(circle.id).area
    win.set_mode("pushpull")
    prj.checkpoint()
    win._drag = {"kind": "roof", "ids": [circle.id], "pos": np.array([600.0, 0.0, 6.0]),
                 "dir": np.array([0.0, 0.0, 1.0]), "h0": prj.building(circle.id).height,
                 "base": prj.building_pose([circle.id])}
    win._end_drag()
    typed("14")
    assert abs(prj.building(circle.id).height - 14.0) < 1e-9
    win.osnap_on = False
    xy, _ = win._cad_xy(np.array([620.0, 0.3]), base=np.array([600.0, 0.0, 0.0]))
    assert win._axis_hit == "x" and np.allclose(xy, (620.0, 0.0)), (xy, win._axis_hit)
    win.osnap_on = True
    win.add_text_label("Entrance", (600.0, -12.0, 0.0))
    assert "annotations-labels" in win.plotter.actors and len(prj.annotations) == 1
    win.set_mode("eraser")
    assert win.click_at(*_world_to_display(win.plotter, (600.0, -12.0, 0.0))) and not prj.annotations
    win.zoom_to_building(circle.id)
    win.plotter.render()
    assert not win.click_at(*_world_to_display(win.plotter, (609.9, 0.0, 5.0))), "a click on a wall erases nothing"
    assert prj.building(circle.id) is not None
    assert win.click_at(*_world_to_display(win.plotter, (610.0, 0.0, 14.0))), "the eraser missed the building's edge"
    gone = prj.building(circle.id).solid.marks  # its rim is gone, the building stays
    assert len(gone) > 20 and set(gone.values()) == {"hidden"}, gone
    win.undo()
    assert prj.building(circle.id).solid is None
    win.set_section((600.0, 0.0, 3.0), (1.0, 0.0, 0.0))

    def cuts():
        return [(a.GetMapper().GetClippingPlanes().GetNumberOfItems() if a.GetMapper().GetClippingPlanes() else 0)
                for a in win.model_actors]

    assert cuts() and all(c == 1 for c in cuts()), cuts()
    win.clear_section()
    assert not any(cuts())
    for key, _label in FACE_STYLES:
        win.set_face_style(key)
        opacity = max(a.GetProperty().GetOpacity() for a in win.model_actors)
        assert opacity < 0.05 if key == "wire" else opacity < 0.5 if key == "xray" else opacity == 1.0, (key, opacity)
        assert ("style_edges" in win.plotter.actors) == (key in ("hidden", "wire", "xray")), key
    win.set_face_style("textured")
    scene = win.add_scene_now()
    saved = np.array(win.plotter.camera.position)
    win.plotter.camera.position = tuple(saved + 40.0)
    win.go_to_scene(0)
    assert np.allclose(win.plotter.camera.position, saved) and win._scene_buttons.count() == 1
    prj.save(tmp / "sketchup.ptsm")
    assert Project.open(tmp / "sketchup.ptsm").scenes[0]["name"] == scene["name"]
    win.set_mode("select")
    print("sketchup-style: circle, scale and push/pull with typed values, red axis, text, eraser, section, "
          "6 face styles, scenes")

    # scans: a dropped LAS opens as the design's scan, Find outlines finds its buildings, Build 3D makes them blocks
    files = demo_data.write_demo_files(tmp / "scans")
    mime = QtCore.QMimeData()
    mime.setUrls([QtCore.QUrl.fromLocalFile(str(files["las"]))])
    win.dropEvent(QtGui.QDropEvent(QtCore.QPointF(10, 10), Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier))
    prj = win.project
    assert isinstance(prj.data, PointCloud) and Path(prj.source).name == "demo.las", prj.data
    assert win.points_actor is not None and not win.find_btn.isHidden(), "the scan's points or Find outlines are missing"
    assert not prj.models and win.summary_card.text() == "No buildings yet: Find outlines.", win.summary_card.text()
    win.extract_outlines()
    assert len(prj.buildings) == 3 and prj.building_mesh is None, prj.buildings
    assert win.build_blocks_act.isEnabled() and win.summary_card.text().startswith("3 outlines found")
    win.build_3d()
    assert prj.building_mesh is not None and len(win.model_actors) > 0
    print("scan: dropped LAS opened, Find outlines found 3 buildings, Build 3D blocks made them")
    # a sticker placed 1 m before a corner wraps round it, like vinyl; the panel's tick box turns that off
    b = min(prj.buildings, key=lambda x: x.area)
    ring = np.asarray(shapely.geometry.polygon.orient(b.polygon, 1.0).exterior.coords)[:, :2]
    a, c = ring[0], ring[1]
    d = (c - a) / np.linalg.norm(c - a)
    out = np.array([d[1], -d[0]])
    st = prj.add_sticker(text_image("WRAP", color=(255, 255, 255), background=(200, 30, 45)),
                         center=[*(c - d * 1.0), (b.base_z + b.roof_z) / 2], normal=[*out, 0.0], width=4.0)

    def round_the_corner(s):  # sticker points on the next wall lie behind the face of the first one
        rel = s.decal.vertices[:, :2] - a
        return int(np.count_nonzero((rel @ -out) > 0.05))

    assert st.wrap and round_the_corner(st) > 0, "the sticker did not wrap round the corner"
    win._refresh_placed_list(select=len(prj.stickers) - 1)
    win._refresh_sections()
    assert win.s_wrap.isChecked() and win.s_wrap.isEnabled()
    win.s_wrap.setChecked(False)
    assert not prj.stickers[-1].wrap and round_the_corner(prj.stickers[-1]) == 0
    win.undo()
    assert prj.stickers[-1].wrap and round_the_corner(prj.stickers[-1]) > 0
    win.project.export_outlines(tmp / "outlines_3d.dxf", three_d=True)
    assert (tmp / "outlines_3d.dxf").read_text().count("EDGES") >= 4 * 3
    print("wrap: a sticker by a corner goes round it, the tick box turns it off, Undo; 3D outlines exported")
    win.open_data(str(files["bin"]))  # a raw KITTI-style .bin
    win.extract_outlines()
    assert isinstance(win.project.data, PointCloud) and len(win.project.buildings) == 3, win.project.buildings
    win.open_data(str(files["outlines"]))  # CloudCompare / Cloud Mapper outlines open as blocks straight away
    assert win.project.is_outline_file and len(win.project.buildings) == 4 and win.project.building_mesh is not None
    win.open_scan(str(files["obj"]))  # an OBJ opened as a scan, to find outlines in
    win.extract_outlines()
    assert win.project.is_mesh and len(win.project.buildings) == 3, win.project.buildings
    assert "Mesh scan" in win.info.text()
    print("scans: raw .bin, CloudCompare outline .bin and an OBJ mesh scan all give their buildings")

    # the new frame: one rail button per tool, plus Shapes, Sun, Protractor, Position Texture, Import Image on Face and
    # Floor Plan from a Picture; and the light / dark switch recolours the 3D view
    assert len(win.rail.buttons()) == len(TOOLS) + 6, len(win.rail.buttons())
    win.set_theme("dark")
    bg = QtGui.QColor.fromRgbF(*win.plotter.renderer.GetBackground()).name()
    assert bg == "#1d2127", bg
    assert store.theme() == "dark"
    win.set_theme("light")
    bg = QtGui.QColor.fromRgbF(*win.plotter.renderer.GetBackground()).name()
    assert bg == th.view_style("light").bg, bg
    assert not win.top_bar.step_bar.isVisible(), "the step bar shows in the top bar"
    print("frame: top bar (no step bar), tool rail and light / dark theme OK")
    _selftest_themes(win)
    _selftest_layout(win)
    _selftest_christmas(win)
    _selftest_studio(win)

    shot = Path(screenshot)
    win.new_scene()
    win.set_mode("select")
    for poly, h in demo_data.demo_footprints():  # the demo block, drawn
        win.project.add_building(poly, h)
    win._after_model_change()
    assert len(win.project.buildings) == 3, win.project.buildings
    win.bld_list.setCurrentRow(0)
    app.processEvents()
    win.grab().save(str(shot.with_name(shot.stem + "_outlines.png")))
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
    settle()  # the library grid grows a row on a zero-timer; let the layout settle before aiming the click
    win.plotter.render()
    QTest.mouseClick(widget, Qt.LeftButton, Qt.NoModifier, qt_point(target))
    settle()
    assert len(win.project.stickers) == 1, "a mouse click did not place the sticker"
    assert win.sticker_box.isVisibleTo(win), "the Selected sticker section should open for the new sticker"
    sa, b0 = win.right_panel._scroll, win.project.building(win.project.stickers[0].building_id)
    old_name, b0.name = b0.name, "Building 3 (1056 m², 14.0 m high) from the outline file"  # names in files run long
    win._refresh_sections()
    settle()
    b0.name = old_name
    assert sa.widget().minimumSizeHint().width() <= sa.viewport().width(), \
        f"a long building name pushes the right panel past its edge " \
        f"({sa.widget().minimumSizeHint().width()} px needed, {sa.viewport().width()} px there)"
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

    # 2b) handles: in Select the selected sticker shows its outline, 4 corner handles and a rotate handle; dragging a
    #     corner resizes it and the top handle turns it, one undo step each; a click on it leaves it where it is
    win.set_mode("select")
    win.placed_list.setCurrentRow(0)
    settle()
    win.plotter.render()
    st = win.project.stickers[0]
    assert len(win._handle_props) == 3, "the selected sticker shows no handles"
    dpr = widget.devicePixelRatioF()

    def qt_disp(xy):
        return QtCore.QPoint(int(round(xy[0] / dpr)), int(round(widget.height() - 1 - xy[1] / dpr)))

    def drag_disp(path):
        QTest.mousePress(widget, Qt.LeftButton, Qt.NoModifier, qt_disp(path[0]))
        for xy in path[1:]:
            QTest.mouseMove(widget, qt_disp(xy))
            settle()
        QTest.mouseRelease(widget, Qt.LeftButton, Qt.NoModifier, qt_disp(path[-1]))
        settle()

    corners, rot = win._handle_points(st)
    c_d = np.array(_world_to_display(win.plotter, np.asarray(st.center, float)))
    k_d = np.array(_world_to_display(win.plotter, corners[2]))
    assert win._handle_at(*k_d) == 2 and win._handle_at(*c_d) is None
    w0, center0 = st.width, np.array(st.center)
    out = (k_d - c_d) / np.linalg.norm(k_d - c_d)
    drag_disp([k_d + out * 30 * dpr * t for t in (0, 0.33, 0.66, 1.0)])
    st = win.project.stickers[0]
    assert st.width > w0 + 0.1, f"dragging the corner left the width at {st.width:.2f} m (was {w0:.2f})"
    assert abs(win.s_w.value() - st.width) < 0.01, "the W box did not follow the corner"
    assert np.allclose(win._handle_points(st)[0][0], corners[0], atol=1e-6), "the opposite corner moved"
    assert not np.allclose(st.center, center0), "the sticker grew about its middle, not from the opposite corner"
    win.undo()
    assert abs(win.project.stickers[0].width - w0) < 1e-6, "undo did not bring the size back"
    print(f"corner handle: {w0:.2f} m wide grew to {st.width:.2f} m; undo OK")
    win.placed_list.setCurrentRow(0)
    settle()
    st = win.project.stickers[0]
    corners, rot = win._handle_points(st)
    r_d = np.array(_world_to_display(win.plotter, rot))
    c_d = np.array(_world_to_display(win.plotter, np.asarray(st.center, float)))
    rad, a0 = float(np.linalg.norm(r_d - c_d)), math.atan2(*(r_d - c_d)[::-1])
    drag_disp([c_d + rad * np.array([math.cos(a0 + da), math.sin(a0 + da)])
               for da in np.radians(np.linspace(0, 90, 7))])
    turned = win.project.stickers[0].rotation
    assert abs(abs(turned) - 90) <= 10, f"a quarter turn of the top handle turned the sticker {turned:.0f}°"
    win.undo()
    print(f"rotate handle: a quarter turn turned the sticker {turned:.0f}°; undo OK")
    win.placed_list.setCurrentRow(0)
    settle()
    c0 = np.array(win.project.stickers[0].center)
    QTest.mouseClick(widget, Qt.LeftButton, Qt.NoModifier, qt_point(c0))
    settle()
    assert np.allclose(win.project.stickers[0].center, c0), "a click on the selected sticker moved it"
    goal2 = c0 + np.array([*d, 0.0]) * 2.0
    QTest.mousePress(widget, Qt.LeftButton, Qt.NoModifier, qt_point(c0))
    for t in np.linspace(0.25, 1.0, 4):
        QTest.mouseMove(widget, qt_point(c0 + (goal2 - c0) * t))
        settle()
    QTest.mouseRelease(widget, Qt.LeftButton, Qt.NoModifier, qt_point(goal2))
    settle()
    moved = float(np.linalg.norm(win.project.stickers[0].center - c0))
    assert 1.0 < moved < 3.0, f"dragging the middle of the selected sticker moved it {moved:.2f} m, not ~2 m"
    win.undo()
    print("select tool: a click keeps the sticker in place, dragging its middle moves it")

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
    win.placed_list.setCurrentRow(-1)  # nothing selected: a drag on the sticker turns the view, not the sticker
    settle()
    assert not win._handle_props, "the handles stayed after the sticker was deselected"

    # 4) rotating with the mouse (the Orbit tool: in Select a drag draws a selection box, as in SketchUp) still
    #    works and stops when the button is released
    win.set_mode("orbit")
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
    win.set_mode("select")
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
    win.project.save(tmp / "selftest.ptsm")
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
    win.snap.setCurrentIndex(win.snap.findData(1.0))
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
    _tex = win.project.face_texture_at(bid, (16, 2.5, 10), (0, 0, 1))
    assert _tex is not None and _tex.name == "Brick"
    print("paint bucket: roof face painted with Brick")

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
    assert win.scene_dock.side == "right"
    win.swap_panels()
    assert win.scene_dock.side == "left"
    QTest.qWait(50)
    free = win.free_view_rect()
    assert win.scene_dock.geometry().right() < free.left(), "the glass card did not move with its side"
    print("scene tree: select, hide/show and rename OK; panels move left and right")

    # split view: three views share the model, can be reordered, and the tools work in each of them
    win.set_view_count(3)
    QTest.qWait(200)
    assert len(win.order) == 3 and all(win.plotter.ren_win.HasRenderer(v.renderer) for v in win.order)
    assert win._is_plan(win.order[0]) and win.order[1] is win.main_view and win.order[2].kind == "Front"
    assert win.order[2].renderer.GetViewProps().IsItemPresent(win.model_actors[0]), "views do not share the model"
    assert not win.order[0].renderer.GetViewProps().IsItemPresent(win.model_actors[0]), "the plan shows 3D blocks"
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

    # the plan view: Plan + 3D from the view bar; a click in the plan selects a building; the theme reaches it
    win.set_view_count(1)
    win.view_bar_widget.switch._buttons[1].click()
    QTest.qWait(200)
    assert len(win.order) == 2 and win._is_plan(win.order[0]) and win.order[1] is win.main_view
    assert win.view_bar_widget.index() == 1
    plan = win.order[0]
    assert plan.own_props, "the plan view draws nothing"
    assert not plan.renderer.GetViewProps().IsItemPresent(win.model_actors[0]), "the plan shows the 3D blocks"
    pick = next(b for b in win.project.buildings
                if sum(o.polygon.contains(b.polygon.representative_point()) for o in win.project.buildings) == 1)
    c = pick.polygon.representative_point()
    win.set_mode("select")
    win.bld_list.clearSelection()
    QTest.mouseClick(widget, Qt.LeftButton, Qt.NoModifier,
                     qt_point_in(plan, np.array([c.x, c.y, win.project.ground_z()])))
    settle()
    assert win._selected_building_ids() == [pick.id], f"plan click selected {win._selected_building_ids()}"
    assert "walls" in win.status_chip.GetInput(), win.status_chip.GetInput()
    chips = win.wall_bar.chips()
    south = next((c for c in chips if c.text().startswith("South")), chips[0])
    cam_before = np.array(win.main_view.renderer.GetActiveCamera().GetPosition())
    south.click()
    QTest.qWait(50)
    assert not np.allclose(cam_before, win.main_view.renderer.GetActiveCamera().GetPosition()), "camera did not turn"
    assert win.selected_wall == (pick.id, south.property("wallIndex")), win.selected_wall
    assert "wallflash" in win.plotter.actors, "the wall was not highlighted"
    print(f"wall bar: '{south.text()}' turns the 3D view to that wall")
    win.set_theme("dark")
    assert np.allclose(plan.renderer.GetBackground(), QtGui.QColor(th.view_style("dark").plan_bg).getRgbF()[:3],
                       atol=0.01), "the plan did not take the dark theme"
    win.set_theme("light")
    win.set_mode("pushpull")
    QTest.mouseClick(widget, Qt.LeftButton, Qt.NoModifier,
                     qt_point_in(plan, np.array([c.x, c.y, win.project.ground_z()])))
    settle()
    assert "3D view" in win.status_chip.GetInput(), win.status_chip.GetInput()
    win.set_mode("select")
    win.grab().save(str(shot.with_name(shot.stem + "_plan.png")))

    # Present mode: one big 3D view on a sky, the title card and the bar; Before hides the stickers; Esc leaves
    # full screen, then Present, which puts the panels, the Plan + 3D views, the camera, the sun and the tool back
    w0 = next(w for w in building_walls(pick.polygon) if not w.courtyard)
    a0, e0 = max(w0.segments, key=lambda sg: float(np.hypot(*(sg[1] - sg[0]))))
    win.project.add_sticker(text_image("SALE", color=(255, 255, 255), background=(30, 120, 200)),
                            np.array([*(a0 + e0) / 2, (pick.base_z + pick.roof_z) / 2]),
                            np.array([*w0.normal, 0.0]), width=2.0, name="SALE")
    win.render_stickers()
    assert win.sticker_actors
    plain_before = [o.image is None for o in win.model_objs]
    kinds_before = [v.kind for v in win.order]
    mcam = win.main_view.renderer.GetActiveCamera()
    cam_before = np.array(mcam.GetPosition())
    sun_before = (win.sun_on.isChecked(), win.sun_time.value())
    win.top_bar.mode_seg._buttons[1].click()  # Design | Present
    settle()
    assert win.is_presenting and len(win.order) == 1 and win.order[0] is win.main_view
    hidden = (win.scene_dock, win.rail_bar, win.view_bar_widget, win.wall_bar, win.top_bar.step_bar)
    assert not any(w.isVisible() for w in hidden), [type(w).__name__ for w in hidden if w.isVisible()]
    ov = win.present_overlay
    assert ov.isVisible() and ov.title_card.title.text() == win.project.display_title
    assert ov.title_card.subtitle.text().startswith("Vinyl design · ")
    win.plotter.render()
    assert not win.status_chip.GetVisibility(), "the status chip shows in Present"
    marks = [n for n, a in win.plotter.actors.items() if n.startswith(("highlight", "dims")) and a.GetVisibility()]
    assert not marks, f"selection marks show in Present: {marks}"
    sky = QtGui.QColor(win.view_style.sky_top).getRgbF()[:3]
    assert np.allclose(win.main_view.renderer.GetBackground2(), sky, atol=0.01), "no sky behind the buildings"
    sel = win._selected_building_ids()
    assert win.click_at(*_world_to_display(win.plotter, np.array([c.x, c.y, pick.roof_z]))) is False
    assert win._selected_building_ids() == sel and win.click_mode == "present", "a click edited the design"
    win.set_before(True)
    assert not any(a.GetVisibility() for a in win.sticker_actors.values()), "Before still shows the stickers"
    assert all(o.image is None for o in win.model_objs), "Before still shows the materials"
    ov.bar.sun_slider.setValue(10 * 4)
    assert win.sun_on.isChecked() and win.sun_time.value() == 40
    ov.bar.turn_btn.click()
    QTest.qWait(250)
    ov.bar.turn_btn.click()
    assert not np.allclose(cam_before, mcam.GetPosition()), "Turn around did not turn the view"
    card = ov.title_card
    card.start_editing()
    card.editor.setText("Selftest Church")
    QTest.keyClick(card.editor, Qt.Key_Return)
    assert win.project.title == "Selftest Church" and card.title.text() == "Selftest Church"
    win._save_path = lambda *a: str(tmp / "present.png")
    ov.bar.save_btn.click()
    del win._save_path
    assert (tmp / "present.png").exists(), "Save picture saved nothing"
    win.grab().save(str(shot.with_name(shot.stem + "_present.png")))
    if win.isMinimized():  
        win.showNormal()
        settle()
    def wait_until(cond, ms=1500):  
        for _ in range(ms // 50):
            if cond():
                break
            QTest.qWait(50)
        QTest.qWait(200)

    ov.full_btn.click()
    wait_until(win.isFullScreen)
    assert win.isFullScreen(), win.windowState()
    QTest.keyClick(win, Qt.Key_Escape)  # Esc: full screen first
    wait_until(lambda: not win.isFullScreen())
    assert not win.isFullScreen() and win.is_presenting, (win.windowState(), win.is_presenting)
    QTest.keyClick(win, Qt.Key_Escape)  # then Present
    settle()
    assert not win.is_presenting and win.scene_dock.isVisible() and win.rail_bar.isVisible()
    assert [v.kind for v in win.order] == kinds_before and win._is_plan(win.order[0]), "Plan + 3D did not come back"
    assert all(a.GetVisibility() for a in win.sticker_actors.values()), "the stickers did not come back"
    assert [o.image is None for o in win.model_objs] == plain_before, "the materials did not come back"
    assert np.allclose(cam_before, mcam.GetPosition()), "the camera did not come back"
    assert (win.sun_on.isChecked(), win.sun_time.value()) == sun_before and win.click_mode == "select"
    assert win.wall_bar.isVisible() and win.top_bar.mode_seg.index() == 0
    win.activateWindow()
    wait_until(lambda: QtWidgets.QApplication.activeWindow() is win)
    if QtWidgets.QApplication.activeWindow() is win:
        QTest.keyClick(win, Qt.Key_F5)
    else:  # another program has the foreground (someone is using the PC), so no window shortcut can fire
        assert win.present_act.shortcut() == QtGui.QKeySequence(Qt.Key_F5), "Present is not on F5"
        win.present_act.trigger()
    settle()
    assert win.is_presenting, "F5 did not start Present"
    win.open_data(str(tmp / "selftest.ptsm"))
    settle()
    assert not win.is_presenting and win.scene_dock.isVisible(), "opening a project did not leave Present"
    print("present: one big view on a sky, Before hides the stickers, Esc and F5, leaving restores the views")
    win.new_scene()  # nothing in the scene: the plan still draws (the grid)
    QTest.qWait(200)
    assert plan.own_props and win._is_plan(win.order[0])
    print("plan view: drawn like a plan, click selects a building, dark theme, status chip OK")
    from . import selftest_more
    selftest_more.run(win, {"outlines": tmp / "selftest.ptsm"})  # the demo block, saved as a project
    print(f"more checks: {len(selftest_more.CHECKS)} OK (stickers redraw the plan, courtyard, long names, Present, "
          "library, plan walls, layouts, Export, Present glass, glass pills, glass hint chip, DXF import, "
          "Auto 3D model, face tools, menu panel, groups and components, panel tray, curves and shapes, "
          "facade from photos, GDB in and out, Khubaib says hi, camera and keys like SketchUp, designs, high contrast, "
          "sounds, architectural plan, compare, smooth orbit, FXAA edges, map under the design, stickers on a photo, "
          "SLPK import, one Export window, explode a model, compact models)")  # plain text: the Windows console can't print every sign
    print(f"outputs in {tmp}")
    win.close()
    return 0


def _load_later():
    """scipy's k-d tree and image filters and the material pictures, on a helper thread: placing a first window
    waited about 0.7 s for them."""
    from . import design_materials as dm

    def pictures():
        for role in dm.NAMES:
            dm.pattern(role)

    return splash.load_later(splash.LATER, then=(pictures,))


def main(argv=None, start_card=None) -> int:
    """Run the app. *start_card* (ui.splash.StartCard), shown while it loaded, goes once the window is up."""
    argv = list(sys.argv if argv is None else argv)
    if "--selftest" in argv:
        i = argv.index("--selftest")
        return selftest(argv[i + 1] if i + 1 < len(argv) else "postterra_selftest.png")
    for a in argv[1:]:  # --graphics=low (high, balanced, auto): this run only, as for a desktop shortcut
        if a.startswith("--graphics="):
            os.environ[graphics.ENV] = a.split("=", 1)[1].strip().lower()
    # a new user or one from before: decided once, before the theme or the window can write a setting
    judged = welcome_tour.judge()
    set_windows_app_id()
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(argv)
    app.setApplicationName(APP_NAME)
    setup_app_icon(app)
    th.apply(app, appearance.theme_now()[0])  # the theme it was left in, or this month's festival's
    prof = graphics.start()  # what this computer's graphics can do, before the 3D view is made
    from . import start_check  # POSTTERRA_START_CHECK: the publisher's check of a new build starts the app this way

    checking = start_check.result_file()  # then: no tour, greeting, feedback or message box (nobody is there)
    if not graphics.facts().gl_ok:  # it could not draw at all: say so and how to fix it, instead of crashing
        if start_card is not None:
            start_card.hide()
        if checking:
            return start_check.fail(checking, graphics.unsupported_message(graphics.facts()))
        QtWidgets.QMessageBox.critical(None, APP_NAME, graphics.unsupported_message(graphics.facts()))
        return 1
    win = MainWindow()
    win.showMaximized()  # opens filling the screen (the title bar and taskbar stay); F5 Present goes full screen
    apply_window_taskbar_icon(win)
    win.listen_for_handoff()  # a model dropped on PostTerra's icon from now on comes here, not to a second copy
    win.new_scene()  # a modeller starts with an empty scene to draw in
    if not checking:
        welcome_tour.welcome_new_user(win, judged)  # a new user's first start: Khubaib's welcome tour (once)
        win.greet_new_design()  # Khubaib stands by the origin and says hi (the tour's card speaks for him)
    win.set_mode("select")
    if not checking:
        feedback_dialog.flush_outbox_later(win)  # feedback that waited (offline, or no form yet) goes out quietly
    if prof.level == "low" and prof.reason:  # picked for this computer: say why, and where to change it
        win.statusBar().showMessage(f"Graphics quality Low: {prof.reason}. View › Graphics quality changes it.", 15000)
    if start_card is not None:
        start_card.finish(win)
    QtCore.QTimer.singleShot(splash.LATER_MS, _load_later)  # what placing a first window needs, while users look round
    if checking:  # once that has run: draw, render, save and open a project, write the result, end (start_check.py)
        start_check.after_start(win, checking)
    recovered = False
    if not checking:
        win.start_autosave()
        recovered = win.offer_recovered()  # unsaved work of a start that ended in a crash
    for arg in argv[1:]:
        if recovered and Path(arg).suffix.lower() in (*PROJECT_EXTS, *SCAN_EXTS):
            continue  # it would take the place of the work just brought back
        if not arg.startswith("--"):
            win.open_dropped(arg)  # a small model goes on the mouse; projects, scans ... open as before
    if "--open" in argv[1:]:  # the launcher's "Open a file..." button: a project or a 3D model
        QtCore.QTimer.singleShot(0, win.open_project)
    return app.exec()
