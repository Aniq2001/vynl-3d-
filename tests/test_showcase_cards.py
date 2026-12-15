"""Unit and offscreen Qt tests for Zero-AI 3D Property Showcase Cards, Gallery & Mixin."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt
from shapely.geometry import Polygon

from postterra_sketchmapper import showcase as sc
from postterra_sketchmapper.outlines import Building
from postterra_sketchmapper.project import Project
from postterra_sketchmapper.ui.showcase_overlay import (
    ShowcaseCardOverlay,
    ShowcaseEditorDialog,
    ShowcaseTools,
    add_context_action,
    add_menu_entry,
)

SCRATCH_DIR = Path(
    r"C:\Users\User\.gemini\antigravity\brain\66421518-26ff-4acf-a953-1e2243c3da70\scratch"
)


@pytest.fixture(scope="module")
def qapp():
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    return app


def _make_sample_project() -> Project:
    prj = Project()
    b1 = Building(
        polygon=Polygon([(0, 0), (20, 0), (20, 12), (0, 12)]),
        base_z=0.0,
        roof_z=12.8,
        id=1,
        name="Emerald Bay Tower A",
    )
    b2 = Building(
        polygon=Polygon([(30, 0), (45, 0), (45, 10), (30, 10)]),
        base_z=0.0,
        roof_z=9.6,
        id=2,
        name="Garden Pavilion B",
    )
    prj.buildings = [b1, b2]
    return prj


def _draw_arch_photo(path: Path, size: tuple[int, int] = (640, 360)) -> Path:
    """Create a deterministic offline architectural twilight render image via Pillow."""
    w, h = size
    im = Image.new("RGB", (w, h), (22, 34, 58))
    draw = ImageDraw.Draw(im)
    # Twilight sky gradient
    for y in range(h):
        t = y / max(1, h - 1)
        r = int(20 + 185 * (t ** 1.8) * (0.75 if y < int(h * 0.68) else 0.15))
        g = int(32 + 105 * (t ** 1.6) * (0.75 if y < int(h * 0.68) else 0.22))
        b = int(68 + 70 * (1.0 - t) * (1.0 if y < int(h * 0.68) else 0.4))
        draw.line([(0, y), (w, y)], fill=(min(255, r), min(255, g), min(255, b)))
    # Ground / waterfront reflection
    horizon = int(h * 0.68)
    draw.rectangle([0, horizon, w, h], fill=(18, 28, 44))
    # Main architectural glass tower
    draw.rectangle([int(w * 0.34), int(h * 0.14), int(w * 0.66), horizon], fill=(34, 48, 68), outline=(180, 200, 224), width=2)
    # Glowing facade bands
    for fy in range(int(h * 0.18), horizon - 10, 18):
        draw.rectangle([int(w * 0.36), fy, int(w * 0.64), fy + 8], fill=(246, 205, 134))
    # Side pavilion
    draw.rectangle([int(w * 0.14), int(h * 0.44), int(w * 0.32), horizon], fill=(42, 56, 74), outline=(160, 180, 205), width=2)
    draw.rectangle([int(w * 0.68), int(h * 0.48), int(w * 0.86), horizon], fill=(40, 52, 70), outline=(160, 180, 205), width=2)
    im.save(path, format="JPEG", quality=92)
    return path


def _draw_floorplan(path: Path, size: tuple[int, int] = (640, 360)) -> Path:
    """Create a deterministic offline architectural blueprint floor plan PNG via Pillow."""
    w, h = size
    im = Image.new("RGB", (w, h), (245, 248, 252))
    draw = ImageDraw.Draw(im)
    # Subtle drafting grid
    for x in range(0, w, 24):
        draw.line([(x, 0), (x, h)], fill=(228, 235, 244))
    for y in range(0, h, 24):
        draw.line([(0, y), (w, y)], fill=(228, 235, 244))
    # Outer structural walls
    pad_x, pad_y = 70, 44
    draw.rectangle([pad_x, pad_y, w - pad_x, h - pad_y], fill=(255, 255, 255), outline=(26, 46, 72), width=6)
    # Interior partitions (Living, Master Suite, Kitchen, Balcony)
    mid_x = int(w * 0.54)
    mid_y = int(h * 0.52)
    draw.line([(mid_x, pad_y), (mid_x, h - pad_y)], fill=(26, 46, 72), width=4)
    draw.line([(mid_x, mid_y), (w - pad_x, mid_y)], fill=(26, 46, 72), width=4)
    draw.line([(pad_x, int(h * 0.72)), (mid_x, int(h * 0.72))], fill=(56, 98, 148), width=3)
    # Accent room shading & door arcs
    draw.rectangle([pad_x + 6, int(h * 0.72) + 4, mid_x - 4, h - pad_y - 6], fill=(225, 240, 252))
    draw.arc([mid_x - 26, mid_y - 44, mid_x + 26, mid_y + 8], start=180, end=270, fill=(36, 108, 178), width=2)
    draw.text((pad_x + 24, pad_y + 22), "LIVING & DINING  38 m2", fill=(26, 46, 72))
    draw.text((mid_x + 20, pad_y + 22), "MASTER SUITE  24 m2", fill=(26, 46, 72))
    draw.text((mid_x + 20, mid_y + 20), "BEDROOM 2  16 m2", fill=(26, 46, 72))
    draw.text((pad_x + 24, int(h * 0.76)), "SKY BALCONY  14 m2", fill=(24, 95, 165))
    im.save(path, format="PNG")
    return path


# ==============================================================================
# 1. showcase.py unit tests
# ==============================================================================
def test_media_item_from_file_jpeg_png_resize(tmp_path):
    big_photo = _draw_arch_photo(tmp_path / "tower_front.jpg", size=(1600, 900))
    fp_png = _draw_floorplan(tmp_path / "level_01_plan.png", size=(800, 450))

    photo_item = sc.media_item_from_file(big_photo, kind="photo", max_px=640, jpeg_quality=82)
    assert photo_item.kind == "photo"
    assert photo_item.mime == "image/jpeg"
    assert photo_item.title == "tower front"
    raw_photo = sc.media_item_bytes(photo_item)
    assert len(raw_photo) > 500
    with Image.open(Path(tmp_path / "decoded_photo.jpg").write_bytes(raw_photo) and tmp_path / "decoded_photo.jpg") as im:
        assert max(im.size) == 640
        assert im.size == (640, 360)

    fp_item = sc.media_item_from_file(fp_png, title="2BR Layout", kind="floorplan", max_px=1280)
    assert fp_item.kind == "floorplan"
    assert fp_item.mime == "image/png"
    assert fp_item.title == "2BR Layout"
    assert len(sc.media_item_bytes(fp_item)) > 500

    # RGBA photo stays PNG to preserve alpha
    rgba_path = tmp_path / "badge.png"
    Image.new("RGBA", (120, 80), (10, 120, 200, 140)).save(rgba_path)
    rgba_item = sc.media_item_from_file(rgba_path, kind="photo")
    assert rgba_item.mime == "image/png"

    # Bad base64 decodes safely to b""
    assert sc.media_item_bytes(sc.MediaItem(title="bad", data_b64="!!!not_base64")) == b""


def test_crud_and_ptsm_roundtrip(tmp_path):
    prj = _make_sample_project()
    photo = sc.media_item_from_file(_draw_arch_photo(tmp_path / "ext.jpg"), title="Twilight Facade", kind="photo")
    plan = sc.media_item_from_file(_draw_floorplan(tmp_path / "plan.png"), title="Typical Floor Plan", kind="floorplan")

    card = sc.BuildingCard(
        bid=1,
        title="Emerald Bay Tower A",
        subtitle="Waterfront Residences",
        year="2026",
        status="Available",
        currency="RM",
        description="Architectural glass tower overlooking the marina.",
        units=[
            sc.UnitSpec("1 BR", "650 ft²", "RM 380,000", "Available"),
            sc.UnitSpec("2 BR", "940 ft²", "RM 560,000", "Reserved"),
        ],
        media=[photo, plan],
    )
    sc.set_card(prj, 1, card)
    assert prj.extra_doc["showcase"]["version"] == 1
    assert sc.get_card(prj, 1) == card
    assert len(sc.list_cards(prj)) == 1

    # Save & reopen .ptsm project file
    ptsm_path = tmp_path / "showcase_roundtrip.ptsm"
    prj.save(ptsm_path)
    reopened = Project.open(ptsm_path)

    loaded = sc.get_card(reopened, 1)
    assert loaded is not None
    assert loaded.title == "Emerald Bay Tower A"
    assert loaded.year == "2026"
    assert len(loaded.units) == 2
    assert loaded.units[1].price_text == "RM 560,000"
    assert len(loaded.media) == 2
    assert loaded.media[0].data_b64 == photo.data_b64
    assert loaded.media[1].kind == "floorplan"
    assert sc.media_item_bytes(loaded.media[1]) == sc.media_item_bytes(plan)

    assert sc.delete_card(reopened, 1) is True
    assert sc.delete_card(reopened, 1) is False
    assert sc.get_card(reopened, 1) is None


def test_metrics_and_effective_card_fallback():
    prj = _make_sample_project()
    m = sc.building_metrics(prj, 1)
    assert m["bid"] == 1
    assert m["name"] == "Emerald Bay Tower A"
    assert math.isclose(m["height_m"], 12.8, rel_tol=1e-6)
    assert math.isclose(m["footprint_m2"], 240.0, rel_tol=1e-6)
    assert math.isclose(m["footprint_sqft"], 240.0 * 10.76391, rel_tol=1e-5)
    assert m["est_floors"] == 4
    assert math.isclose(m["gross_floor_m2"], 960.0, rel_tol=1e-6)
    assert m["centroid_xy"] == (10.0, 6.0)

    # Missing building returns clean zeroed dict
    missing = sc.building_metrics(prj, 999)
    assert missing["height_m"] == 0.0
    assert missing["footprint_m2"] == 0.0

    # Auto-filled effective card when none saved
    auto = sc.effective_card(prj, 2)
    assert auto.bid == 2
    assert auto.title == "Garden Pavilion B"
    assert "3-storey" in auto.subtitle
    assert "150 m²" in auto.subtitle


def test_camera_fly_to_math_and_easing():
    prj = _make_sample_project()
    b1 = prj.building(1)

    # Default 3/4 pose
    pos, focal = sc.camera_pose_for_building(b1)
    assert math.isclose(focal[0], 10.0, abs_tol=1e-6)
    assert math.isclose(focal[1], 6.0, abs_tol=1e-6)
    assert math.isclose(focal[2], 0.45 * 12.8, abs_tol=1e-6)

    vec = np.array(pos) - np.array(focal)
    dist = float(np.linalg.norm(vec))
    assert dist >= 18.0
    horiz = float(np.linalg.norm(vec[:2]))
    elev_deg = math.degrees(math.atan2(vec[2], horiz))
    assert 28.0 <= elev_deg <= 32.0

    # Preserves existing user viewing azimuth
    pos2, focal2 = sc.camera_pose_for_building(
        b1, current_pos=(-30.0, 40.0, 25.0), current_focal=(0.0, 0.0, 5.0)
    )
    want_dir = np.array([-30.0, 40.0]) / np.linalg.norm([-30.0, 40.0])
    got_dir = (np.array(pos2[:2]) - np.array(focal2[:2]))
    got_dir /= np.linalg.norm(got_dir)
    assert float(np.dot(want_dir, got_dir)) > 0.9999

    # Interpolation endpoints, clamping, and monotonic ease-out
    sp, sf = (0.0, 0.0, 10.0), (0.0, 0.0, 0.0)
    ep, ef = (100.0, -50.0, 40.0), (10.0, 20.0, 5.0)
    assert sc.interpolate_camera_pose(sp, sf, ep, ef, 0.0) == (sp, sf)
    assert sc.interpolate_camera_pose(sp, sf, ep, ef, -0.5) == (sp, sf)
    assert sc.interpolate_camera_pose(sp, sf, ep, ef, 1.0) == (ep, ef)
    assert sc.interpolate_camera_pose(sp, sf, ep, ef, 2.0) == (ep, ef)

    xs = [sc.interpolate_camera_pose(sp, sf, ep, ef, t)[0][0] for t in np.linspace(0.0, 1.0, 11)]
    assert all(xs[i] < xs[i + 1] for i in range(len(xs) - 1))
    # Ease-out: halfway through time (t=0.5) should already be > 50% of distance (0.875)
    mid_x = sc.interpolate_camera_pose(sp, sf, ep, ef, 0.5)[0][0]
    assert math.isclose(mid_x, 87.5, abs_tol=1e-6)


# ==============================================================================
# 2. Offscreen Qt tests + visual screenshot renders
# ==============================================================================
def test_showcase_card_overlay_and_screenshot(qapp, tmp_path):
    prj = _make_sample_project()
    photo = sc.media_item_from_file(_draw_arch_photo(tmp_path / "hero.jpg"), title="Twilight Waterfront View", kind="photo")
    plan = sc.media_item_from_file(_draw_floorplan(tmp_path / "fp.png"), title="Type B · 2 BR Floor Plan", kind="floorplan")

    card = sc.BuildingCard(
        bid=1,
        title="Emerald Bay Tower A",
        subtitle="Waterfront Luxury Residences",
        year="2026",
        status="Available",
        currency="RM",
        description="Double-glazed curtain wall tower with sky deck, infinity pool, and direct marina promenade access.",
        units=[
            sc.UnitSpec("1 BR", "650 ft²", "RM 380,000", "Available"),
            sc.UnitSpec("2 BR", "940 ft²", "RM 560,000", "Reserved"),
            sc.UnitSpec("Penthouse", "1,850 ft²", "RM 1,280,000", "Available"),
        ],
        media=[photo, plan],
    )
    metrics = sc.building_metrics(prj, 1)

    ov = ShowcaseCardOverlay()
    ov.set_card(card, metrics)
    ov.show()
    qapp.processEvents()

    assert ov.title_label.text() == "Emerald Bay Tower A"
    assert "2026" in ov.subtitle_label.text()
    assert ov.status_pill.text() == "Available"
    assert ov.metric_height_val.text() == "12.8 m"
    assert "240" in ov.metric_area_val.text()
    assert ov.metric_floors_val.text() == "~4 fl"
    assert ov.units_container.isVisible()
    assert ov.gallery_frame.isVisible()
    assert not ov.add_media_btn.isVisible()

    # Gallery navigation: 01 / 02 -> next -> 02 / 02 -> thumbnail 0 -> 01 / 02
    assert ov.current_media_index() == 0
    assert ov.media_counter_label.text() == "01 / 02"
    assert ov.media_kind_badge.text() == "Photo"

    ov.next_media()
    assert ov.current_media_index() == 1
    assert ov.media_counter_label.text() == "02 / 02"
    assert ov.media_kind_badge.text() == "Floor Plan"

    ov.thumb_buttons[0].click()
    assert ov.current_media_index() == 0
    assert ov.media_counter_label.text() == "01 / 02"

    # Retint light & contrast & back to dark cleanly
    ov.retint("light")
    qapp.processEvents()
    ov.retint("contrast")
    qapp.processEvents()
    ov.retint("dark")
    qapp.processEvents()

    # Save visual screenshot over a sleek architectural dark backdrop
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    ov.adjustSize()
    qapp.processEvents()
    card_pix = ov.grab()
    pad = 24
    canvas = QtGui.QPixmap(card_pix.width() + pad * 2, card_pix.height() + pad * 2)
    canvas.fill(QtGui.QColor("#0d1320"))
    painter = QtGui.QPainter(canvas)
    painter.drawPixmap(pad, pad, card_pix)
    painter.end()
    out_card = SCRATCH_DIR / "showcase_card_dark.png"
    assert canvas.save(str(out_card), "PNG")
    assert out_card.stat().st_size > 5_000

    # Empty card hides units & gallery and shows discovery CTA
    ov.set_card(sc.effective_card(prj, 2), sc.building_metrics(prj, 2))
    assert not ov.units_container.isVisible()
    assert not ov.gallery_frame.isVisible()
    assert ov.add_media_btn.isVisible()
    ov.close()


def test_showcase_editor_dialog_and_screenshot(qapp, tmp_path):
    prj = _make_sample_project()
    prj.dirty = False
    photo_path = _draw_arch_photo(tmp_path / "facade.jpg")
    fp_path = _draw_floorplan(tmp_path / "unit_2br_plan.png")

    dlg = ShowcaseEditorDialog(prj, bid=1)
    dlg.title_edit.setText("Emerald Bay Tower A")
    dlg.subtitle_edit.setText("Marina Front Collection")
    dlg.year_edit.setText("2026")
    dlg.description_edit.setPlainText("Boutique residential tower with panoramic sea views.")
    dlg.add_unit_row("1 BR", "650 ft²", "RM 380,000", "Available")
    dlg.add_unit_row("2 BR", "940 ft²", "RM 560,000", "Reserved")
    dlg.add_media_from_file(photo_path, kind="photo", title="Twilight Facade")
    dlg.add_media_from_file(fp_path, kind="floorplan", title="2 BR Floor Plan")

    dlg.show()
    qapp.processEvents()

    # Save screenshot of the populated editor dialog
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    out_editor = SCRATCH_DIR / "showcase_editor.png"
    assert dlg.grab().save(str(out_editor), "PNG")
    assert out_editor.stat().st_size > 5_000

    # Save writes back to prj.extra_doc["showcase"] and sets prj.dirty
    dlg.save_btn.click()
    saved = sc.get_card(prj, 1)
    assert saved is not None
    assert saved.title == "Emerald Bay Tower A"
    assert saved.year == "2026"
    assert len(saved.units) == 2
    assert len(saved.media) == 2
    assert saved.media[1].kind == "floorplan"
    assert prj.dirty is True

    # Menu & context action helpers wire cleanly
    opened_bids: list[int | None] = []

    class _StubWin:
        def open_showcase_editor(self, bid=None):
            opened_bids.append(bid)

    menu = QtWidgets.QMenu()
    act_main = add_menu_entry(menu, _StubWin())
    act_ctx = add_context_action(menu, _StubWin(), 2)
    act_main.trigger()
    act_ctx.trigger()
    assert opened_bids == [None, 2]
    dlg.close()


def test_showcase_tools_mixin_behavior_and_zero_clashes(qapp):
    # Verify zero method clashes against gui.MainWindow (same rule as test_window_parts.py)
    import inspect
    from postterra_sketchmapper import gui

    if ShowcaseTools in gui.MainWindow.__mro__:
        target_cls = gui.MainWindow
    else:
        class _Combined(ShowcaseTools, gui.MainWindow):
            __module__ = "postterra_sketchmapper.gui"
        target_cls = _Combined

    owners: dict[str, list[type]] = {}
    for cls in target_cls.__mro__:
        if not cls.__module__.startswith("postterra_sketchmapper"):
            continue
        for name, value in cls.__dict__.items():
            if not name.startswith("__") and callable(value):
                owners.setdefault(name, []).append(cls)

    def _hands_on(cls: type, name: str) -> bool:
        try:
            return f"super().{name}(" in inspect.getsource(cls.__dict__[name])
        except (OSError, TypeError):
            return False

    clashes = {
        n: [f"{c.__module__}.{c.__name__}" for c in parts]
        for n, parts in owners.items()
        if len(parts) > 1 and not all(_hands_on(c, n) for c in parts[:-1])
    }
    assert clashes == {}

    # Functional smoke test of ShowcaseTools on a lightweight Qt host
    class _MockCamera:
        def __init__(self):
            self.pos = (40.0, -50.0, 35.0)
            self.focal = (0.0, 0.0, 0.0)

        def GetPosition(self):
            return self.pos

        def GetFocalPoint(self):
            return self.focal

        def SetPosition(self, x, y, z):
            self.pos = (x, y, z)

        def SetFocalPoint(self, x, y, z):
            self.focal = (x, y, z)

    class _MockRenderer:
        def __init__(self):
            self.cam = _MockCamera()
            self.clipped = 0

        def GetActiveCamera(self):
            return self.cam

        def ResetCameraClippingRange(self):
            self.clipped += 1

    class _MockOverlay(QtWidgets.QWidget):
        def __init__(self):
            super().__init__()
            self.registered = []
            self.relayouts = 0
            self.sun_playing = False
            self.sun_val = 48

        def register_floating_widget(self, w, anchor="top_right"):
            self.registered.append((w, anchor))

        def relayout(self):
            self.relayouts += 1

        def set_sun_playing(self, on):
            self.sun_playing = bool(on)

        def set_sun(self, val):
            self.sun_val = int(val)

        def set_turning(self, on):
            self.turning = bool(on)

    class _MockWin(ShowcaseTools, QtWidgets.QWidget):
        def __init__(self):
            super().__init__()
            self.project = _make_sample_project()
            sc.set_card(self.project, 2, sc.BuildingCard(bid=2, title="Featured Pavilion"))
            self.present_overlay = _MockOverlay()
            self.theme_name = "dark"
            self.hidden_ids = set()
            self.is_presenting = True
            self.main_view = type("MV", (), {"renderer": _MockRenderer()})()
            self.plotter = type("PL", (), {"render": lambda self: None})()
            self._turn_timer = QtCore.QTimer(self)
            self.sun_time = QtWidgets.QSlider(Qt.Horizontal)
            self.sun_time.setRange(16, 80)
            self.sun_time.setValue(79)
            self._sun_calls = []
            self._hit_result = {"bid": 1}
            self._sc_init()

        def _model_hit(self, x, y):
            return self._hit_result

        def _present_sun(self, val):
            self.sun_time.setValue(int(val))
            self._sun_calls.append(int(val))

    win = _MockWin()
    win.present_overlay.show()
    qapp.processEvents()
    assert len(win.present_overlay.registered) == 1
    assert win.present_overlay.registered[0][1] == "top_right"

    # Click building 1 -> opens card and starts fly-to
    win._sc_present_click(100, 100)
    assert win._sc_active_bid == 1
    assert win.showcase_card.isVisible()
    assert win._sc_fly_timer.isActive()

    # Click empty space -> hides card
    win._hit_result = None
    win._sc_present_click(10, 10)
    assert win._sc_active_bid is None
    assert not win.showcase_card.isVisible()

    # Tour step puts custom-card building (2) first, then building (1)
    win._sc_tour_step(1)
    assert win._sc_active_bid == 2
    win._sc_tour_step(1)
    assert win._sc_active_bid == 1

    # Sun timeline playback wraps smoothly lo..hi
    win._sc_set_sun_playing(True)
    assert win.present_overlay.sun_playing is True
    win._sc_sun_tick()  # 79 -> 80
    win._sc_sun_tick()  # 80 -> 16 (wrap)
    assert win._sun_calls == [80, 16]

    # Stop all cleans everything up
    win._sc_stop_all()
    assert not win._sc_fly_timer.isActive()
    assert not win._sc_sun_timer.isActive()
    assert not win.showcase_card.isVisible()
    assert win.present_overlay.sun_playing is False
    win.close()


def test_showcase_dynamic_sky_integration(qapp):
    """Verify ShowcaseTools._sc_apply_dynamic_sky drives gradient sky, compare & lights."""
    class _MockLight:
        def __init__(self, head: bool):
            self._head = head
            self.color = None
            self.intensity = None

        def LightTypeIsHeadlight(self):
            return self._head

        def SetColor(self, r, g, b):
            self.color = (r, g, b)

        def SetIntensity(self, val):
            self.intensity = val

    class _MockLightColl:
        def __init__(self, items):
            self._items = list(items)
            self._idx = 0

        def InitTraversal(self):
            self._idx = 0

        def GetNextItem(self):
            if self._idx >= len(self._items):
                return None
            it = self._items[self._idx]
            self._idx += 1
            return it

    class _MockRen:
        def __init__(self):
            self.grad = False
            self.bg = None
            self.bg2 = None
            self.sun_light = _MockLight(False)
            self.fill_light = _MockLight(True)

        def SetGradientBackground(self, on):
            self.grad = bool(on)

        def SetBackground(self, r, g, b):
            self.bg = (r, g, b)

        def SetBackground2(self, r, g, b):
            self.bg2 = (r, g, b)

        def GetLights(self):
            return _MockLightColl([self.sun_light, self.fill_light])

    class _MockCompare:
        def __init__(self):
            self.active = True
            self.bg = None

        def set_background(self, bot, top):
            self.bg = (bot, top)

    class _Host(ShowcaseTools):
        def __init__(self):
            self.main_view = type("MV", (), {"renderer": _MockRen()})()
            self.compare = _MockCompare()
            self.renders = 0
            self.plotter = type("PL", (), {"render": lambda _s: setattr(self, "renders", self.renders + 1)})()
            self._sc_dynamic_sky = False

        def _sun_params(self):
            return (3.14, 172, 18.0)

    host = _Host()
    host._sc_apply_dynamic_sky(18 * 4)  # 18:00 Sunset / Golden Hour
    assert host._sc_dynamic_sky is True
    assert host.main_view.renderer.grad is True
    assert host.main_view.renderer.bg is not None
    assert host.main_view.renderer.bg2 is not None
    assert host.compare.bg == (host.main_view.renderer.bg, host.main_view.renderer.bg2)
    assert host.main_view.renderer.sun_light.color is not None
    assert host.main_view.renderer.fill_light.intensity is not None
    assert host.renders == 1

