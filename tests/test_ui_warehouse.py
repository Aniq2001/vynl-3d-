"""The 3D Warehouse in the window (ui/warehousetools.py, ui/warehouse_window.py, ui/warehouse_web.py): searching with
pictures, placing a model as a component (one undo step), My warehouse, files from SketchUp's 3D Warehouse coming
in through the Downloads folder, the tray panel and the menus. A small stand-in for the main window (as in
tests/test_ui_community.py) and fake fetchers: no internet, no browser opened."""
import io
import json
import subprocess
import sys
import threading
import time
import zipfile

import numpy as np
import pytest
import trimesh
from PIL import Image
from PySide6 import QtCore, QtGui, QtWidgets

from postterra_sketchmapper import warehouse as wh
from postterra_sketchmapper.loaders import MeshPart
from postterra_sketchmapper.project import Project
from postterra_sketchmapper.ui import warehouse_web as web
from postterra_sketchmapper.ui import warehousetools as wt
from postterra_sketchmapper.ui.communitytools import CommunityTools
from postterra_sketchmapper.ui.designs_panel import DesignsPanel
from postterra_sketchmapper.ui.designtools import DesignTools
from postterra_sketchmapper.ui.warehouse_window import SKETCHUP_PAGE
from postterra_sketchmapper.ui.warehousetools import WarehouseTools

from test_warehouse import LIST, FakeFetcher, box_gltf, glb_bytes, pages_for, part_box  # noqa: E402


def png(colour=(10, 120, 200), side=32) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (side, side), colour).save(buf, format="PNG")
    return buf.getvalue()


def web_pages() -> dict:
    """Poly Haven as the fake web: the list, every picture, and Arm Chair 01's files."""
    pages = {wh.PH_LIST: json.dumps(LIST).encode()}
    for it in wh.parse_polyhaven(pages[wh.PH_LIST]):
        pages[it.thumb_url] = png()
    pages.update(pages_for("ArmChair_01", box_gltf()))
    return pages


class _Plotter:
    def __init__(self):
        self.actors = {}

    def remove_actor(self, name, render=False):
        self.actors.pop(name, None)

    def render(self):
        pass


class _Status:
    def __init__(self):
        self.text = ""

    def showMessage(self, text, *_):
        self.text = text


class Host(WarehouseTools, CommunityTools, DesignTools, QtWidgets.QWidget):
    """What the warehouse uses of the main window."""

    def __init__(self, prj, warehouse):
        QtWidgets.QWidget.__init__(self)
        self.project = prj
        self.click_mode = "select"
        self.is_presenting = False
        self.edit_context = None
        self.plotter = _Plotter()
        self.hints, self.errors, self.selected = [], [], []
        self.ground = np.array([4.0, 2.0, 0.0])
        self.sel = (set(), set())
        self._status = _Status()
        self._warehouse = warehouse
        self.designs_panel = DesignsPanel()
        self.opened_folder = 0

    def __getattr__(self, name):
        if name.endswith("_act"):
            act = QtGui.QAction(name, self)
            self.__dict__[name] = act
            return act
        raise AttributeError(name)

    def set_mode(self, mode):
        self.click_mode = mode

    def _hint(self, text):
        self.hints.append(text)

    def error(self, text):
        self.errors.append(text)

    def statusBar(self):
        return self._status

    def _after_model_change(self, select=None):
        pass

    def select_group(self, gid):
        self.selected.append(gid)

    def _design_ground_point(self, x, y):
        return np.array(self.ground)

    def _face_under(self, x, y):
        return None

    def _model_hit(self, x, y):
        return None

    def _selection(self):
        return set(self.sel[0]), set(self.sel[1])

    def _show_preview(self, lines, at, labels):
        self.plotter.actors["preview"] = (lines, labels)

    def _open_library_folder(self):
        self.opened_folder += 1

    def import_model_dialog(self, path=None):
        pass


@pytest.fixture
def make_host(qapp, tmp_path):
    made = []

    def make(pages=None, prj=None):
        f = FakeFetcher(web_pages() if pages is None else pages)
        w = wh.Warehouse(tmp_path / "wh", f, library=tmp_path / "models")
        h = Host(prj or Project(), w)
        h._wh_downloads = tmp_path / "Downloads"
        h._wh_downloads.mkdir(exist_ok=True)
        made.append(h)
        return h, f

    yield make
    for h in made:
        h._wh_stop_work()
        h.watch_downloads(False)
        if h._wh_window is not None:
            h._wh_window.close()
            h._wh_window.deleteLater()
        h.designs_panel.deleteLater()
        h.deleteLater()
    QtWidgets.QApplication.processEvents()


def counts(prj):
    return len(prj.models), len(prj.groups), len(prj.definitions)


def settle(h, until=None, timeout=20.0):
    """Let the background work (pictures, model files) finish and its results reach the window."""
    end = time.time() + timeout
    while time.time() < end:
        QtWidgets.QApplication.processEvents()
        if until() if until is not None else not getattr(h, "_wh_jobs", None):
            return True
        time.sleep(0.005)
    raise AssertionError("the background work did not finish")


# ---------------------------------------------------------------- the window
def test_the_window_searches_every_place_with_pictures(make_host):
    h, f = make_host()
    w = h.open_warehouse("chair")
    keys = w.browser.shown()
    assert keys[0] == "polyhaven:ArmChair_01" and "polyhaven:lamp_tall" in keys
    settle(h)
    assert ("polyhaven:ArmChair_01", False) in h._wh_pics  # Poly Haven's picture on the tile
    assert "for “chair”" in w.browser.status.text()
    assert w.current().key == "polyhaven:ArmChair_01" and w.place_btn.isEnabled()
    assert "Poly Haven by Kirill (CC0)" in w.d_facts.text() and "0.85 × 0.77 × 1.06 m" in w.d_facts.text()
    assert "Poly Haven (CC0)" in w.credit.text()
    w.open_place("designs")
    w.browser.search("door")
    assert w.browser.shown() and all(k.startswith("design:") for k in w.browser.shown())
    w.open_place(SKETCHUP_PAGE)
    assert w.stack.currentWidget() is w.sketchup_page and not w.details.isVisible()
    assert w.su_search.text() == "door"
    assert f.gets.count(wh.PH_LIST) == 1  # the list once, though the window searched several times


def test_church_and_each_sarawak_kind_have_their_own_place(make_host):
    from postterra_sketchmapper import designs as ds
    from postterra_sketchmapper import design_sarawak as sw

    h, _f = make_host()
    w = h.open_warehouse()
    labels = [w.places.item(i).text().strip() for i in range(w.places.count())]
    built = [k for k in sw.KINDS if k in ds.CATEGORIES]
    assert tuple(built) == sw.KINDS  # all five Sarawak kinds are now built and shown
    assert "Church" in labels and "Sarawak" in labels
    assert labels.index("Designs") < labels.index("Church") < labels.index("Sarawak")
    assert all(k in labels for k in built)
    for k in built:
        assert labels.index("Sarawak") < labels.index(k) < labels.index("SketchUp 3D Warehouse ↗")
    heading = w.places.item(labels.index("Sarawak"))
    assert not heading.flags() & QtCore.Qt.ItemIsSelectable  # a heading, not a place
    for k in built:
        expected = {f"design:{d.key}" for d in ds.in_category(k)}
        assert w.open_place(f"designs:{k}")
        assert set(w.browser.shown()) <= expected and len(w.browser._found) == len(expected)
        assert f"in {k}" in w.browser.status.text()
    longhouse = {f"design:{d.key}" for d in ds.in_category("Longhouse")}
    assert w.open_place("designs:Longhouse")
    w.browser.search("ladder")  # a search stays inside the kind
    assert w.browser.shown() and set(w.browser.shown()) <= longhouse
    assert w.open_place("designs:Church")
    w.browser.search("")
    church = {f"design:{d.key}" for d in ds.in_category("Church")}
    assert set(w.browser._found and [it.key for it in w.browser._found]) == church
    w.open_place("designs")  # the pieces stay in Designs too
    w.browser.search("ladder")
    assert set(w.browser.shown()) & longhouse

def test_community_is_a_place_and_share_is_a_button(make_host, monkeypatch):
    from postterra_sketchmapper.ui.community_panel import CommunityView
    from postterra_sketchmapper.ui.warehouse_window import COMMUNITY_PAGE

    h, _f = make_host()
    asked, shared = [], []
    monkeypatch.setattr(h, "refresh_community", lambda force=False: asked.append(force))
    monkeypatch.setattr(h, "share_selection", lambda: shared.append(1))
    w = h.open_warehouse()
    labels = [w.places.item(i).text().strip() for i in range(w.places.count())]
    assert labels.index("Designs") < labels.index("Community") < labels.index("Church")
    assert isinstance(w.community_page, CommunityView)
    assert w.open_place(COMMUNITY_PAGE)
    assert w.stack.currentWidget() is w.community_page and not w.details.isVisible() and asked == [False]
    w.community_page.refresh_clicked.emit()
    assert asked == [False, True]
    w.share_btn.click()  # the foot's button, and the Community page's own
    w.community_page.share_clicked.emit()
    assert "Share" in w.share_btn.text() and shared == [1, 1]
    # the list and its pictures reach this page as well as the Designs panel's Community kind
    assert w.community_page in h._community_views() and h.designs_panel.community in h._community_views()
    h._community_listed([], "ok")
    assert w.community_page.shown() == []
    w.open_place("designs")
    assert w.stack.currentWidget() is w.browser and w.details.isVisible()

def test_no_internet_still_finds_the_apps_own_models(make_host):
    h, f = make_host(pages={})
    f.offline = True
    w = h.open_warehouse("door")
    assert w.browser.shown() and "No internet" in w.browser.status.text()
    w.open_place("polyhaven")
    assert w.browser.shown() == [] and "No internet" in w.browser.status.text()


# ---------------------------------------------------------------- placing
def test_a_poly_haven_model_downloads_then_places_as_one_undo_step(make_host):
    h, f = make_host()
    w = h.open_warehouse("arm chair")
    item = w.current()
    assert h.use_warehouse_item(item)
    settle(h, lambda: h.click_mode == "warehouse")  # read on a background thread, then on the cursor
    assert h.click_mode == "warehouse" and not w.isVisible()  # on the cursor; the window steps aside
    assert any("Click the ground" in t for t in h.hints)
    h._warehouse_mouse_move(10, 10)
    lines, labels = h.plotter.actors["preview"]
    assert labels == ["Arm Chair 01"] and len(lines) == 6
    assert h._warehouse_click(10, 10, ctrl=True)  # Ctrl: place more
    assert h.click_mode == "warehouse" and counts(h.project) == (1, 1, 1)
    h.ground = np.array([8.0, 2.0, 0.0])
    assert h._warehouse_click(10, 10)
    assert h.click_mode == "select" and counts(h.project) == (2, 2, 1)
    d = h.project.definitions[0]
    assert d.name == "Arm Chair 01" and d.attributes["warehouse"] == "polyhaven:ArmChair_01"
    assert d.attributes["url"] == "https://polyhaven.com/a/ArmChair_01" and "Poly Haven" in d.description
    assert h.project.undo() and h.project.undo() and counts(h.project) == (0, 0, 0)
    asked = len(f.gets)
    assert h.use_warehouse_item(item) and len(f.gets) == asked  # read before: no download, no reading again


def test_a_download_with_no_internet_says_so(make_host):
    h, f = make_host()
    w = h.open_warehouse("chair")
    f.offline = True
    h.use_warehouse_item(w.current())
    assert h.click_mode == "select" and "no internet" in h.hints[-1] and counts(h.project) == (0, 0, 0)


def test_a_design_goes_the_designs_way(make_host):
    h, _f = make_host()
    item = next(it for it in h.warehouse.design_items() if it.ident == "door_panel")
    assert h.use_warehouse_item(item) and h.click_mode == "design" and h._design_key == "door_panel"


# ---------------------------------------------------------------- My warehouse
def test_save_to_my_warehouse_then_place_it_in_another_design(make_host):
    h, _f = make_host()
    wh.place(h.project, wh.Item(key="file:bench.glb", source="files", name="Bench"), part_box(), (0, 0, 0))
    h.sel = (set(), {h.project.models[0].id})
    assert h.save_to_my_warehouse("Teak bench")
    path = h.warehouse._mine_folder() / "Teak bench.ptpreset"
    settle(h, lambda: "Saved Teak bench" in h._status.text)
    assert path.is_file() and not h.errors
    w = h.open_warehouse()
    w.open_place("mine")
    assert w.browser.shown() == ["mine:Teak bench.ptpreset"]
    # Wait for this tile's picture only: opening the window also queued pictures of the ~60 ready designs
    # (about 12 s, longer on a busy PC), and those don't matter here.
    settle(h, lambda: ("mine:Teak bench.ptpreset", False) in h._wh_pics)  # its picture is the preset's own
    other, _f2 = make_host(prj=Project())
    item = other.warehouse.mine()[0]
    assert other.use_warehouse_item(item) and other.click_mode == "preset"
    assert other.place_preset(other._preset, point=np.array([2.0, 2.0, 0.0]))
    assert len(other.project.models) == 1 and len(other.project.groups) == 1
    assert h.remove_warehouse_item(item) and not path.exists()


def _slow_pack(monkeypatch, hold):
    """Packing waits for *hold* (a threading.Event), and says on which thread it ran."""
    from postterra_sketchmapper.ui import warehousetools as wt

    ran = []
    real = wt.pu.prepare_preset

    def prepare(*a, **k):
        pack = real(*a, **k)

        def slow(thumb):
            hold.wait(20)
            ran.append(threading.current_thread())
            return pack(thumb)

        return slow

    monkeypatch.setattr(wt.pu, "prepare_preset", prepare)
    return ran


def test_saving_leaves_the_window_free_and_says_how_it_goes(make_host, monkeypatch):
    h, _f = make_host()
    wh.place(h.project, wh.Item(key="file:bench.glb", source="files", name="Bench"), part_box(), (0, 0, 0))
    h.sel = (set(), {h.project.models[0].id})
    hold = threading.Event()
    ran = _slow_pack(monkeypatch, hold)
    t = time.time()
    assert h.save_to_my_warehouse("Teak bench")
    assert time.time() - t < 5.0 and not ran  # back at once: the packing still waits
    assert h._status.text.startswith("Saving Teak bench")
    h.project.models.clear()  # working on while it saves
    hold.set()
    settle(h, lambda: "Saved Teak bench" in h._status.text)
    assert ran and ran[0] is not threading.main_thread()
    assert [it.name for it in h.warehouse.mine()] == ["Teak bench"]


def test_closing_the_app_while_saving_still_keeps_the_model(make_host, monkeypatch):
    h, _f = make_host()
    wh.place(h.project, wh.Item(key="file:bench.glb", source="files", name="Bench"), part_box(), (0, 0, 0))
    h.sel = (set(), {h.project.models[0].id})
    busy = threading.Event()
    for _ in range(2):  # both background threads are busy: the save is still waiting its turn at the close
        h._wh_run(lambda: busy.wait(20), lambda *_: None)
    assert h.save_to_my_warehouse("Teak bench")
    threading.Timer(0.3, busy.set).start()
    h._wh_stop_work()
    assert [it.name for it in h.warehouse.mine()] == ["Teak bench"]


def test_a_save_that_fails_says_why(make_host, monkeypatch):
    h, _f = make_host()
    wh.place(h.project, wh.Item(key="file:bench.glb", source="files", name="Bench"), part_box(), (0, 0, 0))
    h.sel = (set(), {h.project.models[0].id})
    monkeypatch.setattr(h.warehouse, "save_mine", lambda *_a: (_ for _ in ()).throw(OSError("the disk is full")))
    h.save_to_my_warehouse("Teak bench")
    settle(h, lambda: h.errors)
    assert "Teak bench can't be kept in My warehouse" in h.errors[-1] and "the disk is full" in h.errors[-1]


def test_saving_nothing_says_what_to_select(make_host):
    h, _f = make_host()
    assert not h.save_to_my_warehouse("x") and "Select what to keep" in h.errors[-1]


# ---------------------------------------------------------------- SketchUp's 3D Warehouse
def test_search_in_my_browser_opens_3d_warehouse_and_watches_downloads(make_host, monkeypatch):
    opened = []
    monkeypatch.setattr(QtGui.QDesktopServices, "openUrl", lambda url: opened.append(bytes(url.toEncoded()).decode()) or True)
    h, _f = make_host()
    w = h.open_warehouse(place=SKETCHUP_PAGE)
    w.su_search.setText("park bench")
    w.su_browser_btn.click()
    assert opened == ["https://3dwarehouse.sketchup.com/search/models?q=park%20bench"]
    assert h._wh_timer.isActive() and h._wh_until is not None and "browser" in w.su_status.text()
    w.close()
    assert h._wh_timer.isActive()  # still watching for a while after the window is closed


def test_a_model_downloaded_from_3d_warehouse_comes_in_on_the_cursor(make_host):
    h, _f = make_host()
    h.open_warehouse(place=SKETCHUP_PAGE)
    assert h._wh_timer.isActive()  # the window watches while it is open (its tick box)
    (h._wh_downloads / "Bus_Stop.glb").write_bytes(glb_bytes((3.0, 2.5, 1.5)))
    (h._wh_downloads / "holiday_photos.zip").write_bytes(b"PK\x05\x06" + b"\0" * 18)  # not a model
    assert h._check_downloads() == []  # first look: the sizes are noted
    took = h._check_downloads()
    assert sorted(p.name for p in took) == ["Bus_Stop.glb", "holiday_photos.zip"]
    settle(h, lambda: h.click_mode == "warehouse")  # the zip with no model doesn't stop the model behind it
    assert h.click_mode == "warehouse" and h._wh_place[0].origin == wh.SKETCHUP
    assert h.errors == []  # the zip with no model is noted quietly, never a message box
    item = h._wh_place[0]
    assert item.key == "file:Bus_Stop.glb" and item.name == "Bus Stop" and h.warehouse.has_thumb(item)
    assert h._check_downloads() == []  # taken once
    assert h._wh_place[2] == pytest.approx((3.0, 1.5, 2.5))
    h._wh_window.open_place("files")
    assert h._wh_window.browser.shown() == ["file:Bus_Stop.glb"]


def test_the_tick_box_stops_watching_and_is_remembered(make_host):
    h, _f = make_host()
    w = h.open_warehouse(place=SKETCHUP_PAGE)
    w.watch_box.setChecked(False)
    assert not h._wh_timer.isActive() and not h._wh_watch_setting()
    w.watch_box.setChecked(True)
    assert h._wh_timer.isActive() and h._wh_watch_setting()


def test_bring_in_a_file_by_hand(make_host, tmp_path):
    h, _f = make_host()
    src = tmp_path / "Kiosk.zip"
    with zipfile.ZipFile(src, "w") as z:
        z.writestr("kiosk/kiosk.glb", glb_bytes())
    assert h.bring_in_warehouse_file(src)
    settle(h, lambda: h.click_mode == "warehouse")
    assert h.place_warehouse(np.array([1.0, 1.0, 0.0])) and counts(h.project) == (1, 1, 1)
    bad = tmp_path / "notes.txt"
    bad.write_text("x")
    assert not h.bring_in_warehouse_file(bad) and "not 3D models" in h.errors[-1]


def test_the_web_view_search_address_and_that_it_loads_only_when_shown():
    assert web.search_url("") == "https://3dwarehouse.sketchup.com/"
    assert web.search_url(" tree &  bench ") == "https://3dwarehouse.sketchup.com/search/models?q=tree%20%26%20bench"
    assert isinstance(web.available(), bool)
    code = ("import sys; import postterra_sketchmapper.gui; "
            "print(any(m.startswith('PySide6.QtWebEngine') for m in sys.modules))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120,
                         env={**__import__("os").environ, "QT_QPA_PLATFORM": "offscreen"})
    assert out.stdout.strip().endswith("False"), out.stderr[-2000:]


# A window deleted while one of its background jobs runs used to freeze for ever: PySide holds Python's lock while it
# deletes the window, its thread pool waits for the job, and the job needs that lock. It froze full test runs in
# test_ui_widgets (the first QTest.qWait after these tests deletes their windows). Run apart: the old code hangs.
_DELETE_WHILE_BUSY = """
import time
from PySide6 import QtWidgets
from PySide6.QtTest import QTest
from postterra_sketchmapper.ui.warehousetools import WarehouseTools

class Window(WarehouseTools, QtWidgets.QWidget):
    pass

app = QtWidgets.QApplication([])

def busy():
    end = time.time() + 1.5
    while time.time() < end:
        pass

for stop_first in (False, True):
    w = Window()
    for _ in range(4):
        w._wh_run(busy, lambda *a: None)
    time.sleep(0.2)
    if stop_first:
        w._wh_stop_work()
        w._wh_run(busy, lambda *a: None)  # work asked for after the stop (a timer, a picture callback) is not started
    w.deleteLater()
    QTest.qWait(20)
print("deleted")
"""


def test_deleting_a_window_while_its_pictures_are_being_made_does_not_freeze():
    out = subprocess.run([sys.executable, "-c", _DELETE_WHILE_BUSY], capture_output=True, text=True, timeout=60,
                         env={**__import__("os").environ, "QT_QPA_PLATFORM": "offscreen"})
    assert out.stdout.strip() == "deleted", out.stderr[-2000:]


# ---------------------------------------------------------------- the tray panel and the menus
def test_the_tray_panel_searches_and_a_click_places(make_host):
    h, _f = make_host()
    holder = QtWidgets.QWidget()
    lay = QtWidgets.QVBoxLayout(holder)
    h._warehouse_tray(lay)
    holder.show()
    h._warehouse_tray_fill()
    tray = h.wh_tray
    assert tray.compact and tray.shown()[0] == "polyhaven:ArmChair_01"  # the most downloaded first
    tray.search("window")
    first = tray.list.item(0)
    assert first.data(QtCore.Qt.UserRole).startswith("design:")
    tray.list.itemClicked.emit(first)
    assert h.click_mode == "design"
    texts = [b.text() for b in holder.findChildren(QtWidgets.QPushButton)]
    assert {"Open 3D Warehouse…", "SketchUp 3D Warehouse…", "Save to My warehouse…", "Bring in a file…"} <= set(texts)
    holder.deleteLater()


def test_the_menus_get_3d_warehouse(make_host):
    h, _f = make_host()
    menu = QtWidgets.QMenu()
    file_menu = menu.addMenu("&File")
    file_menu.addAction("Import 3D model…")
    wh = menu.addMenu("3D Wa&rehouse")
    wh.addAction("Add a sample model")
    view = menu.addMenu("&View")
    h.main_menu = menu
    h._init_warehouse()
    assert [a.text() for a in wh.actions()] == ["3D Warehouse… (ready-made models)", "SketchUp 3D Warehouse…",
                                                "Save to My warehouse… (the selection)", "Add a sample model"]
    assert [a.text() for a in file_menu.actions()] == ["Import 3D model…"]  # File keeps only files
    assert view.actions() == []
    h.warehouse_act.trigger()
    assert h._wh_window is not None and h._wh_window.isVisible()
    menu.deleteLater()


def test_a_model_part_picture_is_drawn():
    from postterra_sketchmapper.ui.warehousetools import parts_pixmap

    pm = parts_pixmap(part_box(), 64)
    assert not pm.isNull() and pm.width() == 128
    empty = [MeshPart(vertices=np.zeros((0, 3)), faces=np.zeros((0, 3), np.int64), uv=None, image=None,
                      color=None, name="x")]
    assert parts_pixmap(empty, 64).isNull()


# ---------------------------------------------------------------- speed: nothing slow on the window's thread
def test_pictures_are_made_on_a_background_thread_and_fit_the_tile(make_host, monkeypatch):
    h, _f = make_host()
    h.open_warehouse("chair")
    settle(h)
    item = h.warehouse.find("polyhaven:ArmChair_01")
    h._wh_pics.clear()
    threads = []
    real = wt._image
    monkeypatch.setattr(wt, "_image", lambda data: threads.append(threading.current_thread()) or real(data))
    got = []
    h._wh_picture(item, got.append)
    h._wh_picture(item, got.append)  # asked twice while being made: made once
    assert got == []  # not yet: the window's thread did not wait for it
    settle(h, lambda: len(got) == 2)
    assert got[0] is got[1] and len(threads) == 1 and threads[0] is not threading.main_thread()
    assert got[0].width() <= round(wt.TILE * got[0].devicePixelRatio())  # scaled once, to the tile
    design = next(it for it in h.warehouse.design_items() if it.ident == "door_panel")
    h._wh_picture(design, got.append, big=True)
    settle(h, lambda: len(got) == 3)
    assert not got[2].isNull() and got[2].width() <= round(wt.BIG * got[2].devicePixelRatio())


def test_opening_again_searches_nothing_again(make_host, monkeypatch):
    h, f = make_host()
    w = h.open_warehouse("chair")
    settle(h)
    w.close()
    calls = []
    real = wh.search
    monkeypatch.setattr(wh, "search", lambda *a, **k: calls.append(1) or real(*a, **k))
    h.open_warehouse()
    settle(h)
    assert calls == [] and f.gets.count(wh.PH_LIST) == 1  # the list kept in memory, the tiles kept


def test_a_model_file_is_read_on_a_background_thread(make_host, monkeypatch, tmp_path):
    h, _f = make_host()
    threads = []
    real = wh.model_parts
    monkeypatch.setattr(wh, "model_parts", lambda path: threads.append(threading.current_thread()) or real(path))
    src = tmp_path / "Bench.glb"
    src.write_bytes(glb_bytes())
    assert h.bring_in_warehouse_file(src) and h.click_mode == "select"  # the window is free while it is read
    settle(h, lambda: h.click_mode == "warehouse")
    assert threads and threads[0] is not threading.main_thread()


def test_another_tool_taken_while_a_model_is_read_keeps_that_tool(make_host, tmp_path):
    h, _f = make_host()
    src = tmp_path / "Bench.glb"
    src.write_bytes(glb_bytes())
    assert h.bring_in_warehouse_file(src)
    h.set_mode("line")  # the user went on drawing
    settle(h)
    assert h.click_mode == "line" and "is ready" in h._status.text
    item = h.warehouse.files()[0]
    assert h.use_warehouse_item(item) and h.click_mode == "warehouse"  # read already: on the cursor at once


def test_the_newest_pick_wins(make_host, tmp_path):
    h, _f = make_host()
    a, b = tmp_path / "Bench.glb", tmp_path / "Kiosk.glb"
    a.write_bytes(glb_bytes((2.0, 1.0, 1.0)))
    b.write_bytes(glb_bytes((3.0, 2.0, 2.5)))
    assert h.bring_in_warehouse_file(a) and h.bring_in_warehouse_file(b)
    settle(h, lambda: h.click_mode == "warehouse")
    assert h._wh_place[0].name == "Kiosk"


def test_search_as_you_type_and_more_tiles_at_the_end(make_host):
    from PySide6.QtTest import QTest

    h, _f = make_host()
    w = h.open_warehouse("")
    b = w.browser
    everything = len(b._found)
    assert everything > b._shown  # more than one page
    b._scrolled(b.list.verticalScrollBar().maximum())  # the list reached its end
    assert b._shown == min(everything, 2 * 60)
    QTest.keyClicks(b.search_edit, "door")
    assert "door" not in b.status.text()  # not at once: the search waits for the typing to stop
    settle(h, lambda: "for “door”" in b.status.text(), timeout=5)
    assert b.shown()[0].startswith("design:door")


def test_a_hidden_tray_panel_waits_until_it_is_shown(make_host):
    h, _f = make_host()
    holder = QtWidgets.QWidget()
    lay = QtWidgets.QVBoxLayout(holder)
    h._warehouse_tray(lay)
    h._warehouse_tray_fill()
    assert h.wh_tray.shown() == []  # hidden: no search, no pictures
    holder.show()
    settle(h, lambda: h.wh_tray.shown())
    holder.deleteLater()
