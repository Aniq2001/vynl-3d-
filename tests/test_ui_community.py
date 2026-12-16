"""The Community kind of the Designs panel, placing presets with the mouse, the Share window and preset files
(ui/communitytools.py, ui/community_panel.py, ui/share_dialog.py). A small stand-in for the main window (as in
tests/test_ui_ornament.py) and fake fetchers: no internet."""
import datetime
import hashlib
import io
import json
import zipfile

import numpy as np
import pytest
from PIL import Image
from PySide6 import QtGui, QtWidgets
from shapely.geometry import Polygon, box

from postterra_sketchmapper import community as cm
from postterra_sketchmapper import design_materials as dm
from postterra_sketchmapper import designs as ds
from postterra_sketchmapper import preset_use as pu
from postterra_sketchmapper import presets as pr
from postterra_sketchmapper.project import Project, _solid_of
from postterra_sketchmapper.ui import store
from postterra_sketchmapper.ui.communitytools import CommunityTools
from postterra_sketchmapper.ui.designs_panel import COMMUNITY, DesignsPanel
from postterra_sketchmapper.ui.designtools import DesignTools
from postterra_sketchmapper.ui.share_dialog import ShareDialog
from postterra_sketchmapper.ui.sketchup_extras import SketchUpExtras

RAW = cm.RAW_BASE
RELAY = "https://relay.example.workers.dev"
DOOR, SHOP, THEME = "teak-door-111111", "corner-shop-222222", "harbour-333333"
TIMBER = 1  # door_panel's parts: frame, timber, dark timber, brass
WALL = {"pos": np.array([3.0, 0.0, 1.0]), "normal": np.array([0.0, -1.0, 0.0])}


class FakeFetcher:
    def __init__(self, pages=None):
        self.pages = dict(pages or {})
        self.offline = False
        self.gets, self.posts = [], []
        self.answer = (b'{"id": "teak-door-1a2b3c"}', 200, False)

    def get(self, url, done):
        self.gets.append(url)
        done(None if self.offline else self.pages.get(url), self.offline)

    def post(self, url, body, content_type, done):
        self.posts.append((url, body, content_type))
        done(*self.answer)


def _png(colour=(90, 120, 150)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (pr.THUMB, pr.THUMB), colour).save(buf, format="PNG")
    return buf.getvalue()


def _info(name, category):
    return {"name": name, "category": category, "description": "Dark teak, for the tests.", "tags": ["wood"],
            "author": "Ali"}


def _stripes():
    img = np.zeros((20, 10, 3), np.uint8)
    img[:] = (150, 100, 60)
    img[::3] = (90, 60, 30)
    return img


def _block():
    prj = Project()
    prj.new_scene()
    b = prj.add_building(Polygon([(0, 0), (12, 0), (12, 8), (0, 8)]), 9.0)
    return prj, b.id


def _painted_door(prj, bid):
    _b, _g, m = ds.place_in_wall(prj, "door_panel", bid, (3.0, 0.0, 1.0), (0.0, -1.0, 0.0),
                                 values={"width": 0.9, "height": 2.1})
    dm.paint_part(prj, m.id, TIMBER, _stripes(), (0.5, 1.0))
    return m


@pytest.fixture(scope="module")
def files():
    prj, bid = _block()
    m = _painted_door(prj, bid)
    door = pu.make_preset(prj, [], [m.id], _info("Teak door", "Doors"), _png())
    shop_prj = Project()
    shop_prj.new_scene()
    b = shop_prj.add_building(box(0, 0, 6, 5), 4.0)
    shop_prj.make_component([b.id], [], "Corner shop")
    shop = pu.make_preset(shop_prj, list(shop_prj.groups[0].buildings), [], _info("Corner shop", "Buildings"), _png())
    from postterra_sketchmapper.ui import appearance as ap

    theme = pu.make_theme_preset(ap.preset("christmas"), _info("Harbour", "Themes"), _png())
    return {DOOR: door, SHOP: shop, THEME: theme}


def _row(pid, data, kind, name, category):
    return {"id": pid, "kind": kind, "name": name, "category": category, "author": "Ali", "tags": ["wood"],
            "description": "A dark teak door." if kind == "design" else f"{name}, for the tests.",
            "thumb": f"presets/{pid}/thumb.png",
            "file": f"presets/{pid}/{pid}.ptpreset", "size": len(data), "sha256": hashlib.sha256(data).hexdigest(),
            "created": "2026-12-07"}


ROWS = {DOOR: ("design", "Teak door", "Doors"), SHOP: ("component", "Corner shop", "Buildings"),
        THEME: ("theme", "Harbour", "Themes")}


def _site(files, ids=(DOOR, SHOP, THEME), data=None):
    pages, rows = {}, []
    for pid in ids:
        blob = (data or {}).get(pid) or files.get(pid) or files[DOOR]
        row = _row(pid, blob, *ROWS[pid]) if pid in ROWS else _row(pid, blob, "design", "Teak door", "Doors")
        rows.append(row)
        pages[RAW + row["file"]] = blob
        pages[RAW + row["thumb"]] = _png()
    pages[RAW + "index.json"] = json.dumps({"format": 1, "updated": "2026-12-07T10:00:00Z", "presets": rows}).encode()
    return pages


# ---------------------------------------------------------------- the stand-in main window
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


class Host(CommunityTools, SketchUpExtras, DesignTools, QtWidgets.QWidget):
    """What the community parts use of the main window."""

    def __init__(self, prj, community):
        QtWidgets.QWidget.__init__(self)
        self.project = prj
        self.click_mode = "select"
        self.is_presenting = False
        self.edit_context = None
        self.plotter = _Plotter()
        self.hints, self.errors, self.selected, self.materials, self.themes = [], [], [], [], []
        self.face = None
        self.ground = np.array([30.0, 10.0, 0.0])
        self.sel = (set(), set())
        self.hidden_ids, self.hidden_models, self.guides, self.guide_points = set(), set(), [], []
        self._status = _Status()
        self._community = community
        self.designs_panel = DesignsPanel()
        self._wire_community(self.designs_panel)

    def __getattr__(self, name):  # the main window's actions the right-click menu adds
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

    def _face_under(self, x, y):
        return None if self.face is None else dict(self.face)

    def _design_ground_point(self, x, y):
        return np.array(self.ground)

    def _model_hit(self, x, y):
        return None

    def _selection(self):
        return set(self.sel[0]), set(self.sel[1])

    def _show_preview(self, lines, at, labels):
        self.plotter.actors["preview"] = (lines, labels)

    def _set_material(self, name, image=None, tile=None, fit=False):
        self.materials.append((name, tile))
        return name

    def apply_ui_theme(self, theme):
        self.themes.append(theme)

    def _standard_views_menu(self, parent):
        return QtWidgets.QMenu("Standard Views", parent)


def _community(tmp_path, pages=None, relay=RELAY, clock=None):
    clock = clock if clock is not None else [1000.0]
    f = FakeFetcher(pages)
    return cm.Community(f, tmp_path / "community", relay, now=lambda: clock[0]), f


@pytest.fixture
def make_host(qapp):
    made = []

    def make(prj, community):
        h = Host(prj, community)
        made.append(h)
        return h

    yield make
    for h in made:
        h.designs_panel.deleteLater()
        h.deleteLater()


def _open_community(h):
    panel = h.designs_panel
    panel.kind_buttons[COMMUNITY].click()
    return panel.community


def _read(data):
    return pr.read_preset(data, pu.catalogue())[0]


def _volume(prj, bid):
    return _solid_of(prj.building(bid)).volume()


# ---------------------------------------------------------------- the Community kind
def test_community_kind_lists_entries_and_searches(make_host, files, tmp_path):
    c, f = _community(tmp_path, _site(files))
    h = make_host(Project(), c)
    panel = h.designs_panel
    view = _open_community(h)
    assert panel.kind == COMMUNITY and not view.isHidden()
    assert all(t.isHidden() for t in panel.tiles.values()) and panel.title.isHidden()
    assert view.shown() == [DOOR, SHOP]  # themes are in the Theme studio
    assert "2 presets" in view.status.text()
    assert all(view.tiles[i].has_picture() for i in view.shown())
    assert "Teak door" in view.tiles[DOOR].text() and "Ali" in view.tiles[DOOR].text()
    panel.search.setText("teak")
    assert view.shown() == [DOOR] and panel.kind == COMMUNITY
    panel.search.setText("buildings ali")
    assert view.shown() == [SHOP]
    panel.search.setText("")
    assert view.shown() == [DOOR, SHOP]
    panel.kind_buttons["Doors"].click()
    assert view.isHidden() and panel.shown() and not panel.title.isHidden()
    gets = len(f.gets)
    _open_community(h)  # fetched less than an hour ago: the cached list, no new fetch of the index
    assert [u for u in f.gets[gets:] if u.endswith("index.json")] == []


def test_offline_shows_downloaded_only(make_host, files, tmp_path):
    clock = [1000.0]
    c, f = _community(tmp_path, _site(files), clock=clock)
    c.refresh(lambda *_: None)
    door = next(e for e in c.entries() if e.id == DOOR)
    c.download(door, lambda *_: None)
    clock[0] += 7200.0
    f.offline = True
    h = make_host(Project(), c)
    view = _open_community(h)
    assert view.shown() == [DOOR]
    assert "No internet" in view.status.text()


def test_newer_tile_says_needs_newer(make_host, files, tmp_path):
    out = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(files[DOOR])) as zin, zipfile.ZipFile(out, "w") as z:
        for n in zin.namelist():
            blob = zin.read(n)
            if n == "preset.json":
                blob = json.dumps(dict(json.loads(blob), format=pr.FORMAT + 1)).encode("utf-8")
            z.writestr(n, blob)
    c, _f = _community(tmp_path, _site(files, ids=(DOOR,), data={DOOR: out.getvalue()}))
    h = make_host(Project(), c)
    view = _open_community(h)
    view.tiles[DOOR].click()
    assert view.tiles[DOOR].note() == pr.NEWER
    assert h.click_mode == "select" and pr.NEWER in h.hints[-1]


# ---------------------------------------------------------------- placing
def test_place_door_preset_pushes_into_wall(make_host, files, tmp_path):
    preset = _read(files[DOOR])
    prj, bid = _block()
    c, _f = _community(tmp_path)
    h = make_host(prj, c)
    h.face = dict(WALL, bid=bid)
    before = _volume(prj, bid)
    steps = len(prj._undo)
    assert h.start_preset_placing(preset) and h.click_mode == "preset"
    assert "Teak door" in h.hints[-1] and "Esc" in h.hints[-1]
    h._preset_mouse_move(10, 10)
    assert "preview" in h.plotter.actors
    assert h._preset_click(10, 10, ctrl=True)  # Ctrl: another one next
    assert h.click_mode == "preset" and len(prj._undo) == steps + 1
    opening = Polygon(ds.opening_outline("door_panel", 0.9, 2.1)).area * preset.meta["design"]["values"]["depth"]
    assert before - _volume(prj, bid) == pytest.approx(opening, rel=1e-6)
    m = prj.models[-1]
    assert np.array_equal(np.asarray(m.parts[TIMBER].image)[..., :3], _stripes())
    assert h.place_preset(preset, bid=bid, point=(8.0, 0.0, 1.0), normal=(0.0, -1.0, 0.0))
    assert h.click_mode == "select" and len(prj._undo) == steps + 2 and len(prj.models) == 2
    assert prj.undo() and prj.undo()
    assert _volume(prj, bid) == pytest.approx(before) and not prj.models


def test_place_component_preset_on_ground(make_host, files, tmp_path):
    preset = _read(files[SHOP])
    prj = Project()
    prj.new_scene()
    c, _f = _community(tmp_path)
    h = make_host(prj, c)
    assert h.start_preset_placing(preset) and h.click_mode == "preset"
    h._preset_mouse_move(5, 5)
    assert "preview" in h.plotter.actors
    steps = len(prj._undo)
    assert h._preset_click(5, 5)
    assert h.click_mode == "select" and len(prj._undo) == steps + 1
    g = prj.groups[-1]
    assert g.is_component and len(g.buildings) == 1 and h.selected == [g.id]
    b = prj.building(g.buildings[0])
    assert _solid_of(b).is_closed() and np.allclose(b.polygon.bounds, (30.0, 10.0, 36.0, 15.0))
    assert prj.undo() and not prj.groups and not prj.buildings
    h.place_preset(preset, position=(0.0, 0.0, 0.0))
    h.place_preset(preset, position=(10.0, 0.0, 0.0))
    assert len({g.definition for g in prj.groups}) == 1 and len(prj.groups) == 2


# ---------------------------------------------------------------- sharing
def test_share_dialog_send_needs_cc0(qapp):
    d = ShareDialog(None, "design", ["Doors", "Windows"], QtGui.QPixmap(pr.THUMB, pr.THUMB), "Ali", name="Panel door")
    assert d.author_edit.text() == "Ali" and d.name_edit.text() == "Panel door"
    assert "This is my own work and I share it under CC0" in d.cc0.text()
    assert not d.send_btn.isEnabled() and not d.file_btn.isEnabled()
    d.cc0.setChecked(True)
    assert d.send_btn.isEnabled() and d.file_btn.isEnabled()
    d.name_edit.setText("  ")
    assert not d.send_btn.isEnabled()
    d.name_edit.setText("Teak door")
    d.category.setCurrentText("Doors")
    d.desc_edit.setPlainText("Dark teak.")
    d.tags_edit.setText("wood, teak, , door")
    assert d.values() == {"name": "Teak door", "category": "Doors", "description": "Dark teak.",
                          "tags": ["wood", "teak", "door"], "author": "Ali"}
    d.send_btn.click()
    assert d.choice == "send" and d.result() == QtWidgets.QDialog.Accepted
    d.deleteLater()


def _share_door(h, m, name="Teak door"):
    h.sel = (set(), {m.id})
    h.share_selection()
    dlg = h._share_dialog
    dlg.name_edit.setText(name)
    dlg.author_edit.setText("Ali")
    dlg.cc0.setChecked(True)
    dlg.send_btn.click()
    return dlg


def test_share_selection_posts_to_relay(make_host, tmp_path):
    prj, bid = _block()
    m = _painted_door(prj, bid)
    c, f = _community(tmp_path)
    h = make_host(prj, c)
    h.sel = (set(), {m.id})
    h.share_selection()
    dlg = h._share_dialog
    assert dlg.kind == "design" and dlg.category.currentText() == "Doors"
    assert dlg.picture.pixmap().width() == pr.THUMB
    _share_door(h, m)
    url, body, content_type = f.posts[-1]
    assert url == RELAY + "/submit" and content_type.startswith("multipart/form-data")
    assert b'name="preset"' in body and b"preset.json" in body and b'name="thumb"' in body
    assert h.statusBar().text == cm.SENT
    assert store.settings().value(cm.AUTHOR_KEY) == "Ali"
    assert [r["name"] for r in c.my_shared()] == ["Teak door"]
    c2, f2 = _community(tmp_path / "two", relay="")  # not set up: nothing is sent, and the user is told
    h2 = make_host(prj, c2)
    _share_door(h2, m)
    assert not f2.posts and cm.NOT_SET_UP in h2.statusBar().text


def test_export_then_import_preset_file(make_host, tmp_path):
    prj, bid = _block()
    m = _painted_door(prj, bid)
    c, _f = _community(tmp_path)
    h = make_host(prj, c)
    h.sel = (set(), {m.id})
    path = tmp_path / "teak.ptpreset"
    assert h.export_preset_file(path)
    preset = _read(path.read_bytes())
    assert preset.kind == "design" and preset.meta["licence"] == pr.LICENCE
    prj2, bid2 = _block()
    h2 = make_host(prj2, c)
    assert h2.import_preset_file(path) and h2.click_mode == "preset"
    h2.face = dict(WALL, bid=bid2)
    assert h2._preset_click(10, 10)
    m2 = prj2.models[-1]
    assert np.array_equal(np.asarray(m2.parts[TIMBER].image)[..., :3], _stripes())
    bad = tmp_path / "bad.ptpreset"
    bad.write_bytes(b"not a zip")
    assert not h2.import_preset_file(bad) and "bad.ptpreset" in h2.errors[-1]


def test_right_click_menu_has_share(make_host, tmp_path):
    prj, bid = _block()
    m = _painted_door(prj, bid)
    c, _f = _community(tmp_path)
    h = make_host(prj, c)
    h.sel = (set(), {m.id})
    menu = h.view_menu_at(10, 10)
    share = [a for a in menu.actions() if a.text() == "Share to the community…"]
    assert len(share) == 1
    share[0].trigger()
    assert h._share_dialog.kind == "design"
    h.sel = (set(), set())
    assert "Share to the community…" not in [a.text() for a in h.view_menu_at(10, 10).actions()]


def test_tile_menu_about_and_remove_download(make_host, files, tmp_path):
    c, _f = _community(tmp_path, _site(files))
    c.refresh(lambda *_: None)
    door = next(e for e in c.entries() if e.id == DOOR)
    c.download(door, lambda *_: None)
    h = make_host(Project(), c)
    view = _open_community(h)
    acts = {a.text(): a for a in view.tiles[DOOR].menu.actions()}
    acts["About"].trigger()
    text = view.about.text()
    assert "Teak door" in text and "Ali" in text and "CC0" in text and "dark teak" in text
    assert acts["Remove download"].isEnabled() and c.downloaded(door)
    acts["Remove download"].trigger()
    assert not c.downloaded(door) and not acts["Remove download"].isEnabled()
    shop = {a.text(): a for a in view.tiles[SHOP].menu.actions()}
    assert not shop["Remove download"].isEnabled()


def test_a_shared_preset_can_be_reported(qapp, monkeypatch):
    """Presets go out without anyone approving them, so anyone must be able to say that one is bad."""
    from postterra_sketchmapper.ui import feedback_dialog as fd

    h = object()
    opened = []
    monkeypatch.setattr(fd, "open_feedback", lambda win, text="": opened.append((win, text)))
    entry = cm.Entry(id="teak-door-1a2b3c", kind="design", name="Teak door", category="Doors", author="Ali")
    CommunityTools.report_preset(h, entry)
    assert opened[0][0] is h and "teak-door-1a2b3c" in opened[0][1] and "Teak door" in opened[0][1]
    from postterra_sketchmapper.ui.community_panel import CommunityTile

    tile = CommunityTile(entry)
    assert "Report…" in [a.text() for a in tile.menu.actions()]
    mine = cm.Entry(id="x-1a2b3c", kind="design", name="Mine", category="Doors", author="Ali", local="local")
    own = CommunityTile(mine)
    assert "Report…" not in [a.text() for a in own.menu.actions()]


def test_my_shared_marks_approved(make_host, files, tmp_path):
    prj, bid = _block()
    m = _painted_door(prj, bid)
    c, f = _community(tmp_path, _site(files, ids=(DOOR,)))
    h = make_host(prj, c)
    _share_door(h, m)
    menu = QtWidgets.QMenu()
    h._fill_my_shared_menu(menu)
    texts = [a.text() for a in menu.actions()]
    today = datetime.date.today().isoformat()
    assert texts == [f"Teak door · sent {today} · being checked"]
    f.pages.update(_site(files, ids=(DOOR, "teak-door-1a2b3c")))
    h.refresh_community(force=True)
    menu = QtWidgets.QMenu()
    h._fill_my_shared_menu(menu)
    assert [a.text() for a in menu.actions()] == [f"Teak door · sent {today} · published"]


def test_long_names_do_not_widen_the_designs_panel(qapp):
    """Long names and authors (up to 60 and 40 letters) are shortened to fit the tile: the Community kind must not
    make the Designs panel wider than its own kinds do (the third column was cut off)."""
    panel = DesignsPanel()
    panel.show_kind(ds.CATEGORIES[0])
    wide = panel.minimumSizeHint().width()
    long_name, long_author = "Two-storey corner shophouse with a five-foot way", "Mei Ling binti Abdullah Tan"
    entries = [cm.Entry(id=f"long-{i:06x}", kind="design", name=long_name, category="Buildings", author=long_author)
               for i in range(6)]
    panel.show_kind(COMMUNITY)
    panel.community.show_entries(entries, "online")
    assert panel.minimumSizeHint().width() <= wide, (panel.minimumSizeHint().width(), wide)
    panel.resize(wide, 900)
    panel.show()
    qapp.processEvents()
    for tile in panel.community.tiles.values():
        name, by = tile.button.text().split("\n")
        fm = tile.button.fontMetrics()
        assert name.startswith("Two-storey") and name.endswith("…"), name
        assert fm.horizontalAdvance(name) <= tile.button.width() and fm.horizontalAdvance(by) <= tile.button.width()
        assert long_name in tile.button.toolTip() and long_author in tile.button.toolTip()
    panel.hide()
    panel.deleteLater()


def test_failed_placing_leaves_the_model_as_it_was(make_host, files, tmp_path, monkeypatch):
    """Anything going wrong half-way through placing a component preset puts the model back as it was: no copies,
    no added components, no extra undo step, and a plain message."""
    preset = _read(files[SHOP])
    prj = Project()
    prj.new_scene()
    mine = prj.add_building(box(50, 50, 54, 54), 3.0)
    c, _f = _community(tmp_path)
    h = make_host(prj, c)
    steps, defs = len(prj._undo), len(prj.definitions)

    def broken(self, g, content, depth=0):
        self.models.append(None)
        raise KeyError("id")

    monkeypatch.setattr(Project, "_unpack_into", broken)
    with pytest.raises(ValueError, match="could not be placed"):
        h.place_preset(preset, position=(0.0, 0.0, 0.0))
    assert [b.id for b in prj.buildings] == [mine.id] and not prj.groups and not prj.models
    assert len(prj.definitions) == defs and len(prj._undo) == steps


def test_online_404_does_not_say_no_internet(make_host, tmp_path):
    """When the user is online but the remote index returns 404 (not published yet / server error), Community must
    not falsely say 'No internet'."""
    c, f = _community(tmp_path, pages={})
    h = make_host(Project(), c)
    view = _open_community(h)
    assert view.shown() == []
    assert "No internet" not in view.status.text()
    assert "reachable" in view.status.text().lower()
    f.offline = True
    h.refresh_community(force=True)
    assert "No internet" in view.status.text()


def test_sharing_without_relay_shows_preset_in_community_and_places(make_host, tmp_path):
    """Even when the online relay is not configured and the remote catalog is 404, sharing a model saves it to
    Community on this PC, displays its tile immediately, survives Refresh, places cleanly, and can be removed."""
    prj, bid = _block()
    m = _painted_door(prj, bid)
    c, _f = _community(tmp_path, pages={}, relay="")
    h = make_host(prj, c)
    view = _open_community(h)
    assert view.shown() == [] and "No internet" not in view.status.text()

    dlg = _share_door(h, m, name="My Sarawak door")
    assert dlg.send_btn.text() == "Save to Community"
    assert cm.NOT_SET_UP in h.statusBar().text and "Community" in h.statusBar().text
    shown = view.shown()
    assert len(shown) == 1
    pid = shown[0]
    tile = view.tiles[pid]
    assert tile.has_picture() and "My Sarawak door" in tile.text() and "Shared on this PC" in tile.text()
    assert "No internet" not in view.status.text() and "1 preset" in view.status.text()

    # Survives Refresh even when remote index is still 404
    h.refresh_community(force=True)
    assert view.shown() == [pid] and view.tiles[pid].has_picture()

    # Clicking the tile places it right away with its painted texture intact
    view.tiles[pid].click()
    assert h.click_mode == "preset"
    h.face = {"pos": np.array([8.0, 0.0, 1.0]), "normal": np.array([0.0, -1.0, 0.0]), "bid": bid}
    assert h._preset_click(10, 10)
    assert np.array_equal(np.asarray(prj.models[-1].parts[TIMBER].image)[..., :3], _stripes())

    # About and Remove from this PC both work
    acts = {a.text(): a for a in view.tiles[pid].menu.actions()}
    acts["About"].trigger()
    assert "My Sarawak door" in view.about.text() and "saved in Community on this PC" in view.about.text()
    acts["Remove from this PC"].trigger()
    assert view.shown() == []


def test_sharing_with_relay_shows_pending_tile_until_approved(make_host, files, tmp_path):
    """When the relay accepts a share, the preset appears immediately in Community as Being checked, then
    transitions cleanly into the approved online entry with no duplicate once published."""
    prj, bid = _block()
    m = _painted_door(prj, bid)
    c, f = _community(tmp_path, _site(files, ids=(DOOR,)))
    h = make_host(prj, c)
    view = _open_community(h)
    assert view.shown() == [DOOR]

    _share_door(h, m, name="Teak door")
    assert view.shown() == ["teak-door-1a2b3c", DOOR]
    pending = view.tiles["teak-door-1a2b3c"]
    assert pending.has_picture() and "Being checked" in pending.text()

    # Publish it in the remote catalog and refresh: single approved tile, no duplicate
    f.pages.update(_site(files, ids=(DOOR, "teak-door-1a2b3c")))
    h.refresh_community(force=True)
    assert sorted(view.shown()) == sorted([DOOR, "teak-door-1a2b3c"])
    assert len(view.shown()) == 2
    assert "Being checked" not in view.tiles["teak-door-1a2b3c"].text()
    assert "by Ali" in view.tiles["teak-door-1a2b3c"].text()
