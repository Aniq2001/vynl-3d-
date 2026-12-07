"""Free materials from ambientCG (ambientcg.py and the Materials panel's list, ui/ambientcg_box.py): a v3 search
answer gives each material's real size, picture and 1K download; a size of 0 means 1 m; the colour map is taken
out of the download (anything else in it is left), and a download without one is refused; the list searches, shows
the pictures, and a click makes the material current at its real size, kept so the next click needs no internet.
tests/data/ambientcg_search.json is a trimmed copy of a real answer. Fake fetcher: no internet."""
import io
import json
import zipfile
from pathlib import Path

import pytest
from PIL import Image

from postterra_sketchmapper import ambientcg as acg

DATA = Path(__file__).parent / "data" / "ambientcg_search.json"


class FakeFetcher:
    def __init__(self, pages):
        self.pages = dict(pages)
        self.offline = False
        self.gets = []

    def get(self, url, done):
        self.gets.append(url)
        done(None if self.offline else self.pages.get(url), self.offline)


def _zip(members) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, blob in members.items():
            z.writestr(name, blob)
    return buf.getvalue()


def _picture(colour=(150, 100, 60), size=(64, 32), fmt="JPEG") -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, colour).save(buf, format=fmt)
    return buf.getvalue()


def test_parse_assets_reads_size_thumb_and_zip():
    found = acg.parse_assets(DATA.read_bytes())
    assert [m.id for m in found] == ["Planks040", "WoodFloor064"]
    m = found[0]
    assert m.title == "Planks 040" and m.size_m == (1.2, 1.2) and "planks" in m.tags
    assert m.thumb_url.endswith("/128-PNG/Planks040.png")
    assert m.zip_url == "https://ambientcg.com/get?file=Planks040_1K-JPG.zip" and m.zip_size == 7825896
    u = acg.search_url("red brick", offset=60)
    assert u.startswith(acg.API + "?") and "type=material" in u and "q=red+brick" in u and "offset=60" in u
    assert "limit=60" in u and "sort=popular" in u and "include=title%2Ctags%2Cdimensions%2Cthumbnails%2Cdownloads" in u


def test_zero_dimension_means_one_metre():
    assert acg.parse_assets(DATA.read_bytes())[1].size_m == (1.0, 1.0)
    odd = {"assets": [{"id": "X1", "title": "No 1K", "dimensions": {"width": 50}, "thumbnails": {}, "downloads": []},
                      "not an asset", {"id": "../bad", "title": "Bad id", "downloads": []}]}
    assert acg.parse_assets(json.dumps(odd).encode("utf-8")) == []
    assert acg.parse_assets(b"not json") == []


def test_color_from_zip_picks_color_map():
    data = _zip({"Planks040_1K-JPG_NormalGL.jpg": _picture((128, 128, 255)),
                 "Planks040_1K-JPG_Color.jpg": _picture((150, 100, 60)), "Planks040_1K-JPG.usda": b"#usda 1.0"})
    img = acg.color_from_zip(data)
    assert img.shape == (32, 64, 3) and abs(float(img[..., 0].mean()) - 150) < 4
    png = acg.color_from_zip(_zip({"Wood_1K-PNG_Color.png": _picture((10, 200, 30), fmt="PNG")}))
    assert png.shape == (32, 64, 3) and int(png[0, 0, 1]) == 200


def test_zip_without_color_is_refused():
    with pytest.raises(ValueError):
        acg.color_from_zip(_zip({"Planks040_1K-JPG_NormalGL.jpg": _picture()}))
    with pytest.raises(ValueError):
        acg.color_from_zip(b"not a zip")
    with pytest.raises(ValueError):
        acg.color_from_zip(_zip({"Huge_Color.jpg": _picture(size=(4096, 16))}))  # over 2048 px


def test_materials_panel_search_and_pick(qapp, tmp_path):
    from postterra_sketchmapper.ui.ambientcg_box import AmbientCGBox

    found = acg.parse_assets(DATA.read_bytes())
    pages = {acg.search_url("planks"): DATA.read_bytes(),
             found[0].zip_url: _zip({"Planks040_1K-JPG_Color.jpg": _picture()})}
    for m in found:
        pages[m.thumb_url] = _picture(fmt="PNG")
    f = FakeFetcher(pages)
    used = []
    box = AmbientCGBox(f, tmp_path / "ambientcg", lambda title, img, size: used.append((title, img, size)))
    assert "ambientCG.com" in box.credit.text() and "CC0" in box.credit.text()
    box.search_edit.setText("planks")
    box.search_btn.click()
    assert box.shown() == ["Planks040", "WoodFloor064"] and box.list.item(0).text() == "Planks 040"
    assert not box.list.item(0).icon().isNull()
    box.list.itemClicked.emit(box.list.item(0))
    title, img, size = used[-1]
    assert title == "Planks 040" and size == (1.2, 1.2) and img.shape == (32, 64, 3)
    assert (tmp_path / "ambientcg" / "Planks040.jpg").is_file()
    gets = len(f.gets)
    box.list.itemClicked.emit(box.list.item(0))  # again: from the folder, no download
    assert len(f.gets) == gets and len(used) == 2
    f.offline = True
    box.search_edit.setText("bricks")
    box.search_btn.click()
    assert "internet" in box.status.text().lower()
    box.deleteLater()


def test_window_paints_with_an_ambientcg_material(qapp, tmp_path, monkeypatch):
    """The Materials panel holds the box (its web cache small: downloads are not kept); pick_ambientcg opens the
    panel, downloads once and makes the material current at its real size, in Paint mode."""
    from PySide6 import QtWidgets

    from postterra_sketchmapper.ui import mappicker, store, tray

    found = acg.parse_assets(DATA.read_bytes())
    pages = {found[0].zip_url: _zip({"Planks040_1K-JPG_Color.jpg": _picture()})}
    made = []

    class Fetcher(FakeFetcher):
        def __init__(self, parent, cache_dir=None, cache_mb=300):
            super().__init__(pages)
            made.append((parent, cache_dir, cache_mb))

    monkeypatch.setattr(mappicker, "NetworkFetcher", Fetcher)
    monkeypatch.setattr(store, "app_data_dir", lambda: tmp_path)

    class Host(QtWidgets.QWidget, tray.TrayPanels):
        def __init__(self):
            super().__init__()
            self.calls, self.mat_note, self.panel = [], QtWidgets.QLabel(), QtWidgets.QVBoxLayout()

        def open_panel(self, key, toggle=False):
            self.calls.append(("panel", key))
            self._ambientcg_box(self.panel)

        def _set_material(self, *a):
            self.calls.append(("material",) + a)

        def set_mode(self, mode):
            self.calls.append(("mode", mode))

    host = Host()
    host.pick_ambientcg(found[0])
    assert made and made[0][0] is host and made[0][2] <= 16
    assert host.panel.indexOf(host.acg_box) >= 0
    kinds = [c[0] for c in host.calls]
    assert kinds == ["panel", "material", "mode"]
    _, title, img, size = host.calls[1]
    assert title == "Planks 040" and size == (1.2, 1.2) and img.shape == (32, 64, 3)
    assert host.calls[2] == ("mode", "paint") and "Planks 040" in host.mat_note.text()
    assert (tmp_path / "ambientcg" / "Planks040.jpg").is_file()
    host.pick_ambientcg(found[0])  # the panel is there now: not opened again
    assert [c[0] for c in host.calls].count("panel") == 1
    host.deleteLater()
