"""The Theme studio's Community tab (ui/theme_studio.py): shared themes as tiles; a click shows one on the app
(closing without Use this theme puts back the theme before); Use this theme adds it to the own themes and wears it;
Share this theme… sends the own theme, as a theme preset that comes back as the same theme. Fake fetcher: no
internet."""
import hashlib
import io
import json
from dataclasses import replace

from PIL import Image
from PySide6 import QtWidgets

from postterra_sketchmapper import community as cm
from postterra_sketchmapper import preset_use as pu
from postterra_sketchmapper import presets as pr
from postterra_sketchmapper.ui import appearance as ap
from postterra_sketchmapper.ui.communitytools import CommunityTools
from postterra_sketchmapper.ui.theme_studio import ThemeStudio

LAYOUT = {"mirror": False, "spacing": "normal", "icons": "normal", "tool_names": False}
HARBOUR = replace(ap.preset("ocean"), name="Harbour", accent="#123456", builtin=False)
PID = "harbour-1a2b3c"


class FakeFetcher:
    def __init__(self, pages):
        self.pages = pages

    def get(self, url, done):
        done(self.pages.get(url), False)

    def post(self, url, body, content_type, done):
        done(None, 0, True)


def _png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (pr.THUMB, pr.THUMB), (20, 120, 140)).save(buf, format="PNG")
    return buf.getvalue()


def _community(tmp_path):
    info = {"name": "Harbour", "category": "Themes", "description": "Sea blues.", "tags": ["sea"], "author": "Ali"}
    data = pu.make_theme_preset(HARBOUR, info, _png())
    row = {"id": PID, "kind": "theme", "name": "Harbour", "category": "Themes", "author": "Ali", "tags": ["sea"],
           "description": "Sea blues.", "thumb": f"presets/{PID}/thumb.png", "file": f"presets/{PID}/{PID}.ptpreset",
           "size": len(data), "sha256": hashlib.sha256(data).hexdigest(), "created": "2026-12-07"}
    pages = {cm.RAW_BASE + "index.json": json.dumps({"format": 1, "presets": [row]}).encode("utf-8"),
             cm.RAW_BASE + row["file"]: data, cm.RAW_BASE + row["thumb"]: _png()}
    return cm.Community(FakeFetcher(pages), tmp_path / "community", "")


def _studio(tmp_path, start="light"):
    applied = []
    s = ThemeStudio(None, applied.append, lambda: dict(LAYOUT), lambda d: None, ap.preset(start),
                    community=_community(tmp_path))
    s.show()
    s.tabs.setCurrentWidget(s.community_tab)
    return s, applied


def test_theme_tiles_show_and_preview(qapp, tmp_path):
    s, applied = _studio(tmp_path)
    assert s.community_list.count() == 1
    item = s.community_list.item(0)
    assert item.text().startswith("Harbour") and "Ali" in item.text() and not item.icon().isNull()
    assert not s.use_btn.isEnabled()
    s.community_list.itemClicked.emit(item)
    assert applied[-1].accent == "#123456" and applied[-1].name == "Harbour"
    assert s.current == ap.preset("light") and s.use_btn.isEnabled()
    s.close()
    assert applied[-1] == ap.preset("light")  # not used: the theme before is back
    assert ap.own_themes() == []
    s.deleteLater()


def test_use_theme_imports_and_applies(qapp, tmp_path):
    s, applied = _studio(tmp_path)
    s.community_list.itemClicked.emit(s.community_list.item(0))
    s.use_btn.click()
    assert [t.name for t in ap.own_themes()] == ["Harbour"]
    assert applied[-1].name == "Harbour" and applied[-1].accent == "#123456" and not applied[-1].builtin
    assert s.current.name == "Harbour" and not s.use_btn.isEnabled()
    s.close()
    assert applied[-1].name == "Harbour"  # used: it stays
    s.show()
    s.tabs.setCurrentWidget(s.community_tab)
    s.community_list.itemClicked.emit(s.community_list.item(0))
    s.use_btn.click()  # the same name again: a free name
    assert sorted(t.name for t in ap.own_themes()) == ["Harbour", "Harbour 2"]
    s.close()
    s.deleteLater()


class _Status:
    def __init__(self):
        self.text = ""

    def showMessage(self, text, *_):
        self.text = text


class Host(CommunityTools, QtWidgets.QWidget):
    def __init__(self, community):
        QtWidgets.QWidget.__init__(self)
        self._community = community
        self._status = _Status()
        self.errors, self.hints = [], []

    def statusBar(self):
        return self._status

    def error(self, text):
        self.errors.append(text)

    def _hint(self, text):
        self.hints.append(text)


def test_share_theme_builds_theme_preset(qapp, tmp_path):
    mine = replace(HARBOUR, name="My sea")
    ap.save_theme(mine)
    shared = []
    s = ThemeStudio(None, lambda t: None, lambda: dict(LAYOUT), lambda d: None, mine, share=shared.append)
    assert s._buttons["share"].isEnabled()
    s._buttons["share"].click()
    assert shared == [mine]
    s2 = ThemeStudio(None, lambda t: None, lambda: dict(LAYOUT), lambda d: None, ap.preset("light"),
                     share=shared.append)
    assert not s2._buttons["share"].isEnabled()  # a preset is not the user's own to share
    c = _community(tmp_path)
    sent = []
    c.submit = lambda data, meta, png, done: (sent.append((data, meta)), done("my-sea-1a2b3c", cm.SENT))
    h = Host(c)
    h.share_theme(mine)
    dlg = h._share_dialog
    assert dlg.kind == "theme" and dlg.category.currentText() == "Themes" and dlg.name_edit.text() == "My sea"
    dlg.author_edit.setText("Ali")
    dlg.cc0.setChecked(True)
    dlg.send_btn.click()
    data, meta = sent[0]
    preset = pr.read_preset(data, pu.catalogue())[0]
    back = pu.theme_of(preset)
    assert preset.kind == "theme" and meta["category"] == "Themes" and h.statusBar().text == cm.SENT
    assert (back.name, back.accent, back.blobs, back.base) == (mine.name, mine.accent, mine.blobs, mine.base)
    for w in (s, s2, h):
        w.deleteLater()
