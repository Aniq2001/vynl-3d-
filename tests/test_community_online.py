"""End-to-end tests for making the 3D Warehouse Community catalog online (URL normalization,
starter catalog builder, live HTTP serving -> Community.refresh + download, and Online Setup UI)."""
from __future__ import annotations

import functools
import http.server
import threading
import urllib.request

import pytest
from PySide6 import QtWidgets

from postterra_sketchmapper import community as cm
from postterra_sketchmapper.ui.community_panel import CommunityView
from postterra_sketchmapper.ui.communitytools import CommunityOnlineDialog


@pytest.fixture(scope="module")
def qapp():
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    return app


def test_normalize_catalog_base():
    assert cm.normalize_catalog_base("") == ""
    assert cm.normalize_catalog_base("Anthony03s/sketchmapper-community") == (
        "https://raw.githubusercontent.com/Anthony03s/sketchmapper-community/main/"
    )
    assert cm.normalize_catalog_base("owner/repo@dev") == (
        "https://raw.githubusercontent.com/owner/repo/dev/"
    )
    assert cm.normalize_catalog_base("https://github.com/Anthony03s/sketchmapper-community") == (
        "https://raw.githubusercontent.com/Anthony03s/sketchmapper-community/main/"
    )
    assert cm.normalize_catalog_base("https://cdn.example.com/catalog/index.json") == (
        "https://cdn.example.com/catalog/"
    )
    assert cm.normalize_catalog_base("not-a-valid-url") == ""


def test_build_starter_catalog_and_live_http_online_download(tmp_path):
    pub_dir = tmp_path / "public_repo"
    res = cm.build_starter_catalog(pub_dir, author="PostTerra QA")
    assert res["count"] >= 6
    assert (pub_dir / "index.json").is_file()
    assert (pub_dir / "publish_to_github.ps1").is_file()

    # Serve pub_dir over a real local HTTP server and verify Community goes ONLINE and downloads a preset
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(pub_dir))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base_url = f"http://127.0.0.1:{port}/"
        probe = cm.probe_catalog_url(base_url, timeout=4.0)
        assert probe["ok"] is True
        assert probe["preset_count"] == res["count"]

        class _LiveUrllibFetcher:
            def get(self, url, done):
                try:
                    with urllib.request.urlopen(url, timeout=4.0) as r:
                        done(r.read(), False)
                except Exception:
                    done(None, False)

            def post(self, url, body, ct, done):
                done(None, 0, True)

        client = cm.Community(_LiveUrllibFetcher(), tmp_path / "client_cache", raw_base=base_url)
        listed = []
        client.refresh(lambda entries, status: listed.append((entries, status)), force=True)
        assert len(listed) == 1
        entries, status = listed[0]
        assert status == "online"
        assert len(entries) == res["count"]

        # Download & validate thumbnail + full .ptpreset over HTTP
        thumbs = []
        client.thumb(entries[0], lambda png: thumbs.append(png))
        assert thumbs and thumbs[0].startswith(b"\x89PNG")

        got = []
        client.download(entries[0], lambda preset, st: got.append((preset, st)))
        assert len(got) == 1
        preset, dl_status = got[0]
        assert dl_status == "ok" and preset is not None
        assert preset.name == entries[0].name
    finally:
        server.shutdown()
        server.server_close()


def test_community_online_setup_button_and_dialog(qapp, tmp_path):
    view = CommunityView()
    opened = []
    view.online_setup_clicked.connect(lambda: opened.append(True))
    view.online_btn.click()
    assert opened == [True]

    class _StubHost:
        def __init__(self):
            self.refreshed = 0
            self.community = cm.Community(None, tmp_path / "comm")

        def refresh_community(self, force=False):
            self.refreshed += 1

    host = _StubHost()
    dlg = CommunityOnlineDialog(host)
    dlg.catalog_edit.setText("Anthony03s/sketchmapper-community")
    dlg.save_btn.click()
    assert host.refreshed == 1
    assert host.community.catalog_base == "https://raw.githubusercontent.com/Anthony03s/sketchmapper-community/main/"
    dlg.close()
    view.close()


def test_community_button_and_unavailable_copy(qapp):
    view = CommunityView()
    assert view.online_btn.text() == "Connect…"
    assert "GitHub" not in view.online_btn.toolTip()

    local_entry = cm.Entry(
        id="local-1",
        kind="component",
        name="Courtyard Bench",
        category="Furniture",
        author="Studio",
        local="local",
    )
    view.show_entries([local_entry], "unavailable", downloaded={"local-1"})
    assert "No internet" not in view.status.text()
    assert "1 preset" in view.status.text()
    assert "HTTP" not in view.status.text()
    view.close()


def test_community_dialog_default_view_is_non_it(qapp, tmp_path):
    class _StubHost:
        def __init__(self):
            self.community = cm.Community(None, tmp_path / "comm")

        def refresh_community(self, force=False):
            pass

    dlg = CommunityOnlineDialog(_StubHost())
    assert dlg.windowTitle() == "Community Library — Connection"
    assert dlg.advanced_toggle.isChecked() is False
    assert dlg.advanced_box.isHidden() is True
    assert dlg.save_btn.text() == "Save && Connect"
    assert dlg.test_btn.text() == "Check Connection"
    assert dlg.official_btn.text() == "Use Official Library"

    visible_text = "\n".join(
        lbl.text() for lbl in dlg.findChildren(QtWidgets.QLabel)
        if not lbl.isHidden() and not dlg.advanced_box.isAncestorOf(lbl)
    )
    for jargon in ("index.json", "HTTP 404", "workers.dev", "GitHub", ".ps1", "raw.githubusercontent"):
        assert jargon.lower() not in visible_text.lower()
    dlg.close()


def test_community_dialog_official_button_and_advanced_toggle(qapp, tmp_path):
    class _StubHost:
        def __init__(self):
            self.community = cm.Community(None, tmp_path / "comm")

        def refresh_community(self, force=False):
            pass

    dlg = CommunityOnlineDialog(_StubHost())
    dlg.catalog_edit.setText("https://example.com/team-library")
    dlg.official_btn.click()
    assert dlg.catalog_edit.text() == ""
    assert "official" in dlg.status_lbl.text().lower()

    assert dlg.advanced_box.isHidden() is True
    dlg.advanced_toggle.click()
    assert dlg.advanced_toggle.isChecked() is True
    assert dlg.advanced_box.isHidden() is False
    assert dlg.github_btn.text() == "Open Existing Library on GitHub ↗"
    assert dlg.starter_btn.text() == "Export Starter Pack Folder…"
    assert dlg.relay_edit.isHidden() is False

    dlg.advanced_toggle.click()
    assert dlg.advanced_toggle.isChecked() is False
    assert dlg.advanced_box.isHidden() is True
    dlg.close()


def test_community_dialog_friendly_connection_checks_and_validation(qapp, tmp_path, monkeypatch):
    class _StubHost:
        def __init__(self):
            self.refreshed = 0
            self.community = cm.Community(None, tmp_path / "comm")

        def refresh_community(self, force=False):
            self.refreshed += 1

    host = _StubHost()
    dlg = CommunityOnlineDialog(host)

    cases = [
        ({"ok": True, "status_code": 200, "status": "online", "url": "https://example.com/index.json",
          "preset_count": 8, "reason": "Connected"}, "8 community models"),
        ({"ok": False, "status_code": 404, "status": "not_found", "url": "https://example.com/index.json",
          "preset_count": 0, "reason": "Not online"}, "isn't online yet"),
        ({"ok": False, "status_code": 0, "status": "offline", "url": "https://example.com/index.json",
          "preset_count": 0, "reason": "Offline"}, "No internet right now"),
        ({"ok": False, "status_code": None, "status": "invalid", "url": "",
          "preset_count": 0, "reason": "Invalid catalog address"}, "valid library link"),
    ]
    for payload, expected in cases:
        monkeypatch.setattr(cm, "probe_catalog_url", lambda _raw, p=payload: p)
        dlg.test_btn.click()
        text = dlg.status_lbl.text()
        assert expected in text
        assert "HTTP 404" not in text
        assert "index.json" not in text
        assert "https://example.com" not in text

    dlg.catalog_edit.setText("not-a-valid-link")
    dlg.save_btn.click()
    assert host.refreshed == 0
    assert "valid library link" in dlg.status_lbl.text()
    dlg.close()


def test_builtin_community_catalog_folder_and_subfolder_probe(tmp_path):
    from pathlib import Path
    import json
    from postterra_sketchmapper import presets as pr, preset_use as pu

    assert cm.RAW_BASE == "https://raw.githubusercontent.com/Aniq2001/vynl-3d-/main/community_catalog/"
    repo_root = Path(__file__).resolve().parent.parent
    cat_dir = repo_root / "community_catalog"
    index_path = cat_dir / "index.json"
    assert index_path.is_file()
    doc = json.loads(index_path.read_text(encoding="utf-8"))
    assert len(doc["presets"]) >= 6
    cat = pu.catalogue()
    for row in doc["presets"]:
        blob = (cat_dir / row["file"]).read_bytes()
        assert (cat_dir / row["thumb"]).is_file()
        pr.read_preset(blob, cat)

    # Probe pointing at repo root should automatically detect community_catalog/index.json
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(repo_root))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        res = cm.probe_catalog_url(f"http://127.0.0.1:{port}/", timeout=4.0)
        assert res["ok"] is True
        assert res["preset_count"] == len(doc["presets"])
        assert res["resolved_base"].endswith("/community_catalog/")
    finally:
        server.shutdown()
        server.server_close()


def test_stream_only_mode_saves_zero_files_and_clear_cache_preserves_user_models(qapp, tmp_path):
    from postterra_sketchmapper import warehouse as wh

    pub_dir = tmp_path / "pub"
    res = cm.build_starter_catalog(pub_dir, author="PostTerra QA")
    assert res["count"] >= 6

    pages = {}
    for p in pub_dir.rglob("*"):
        if p.is_file():
            rel = p.relative_to(pub_dir).as_posix()
            pages[f"https://example.test/cat/{rel}"] = p.read_bytes()

    class _MemFetcher:
        def get(self, url, done):
            done(pages.get(url), False)

        def post(self, url, body, ct, done):
            done(None, 0, True)

    comm_dir = tmp_path / "comm_stream"
    client = cm.Community(_MemFetcher(), comm_dir, raw_base="https://example.test/cat/", stream_only=True)
    listed = []
    client.refresh(lambda entries, st: listed.append((entries, st)), force=True)
    entries, status = listed[0]
    assert status == "online" and len(entries) == res["count"]

    thumbs = []
    client.thumb(entries[0], lambda png: thumbs.append(png))
    assert thumbs and thumbs[0].startswith(b"\x89PNG")

    got = []
    client.download(entries[0], lambda preset, st: got.append((preset, st)))
    assert got[0][1] == "ok" and got[0][0] is not None

    # Zero disk files written in stream_only mode
    assert not comm_dir.exists() or list(comm_dir.rglob("*")) == []

    # Warehouse clear_cache removes only re-downloadable caches, preserving user's mine/ and files/
    wh_dir = tmp_path / "wh"
    (wh_dir / "thumbs").mkdir(parents=True)
    (wh_dir / "thumbs" / "a.png").write_bytes(b"x" * 2048)
    (wh_dir / "web_cache").mkdir(parents=True)
    (wh_dir / "web_cache" / "b.bin").write_bytes(b"y" * 4096)
    (wh_dir / "mine").mkdir(parents=True)
    (wh_dir / "mine" / "my_chair.ptpreset").write_bytes(b"keep-me")
    wh_store = wh.Warehouse(wh_dir, None, stream_only=True)

    class _Host:
        def __init__(self):
            self.community = client
            self._warehouse = wh_store
            self.refreshed = 0

        def refresh_community(self, force=False):
            self.refreshed += 1

    dlg = CommunityOnlineDialog(_Host())
    assert dlg.stream_only_box.isChecked() is True
    assert dlg.clear_cache_btn.isEnabled() is True
    dlg.clear_cache_btn.click()
    assert dlg.clear_cache_btn.isEnabled() is False
    assert (wh_dir / "mine" / "my_chair.ptpreset").is_file()
    assert not (wh_dir / "thumbs" / "a.png").exists()
    assert not (wh_dir / "web_cache" / "b.bin").exists()
    dlg.close()
