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
