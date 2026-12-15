"""The community client (community.py): the index of approved presets is cached for an hour and still there
offline, a preset taken down is deleted from the cache, a download must match its sha256 and is never left
half-written, a preset from a newer app says so, sharing sends three form fields to the relay and remembers what
was sent, the relay's refusal reaches the caller, no relay address means sharing is not set up, and the review
jobs get a byte copy of the checks plus the design catalogue. No internet: a fake fetcher (and one local server for
NetworkFetcher.post)."""
import hashlib
import http.server
import io
import json
import subprocess
import sys
import threading
import time
import zipfile

import numpy as np
import pytest
from PIL import Image

from postterra_sketchmapper import community as cm
from postterra_sketchmapper import preset_use as pu
from postterra_sketchmapper import presets as pr

RAW = cm.RAW_BASE
RELAY = "https://relay.example.workers.dev"


class FakeFetcher:
    def __init__(self, pages=None):
        self.pages = dict(pages or {})
        self.offline = False
        self.gets, self.posts = [], []
        self.answer = (b'{"id": "teak-1a2b3c"}', 200, False)

    def get(self, url, done):
        self.gets.append(url)
        done(None if self.offline else self.pages.get(url), self.offline)

    def post(self, url, body, content_type, done):
        self.posts.append((url, body, content_type))
        done(*self.answer)


def _thumb():
    buf = io.BytesIO()
    Image.new("RGB", (pr.THUMB, pr.THUMB), (90, 120, 150)).save(buf, format="PNG")
    return buf.getvalue()


def _material_bytes(name="Teak"):
    img = np.zeros((16, 16, 3), np.uint8)
    img[::2] = (150, 100, 60)
    info = {"name": name, "category": "Materials", "description": "", "tags": [], "author": "Ali"}
    return pu.make_material_preset(name, img, (0.5, 1.0), info, _thumb())


def _entry(pid, data, kind="material", name="Teak"):
    return {"id": pid, "kind": kind, "name": name, "category": "Materials", "author": "Ali", "tags": ["wood"],
            "description": "A teak board.", "thumb": f"presets/{pid}/thumb.png", "file": f"presets/{pid}/{pid}.ptpreset",
            "size": len(data), "sha256": hashlib.sha256(data).hexdigest(), "created": "2026-12-07"}


def _site(*entries_and_data):
    pages, rows = {}, []
    for pid, data in entries_and_data:
        e = _entry(pid, data)
        rows.append(e)
        pages[RAW + e["file"]] = data
        pages[RAW + e["thumb"]] = _thumb()
    pages[RAW + "index.json"] = json.dumps({"format": 1, "updated": "2026-12-07T10:00:00Z", "presets": rows}).encode()
    return pages


def _community(tmp_path, pages, relay=RELAY, t=None):
    clock = t if t is not None else [1000.0]
    f = FakeFetcher(pages)
    return cm.Community(f, tmp_path / "community", relay, now=lambda: clock[0]), f, clock


def _refresh(c, force=False):
    got = []
    c.refresh(lambda entries, status: got.append((entries, status)), force=force)
    assert len(got) == 1
    return got[0]


def _download(c, entry):
    got = []
    c.download(entry, lambda preset, status: got.append((preset, status)))
    assert len(got) == 1
    return got[0]


def test_refresh_caches_index_for_an_hour(tmp_path):
    data = _material_bytes()
    c, f, clock = _community(tmp_path, _site(("teak-1a2b3c", data)))
    entries, status = _refresh(c)
    assert status == "online" and [e.id for e in entries] == ["teak-1a2b3c"] and entries[0].name == "Teak"
    clock[0] += 600
    assert _refresh(c)[1] == "cached" and f.gets.count(RAW + "index.json") == 1
    clock[0] += 3600
    assert _refresh(c)[1] == "online" and f.gets.count(RAW + "index.json") == 2
    assert _refresh(c, force=True)[1] == "online" and f.gets.count(RAW + "index.json") == 3
    again = cm.Community(f, tmp_path / "community", RELAY, now=lambda: clock[0])
    assert [e.id for e in again.entries()] == ["teak-1a2b3c"]  # the cache is on disk


def test_offline_uses_cache_and_says_offline(tmp_path):
    c, f, clock = _community(tmp_path, _site(("teak-1a2b3c", _material_bytes())))
    _refresh(c)
    f.offline = True
    clock[0] += 7200
    entries, status = _refresh(c)
    assert status == "offline" and [e.id for e in entries] == ["teak-1a2b3c"]


def test_takedown_deletes_cached_preset(tmp_path):
    teak, oak = _material_bytes("Teak"), _material_bytes("Oak")
    c, f, _clock = _community(tmp_path, _site(("teak-1a2b3c", teak), ("oak-4d5e6f", oak)))
    entries, _status = _refresh(c)
    for e in entries:
        assert _download(c, e)[1] == "ok" and c.downloaded(e)
        c.thumb(e, lambda data: None)
    assert (tmp_path / "community" / "thumbs" / "teak-1a2b3c.png").exists()
    f.pages = _site(("oak-4d5e6f", oak))
    entries, _status = _refresh(c, force=True)
    assert [e.id for e in entries] == ["oak-4d5e6f"]
    assert not (tmp_path / "community" / "presets" / "teak-1a2b3c.ptpreset").exists()
    assert not (tmp_path / "community" / "thumbs" / "teak-1a2b3c.png").exists()
    assert c.downloaded(entries[0])


def test_download_checks_sha256(tmp_path):
    data = _material_bytes()
    pages = _site(("teak-1a2b3c", data))
    pages[RAW + "presets/teak-1a2b3c/teak-1a2b3c.ptpreset"] = data + b"x"  # changed on the way
    c, _f, _clock = _community(tmp_path, pages)
    entries, _status = _refresh(c)
    preset, status = _download(c, entries[0])
    assert (preset, status) == (None, "bad") and not c.downloaded(entries[0])
    folder = tmp_path / "community" / "presets"
    assert not folder.exists() or not list(folder.iterdir())


def test_failed_download_leaves_no_cache_file(tmp_path):
    data = _material_bytes()
    pages = _site(("teak-1a2b3c", data))
    c, f, _clock = _community(tmp_path, pages)
    entries, _status = _refresh(c)
    f.offline = True
    assert _download(c, entries[0]) == (None, "offline")
    f.offline = False
    del f.pages[RAW + entries[0].file]
    assert _download(c, entries[0]) == (None, "unavailable")
    folder = tmp_path / "community" / "presets"
    assert not folder.exists() or not list(folder.iterdir())
    f.pages = pages  # back online: trying again works
    preset, status = _download(c, entries[0])
    assert status == "ok" and preset.kind == "material" and c.downloaded(entries[0])
    assert not list(folder.glob("*.part"))
    f.offline = True
    preset, status = _download(c, entries[0])  # a downloaded preset works offline
    assert status == "ok" and preset.name == "Teak"


def test_newer_preset_reports_newer(tmp_path):
    good = _material_bytes()
    with zipfile.ZipFile(io.BytesIO(good)) as z:
        members = {n: z.read(n) for n in z.namelist()}
    meta = json.loads(members["preset.json"])
    meta["format"] = 2
    members["preset.json"] = json.dumps(meta).encode()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for n, b in members.items():
            z.writestr(n, b)
    c, _f, _clock = _community(tmp_path, _site(("future-123456", buf.getvalue())))
    entries, _status = _refresh(c)
    assert _download(c, entries[0]) == (None, "newer") and not c.downloaded(entries[0])


def test_submit_posts_three_fields_and_remembers(tmp_path):
    c, f, _clock = _community(tmp_path, _site())
    data = _material_bytes()
    got = []
    c.submit(data, {"name": "Teak", "author": "Ali", "kind": "material", "category": "Materials"}, _thumb(),
             lambda pid, message: got.append((pid, message)))
    assert got == [("teak-1a2b3c", cm.SENT)]
    url, body, content_type = f.posts[0]
    assert url == RELAY + "/submit" and content_type.startswith("multipart/form-data; boundary=")
    for field in (b'name="preset"', b'name="meta"', b'name="thumb"'):
        assert field in body
    assert data in body and _thumb() in body
    shared = c.my_shared()
    assert [(s["id"], s["name"], s["approved"]) for s in shared] == [("teak-1a2b3c", "Teak", False)]
    f.pages = _site(("teak-1a2b3c", data))
    _refresh(c, force=True)
    assert c.my_shared()[0]["approved"] is True


def test_relay_refusal_message_reaches_caller(tmp_path):
    c, f, _clock = _community(tmp_path, _site())
    f.answer = (b'{"error": "Too many shares this hour"}', 429, False)
    got = []
    c.submit(_material_bytes(), {"name": "Teak"}, _thumb(), lambda pid, message: got.append((pid, message)))
    assert got == [(None, "Too many shares this hour")] and c.my_shared() == []
    f.answer = (None, 0, True)
    got.clear()
    c.submit(_material_bytes(), {"name": "Teak"}, _thumb(), lambda pid, message: got.append((pid, message)))
    assert got[0][0] is None and "internet" in got[0][1]


def test_sharing_not_set_up_without_relay_url(tmp_path):
    c, f, _clock = _community(tmp_path, _site(), relay="")
    got = []
    c.submit(_material_bytes(), {"name": "Teak"}, _thumb(), lambda pid, message: got.append((pid, message)))
    assert got[0][0] is None and "not set up" in got[0][1] and f.posts == []
    assert not c.sharing_ready()


def test_bad_index_entries_are_skipped(tmp_path):
    data = _material_bytes()
    pages = _site(("teak-1a2b3c", data))
    index = json.loads(pages[RAW + "index.json"])
    index["presets"].append(dict(index["presets"][0], id="../../evil"))
    index["presets"].append(dict(index["presets"][0], id="far-aaaaaa", file="https://elsewhere.example/x.ptpreset"))
    pages[RAW + "index.json"] = json.dumps(index).encode()
    c, _f, _clock = _community(tmp_path, pages)
    assert [e.id for e in _refresh(c)[0]] == ["teak-1a2b3c"]


def test_export_checks_writes_presets_and_catalogue(tmp_path):
    cm.main(["--export-checks", str(tmp_path)])
    copy = tmp_path / "tools" / "presets.py"
    assert copy.read_bytes() == open(pr.__file__, "rb").read()
    assert json.loads((tmp_path / "catalogue" / "designs.json").read_text()) == pu.catalogue()
    code = "import sys; sys.path.insert(0, sys.argv[1]); import presets; print(presets.FORMAT)"  # as the jobs do
    out = subprocess.run([sys.executable, "-P", "-c", code, str(copy.parent)], capture_output=True, text=True,
                         timeout=60, cwd=tmp_path)
    assert out.stdout.strip() == "1", out.stderr  # the copy works on its own, without the app


class _Relay(http.server.BaseHTTPRequestHandler):
    seen = []

    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        _Relay.seen.append((self.path, self.headers["Content-Type"], body))
        answer = b'{"error": "Too many shares this hour"}'
        self.send_response(429)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(answer)))
        self.end_headers()
        self.wfile.write(answer)

    def log_message(self, *args):
        pass


def test_missing_or_bad_index_while_online_reports_unavailable(tmp_path):
    c, f, _clock = _community(tmp_path, {})  # HTTP 404 while online
    entries, status = _refresh(c)
    assert entries == [] and status == "unavailable"
    f.pages[RAW + "index.json"] = b"<html>404</html>"
    entries, status = _refresh(c, force=True)
    assert entries == [] and status == "unavailable"
    f.offline = True
    entries, status = _refresh(c, force=True)
    assert entries == [] and status == "offline"


def test_local_shared_presets_persist_survive_takedown_and_dedup_on_publish(tmp_path):
    teak, oak = _material_bytes("Teak"), _material_bytes("Oak")
    c, f, _clock = _community(tmp_path, _site(("oak-4d5e6f", oak)))
    # 1) Submitted preset (pending review) is immediately kept locally and usable
    got = []
    meta = {"name": "Teak", "author": "Ali", "kind": "material", "category": "Materials", "tags": ["wood"]}
    c.submit(teak, meta, _thumb(), lambda pid, msg: got.append((pid, msg)))
    assert got == [("teak-1a2b3c", cm.SENT)]
    # 2) Local-only preset (e.g. when relay is not set up)
    local_only = c.save_local(_material_bytes("Meranti"),
                              {"name": "Meranti", "author": "Aniq", "kind": "material", "category": "Materials"},
                              _thumb(), state="local")
    assert local_only.local == "local" and c.downloaded(local_only)
    # Survives reload from disk and remote refresh (never wiped by _forget_taken_down)
    reloaded = cm.Community(f, tmp_path / "community", RELAY)
    entries, status = _refresh(reloaded, force=True)
    assert status == "online"
    assert [e.id for e in entries] == [local_only.id, "teak-1a2b3c", "oak-4d5e6f"]
    assert [e.local for e in entries] == ["local", "pending", ""]
    assert reloaded.my_shared()[0]["approved"] is False
    # Thumbnail and preset load directly from disk with zero network fetches
    gets_before = len(f.gets)
    pics = []
    reloaded.thumb(entries[0], pics.append)
    assert pics == [_thumb()]
    preset, dstatus = _download(reloaded, entries[0])
    assert dstatus == "ok" and preset.name == "Meranti" and len(f.gets) == gets_before
    # Once the submitted preset is published in index.json, it is deduplicated cleanly
    f.pages = _site(("oak-4d5e6f", oak), ("teak-1a2b3c", teak))
    entries, status = _refresh(reloaded, force=True)
    assert status == "online"
    assert [e.id for e in entries] == [local_only.id, "oak-4d5e6f", "teak-1a2b3c"]
    assert next(e for e in entries if e.id == "teak-1a2b3c").local == ""
    assert reloaded.my_shared()[0]["approved"] is True
    # Removing a local preset deletes it from entries and disk
    reloaded.remove_download(local_only)
    assert local_only.id not in [e.id for e in reloaded.entries()]
    assert not (tmp_path / "community" / "local" / f"{local_only.id}{pr.SUFFIX}").exists()


def test_network_fetcher_post_reaches_a_local_server(qapp, tmp_path):
    from postterra_sketchmapper.ui.mappicker import NetworkFetcher

    server = http.server.HTTPServer(("127.0.0.1", 0), _Relay)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    fetcher = NetworkFetcher(cache_dir=str(tmp_path / "cache"))
    try:
        got = []
        fetcher.post(f"http://127.0.0.1:{server.server_port}/submit", b"hello", "text/plain",
                     lambda body, status, offline: got.append((body, status, offline)))
        end = time.time() + 10
        while not got and time.time() < end:
            qapp.processEvents()
            time.sleep(0.01)
        assert got == [(b'{"error": "Too many shares this hour"}', 429, False)]
        assert _Relay.seen[0][0] == "/submit" and _Relay.seen[0][2] == b"hello"
    finally:
        server.shutdown()
        fetcher.stop()
        fetcher.deleteLater()  # Qt deletes it and its replies before the next test
        for _ in range(20):
            qapp.processEvents()
            time.sleep(0.005)
