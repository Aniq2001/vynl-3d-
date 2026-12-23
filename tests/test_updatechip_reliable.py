"""Regression tests for reliable update detection and UpdateChip visibility."""
import hashlib
import io
import json
import threading
import time
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest
from PySide6 import QtCore, QtNetwork, QtWidgets

from postterra_sketchmapper import ed25519, liveupdate as lu
from postterra_sketchmapper.ui import memorymeter, pet, store
from postterra_sketchmapper.ui import updatechip as uc

SEED = b"\x07" * 32
OTHER_SEED = b"\x09" * 32
OLD, OLD_AT = "2026-12-10T0815Z-aaaaaaa", "2026-12-10T08:15:00Z"
NEW, NEW_AT = "2026-12-10T1505Z-bbbbbbb", "2026-12-10T15:05:12Z"
NEWER, NEWER_AT = "2026-12-10T1630Z-ccccccc", "2026-12-10T16:30:00Z"
RUNTIME = "runtime-one"
MUTEX = 4242


def wait_until(cond, ms: int = 15000) -> bool:
    loop = QtCore.QEventLoop()
    end = time.monotonic() + ms / 1000

    def poll():
        if cond() or time.monotonic() > end:
            loop.quit()
        else:
            QtCore.QTimer.singleShot(15, poll)

    QtCore.QTimer.singleShot(0, poll)
    loop.exec()
    return bool(cond())


def wait_ms(ms: int) -> None:
    loop = QtCore.QEventLoop()
    QtCore.QTimer.singleShot(ms, loop.quit)
    loop.exec()


class _SequenceHandler(BaseHTTPRequestHandler):
    """Test HTTP handler supporting per-path response sequences (status, bytes) for transient failure tests."""

    def do_GET(self):
        st = self.server.state
        st.hits.append(self.path)
        seq = st.sequences.get(self.path)
        if seq:
            status, body = seq.pop(0)
            if status == 404:
                self.send_response(404)
                self.send_header("Content-Type", "text/html")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(status)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        body = st.files.get(self.path)
        if body is None:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture
def server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _SequenceHandler)
    srv.daemon_threads = True
    srv.state = SimpleNamespace(
        files={},
        sequences={},
        hits=[],
        url=f"http://127.0.0.1:{srv.server_address[1]}/",
    )
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield srv.state
    srv.shutdown()
    srv.server_close()


def build_txt(build: str, built_at: str) -> str:
    return f"build={build}\ncommit={build[-7:]}\nbuilt_at={built_at}\n"


@pytest.fixture
def inst(tmp_path):
    top = tmp_path / "PostTerra SketchMapper"
    pkg = top / "app" / "postterra_sketchmapper"
    pkg.mkdir(parents=True)
    (pkg / "BUILD.txt").write_text(build_txt(OLD, OLD_AT), encoding="utf-8")
    (top / "runtime").mkdir()
    (top / "runtime" / "runtime-id.txt").write_text(RUNTIME + "\n", encoding="utf-8")
    return top


def publish(server, build=NEW, built_at=NEW_AT, runtime=RUNTIME, seed=SEED):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
        z.writestr("postterra_sketchmapper/BUILD.txt", build_txt(build, built_at))
        z.writestr("postterra_sketchmapper/__init__.py", f"# {build}\n".encode())
    payload = buf.getvalue()
    name = f"app-{build}.zip"
    d = {
        "format": 1,
        "build": build,
        "version": "1.0",
        "commit": build[-7:],
        "built_at": built_at,
        "runtime_id": runtime,
        "zip": name,
        "size": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "setup": None,
    }
    data = json.dumps(d).encode()
    server.files["/manifest.json"] = data
    server.files["/manifest.json.sig"] = ed25519.sign(seed, data).hex().encode() + b"\n"
    server.files["/" + name] = payload
    return d


@pytest.fixture
def env(monkeypatch, server, inst):
    monkeypatch.setattr(lu, "PUBLIC_KEY", ed25519.public_key(SEED))
    monkeypatch.setattr(lu, "install_dir", lambda: inst)
    monkeypatch.setenv("POSTTERRA_UPDATE_URL", server.url)
    monkeypatch.delenv("POSTTERRA_NO_UPDATES", raising=False)
    monkeypatch.setattr(lu, "hold_running_mutex", lambda: MUTEX)
    monkeypatch.setattr(lu, "carry_over", lambda install: None)
    monkeypatch.setattr(uc, "FIRST_CHECK_MS", 3_600_000)
    monkeypatch.setattr(uc, "CHECK_EVERY_MS", 3_600_000)
    return SimpleNamespace(server=server, inst=inst)


@pytest.fixture
def win(qapp):
    w = QtWidgets.QMainWindow()
    w.resize(900, 600)
    memorymeter.install(w)
    yield w
    if getattr(w, "updater", None) is not None:
        w.updater.stop()
    w.close()
    w.deleteLater()
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


def test_fast_default_timings():
    assert uc.FIRST_CHECK_MS == 5_000
    assert uc.CHECK_EVERY_MS == 60_000
    assert uc.RETRY_MS == 15_000
    assert uc.MAX_RETRIES == 3
    assert uc.FOREGROUND_COOLDOWN_S == 30.0


def test_request_cache_busting_headers(env, win):
    up = uc.install(win)
    req = up._request(env.server.url + "manifest.json", uc.MANIFEST_TIMEOUT_MS)
    assert req.attribute(QtNetwork.QNetworkRequest.CacheLoadControlAttribute) == QtNetwork.QNetworkRequest.AlwaysNetwork
    assert req.attribute(QtNetwork.QNetworkRequest.CacheSaveControlAttribute) is False
    assert b"no-cache" in bytes(req.rawHeader("Cache-Control").data())
    assert b"no-store" in bytes(req.rawHeader("Cache-Control").data())
    assert bytes(req.rawHeader("Pragma").data()) == b"no-cache"


def test_transient_oversized_sig_retries_and_shows_chip(env, win, monkeypatch):
    """Mid-publish >64 KB response on manifest.json.sig automatically retries and shows UpdateChip."""
    monkeypatch.setattr(uc, "RETRY_MS", 60)
    publish(env.server, build=NEW, built_at=NEW_AT)
    oversized_html = b"<html>404 Not Found" + (b"x" * (2 * uc.LIST_MAX_BYTES)) + b"</html>"
    env.server.sequences["/manifest.json.sig"] = [(200, oversized_html)]

    up = uc.install(win)
    assert win.update_chip.isHidden()
    up.check_now(manual=False)

    assert wait_until(lambda: lu.staged_build(env.inst) == NEW, ms=10000)
    assert wait_until(lambda: not win.update_chip.isHidden(), ms=5000)
    assert win.update_chip.text() == uc.READY_TEXT
    assert env.server.hits.count("/manifest.json.sig") >= 2
    logged = (env.inst / "updates" / "update.log").read_text(encoding="utf-8")
    assert "bigger than 64 KB" in logged
    assert "will retry update check" in logged


def test_transient_404_and_mismatched_sig_retries_and_recovers(env, win, monkeypatch):
    """404 on attempt 1 and mismatched sig on attempt 2 recover on retry 2 and show UpdateChip."""
    monkeypatch.setattr(uc, "RETRY_MS", 60)
    publish(env.server, build=NEW, built_at=NEW_AT)
    bad_sig = ed25519.sign(OTHER_SEED, env.server.files["/manifest.json"]).hex().encode() + b"\n"
    env.server.sequences["/manifest.json.sig"] = [
        (404, b"Not Found"),
        (200, bad_sig),
    ]

    up = uc.install(win)
    up.check_now(manual=False)

    assert wait_until(lambda: lu.staged_build(env.inst) == NEW, ms=10000)
    assert wait_until(lambda: not win.update_chip.isHidden(), ms=5000)
    assert win.update_chip.text() == uc.READY_TEXT
    assert env.server.hits.count("/manifest.json.sig") == 3


def test_retry_caps_at_max_retries(env, win, monkeypatch):
    """Persistent failure stops after MAX_RETRIES instead of looping forever."""
    monkeypatch.setattr(uc, "RETRY_MS", 40)
    publish(env.server, build=NEW, built_at=NEW_AT)
    env.server.files.pop("/manifest.json.sig")

    up = uc.install(win)
    up.check_now(manual=False)

    assert wait_until(
        lambda: env.server.hits.count("/manifest.json.sig") == 1 + uc.MAX_RETRIES and not up.busy,
        ms=8000,
    )
    wait_ms(200)
    assert env.server.hits.count("/manifest.json.sig") == 1 + uc.MAX_RETRIES
    assert win.update_chip.isHidden()


def test_staged_update_chip_stays_visible_on_transient_check_failure(env, win, monkeypatch):
    """When an update is already staged and a later check fails transiently, UpdateChip stays visible."""
    monkeypatch.setattr(uc, "RETRY_MS", 60_000)
    nxt = env.inst / "app.next"
    nxt.mkdir()
    (nxt / "READY").write_text(NEW, encoding="utf-8")

    up = uc.install(win)
    assert not win.update_chip.isHidden()
    assert NEW in win.update_chip.toolTip()

    # Transient failure (404 / missing files on server)
    up.check_now(manual=False)
    assert wait_until(lambda: "/manifest.json" in env.server.hits)
    assert wait_until(lambda: not up.busy)

    assert not win.update_chip.isHidden()
    assert win.update_chip.text() == uc.READY_TEXT
    assert NEW in win.update_chip.toolTip()


def test_newer_update_replaces_staged_while_keeping_chip_visible(env, win):
    """When a newer update arrives while an older update is staged, chip stays visible and updates tooltip."""
    nxt = env.inst / "app.next"
    nxt.mkdir()
    (nxt / "READY").write_text(NEW, encoding="utf-8")

    up = uc.install(win)
    assert not win.update_chip.isHidden()
    assert NEW in win.update_chip.toolTip()

    publish(env.server, build=NEWER, built_at=NEWER_AT)
    up.check_now(manual=False)
    assert not win.update_chip.isHidden(), "chip must remain visible while downloading newer update"

    assert wait_until(lambda: lu.staged_build(env.inst) == NEWER, ms=10000)
    assert wait_until(lambda: NEWER in win.update_chip.toolTip(), ms=5000)
    assert not win.update_chip.isHidden()
    assert win.update_chip.text() == uc.READY_TEXT


def test_click_while_staging_newer_update_keeps_chip_visible(env, win, monkeypatch):
    """Clicking UpdateChip while a newer update is mid-unpacking shows status message instead of hiding chip."""
    nxt = env.inst / "app.next"
    nxt.mkdir()
    (nxt / "READY").write_text(NEW, encoding="utf-8")

    restarted = []
    monkeypatch.setattr(uc, "restart", lambda w, i: restarted.append(i) or True)

    up = uc.install(win)
    chip = win.update_chip
    assert not chip.isHidden()

    # Simulate _StageJob having temporarily cleared READY while busy
    (nxt / "READY").unlink()
    up._busy = True
    chip.click()

    assert not chip.isHidden(), "chip must not hide permanently while a newer update is finishing"
    assert restarted == []
    assert win.statusBar().currentMessage() == uc.FINISHING_UPDATE


def test_foreground_activation_triggers_check_after_cooldown(env, win, monkeypatch):
    """Returning to foreground after FOREGROUND_COOLDOWN_S checks for updates and shows UpdateChip."""
    publish(env.server, build=NEW, built_at=NEW_AT)
    up = uc.install(win)

    # Within cooldown: no check
    up._on_app_state(QtCore.Qt.ApplicationActive)
    wait_ms(100)
    assert env.server.hits == []

    # Past cooldown with auto off: still no check
    store.settings().setValue(uc.AUTO_KEY, False)
    up.set_auto(False, save=True)
    up._last_check_mono = time.monotonic() - (uc.FOREGROUND_COOLDOWN_S + 5.0)
    up._on_app_state(QtCore.Qt.ApplicationActive)
    wait_ms(100)
    assert env.server.hits == []

    # Re-enable auto and backdate cooldown: returning to foreground triggers check and shows chip
    up.set_auto(True, save=True)
    up._last_check_mono = time.monotonic() - (uc.FOREGROUND_COOLDOWN_S + 5.0)
    up._on_app_state(QtCore.Qt.ApplicationActive)

    assert wait_until(lambda: lu.staged_build(env.inst) == NEW, ms=10000)
    assert wait_until(lambda: not win.update_chip.isHidden(), ms=5000)
    assert win.update_chip.text() == uc.READY_TEXT


def test_chip_size_policy_width_themes_and_no_pet_overlap(env, win):
    """UpdateChip has Fixed horizontal policy, non-zero width beside long messages, theme styling, and no pet overlap."""
    win.resize(520, 400)
    up = uc.install(win)
    assert up is not None
    chip = win.update_chip
    assert chip.sizePolicy().horizontalPolicy() == QtWidgets.QSizePolicy.Fixed

    win.show()
    win.statusBar().showMessage("A" * 240)
    chip.show_ready(NEW)
    QtWidgets.QApplication.processEvents()

    assert chip.isVisible()
    assert chip.width() > 80 and chip.height() > 0

    styles = {}
    for name in ("light", "dark", "contrast"):
        chip.apply_theme(name)
        styles[name] = chip.styleSheet()
        assert "QToolButton#updateChip" in styles[name]
    assert len(set(styles.values())) == 3, "light, dark and high-contrast themes should have distinct chip styling"

    # Docked pet's span must stay strictly to the right of UpdateChip (zero overlap)
    p = pet.Pet(win.statusBar())
    p.set_on(True)
    QtWidgets.QApplication.processEvents()
    chip_right = chip.mapTo(win.statusBar(), QtCore.QPoint(chip.width(), 0)).x()
    pet_left, _pet_right = p.span()
    assert pet_left >= chip_right
