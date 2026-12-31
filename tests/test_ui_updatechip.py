"""The updater in the installed app: it checks the signed list of the newest version on a timer, downloads and gets a
newer version ready in the background, and shows "Update ready · Restart" in the status strip. Everything here talks
to a small web server on 127.0.0.1 only; waits run the real event loop (QEventLoop), never QTest.qWait."""
import hashlib
import io
import json
import subprocess
import threading
import time
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest
from PySide6 import QtCore, QtWidgets

from postterra_sketchmapper import ed25519, liveupdate as lu
from postterra_sketchmapper.ui import memorymeter, store
from postterra_sketchmapper.ui import updatechip as uc

SEED = b"\x07" * 32
OTHER_SEED = b"\x09" * 32
OLD, OLD_AT = "2026-12-10T0815Z-aaaaaaa", "2026-12-10T08:15:00Z"
NEW, NEW_AT = "2026-12-10T1505Z-bbbbbbb", "2026-12-10T15:05:12Z"
RUNTIME = "runtime-one"
MUTEX = 4242


# ---------------------------------------------------------------------------------------------- helpers
def wait_until(cond, ms: int = 15000) -> bool:
    """Run the event loop until *cond()* holds (or *ms* pass)."""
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


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        st = self.server.state
        st.hits.append(self.path)
        if self.path in st.moved:  # as GitHub's release downloads do: the file is somewhere else
            self.send_response(302)
            self.send_header("Location", st.moved[self.path])
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        body = st.files.get(self.path)
        if body is None:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.path in st.cut:  # half the bytes, then the line goes dead
            self.wfile.write(body[: len(body) // 2])
            self.wfile.flush()
            self.close_connection = True
            return
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture
def server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    srv.daemon_threads = True
    srv.state = SimpleNamespace(files={}, cut=set(), moved={}, hits=[],
                                url=f"http://127.0.0.1:{srv.server_address[1]}/")
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield srv.state
    srv.shutdown()
    srv.server_close()


def build_txt(build: str, built_at: str) -> str:
    return f"build={build}\ncommit={build[-7:]}\nbuilt_at={built_at}\n"


@pytest.fixture
def inst(tmp_path):
    """An installed app: runtime\\ (with its id) beside app\\ (holding build OLD)."""
    top = tmp_path / "PostTerra SketchMapper"
    pkg = top / "app" / "postterra_sketchmapper"
    pkg.mkdir(parents=True)
    (pkg / "BUILD.txt").write_text(build_txt(OLD, OLD_AT), encoding="utf-8")
    (top / "runtime").mkdir()
    (top / "runtime" / "runtime-id.txt").write_text(RUNTIME + "\n", encoding="utf-8")
    return top


def publish(server, build=NEW, built_at=NEW_AT, runtime=RUNTIME, setup=None, seed=SEED, size_off=0):
    """Put a signed list and its zip on the test server; returns the manifest dict."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
        z.writestr("postterra_sketchmapper/BUILD.txt", build_txt(build, built_at))
        z.writestr("postterra_sketchmapper/__init__.py", b"# the new code\n")
        z.writestr("postterra_sketchmapper/big.bin", bytes(range(256)) * 1200)  # ~300 KB: arrives in pieces
    payload = buf.getvalue()
    name = f"app-{build}.zip"
    d = {"format": 1, "build": build, "version": "1.0", "commit": build[-7:], "built_at": built_at,
         "runtime_id": runtime, "zip": name, "size": len(payload) + size_off,
         "sha256": hashlib.sha256(payload).hexdigest(), "setup": setup}
    data = json.dumps(d).encode()
    server.files["/manifest.json"] = data
    server.files["/manifest.json.sig"] = ed25519.sign(seed, data).hex().encode() + b"\n"
    server.files["/" + name] = payload
    return d


@pytest.fixture
def calls():
    return SimpleNamespace(carry=[], mutex=[], started=[], opened=[])


@pytest.fixture
def env(monkeypatch, server, inst, calls):
    """The updater sees *inst* as its install, trusts the test key and fetches from the test server; nothing is
    started or opened for real, and no automatic check runs unless a test shortens the timers."""
    monkeypatch.setattr(lu, "PUBLIC_KEY", ed25519.public_key(SEED))
    monkeypatch.setattr(lu, "install_dir", lambda: inst)
    monkeypatch.setenv("POSTTERRA_UPDATE_URL", server.url)
    monkeypatch.delenv("POSTTERRA_NO_UPDATES", raising=False)
    monkeypatch.setattr(lu, "hold_running_mutex", lambda: calls.mutex.append(1) or MUTEX)
    monkeypatch.setattr(lu, "carry_over", lambda install: calls.carry.append(Path(install)))
    monkeypatch.setattr(uc, "FIRST_CHECK_MS", 3_600_000)
    monkeypatch.setattr(uc, "CHECK_EVERY_MS", 3_600_000)
    monkeypatch.setattr(uc, "open_url", lambda url: calls.opened.append(url))
    return SimpleNamespace(server=server, inst=inst, calls=calls)


@pytest.fixture
def win(qapp):
    """A plain main window with the status strip (the meter and the messages), as the app's window has."""
    w = QtWidgets.QMainWindow()
    w.resize(900, 600)
    memorymeter.install(w)
    yield w
    w.close()
    w.deleteLater()
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


def heard(updater) -> list:
    said = []
    updater.message.connect(said.append)
    return said


def help_items(win) -> dict:
    menu = QtWidgets.QMenu(win)
    uc.add_help_items(win, menu)
    return {a.text(): a for a in menu.actions() if a.text()}


# ---------------------------------------------------------------------------------------------- the tests
def test_new_build_is_staged_and_the_chip_shows(env, win):
    d = publish(env.server)
    zip_path = "/" + d["zip"]
    env.server.files["/objects" + zip_path] = env.server.files.pop(zip_path)
    env.server.moved[zip_path] = env.server.url + "objects" + zip_path  # the download is sent on: it is followed
    up = uc.install(win)
    assert up is win.updater and win.update_chip.objectName() == "updateChip"
    assert win.update_chip.parent() is win.memory_meter.parent(), "the chip sits in the status strip"
    assert win.update_chip.isHidden()
    said = heard(up)
    up.check_now(manual=True)
    assert wait_until(lambda: lu.staged_build(env.inst) == NEW)
    assert wait_until(lambda: not win.update_chip.isHidden())
    assert win.update_chip.text() == "Update ready · Restart"
    assert "Downloading the update…" in said
    assert (env.inst / "app.next" / "postterra_sketchmapper" / "__init__.py").read_bytes() == b"# the new code\n"
    assert zip_path in env.server.hits and "/objects" + zip_path in env.server.hits
    assert not list((env.inst / "updates").glob("app-*")), "no part file, and the unpacked zip is gone"
    assert store.settings().value("updates/last_check"), "the time of the check is kept"
    assert win._app_mutex == MUTEX and env.calls.carry == [env.inst]


def test_same_build_does_nothing(env, win):
    (env.inst / "app" / "postterra_sketchmapper" / "BUILD.txt").write_text(build_txt(NEW, NEW_AT), encoding="utf-8")
    d = publish(env.server)
    up = uc.install(win)
    said = heard(up)
    up.check_now(manual=True)
    assert wait_until(lambda: "You have the newest version" in said)
    assert wait_until(lambda: not up.busy)
    assert "/" + d["zip"] not in env.server.hits
    assert not (env.inst / "app.next").exists() and win.update_chip.isHidden()


@pytest.mark.parametrize("how", ["cut", "longer"])
def test_cut_off_download_stages_nothing(env, win, how):
    d = publish(env.server, size_off=-1000 if how == "longer" else 0)  # longer: more bytes come than the list says
    if how == "cut":
        env.server.cut.add("/" + d["zip"])
    up = uc.install(win)
    said = heard(up)
    up.check_now(manual=True)
    assert wait_until(lambda: "/" + d["zip"] in env.server.hits)
    assert wait_until(lambda: not up.busy)
    assert "The update couldn't be downloaded. Try again later." in said
    assert not (env.inst / "app.next").exists() and not (env.inst / "app.next.tmp").exists()
    assert not list((env.inst / "updates").glob("app-*")), "no part or whole zip is left"
    assert win.update_chip.isHidden()


def test_bad_signature_is_ignored(env, win):
    d = publish(env.server, seed=OTHER_SEED)
    up = uc.install(win)
    said = heard(up)
    up.check_now()  # automatic: quiet
    assert wait_until(lambda: "/manifest.json.sig" in env.server.hits and "/manifest.json" in env.server.hits)
    assert wait_until(lambda: not up.busy)
    assert said == []
    up.check_now(manual=True)
    assert wait_until(lambda: "Couldn't check for updates right now. Try again later." in said)
    assert "/" + d["zip"] not in env.server.hits
    assert not (env.inst / "app.next").exists() and win.update_chip.isHidden()


@pytest.mark.parametrize("which", ["/manifest.json", "/manifest.json.sig"])
def test_a_list_bigger_than_64_kb_is_not_read(env, win, which):
    """The list and its signature are under 1 KB: a bigger file is not them, so reading stops (not kept in memory)."""
    d = publish(env.server)
    env.server.files[which] = env.server.files[which] + b" " * (2 * uc.LIST_MAX_BYTES)  # still signed/valid JSON
    up = uc.install(win)
    said = heard(up)
    up.check_now(manual=True)
    assert wait_until(lambda: "Couldn't check for updates right now. Try again later." in said)
    assert wait_until(lambda: not up.busy)
    assert "/" + d["zip"] not in env.server.hits and not (env.inst / "app.next").exists()
    logged = (env.inst / "updates" / "update.log").read_text(encoding="utf-8")
    assert f"{which[1:]}: bigger than 64 KB, so not an update list: not read" in logged, logged
    assert uc.LIST_MAX_BYTES == 64 * 1024


def test_a_list_just_under_64_kb_is_still_read(env, win):
    d = publish(env.server)
    data = env.server.files["/manifest.json"]
    padded = data[:-1] + b" " * (uc.LIST_MAX_BYTES - len(data)) + data[-1:]  # JSON allows the spaces
    assert len(padded) == uc.LIST_MAX_BYTES
    env.server.files["/manifest.json"] = padded
    env.server.files["/manifest.json.sig"] = ed25519.sign(SEED, padded).hex().encode() + b"\n"
    up = uc.install(win)
    up.check_now(manual=True)
    assert wait_until(lambda: lu.staged_build(env.inst) == NEW)
    assert "/" + d["zip"] in env.server.hits


def test_other_runtime_offers_the_setup(env, win):
    setup = {"file": "PostTerra-SketchMapper-Setup-2.1.exe", "runtime_id": "runtime-two", "size": 1, "sha256": "0" * 64}
    d = publish(env.server, runtime="runtime-two", setup=setup)
    up = uc.install(win)
    urls = []
    up.setup_needed.connect(urls.append)
    up.check_now()
    assert wait_until(lambda: not win.update_chip.isHidden())
    url = env.server.url + "PostTerra-SketchMapper-Setup-2.1.exe"
    assert urls == [url]
    assert win.update_chip.text() == "New setup needed · Download"
    assert "/" + d["zip"] not in env.server.hits and not (env.inst / "app.next").exists()
    win.update_chip.click()
    assert env.calls.opened == [url]


def test_read_only_install_says_so_once(env, win):
    (env.inst / "updates").write_text("a file where the updates folder should be")  # nothing can be written there
    publish(env.server)
    up = uc.install(win)
    said = heard(up)
    up.check_now()
    up.check_now()
    wait_ms(100)
    need = "Updates need the per-user install: install the newest setup again."
    assert said == [need]
    assert env.server.hits == [], "no more checks"
    up.check_now(manual=True)  # Help › Check for updates still answers
    assert said == [need, need] and env.server.hits == []


def test_no_key_means_no_checks(env, win, monkeypatch):
    """The placeholder (all-zero) key is not a key: the updater asks nothing until the real one is built in."""
    monkeypatch.setattr(lu, "PUBLIC_KEY", bytes(32))
    monkeypatch.setattr(uc, "FIRST_CHECK_MS", 20)
    monkeypatch.setattr(uc, "CHECK_EVERY_MS", 60)
    publish(env.server)
    up = uc.install(win)
    said = heard(up)
    wait_ms(300)
    up.check_now()
    assert said == [] and env.server.hits == []
    up.check_now(manual=True)
    assert said == ["Updates aren't switched on in this copy yet."]
    assert env.server.hits == [] and not (env.inst / "app.next").exists()
    logged = (env.inst / "updates" / "update.log").read_text(encoding="utf-8")
    assert logged.count("no update key") == 1, "logged once"


def test_auto_off_means_no_timer_checks(env, win, monkeypatch):
    monkeypatch.setattr(uc, "FIRST_CHECK_MS", 20)
    monkeypatch.setattr(uc, "CHECK_EVERY_MS", 60)
    store.settings().setValue("updates/auto", False)
    publish(env.server)
    up = uc.install(win)
    wait_ms(400)
    assert env.server.hits == []
    auto = help_items(win)["Get updates automatically"]
    assert auto.isCheckable() and not auto.isChecked() and auto.isEnabled()
    auto.setChecked(True)  # the user switches it on: checks start by themselves
    assert store.settings().value("updates/auto", type=bool) is True
    assert wait_until(lambda: "/manifest.json" in env.server.hits)
    assert wait_until(lambda: lu.staged_build(env.inst) == NEW and not up.busy)
    auto.setChecked(False)
    count = len(env.server.hits)
    wait_ms(300)
    assert len(env.server.hits) == count


def test_dev_copy_installs_nothing(qapp, monkeypatch, calls):
    monkeypatch.setattr(lu, "install_dir", lambda: None)
    monkeypatch.delenv("POSTTERRA_NO_UPDATES", raising=False)
    monkeypatch.setattr(lu, "hold_running_mutex", lambda: calls.mutex.append(1) or MUTEX)
    monkeypatch.setattr(lu, "carry_over", lambda install: calls.carry.append(install))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    assert w.updater is None and w.update_chip is None
    assert w.findChild(QtWidgets.QToolButton, "updateChip") is None
    assert not hasattr(w, "_app_mutex") and calls.mutex == [] and calls.carry == []
    help_menu = next(a.menu() for a in w.main_menu.actions() if a.menu() is not None and a.text() == "&Help")
    acts = {a.text(): a for a in help_menu.actions()}
    assert acts["Get updates automatically"].isCheckable() and not acts["Get updates automatically"].isEnabled()
    acts["Check for updates"].trigger()
    assert "already uses the newest files" in w.statusBar().currentMessage()

    w._may_close = lambda *a: True
    started = []
    monkeypatch.setattr(uc, "start_detached", lambda exe, *a, cwd=None: started.append((exe, a, cwd)) or True)
    monkeypatch.setattr(uc, "_STARTED", 0.0)  # every file is newer than this run
    monkeypatch.setattr(uc, "_ask_restart", lambda win: False)
    acts["Check for updates"].trigger()
    assert "open it again" in w.statusBar().currentMessage() and not started
    monkeypatch.setattr(uc, "_ask_restart", lambda win: True)
    acts["Check for updates"].trigger()
    assert len(started) == 1 and started[0][1] == ("-m", "postterra_sketchmapper")
    assert (started[0][2] / "postterra_sketchmapper" / "__main__.py").exists()


def test_updates_off_installs_nothing(env, win, monkeypatch):
    """The publisher's check runs the app in an installed layout with POSTTERRA_NO_UPDATES=1."""
    monkeypatch.setenv("POSTTERRA_NO_UPDATES", "1")
    monkeypatch.setattr(uc, "FIRST_CHECK_MS", 20)
    monkeypatch.setattr(uc, "CHECK_EVERY_MS", 60)
    monkeypatch.setattr(uc, "CLEAR_PENDING_MS", 50)
    (env.inst / "app" / "PENDING").write_text("1", encoding="utf-8")
    publish(env.server)
    assert uc.install(win) is None
    win.show()
    wait_ms(400)
    assert (env.inst / "app" / "PENDING").exists()
    assert env.calls.mutex == [] and env.calls.carry == [] and not hasattr(win, "_app_mutex")
    assert env.server.hits == [] and win.findChild(QtWidgets.QToolButton, "updateChip") is None
    acts = help_items(win)
    assert not acts["Get updates automatically"].isEnabled()
    acts["Check for updates"].trigger()
    assert "off" in win.statusBar().currentMessage()
    assert env.server.hits == []


def test_pending_cleared_after_ten_seconds(env, win, monkeypatch):
    assert uc.CLEAR_PENDING_MS == 10_000
    monkeypatch.setattr(uc, "CLEAR_PENDING_MS", 150)
    flag = env.inst / "app" / "PENDING"
    flag.write_text("1", encoding="utf-8")
    nxt = env.inst / "app.next"
    nxt.mkdir()
    (nxt / "READY").write_text(NEW, encoding="utf-8")  # a staged update must stay
    up = uc.install(win)
    assert up is not None
    wait_ms(300)
    assert flag.exists(), "the clock starts when the window shows"
    win.show()
    wait_ms(30)
    assert flag.exists()
    assert wait_until(lambda: not flag.exists(), 3000)
    assert lu.staged_build(env.inst) == NEW


def test_a_failing_carry_over_never_stops_the_start(env, win, monkeypatch):
    def broken(install):
        raise ImportError("no numpy")

    monkeypatch.setattr(lu, "carry_over", broken)
    assert uc.install(win) is not None and win.update_chip is not None


def test_restart_closes_the_window_then_starts_the_app(env, qapp, monkeypatch):
    class Win(QtWidgets.QMainWindow):
        allow = False

        def closeEvent(self, e):
            e.accept() if self.allow else e.ignore()  # the save question: Cancel keeps the window

    w = Win()
    memorymeter.install(w)
    try:
        started = []
        monkeypatch.setattr(uc.subprocess, "Popen", lambda *a, **k: started.append((a, k)))
        (env.inst / "app.next").mkdir()
        (env.inst / "app.next" / "READY").write_text(NEW, encoding="utf-8")
        uc.install(w)
        w.show()
        chip = w.update_chip
        assert not chip.isHidden() and chip.text() == "Update ready · Restart", "a staged update shows at start"
        chip.click()
        assert started == [] and w.isVisible()
        w.allow = True
        chip.click()
        assert not w.isVisible() and len(started) == 1
        (args,), kw = started[0]
        assert args == [str(env.inst / "PostTerra SketchMapper.exe")]
        flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
        assert kw["creationflags"] & flags == flags and kw["close_fds"] is True
    finally:
        w.allow = True
        w.close()
        w.deleteLater()
        QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


# ---------------------------------------------------------------- "You have the latest version", in a box of its own
def boxes(win) -> list:
    return [b for b in win.findChildren(QtWidgets.QMessageBox) if b.isVisible()]


def said_below(win) -> str:
    return win.status_message.text_shown()


@pytest.fixture
def source_copy(win, monkeypatch):
    """The app run from its project folder, none of whose files changed since it was opened."""
    monkeypatch.setattr(lu, "install_dir", lambda: None)
    monkeypatch.delenv("POSTTERRA_NO_UPDATES", raising=False)
    monkeypatch.setattr(uc, "_STARTED", time.time() + 1e6)
    win.show()
    return win


def test_the_source_copy_says_latest_version_in_a_box(source_copy):
    help_items(source_copy)["Check for updates"].trigger()
    (box,) = boxes(source_copy)
    assert box.text() == "You have the latest version"
    assert box.informativeText() == "This copy already uses the newest files of its project folder."
    assert box.icon() == QtWidgets.QMessageBox.Information
    assert [b.text().replace("&", "") for b in box.buttons()] == ["OK"]
    assert said_below(source_copy) == "This copy already uses the newest files of its project folder", "still there"
    box.button(QtWidgets.QMessageBox.Ok).click()
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
    assert source_copy.findChildren(QtWidgets.QMessageBox) == [], "closed, and nothing of it is kept"
    help_items(source_copy)["Check for updates"].trigger()
    assert len(boxes(source_copy)) == 1, "each check answers"


@pytest.mark.parametrize("restart", [False, True])
def test_changed_files_ask_for_a_restart_as_before(source_copy, monkeypatch, restart):
    asked, started = [], []
    monkeypatch.setattr(uc, "_STARTED", 0.0)  # every file is newer than this run
    monkeypatch.setattr(uc, "_ask_restart", lambda win: asked.append(win) or restart)
    monkeypatch.setattr(uc, "start_detached", lambda exe, *a, cwd=None: started.append(a) or True)
    help_items(source_copy)["Check for updates"].trigger()
    assert asked == [source_copy] and boxes(source_copy) == []
    assert started == ([("-m", "postterra_sketchmapper")] if restart else [])


def test_the_installed_app_says_latest_version_in_a_box(env, win):
    (env.inst / "app" / "postterra_sketchmapper" / "BUILD.txt").write_text(build_txt(NEW, NEW_AT), encoding="utf-8")
    publish(env.server)
    win.show()
    up = uc.install(win)
    up.check_now()  # the timer's own check
    assert wait_until(lambda: "/manifest.json.sig" in env.server.hits and not up.busy)
    assert boxes(win) == [] and said_below(win) == "", "a check nobody asked for stays quiet"
    help_items(win)["Check for updates"].trigger()
    assert wait_until(lambda: boxes(win))
    (box,) = boxes(win)
    assert box.text() == "You have the latest version" and box.informativeText() == ""
    assert said_below(win) == "You have the newest version", "still there"
    up.check_now()
    assert wait_until(lambda: not up.busy)
    assert len(boxes(win)) == 1


@pytest.mark.parametrize("case", ["update", "no list", "read only", "no key", "off"])
def test_no_other_answer_opens_the_box(env, win, monkeypatch, case):
    if case != "no list":
        publish(env.server)
    if case == "read only":
        (env.inst / "updates").write_text("a file where the updates folder should be")
    if case == "no key":
        monkeypatch.setattr(lu, "PUBLIC_KEY", bytes(32))
    if case == "off":
        monkeypatch.setenv("POSTTERRA_NO_UPDATES", "1")
    win.show()
    up = uc.install(win)
    help_items(win)["Check for updates"].trigger()
    last = {"update": "An update is ready: restart the app to use it",
            "no list": "Couldn't check for updates right now. Try again later.",
            "read only": "Updates need the per-user install: install the newest setup again.",
            "no key": "Updates aren't switched on in this copy yet.",
            "off": "Updates are turned off for this copy of the app"}[case]
    assert wait_until(lambda: said_below(win) == last), said_below(win)
    assert boxes(win) == [] and (up is None or not up.busy)


def test_an_answer_that_comes_after_closing_opens_no_box(env, win):
    (env.inst / "app" / "postterra_sketchmapper" / "BUILD.txt").write_text(build_txt(NEW, NEW_AT), encoding="utf-8")
    publish(env.server)
    win.show()
    up = uc.install(win)
    up.check_now(manual=True)
    win.close()
    assert wait_until(lambda: not up.busy)
    assert boxes(win) == []
