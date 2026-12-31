"""The installed app updates itself: every minute (and shortly after returning to the foreground) it reads the signed
list of the newest version (liveupdate.base_url() + "manifest.json" and its ".sig"), downloads a newer version into
``<install>\\updates\\``, checks and unpacks it into ``<install>\\app.next\\`` in the background, and shows
"Update ready · Restart" in the status strip beside the memory display. Transient check or download failures retry
shortly (up to MAX_RETRIES times per cycle) so mid-publish GitHub hiccups recover quickly. Restart closes the window
the normal way (with its save question) and starts ``PostTerra SketchMapper.exe``, whose launcher swaps the folders
once this app has gone.

A version that needs a new runtime can't come this way: the chip then offers the new setup instead.

Only the installed app does any of this (liveupdate.install_dir() is not None), and never with POSTTERRA_NO_UPDATES=1
(the publisher's check runs the app in an installed layout with it set), and nothing is fetched while
liveupdate.PUBLIC_KEY is still the all-zero placeholder. Help › Check for updates and Help › Get
updates automatically (settings ``updates/auto``, on unless switched off) work in every copy.

The network calls run in the main thread on Qt's event loop (as ui/mappicker.py's); the checksum and unpacking run in
a worker of a thread pool owned by the QApplication (never the window: a window-owned pool deadlocks when the window
is deleted while a job runs). Automatic checks are quiet on any failure (written to ``updates\\update.log`` only).
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
import urllib.parse
from pathlib import Path

from PySide6 import QtCore, QtGui, QtNetwork, QtWidgets

from .. import liveupdate as lu
from . import store

CHECK_EVERY_MS = 60 * 1000  # a check every minute...
FIRST_CHECK_MS = 5 * 1000  # ...the first one 5 s after the start
RETRY_MS = 15 * 1000  # quick retry on transient check / manifest / download failure (e.g. mid-publish 404)
MAX_RETRIES = 3  # retries per check cycle before waiting for the next scheduled tick
FOREGROUND_COOLDOWN_S = 30.0  # minimum gap before returning to the foreground triggers a fresh check
CLEAR_PENDING_MS = 10 * 1000  # the window has been open this long: the new version started fine
MANIFEST_TIMEOUT_MS = 20 * 1000  # a stalled request (no bytes for this long) gives up
LIST_MAX_BYTES = 64 * 1024  # manifest.json and its .sig are under 1 KB: reading stops past this
ZIP_TIMEOUT_MS = 60 * 1000
MESSAGE_MS = 8000
LOG_BYTES = 64 * 1024
EXE = "PostTerra SketchMapper.exe"
AUTO_KEY, LAST_CHECK_KEY = "updates/auto", "updates/last_check"

CHECKING = "Checking for updates…"
NEWEST = "You have the newest version"
LATEST = "You have the latest version"  # the box's words for it
DOWNLOADING = "Downloading the update…"
READY_SAID = "An update is ready: restart the app to use it"
SETUP_SAID = "This update needs a new setup: click Download at the bottom of the window"
CANT_CHECK = "Couldn't check for updates right now. Try again later."
CANT_DOWNLOAD = "The update couldn't be downloaded. Try again later."
NEED_PER_USER = "Updates need the per-user install: install the newest setup again."
DEV_COPY = "This copy always uses the files of its project folder: there is nothing to download"
DEV_CHECK = "See if the project folder's files have changed since you opened the app"
DEV_NEWEST = "This copy already uses the newest files of its project folder"
DEV_CHANGED = "SketchMapper's files have changed since you opened it."
DEV_ASK = "Restart now to use the new version? You're asked to save your work first."
DEV_LATER = "Close SketchMapper and open it again to use the new version"
UPDATES_OFF = "Updates are turned off for this copy of the app"
NO_KEY = "Updates aren't switched on in this copy yet."
READY_TEXT = "Update ready · Restart"
SETUP_TEXT = "New setup needed · Download"
FINISHING_UPDATE = "Finishing the newer update…"

_E = QtNetwork.QNetworkReply.NetworkError
_POOL: QtCore.QThreadPool | None = None
_STARTED = time.time()  # when this run of the app began


# ---------------------------------------------------------------------------------------------- small helpers
def updates_off() -> bool:
    return bool(os.environ.get("POSTTERRA_NO_UPDATES", "").strip() not in ("", "0"))


def auto_on() -> bool:
    return store.settings().value(AUTO_KEY, True, type=bool)


def can_write(install: Path) -> bool:
    """True when the install folder and its updates\\ folder take new files (a per-user install)."""
    try:
        folder = Path(install) / "updates"
        folder.mkdir(exist_ok=True)
        for where in (Path(install), folder):
            probe = where / f".write-test-{os.getpid()}"
            probe.write_bytes(b"")
            probe.unlink()
        return True
    except OSError:
        return False


def clear_started_flag(install: Path) -> None:
    """Delete app\\PENDING: the launcher stops counting this version's starts (it started fine)."""
    try:
        (Path(install) / "app" / "PENDING").unlink(missing_ok=True)
    except OSError:
        pass


def log(install: Path, text: str) -> None:
    """One line in updates\\update.log (kept short); never raises."""
    try:
        path = Path(install) / "updates" / "update.log"
        path.parent.mkdir(exist_ok=True)
        if path.exists() and path.stat().st_size > LOG_BYTES:
            path.write_text(path.read_text(encoding="utf-8", errors="replace")[-LOG_BYTES // 2:], encoding="utf-8")
        with open(path, "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {text}\n")
    except OSError:
        pass


def start_detached(exe: Path, *args, cwd: Path | None = None) -> bool:
    """Start *exe* on its own (it outlives this app); False when it couldn't be started."""
    flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    try:
        subprocess.Popen([str(exe), *args], cwd=str(cwd or Path(exe).parent), creationflags=flags, close_fds=True,
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return True
    except OSError:
        return False


def open_url(url: str) -> None:
    QtGui.QDesktopServices.openUrl(QtCore.QUrl(url))


def _pool() -> QtCore.QThreadPool:
    """One worker, owned by the QApplication (never by a window)."""
    global _POOL
    if _POOL is None:
        _POOL = QtCore.QThreadPool(QtCore.QCoreApplication.instance())
        _POOL.setMaxThreadCount(1)
    return _POOL


def _ready_staged_build(install: Path) -> str | None:
    """The staged build in app.next\\READY when it differs from the running build, else None."""
    staged = lu.staged_build(install)
    if not staged:
        return None
    current = (lu.current_build(install) or {}).get("build")
    return staged if staged != current else None


def _say(win, text: str) -> None:
    try:
        win.statusBar().showMessage(text, MESSAGE_MS)
    except (AttributeError, RuntimeError):
        pass


def _show_latest(win, more: str = "") -> None:
    """Nothing newer: said in a small box as well, as the line at the bottom of the window is easily missed."""
    if not win.isVisible():  # closed while the check ran
        return
    Box = QtWidgets.QMessageBox
    box = Box(Box.Information, "Check for updates", LATEST, Box.Ok, win)
    box.setInformativeText(more)
    box.setAttribute(QtCore.Qt.WA_DeleteOnClose)
    box.open()  # not waited for


def _answer(win, text: str) -> None:
    """What the updater has to say to the user."""
    _say(win, text)
    if text == NEWEST:  # said only when the user asked (Updater._finish)
        _show_latest(win)


class _Relay(QtCore.QObject):
    done = QtCore.Signal(str)  # "" when staged, else what went wrong


class _StageJob(QtCore.QRunnable):
    """Checks the downloaded zip (size, sha256) and unpacks it into app.next\\ (READY last), off the main thread."""

    def __init__(self, install: Path, zip_path: Path, m: lu.Manifest, relay: _Relay):
        super().__init__()
        self._install, self._zip, self._m, self._relay = install, zip_path, m, relay

    def run(self):
        problem = ""
        try:
            lu.stage(self._install, self._zip, self._m)
        except (lu.UpdateError, OSError) as e:
            problem = str(e) or type(e).__name__
        except Exception as e:  # never lose the answer: the updater would stay busy for good
            problem = f"{type(e).__name__}: {e}"
        try:
            self._zip.unlink(missing_ok=True)  # unpacked (or refused): the zip is not needed any more
        except OSError:
            pass
        self._relay.done.emit(problem)


# ---------------------------------------------------------------------------------------------- the updater
class Updater(QtCore.QObject):
    """Checks for, downloads and gets ready a newer version of the installed app.

    * ``ready(build)``: a newer version is unpacked in app.next\\; a restart takes it.
    * ``setup_needed(url)``: the newest version needs a new runtime: the setup at *url* brings it.
    * ``message(text)``: something to tell the user (manual checks, a folder that can't be written).
    """

    ready = QtCore.Signal(str)
    setup_needed = QtCore.Signal(str)
    message = QtCore.Signal(str)

    def __init__(self, win, install: Path, nam: QtNetwork.QNetworkAccessManager | None = None):
        super().__init__(win)
        self._win = win
        self.install = Path(install)
        self._nam = nam or QtNetwork.QNetworkAccessManager(self)  # each request sets its redirect policy itself
        self._timer = QtCore.QTimer(self, interval=CHECK_EVERY_MS)
        self._timer.timeout.connect(self._auto_check)
        self._first = QtCore.QTimer(self, singleShot=True, interval=FIRST_CHECK_MS)
        self._first.timeout.connect(self._auto_check)
        self._retry = QtCore.QTimer(self, singleShot=True, interval=RETRY_MS)
        self._retry.timeout.connect(self._retry_check)
        self._busy = False
        self._manual = False
        self._auto_enabled = False
        self._read_only = False
        self._said_read_only = False
        self._said_no_key = False
        self._retries = 0
        self._last_check_mono = time.monotonic()
        self._fetched: dict = {}
        self._manifest_replies: list = []
        self._dl = None  # the download under way: {reply, fh, part, whole, m, got, too_big}
        self._relay: _Relay | None = None
        self._started_timer: QtCore.QTimer | None = None
        app = QtCore.QCoreApplication.instance()
        if app is not None and hasattr(app, "applicationStateChanged"):
            app.applicationStateChanged.connect(self._on_app_state)

    # ------------------------------------------------------------------ the timers
    @property
    def busy(self) -> bool:
        return self._busy

    def start(self) -> None:
        """Checks on the timer from now on (when updates/auto is on)."""
        self.set_auto(auto_on(), save=False)

    def set_auto(self, on: bool, save: bool = True) -> None:
        if save:
            store.settings().setValue(AUTO_KEY, bool(on))
        self._auto_enabled = bool(on) and not self._read_only
        if self._auto_enabled:
            self._first.setInterval(FIRST_CHECK_MS)
            self._timer.setInterval(CHECK_EVERY_MS)
            self._first.start()
            self._timer.start()
        else:
            self._first.stop()
            self._timer.stop()
            self._retry.stop()

    def _auto_check(self) -> None:
        if auto_on():
            self.check_now(manual=False)

    def _retry_check(self) -> None:
        if self._auto_enabled and auto_on() and not self._read_only:
            self.check_now(manual=False, _is_retry=True)

    def _on_app_state(self, state) -> None:
        if state != QtCore.Qt.ApplicationActive:
            return
        if not self._auto_enabled or self._read_only or self._busy or not auto_on():
            return
        if not any(lu.PUBLIC_KEY):
            return
        try:
            if self._win.isMinimized():
                return
        except RuntimeError:
            return
        if time.monotonic() - self._last_check_mono < FOREGROUND_COOLDOWN_S:
            return
        self.check_now(manual=False)

    def watch_start(self) -> None:
        """Delete app\\PENDING once the window has been open for CLEAR_PENDING_MS (the clock starts when it shows)."""
        if self._win.isVisible():
            self._window_shown()
        else:
            self._win.installEventFilter(self)

    def eventFilter(self, obj, e):
        if obj is self._win and e.type() == QtCore.QEvent.Show:
            self._win.removeEventFilter(self)
            self._window_shown()
        return False

    def _window_shown(self) -> None:
        if self._started_timer is not None:
            return
        self._started_timer = QtCore.QTimer(self, singleShot=True, interval=CLEAR_PENDING_MS)
        self._started_timer.timeout.connect(lambda: clear_started_flag(self.install))
        self._started_timer.start()

    # ------------------------------------------------------------------ a check
    def check_now(self, manual: bool = False, *, _is_retry: bool = False) -> None:
        if self._busy:
            if manual:
                self._manual = True
                self.message.emit(DOWNLOADING if self._dl is not None or self._relay is not None else CHECKING)
            return
        if not any(lu.PUBLIC_KEY):  # the all-zero placeholder: no list could be trusted, so none is fetched
            self.set_auto(False, save=False)
            if not self._said_no_key:
                self._said_no_key = True
                log(self.install, "no update key in this copy: updates are not switched on")
            if manual:
                self.message.emit(NO_KEY)
            return
        if self._read_only or not can_write(self.install):
            self._read_only = True
            self.set_auto(False, save=False)  # no more checks this run
            if manual or not self._said_read_only:
                self._said_read_only = True
                self.message.emit(NEED_PER_USER)
            return
        if not _is_retry:
            self._retries = 0
        self._retry.stop()
        self._last_check_mono = time.monotonic()
        self._busy, self._manual = True, manual
        if manual:
            self.message.emit(CHECKING)
        try:
            store.settings().setValue(LAST_CHECK_KEY, time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        except Exception:
            pass
        self._fetched = {}
        self._manifest_replies = []
        base = lu.base_url()
        for name in ("manifest.json", "manifest.json.sig"):
            self._get(base + name, name)

    def _request(self, url: str, timeout_ms: int) -> QtNetwork.QNetworkRequest:
        req = QtNetwork.QNetworkRequest(QtCore.QUrl(url))
        # GitHub's release downloads move to another https host: follow, but never from https to http
        req.setAttribute(QtNetwork.QNetworkRequest.RedirectPolicyAttribute,
                         QtNetwork.QNetworkRequest.NoLessSafeRedirectPolicy)
        req.setAttribute(QtNetwork.QNetworkRequest.CacheLoadControlAttribute, QtNetwork.QNetworkRequest.AlwaysNetwork)
        req.setAttribute(QtNetwork.QNetworkRequest.CacheSaveControlAttribute, False)
        req.setRawHeader(b"User-Agent", b"PostTerra-SketchMapper-Updater")
        req.setRawHeader(b"Cache-Control", b"no-cache, no-store, max-age=0")
        req.setRawHeader(b"Pragma", b"no-cache")
        req.setTransferTimeout(timeout_ms)  # given up when no bytes come for this long
        return req

    def _get(self, url: str, name: str) -> None:
        reply = self._nam.get(self._request(url, MANIFEST_TIMEOUT_MS))
        self._manifest_replies.append(reply)
        reply.downloadProgress.connect(lambda got, total: self._limit(reply, got, total))
        reply.finished.connect(lambda: self._got(reply, name))

    @staticmethod
    def _limit(reply, got: int, total: int) -> None:
        """The list and its signature are small: past LIST_MAX_BYTES it is not them, so reading stops there."""
        if got > LIST_MAX_BYTES or total > LIST_MAX_BYTES:
            try:
                if not reply.property("tooBig"):
                    reply.setProperty("tooBig", True)
                    reply.abort()
            except RuntimeError:  # gone meanwhile
                pass

    def _got(self, reply, name: str) -> None:
        if reply in self._manifest_replies:
            self._manifest_replies.remove(reply)
        if not self._busy:
            try:
                reply.deleteLater()
            except RuntimeError:
                pass
            return
        try:
            too_big = bool(reply.property("tooBig"))
            ok = not too_big and reply.error() == _E.NoError
            data = bytes(reply.readAll().data()) if ok else None
            if data is not None and len(data) > LIST_MAX_BYTES:
                data, too_big = None, True
            if too_big:
                log(self.install, f"{name}: bigger than {LIST_MAX_BYTES // 1024} KB, so not an update list: not read")
            elif not ok:
                log(self.install, f"{name}: {reply.errorString()}")
            reply.deleteLater()
        except RuntimeError:  # closed meanwhile
            return
        self._fetched[name] = data
        if len(self._fetched) < 2:
            return
        data, sig = self._fetched.get("manifest.json"), self._fetched.get("manifest.json.sig")
        self._fetched = {}
        if data is None or sig is None:
            self._finish(CANT_CHECK, retry=True)
            return
        try:
            m = lu.parse_manifest(data, sig)
        except lu.UpdateError as e:  # also a list caught half way through publishing: retry shortly
            log(self.install, f"manifest refused: {e}")
            self._finish(CANT_CHECK, retry=True)
            return
        self._consider(m)

    def _consider(self, m: lu.Manifest) -> None:
        if m.build in lu.bad_builds(self.install):
            self._finish(NEWEST)
            return
        current = lu.current_build(self.install) or {}
        if m.build == current.get("build") or not lu.newer(m, current.get("built_at")):
            self._finish(NEWEST)
            return
        if m.runtime_id != lu.runtime_id(self.install):
            name = (m.setup or {}).get("file")
            if isinstance(name, str) and name and not any(c in name for c in "/\\") and not name.startswith("."):
                self.setup_needed.emit(lu.base_url() + urllib.parse.quote(name))
                self._finish(SETUP_SAID)
            else:  # no setup for it yet: nothing to take
                self._finish(NEWEST)
            return
        if lu.staged_build(self.install) == m.build:
            self.ready.emit(m.build)
            self._finish(READY_SAID)
            return
        self._download(m)

    # ------------------------------------------------------------------ the download
    def _download(self, m: lu.Manifest) -> None:
        folder = self.install / "updates"
        part, whole = folder / (m.zip + ".part"), folder / m.zip
        try:
            folder.mkdir(parents=True, exist_ok=True)
            for p in (part, whole):
                p.unlink(missing_ok=True)
            fh = open(part, "wb")
        except OSError as e:
            log(self.install, f"download not started: {e}")
            self._finish(CANT_DOWNLOAD, retry=True)
            return
        if self._manual:
            self.message.emit(DOWNLOADING)
        reply = self._nam.get(self._request(lu.base_url() + m.zip, ZIP_TIMEOUT_MS))
        self._dl = {"reply": reply, "fh": fh, "part": part, "whole": whole, "m": m, "got": 0, "too_big": False}
        reply.readyRead.connect(self._read_zip)
        reply.finished.connect(self._zip_done)

    def _read_zip(self) -> None:
        dl = self._dl
        if dl is None or dl["too_big"]:
            return
        try:
            chunk = bytes(dl["reply"].readAll().data())
        except RuntimeError:
            return
        dl["got"] += len(chunk)
        if dl["got"] > dl["m"].size:  # more than the list says: not the update
            dl["too_big"] = True
            dl["reply"].abort()
            return
        try:
            dl["fh"].write(chunk)
        except OSError as e:
            log(self.install, f"download not saved: {e}")
            dl["too_big"] = True  # stop: the rest can't be kept either
            dl["reply"].abort()

    def _zip_done(self) -> None:
        dl, self._dl = self._dl, None
        if dl is None:
            return
        reply = dl["reply"]
        try:
            err, why = reply.error(), reply.errorString()
            if not dl["too_big"] and err == _E.NoError:
                rest = bytes(reply.readAll().data())
                dl["got"] += len(rest)
                if dl["got"] > dl["m"].size:
                    dl["too_big"] = True
                else:
                    dl["fh"].write(rest)
            reply.deleteLater()
        except (RuntimeError, OSError) as e:
            err, why = _E.UnknownNetworkError, str(e)
        try:
            dl["fh"].close()
        except OSError:
            pass
        m = dl["m"]
        if dl["too_big"] or err != _E.NoError or dl["got"] != m.size:
            log(self.install, f"download of {m.zip} failed: "
                              f"{'too big' if dl['too_big'] else why or 'cut short'} ({dl['got']} of {m.size} bytes)")
            self._drop(dl["part"])
            self._finish(CANT_DOWNLOAD, retry=True)
            return
        try:
            os.replace(dl["part"], dl["whole"])
        except OSError as e:
            log(self.install, f"download not kept: {e}")
            self._drop(dl["part"])
            self._finish(CANT_DOWNLOAD, retry=True)
            return
        self._relay = _Relay()
        self._relay.done.connect(self._staged)
        _pool().start(_StageJob(self.install, dl["whole"], m, self._relay))

    @staticmethod
    def _drop(path: Path) -> None:
        try:
            Path(path).unlink(missing_ok=True)
        except OSError:
            pass

    def _staged(self, problem: str) -> None:
        self._relay = None
        if problem:
            log(self.install, f"update not unpacked: {problem}")
            self._finish(CANT_DOWNLOAD, retry=True)
            return
        build = lu.staged_build(self.install)
        log(self.install, f"update {build} ready")
        if build:
            self.ready.emit(build)
        self._finish(READY_SAID)

    def _finish(self, said: str, *, retry: bool = False) -> None:
        """The check is over; a manual check tells the user how it went. Re-asserts any already-staged update and
        schedules a short retry on transient failures."""
        manual, self._busy, self._manual = self._manual, False, False
        if said not in (READY_SAID, SETUP_SAID):
            staged = _ready_staged_build(self.install)
            if staged:
                self.ready.emit(staged)
        if retry and self._auto_enabled and not self._read_only and auto_on() and self._retries < MAX_RETRIES:
            self._retries += 1
            self._retry.setInterval(RETRY_MS)
            self._retry.start()
            log(self.install, f"will retry update check in {max(1, RETRY_MS // 1000)}s ({self._retries}/{MAX_RETRIES})")
        elif not retry:
            self._retries = 0
            self._retry.stop()
        if manual and said:
            self.message.emit(said)

    def stop(self) -> None:
        """The app is closing: stop the timers and any download (its part file goes)."""
        self.set_auto(False, save=False)
        self._busy, self._manual = False, False
        self._fetched = {}
        app = QtCore.QCoreApplication.instance()
        if app is not None and hasattr(app, "applicationStateChanged"):
            try:
                app.applicationStateChanged.disconnect(self._on_app_state)
            except (RuntimeError, TypeError):
                pass
        for reply in list(self._manifest_replies):
            try:
                reply.abort()
            except RuntimeError:
                pass
        self._manifest_replies.clear()
        dl, self._dl = self._dl, None
        if dl is not None:
            try:
                dl["reply"].abort()
            except RuntimeError:
                pass
            try:
                dl["fh"].close()
            except OSError:
                pass
            self._drop(dl["part"])


# ---------------------------------------------------------------------------------------------- the chip
class UpdateChip(QtWidgets.QToolButton):
    """"Update ready · Restart" or "New setup needed · Download" in the status strip; hidden until then."""

    def __init__(self, win, updater: Updater, parent=None):
        super().__init__(parent)
        self.setObjectName("updateChip")
        self.setAutoRaise(True)
        self.setToolButtonStyle(QtCore.Qt.ToolButtonTextOnly)
        self.setSizePolicy(QtWidgets.QSizePolicy.Fixed, QtWidgets.QSizePolicy.Preferred)
        self.setCursor(QtCore.Qt.PointingHandCursor)
        self.setFocusPolicy(QtCore.Qt.NoFocus)
        self._win, self._updater = win, updater
        self.mode, self.url, self.build = "", "", ""
        self._styling = False
        self.apply_theme()
        self.hide()
        updater.ready.connect(self.show_ready)
        updater.setup_needed.connect(self.show_setup)
        self.clicked.connect(self._clicked)

    def _theme_name(self, theme_name: str | None = None) -> str:
        if theme_name in ("light", "dark", "contrast"):
            return theme_name
        app = QtWidgets.QApplication.instance()
        if app is not None:
            prop = app.property("ptTheme")
            if prop in ("light", "dark", "contrast"):
                return prop
        win_theme = getattr(self._win, "theme_name", None)
        if win_theme in ("light", "dark", "contrast"):
            return win_theme
        return "dark" if self.palette().color(QtGui.QPalette.Window).lightness() < 128 else "light"

    def apply_theme(self, theme_name: str | None = None) -> None:
        """Apply high-contrast theme-aware pill styling for Light, Dark and High Contrast status bars."""
        if self._styling:
            return
        name = self._theme_name(theme_name)
        if name == "contrast":
            qss = (
                "QToolButton#updateChip { font-weight: 700; color: #ffd400; background: #221c00; "
                "border: 2px solid #ffd400; border-radius: 9px; padding: 1px 9px; }"
                "QToolButton#updateChip:hover { background: #ffd400; color: #000000; border-color: #ffd400; }"
                "QToolButton#updateChip:pressed { background: #ffe14d; color: #000000; border-color: #ffe14d; }"
            )
        elif name == "dark":
            qss = (
                "QToolButton#updateChip { font-weight: 600; color: #8EC5FF; background: rgba(55, 138, 221, 56); "
                "border: 1px solid rgba(120, 184, 248, 128); border-radius: 9px; padding: 1px 9px; }"
                "QToolButton#updateChip:hover { background: rgba(55, 138, 221, 92); color: #B8DBFF; "
                "border-color: #74B9FF; }"
                "QToolButton#updateChip:pressed { background: #378ADD; color: #ffffff; border-color: #378ADD; }"
            )
        else:
            qss = (
                "QToolButton#updateChip { font-weight: 600; color: #0C447C; background: rgba(24, 95, 165, 30); "
                "border: 1px solid rgba(24, 95, 165, 96); border-radius: 9px; padding: 1px 9px; }"
                "QToolButton#updateChip:hover { background: rgba(24, 95, 165, 54); color: #08325E; "
                "border-color: #185FA5; }"
                "QToolButton#updateChip:pressed { background: #185FA5; color: #ffffff; border-color: #185FA5; }"
            )
        self._styling = True
        try:
            if self.styleSheet() != qss:
                self.setStyleSheet(qss)
        finally:
            self._styling = False

    def changeEvent(self, event) -> None:
        super().changeEvent(event)
        if event is not None and event.type() in (QtCore.QEvent.PaletteChange, QtCore.QEvent.StyleChange):
            self.apply_theme()

    def _present(self) -> None:
        self.apply_theme()
        self.ensurePolished()
        self.updateGeometry()
        self.adjustSize()
        self.show()
        self.raise_()
        parent = self.parentWidget()
        if parent is not None and parent.layout() is not None:
            parent.layout().activate()

    def show_ready(self, build: str) -> None:
        self.mode, self.url, self.build = "restart", "", build
        self.setText(READY_TEXT)
        self.setToolTip(f"A new version is ready ({build}).\nRestart the app to use it: your work is kept, "
                        "you're asked to save first.")
        self._present()

    def show_setup(self, url: str) -> None:
        self.mode, self.url, self.build = "setup", url, ""
        self.setText(SETUP_TEXT)
        self.setToolTip("The newest version needs a new setup.\nClick to download it, then run it to update the app.")
        self._present()

    def _clicked(self) -> None:
        if self.mode == "setup" and self.url:
            open_url(self.url)
        elif self.mode == "restart":
            if lu.staged_build(self._updater.install) is None:
                if self._updater.busy:  # a newer update is mid-unpacking and temporarily cleared READY
                    _say(self._win, FINISHING_UPDATE)
                    return
                self.hide()
                return
            restart(self._win, self._updater.install)


def restart(win, install: Path) -> bool:
    """Close the window the normal way (the save question may keep it open), then start the app again: its launcher
    waits for this one to go, then swaps in the new version."""
    if not win.close():
        return False
    updater = getattr(win, "updater", None)
    if updater is not None:
        updater.stop()
    if start_detached(Path(install) / EXE):
        return True
    log(install, f"restart: {EXE} could not be started")
    return False


# ---------------------------------------------------------------------------------------------- wiring
def install(win) -> Updater | None:
    """The updater and its chip for the installed app; None (and nothing done) in the development copy or with
    POSTTERRA_NO_UPDATES=1."""
    win.updater, win.update_chip = None, None
    if updates_off():
        return None
    folder = lu.install_dir()
    if folder is None:
        return None
    win._app_mutex = lu.hold_running_mutex()  # the launcher swaps only once this has gone (the app closed)
    try:
        lu.carry_over(folder)
    except Exception as e:  # never stop the app starting
        log(folder, f"carry over failed: {type(e).__name__}: {e}")
    updater = Updater(win, folder)
    meter = getattr(win, "memory_meter", None)  # ui/memorymeter.py's strip: the meter, then the messages
    strip = meter.parentWidget() if meter is not None else None
    chip = UpdateChip(win, updater, strip)
    if strip is not None and strip.layout() is not None:
        strip.layout().insertWidget(1, chip)  # beside the memory display, before the messages
    else:
        win.statusBar().addPermanentWidget(chip)
    updater.message.connect(lambda text: _answer(win, text))
    app = QtCore.QCoreApplication.instance()
    if app is not None:
        app.aboutToQuit.connect(updater.stop)
    win.updater, win.update_chip = updater, chip
    staged = _ready_staged_build(folder)
    if staged:
        chip.show_ready(staged)  # got ready in an earlier run, not swapped in yet
    updater.watch_start()
    updater.start()
    return updater


def source_changed() -> bool:
    """The development copy: its Python files are newer than this run of the app."""
    for f in Path(lu.__file__).resolve().parent.rglob("*.py"):
        try:
            if f.stat().st_mtime > _STARTED:
                return True
        except OSError:
            pass
    return False


def _ask_restart(win) -> bool:
    Box = QtWidgets.QMessageBox
    box = Box(Box.Question, "Check for updates", DEV_CHANGED, parent=win)
    box.setInformativeText(DEV_ASK)
    now = box.addButton("Restart now", Box.AcceptRole)
    box.addButton("Later", Box.RejectRole)
    box.setDefaultButton(now)
    box.exec()
    return box.clickedButton() is now


def check_source_copy(win) -> None:
    """Help › Check for updates in the development copy: new files in the project folder need a restart."""
    if not source_changed():
        _say(win, DEV_NEWEST)
        _show_latest(win, f"{DEV_NEWEST}.")
    elif not _ask_restart(win):
        _say(win, DEV_LATER)
    elif win.close():
        start_detached(Path(sys.executable), "-m", "postterra_sketchmapper",
                       cwd=Path(lu.__file__).resolve().parent.parent)


def check_for_updates(win) -> None:
    """Help › Check for updates."""
    if updates_off():
        _say(win, UPDATES_OFF)
        return
    updater = getattr(win, "updater", None)
    if updater is None:
        if lu.install_dir() is None:
            check_source_copy(win)
        else:
            _say(win, CANT_CHECK)
        return
    updater.check_now(manual=True)


def set_auto(win, on: bool) -> None:
    """Help › Get updates automatically."""
    updater = getattr(win, "updater", None)
    if updater is not None:
        updater.set_auto(on)
    else:
        store.settings().setValue(AUTO_KEY, bool(on))


def add_help_items(win, menu: QtWidgets.QMenu) -> None:
    """Check for updates, and the Get updates automatically switch, at the end of *menu* so far."""
    off = updates_off()
    dev = lu.install_dir() is None
    check = menu.addAction("Check for updates", lambda: check_for_updates(win))
    auto = QtGui.QAction("Get updates automatically", win, checkable=True, checked=auto_on())
    if off or dev:
        why = UPDATES_OFF if off else DEV_COPY
        check.setToolTip(UPDATES_OFF if off else DEV_CHECK)
        auto.setToolTip(why)
        auto.setEnabled(False)
    else:
        check.setToolTip("See if a newer version of the app is ready to download")
        auto.setToolTip("Look for a newer version every few minutes and get it ready in the background")
    auto.toggled.connect(lambda on: set_auto(win, on))
    menu.addAction(auto)
