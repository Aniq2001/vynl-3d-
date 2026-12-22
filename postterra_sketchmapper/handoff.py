"""Handing files to the PostTerra that is already open, instead of starting a second copy.

A model downloaded from SketchUp's 3D Warehouse (or anywhere) and dropped on PostTerra's icon starts
``python -m postterra_sketchmapper <file>``. Before the start card or the 3D engine loads, __main__.py calls
hand_over: if a PostTerra is open for this Windows user and profile, the file paths go to it over a local socket
(a named pipe on Windows) and this start ends at once; the open window comes to the front and puts a model on the
mouse (MainWindow.take_handed_over). With nobody listening, the start goes on as usual.

The socket's name is a hash of the user name and POSTTERRA_HOME (server_name): the user name never shows, and tests
or the self-test (their own POSTTERRA_HOME) never reach the PostTerra the user has open. Only this user can connect
(UserAccessOption), and the listener takes nothing but a JSON list of paths that exist: one line, at most
MAX_MESSAGE bytes and MAX_PATHS paths; anything else is dropped without an answer.

Only the standard library, QtCore and QtNetwork are imported here (never QtWidgets, pyvista or the app), so a
second start hands over in about a tenth of a second."""
from __future__ import annotations

import getpass
import hashlib
import json
import os
import sys
import time

from PySide6 import QtCore, QtNetwork


def _lean_imports() -> None:
    """PySide6 looks through the source text of every module imported after it for the word PySide6, and Python keeps
    all that text (60 MB for this app). Here it looks in the same way without keeping it."""
    try:
        import shibokensupport.feature as feature

        if not callable(getattr(feature, "_mod_uses_pyside", None)):
            return

        def uses_pyside(module) -> bool:
            name = getattr(module, "__file__", None)
            if not name or not name.endswith((".py", ".pyw")):
                return False
            try:
                with open(name, "rb") as f:
                    return b"PySide6" in f.read()
            except OSError:
                return False

        feature._mod_uses_pyside = uses_pyside
    except Exception:  # noqa: BLE001 - another PySide6: as it does it
        pass


_lean_imports()

MAX_MESSAGE = 64 * 1024  # bytes: the longest message the listener reads
MAX_PATHS = 32  # paths in one message
CONNECT_MS = 500  # how long a second start waits for an open PostTerra to pick up
REPLY_MS = 20000  # once it picked up: an open PostTerra busy for a while (a big file, its own start) answers late
PROBE_MS = 200  # Listener.start: how long it checks whether another copy already listens


def server_name(home: str | None = None) -> str:
    """The local socket's name for this Windows user and *home* (default: POSTTERRA_HOME, "" for the real profile)."""
    try:
        user = getpass.getuser()
    except Exception:  # noqa: BLE001 - no user name to be had: still one name per profile
        user = ""
    if home is None:
        home = os.environ.get("POSTTERRA_HOME", "")
    return "postterra-" + hashlib.sha256(f"{user}\n{home}".encode("utf-8")).hexdigest()[:16]


def file_args(argv: list[str], cwd: str | None = None) -> list[str]:
    """The files and folders named on a start's command line (absolute, existing); [] for the self-test."""
    if "--selftest" in argv:
        return []
    base = cwd or os.getcwd()
    out = []
    for a in argv[1:]:
        if a.startswith("-"):
            continue
        p = os.path.abspath(os.path.join(base, a))
        if os.path.exists(p):
            out.append(p)
    return out


def allow_foreground() -> None:
    """Let the open PostTerra come to the front: Windows lets only the program the user just started do that, so this
    start hands its right on (ASFW_ANY) before it sends the files. Elsewhere, and on any failure, nothing."""
    if sys.platform != "win32":
        return
    try:
        import ctypes

        ctypes.windll.user32.AllowSetForegroundWindow(-1)
    except Exception:  # noqa: BLE001 - only the window coming forward is lost
        pass


def send(paths: list[str], name: str, wait_ms: int = REPLY_MS) -> bool:
    """Hand *paths* to the PostTerra listening on *name*. True only when it answered that it took them."""
    s = QtNetwork.QLocalSocket()
    s.connectToServer(name)
    if not s.waitForConnected(CONNECT_MS):
        return False
    allow_foreground()
    s.write((json.dumps([str(p) for p in paths]) + "\n").encode("utf-8"))
    s.flush()
    reply = b""
    end = time.monotonic() + wait_ms / 1000.0
    while b"\n" not in reply:
        left = int((end - time.monotonic()) * 1000)
        reply += bytes(s.readAll())
        if b"\n" in reply or left <= 0 or not s.waitForReadyRead(left):
            reply += bytes(s.readAll())
            break
    s.abort()
    return reply.split(b"\n", 1)[0].strip() == b"ok"


def hand_over(argv: list[str]) -> bool:
    """__main__.py's first step: True when the files on *argv* went to an open PostTerra (this start can end)."""
    paths = file_args(argv)
    return bool(paths) and send(paths, server_name())


def _paths(line: bytes) -> list[str] | None:
    try:
        got = json.loads(line.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return None
    if not isinstance(got, list) or len(got) > MAX_PATHS or not all(isinstance(p, str) for p in got):
        return None
    return got


def _answers(name: str) -> bool:
    s = QtNetwork.QLocalSocket()
    s.connectToServer(name)
    ok = s.waitForConnected(PROBE_MS)
    s.abort()
    return ok


class Listener(QtCore.QObject):
    """The open PostTerra's end: calls *on_paths* (a list of existing paths) for each message it takes, just after
    answering, so the second start can end before the window gets busy."""

    def __init__(self, name: str, on_paths, parent=None):
        super().__init__(parent)
        self.name = name
        self._on_paths = on_paths
        self._server = None

    def start(self) -> bool:
        """Listen. False when another copy already listens on the name (two starts at once), or it can't listen."""
        if self._server is not None:
            return self._server.isListening()
        if _answers(self.name):
            return False
        srv = QtNetwork.QLocalServer(self)
        srv.setSocketOptions(QtNetwork.QLocalServer.SocketOption.UserAccessOption)
        if not srv.listen(self.name):
            QtNetwork.QLocalServer.removeServer(self.name)  # left behind by a copy that crashed (not on Windows)
            if not srv.listen(self.name):
                srv.deleteLater()
                return False
        srv.newConnection.connect(self._take)
        self._server = srv
        return True

    def close(self) -> None:
        if self._server is not None:
            self._server.close()
            self._server.deleteLater()
            self._server = None

    def _take(self) -> None:
        while self._server is not None and self._server.hasPendingConnections():
            s = self._server.nextPendingConnection()
            buf = bytearray()
            s.readyRead.connect(lambda s=s, buf=buf: self._read(s, buf))
            s.disconnected.connect(s.deleteLater)
            if s.bytesAvailable():
                self._read(s, buf)

    def _read(self, s, buf: bytearray) -> None:
        buf += bytes(s.readAll())
        nl = buf.find(b"\n")
        if nl < 0 or nl > MAX_MESSAGE:
            if nl > MAX_MESSAGE or len(buf) > MAX_MESSAGE:
                buf.clear()
                s.abort()
            return
        paths = _paths(bytes(buf[:nl]))
        buf.clear()
        if paths is None:
            s.disconnectFromServer()
            return
        kept = [p for p in paths if os.path.exists(p)]
        s.write(b"ok\n" if kept else b"no\n")
        s.flush()
        s.disconnectFromServer()
        if kept:
            QtCore.QTimer.singleShot(0, lambda: self._on_paths(kept))
