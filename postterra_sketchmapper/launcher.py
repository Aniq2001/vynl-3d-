"""PostTerra SketchMapper launcher: a page in your web browser for starting the app.

Double-click "PostTerra SketchMapper Launcher.bat" (or run ``python -m postterra_sketchmapper.launcher``). The browser opens a page
where you can start PostTerra SketchMapper, reopen recent files, try the demo data, run the checks (setup, window
self-test, unit tests), open the tester checklist and see the GitHub sync state.

A web page can't start programs by itself, so this small helper does it for the page:
  * it listens on 127.0.0.1 only, so other computers can't reach it;
  * it only does the fixed jobs below and never runs commands sent by the page;
  * every request must carry the secret token the page was opened with, and come from its own page
    (the Host and Origin headers are checked, so other websites can't use it);
  * it stops when the page is closed, or after 10 minutes without the page.
It uses only the standard library, so it still works when parts of the app are missing.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
import secrets
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import webbrowser
from dataclasses import asdict, dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.util import find_spec
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
from urllib.request import ProxyHandler, Request, build_opener

from .qt_env import configure_qt_env

PKG = Path(__file__).resolve().parent
REPO = PKG.parent
PAGE = PKG / "launcher.html"
CHECKLIST = REPO / "docs" / "prototype-test.html"
ONLINE_CHECKLIST = "https://claude.ai/artifact/NJvuL1FT352gPXwe6w3AZ4"
DEFAULT_PORT = 47830  # a fixed port keeps the checklist's saved answers (browser storage is per address)
IDLE_EXIT_S = 10 * 60
BYE_GRACE_S = 10
WINDOW_WAIT_S = 120
WORK_DIR = Path(tempfile.gettempdir()) / "postterra-launcher"
STATE_FILE = WORK_DIR / "launcher.json"
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)  # no console windows popping up

# what the app needs (import name, pip name); "Install missing parts" runs pip on requirements.txt
REQUIRED = [("numpy", "numpy"), ("scipy", "scipy"), ("shapely", "shapely"), ("contourpy", "contourpy"),
            ("trimesh", "trimesh"), ("laspy", "laspy"), ("lazrs", "lazrs"), ("PIL", "pillow"),
            ("vtk", "vtk"), ("pyvista", "pyvista"), ("pyvistaqt", "pyvistaqt"), ("PySide6", "PySide6"),
            ("pyproj", "pyproj"), ("pyogrio", "pyogrio"),  # map formats (KMZ, GDB, SLPK)
            ("ezdxf", "ezdxf")]  # AutoCAD drawings (DXF import)

KINDS = {".las": "LAS point cloud", ".laz": "LAZ point cloud", ".bin": "BIN scan", ".xyz": "XYZ points",
         ".pts": "PTS points", ".ply": "PLY model", ".obj": "OBJ model", ".stl": "STL model", ".glb": "glTF model",
         ".gltf": "glTF model", ".off": "OFF model", ".3mf": "3MF model", ".dae": "Collada model",
         ".fbx": "FBX model", ".3ds": "3DS model", ".usdz": "USDZ model", ".usda": "USD model",
         ".ifc": "IFC building model", ".skp": "SketchUp model", ".dxf": "AutoCAD drawing", ".ptsm": "Project", ".vynl": "Project (older)"}

DEMOS = {  # kind: (file the demo writers make, title, what it is)
    "las": ("demo.las", "LiDAR scan", "Classified points with trees: open it, then Find outlines"),
    "bin": ("demo_kitti.bin", "Raw scan", "Plain points with no classes, like a KITTI .bin"),
    "obj": ("sample_buildings.obj", "Sample buildings", "A small block of buildings as an OBJ model, ready to edit"),
}

TASKS = {  # name: (what the page calls it, time limit in seconds)
    "selftest": ("Window self-test", 15 * 60),
    "tests": ("Unit tests", 15 * 60),
    "install": ("Install missing parts", 30 * 60),
}


# ---------------------------------------------------------------------------------------------- helpers
def console_python() -> str:
    """python.exe (with a console) for jobs whose output we read."""
    exe = Path(sys.executable)
    alt = exe.with_name("python.exe")
    return str(alt) if exe.name.lower() == "pythonw.exe" and alt.exists() else str(exe)


def gui_python() -> str:
    """pythonw.exe on Windows, so the app opens without a black console window."""
    exe = Path(sys.executable)
    alt = exe.with_name("pythonw.exe")
    return str(alt) if os.name == "nt" and exe.name.lower() == "python.exe" and alt.exists() else str(exe)


def tail(path: Path, n: int = 30) -> list:
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 64 * 1024))
            text = f.read().decode("utf-8", "replace")
    except OSError:
        return []
    return [line.rstrip() for line in text.splitlines() if line.strip()][-n:]


def check_setup() -> dict:
    missing = [pip for mod, pip in REQUIRED if find_spec(mod) is None]
    v = sys.version_info
    rust = any(PKG.glob("_core*.pyd")) or any(PKG.glob("_core*.so"))  # tools/build_rust.py made it
    return {"ok": not missing, "missing": missing, "count": len(REQUIRED), "python": f"{v.major}.{v.minor}.{v.micro}",
            "rust": bool(rust)}


def _store():
    """The app's settings store (recent files, theme), or None when PySide6 isn't installed."""
    if find_spec("PySide6") is None:
        return None
    try:
        from .ui import store
        return store
    except Exception:
        return None


def recent_files() -> list:
    store = _store()
    try:
        return store.recent_files() if store else []
    except Exception:
        return []


def app_theme() -> str | None:
    store = _store()
    try:
        return store.theme() if store else None
    except Exception:
        return None


def file_info(path: str) -> dict:
    p = Path(path)
    info = {"path": str(p), "name": p.name, "folder": str(p.parent), "kind": KINDS.get(p.suffix.lower(), "File"),
            "exists": p.is_file(), "size": None, "modified": None}
    if info["exists"]:
        st = p.stat()
        info["size"], info["modified"] = st.st_size, st.st_mtime
    return info


def github_web_url(remote: str) -> str | None:
    """https://github.com/owner/repo for a GitHub remote, without any user name or token in it."""
    m = re.fullmatch(r"(?:https://(?:[^@/]+@)?github\.com/|git@github\.com:)([\w.-]+)/([\w.-]+?)(?:\.git)?/?",
                     remote.strip())
    return f"https://github.com/{m.group(1)}/{m.group(2)}" if m else None


def _git(repo: Path, *args) -> str | None:
    try:
        r = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, timeout=15,
                           creationflags=NO_WINDOW, encoding="utf-8", errors="replace")
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def git_info(repo: Path) -> dict | None:
    head = _git(repo, "log", "-1", "--format=%h%x09%ct%x09%an%x09%s")
    if not head:
        return None
    short, when, author, subject = (head.split("\t", 3) + ["", "", ""])[:4]
    status = _git(repo, "status", "--porcelain") or ""
    ahead = _git(repo, "rev-list", "--count", "@{u}..HEAD")
    remotes = []
    for name in (_git(repo, "remote") or "").split():
        url = github_web_url(_git(repo, "remote", "get-url", name) or "")
        if url:
            remotes.append({"name": name, "url": url})
    return {"commit": short, "time": int(when or 0), "author": author, "subject": subject,
            "changed": len([line for line in status.splitlines() if line.strip()]),
            "ahead": int(ahead) if ahead and ahead.isdigit() else 0, "remotes": remotes}


_LOG_LINE = re.compile(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\s+(.*)")


def sync_info(repo: Path) -> dict:
    """What tools/autosync.py last did, from .git/autosync.log and GITHUB-SYNC-PAUSED.txt."""
    log, note = repo / ".git" / "autosync.log", repo / "GITHUB-SYNC-PAUSED.txt"
    last_ok = last_error = None
    for line in tail(log, 200):
        m = _LOG_LINE.match(line)
        if not m:
            continue
        entry = {"time": m.group(1), "message": m.group(2)}
        if entry["message"].startswith(("error", "paused")) or "not updated" in entry["message"]:
            last_error = entry
        else:
            last_ok = entry
    text = None
    if note.exists():
        try:
            text = note.read_text(encoding="utf-8", errors="replace")[:1500]
        except OSError:
            text = ""
    return {"enabled": log.exists(), "paused": note.exists(), "note": text, "last_ok": last_ok, "last_error": last_error}


def pytest_summary(lines: list) -> str:
    for line in reversed(lines):
        s = line.strip("= ").strip()
        if re.search(r"\d+ (passed|failed|error)", s):
            return s
    return ""


# ---------------------------------------------------------------------------------------------- windows
if os.name == "nt":
    import ctypes
    from ctypes import wintypes

    _user32 = ctypes.WinDLL("user32", use_last_error=True)
    _kernel32 = ctypes.WinDLL("kernel32")
    _ENUM = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    _user32.EnumWindows.argtypes = [_ENUM, wintypes.LPARAM]
    _user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    _user32.GetWindowThreadProcessId.restype = wintypes.DWORD
    _user32.IsWindowVisible.argtypes = [wintypes.HWND]
    _user32.GetWindow.argtypes = [wintypes.HWND, wintypes.UINT]
    _user32.GetWindow.restype = wintypes.HWND
    _user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
    _user32.GetForegroundWindow.restype = wintypes.HWND
    _user32.SetForegroundWindow.argtypes = [wintypes.HWND]
    _user32.BringWindowToTop.argtypes = [wintypes.HWND]
    _user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
    _user32.IsIconic.argtypes = [wintypes.HWND]
    _user32.AttachThreadInput.argtypes = [wintypes.DWORD, wintypes.DWORD, wintypes.BOOL]
    _kernel32.GetCurrentThreadId.restype = wintypes.DWORD


def app_windows(pid: int) -> list:
    """Visible main windows of process *pid* (Windows only)."""
    if os.name != "nt":
        return []
    found = []

    def visit(hwnd, _):
        owner = wintypes.DWORD()
        _user32.GetWindowThreadProcessId(hwnd, ctypes.byref(owner))
        if (owner.value == pid and _user32.IsWindowVisible(hwnd) and not _user32.GetWindow(hwnd, 4)  # GW_OWNER
                and _user32.GetWindowTextLengthW(hwnd) > 0):
            found.append(hwnd)
        return True

    _user32.EnumWindows(_ENUM(visit), 0)
    return found


def bring_to_front(hwnd) -> bool:
    """Show the new window in front of the browser instead of only flashing on the taskbar."""
    if os.name != "nt":
        return False
    fg = _user32.GetForegroundWindow()
    if fg == hwnd:
        return True
    me = _kernel32.GetCurrentThreadId()
    fg_thread = _user32.GetWindowThreadProcessId(fg, None) if fg else 0
    attached = bool(fg_thread and fg_thread != me and _user32.AttachThreadInput(me, fg_thread, True))
    try:
        if _user32.IsIconic(hwnd):
            _user32.ShowWindow(hwnd, 9)  # SW_RESTORE
        _user32.BringWindowToTop(hwnd)
        _user32.SetForegroundWindow(hwnd)
    finally:
        if attached:
            _user32.AttachThreadInput(me, fg_thread, False)
    return _same_process(_user32.GetForegroundWindow(), hwnd)  # its Open dialog in front counts too


def _same_process(a, b) -> bool:
    if not a or not b:
        return False
    pa, pb = wintypes.DWORD(), wintypes.DWORD()
    _user32.GetWindowThreadProcessId(a, ctypes.byref(pa))
    _user32.GetWindowThreadProcessId(b, ctypes.byref(pb))
    return pa.value == pb.value


# ---------------------------------------------------------------------------------------------- state
@dataclass
class AppRun:
    proc: subprocess.Popen
    file: str | None
    log: Path
    started: float = field(default_factory=time.time)
    window: bool = False
    in_front: bool | None = None

    def info(self) -> dict:
        code = self.proc.poll()
        d = {"pid": self.proc.pid, "file": self.file, "name": Path(self.file).name if self.file else None,
             "started": self.started, "window": self.window, "in_front": self.in_front,
             "running": code is None, "exit_code": code}
        if code not in (None, 0):
            d["log"] = tail(self.log, 40)
        return d


@dataclass
class Task:
    state: str = "idle"  # idle | running | passed | failed
    started: float | None = None
    finished: float | None = None
    summary: str = ""
    output: list = field(default_factory=list)


class Launcher:
    """Everything the page can ask for. The web server below only checks requests and calls these."""

    def __init__(self, repo: Path = REPO, work_dir: Path = WORK_DIR, app_prefix=None, python=None):
        self.repo = Path(repo)
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.python = python or console_python()
        self.app_prefix = list(app_prefix or [gui_python(), "-m", "postterra_sketchmapper"])
        self.token = secrets.token_urlsafe(24)
        self.lock = threading.Lock()
        self.apps: list[AppRun] = []
        self.tasks = {name: Task() for name in TASKS}
        self.busy = ""  # e.g. "Preparing the demo data..."
        self.error = ""  # last problem starting something
        self.setup = check_setup()
        self.last_seen = time.monotonic()
        self.bye_at: float | None = None
        self.stop_event = threading.Event()
        self._git_cache = (0.0, None)
        self._clean_old_logs()

    # ---- what the page shows
    def status(self) -> dict:
        with self.lock:
            runs = [a.info() for a in self.apps[-6:]]
            tasks = {k: asdict(t) for k, t in self.tasks.items()}
        demo_dir = self.demo_dir()
        demos = [{"kind": k, "file": f, "title": t, "about": a, "ready": (demo_dir / f).is_file()}
                 for k, (f, t, a) in DEMOS.items()]
        now = time.monotonic()
        if now - self._git_cache[0] > 15:
            self._git_cache = (now, git_info(self.repo))
        return {
            "app": {"running": sum(r["running"] for r in runs), "runs": runs},
            "busy": self.busy, "error": self.error, "setup": self.setup, "tasks": tasks,
            "recent": [file_info(p) for p in recent_files()], "demos": demos,
            "version": self._git_cache[1], "sync": sync_info(self.repo), "theme": app_theme(),
            "checklist": CHECKLIST.is_file(), "online_checklist": ONLINE_CHECKLIST,
            "selftest_png": (self.work_dir / "selftest.png").is_file(), "platform": sys.platform,
        }

    def demo_dir(self) -> Path:
        return self.work_dir / "demo"

    # ---- starting the app
    def launch(self, file: str | None = None, demo: str | None = None, open_dialog: bool = False) -> dict:
        if demo is not None:
            if demo not in DEMOS:
                raise ValueError("unknown demo")
            threading.Thread(target=self._launch_demo, args=(demo,), daemon=True).start()
            return {"ok": True, "busy": True}
        if file is not None:
            allowed = {os.path.normcase(os.path.abspath(p)) for p in recent_files()}
            if os.path.normcase(os.path.abspath(file)) not in allowed:
                raise ValueError("that file is not in the recent files list")
            if not Path(file).is_file():
                raise ValueError("that file no longer exists")
        run = self._start_app([file] if file else (["--open"] if open_dialog else []))
        return {"ok": True, "pid": run.proc.pid}

    def _launch_demo(self, kind: str):
        name = DEMOS[kind][0]
        path = self.demo_dir() / name
        try:
            if not path.is_file():
                if kind == "obj":
                    self.busy = "Making the sample model (first time only)..."
                    code = ("import sys; from postterra_sketchmapper.demo_data import write_demo_obj; "
                            "write_demo_obj(sys.argv[1])")
                    target = path
                else:
                    self.busy = "Making the demo scans (first time only, about half a minute)..."
                    code = ("import sys; from postterra_sketchmapper.demo_data import write_demo_files; "
                            "write_demo_files(sys.argv[1])")
                    target = self.demo_dir()
                r = subprocess.run([self.python, "-c", code, str(target)], cwd=self.repo,
                                   capture_output=True, text=True, timeout=300, creationflags=NO_WINDOW,
                                   encoding="utf-8", errors="replace")
                if r.returncode != 0 or not path.is_file():
                    lines = (r.stderr or r.stdout).strip().splitlines()
                    raise RuntimeError(lines[-1] if lines else "the demo data could not be made")
            self._start_app([str(path)])
        except Exception as e:
            self.error = f"Couldn't open the demo: {e}"
        finally:
            self.busy = ""

    def _start_app(self, args: list) -> AppRun:
        self.error = ""
        log = self.work_dir / f"app-{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(2)}.log"
        env = configure_qt_env(dict(os.environ))
        with open(log, "wb") as out:
            proc = subprocess.Popen(self.app_prefix + args, cwd=self.repo, stdin=subprocess.DEVNULL, stdout=out,
                                    stderr=subprocess.STDOUT, creationflags=NO_WINDOW, env=env)
        run = AppRun(proc=proc, file=next((a for a in args if not a.startswith("--")), None), log=log)
        with self.lock:
            self.apps.append(run)
        threading.Thread(target=self._watch, args=(run,), daemon=True).start()
        return run

    def _watch(self, run: AppRun):
        """Notice when the window appears, and bring it in front of the browser."""
        deadline = time.monotonic() + WINDOW_WAIT_S
        while run.proc.poll() is None and time.monotonic() < deadline and not self.stop_event.is_set():
            if os.name != "nt":
                time.sleep(4)
                run.window = run.proc.poll() is None
                return
            wins = app_windows(run.proc.pid)
            if wins:
                time.sleep(0.3)  # let it finish showing
                run.in_front = bring_to_front(wins[0])
                run.window = True
                return
            time.sleep(0.25)
        run.window = run.proc.poll() is None

    # ---- checks
    def run_task(self, name: str) -> dict:
        if name not in TASKS:
            raise ValueError("unknown task")
        with self.lock:
            if self.tasks[name].state == "running":
                return {"ok": True, "already": True}
            self.tasks[name] = Task(state="running", started=time.time())
        if name == "selftest":
            png = self.work_dir / "selftest.png"
            png.unlink(missing_ok=True)
            cmd = [self.python, "-m", "postterra_sketchmapper", "--selftest", str(png)]
        elif name == "tests":
            cmd = [self.python, "-m", "pytest", "-q", "-p", "no:cacheprovider"]
        else:
            cmd = [self.python, "-m", "pip", "install", "--disable-pip-version-check", "-r",
                   str(self.repo / "requirements.txt")]
        threading.Thread(target=self._run_task, args=(name, cmd), daemon=True).start()
        return {"ok": True}

    def _run_task(self, name: str, cmd: list):
        task = self.tasks[name]
        lines = collections.deque(maxlen=300)
        env = configure_qt_env(dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1"))
        try:
            proc = subprocess.Popen(cmd, cwd=self.repo, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, creationflags=NO_WINDOW, env=env,
                                    text=True, encoding="utf-8", errors="replace")
        except OSError as e:
            task.state, task.finished, task.summary = "failed", time.time(), f"Could not start: {e}"
            return
        timer = threading.Timer(TASKS[name][1], proc.kill)
        timer.start()
        try:
            for line in proc.stdout:
                if line.strip():
                    lines.append(line.rstrip())
                    task.output = list(lines)[-40:]
            code = proc.wait()
        finally:
            timer.cancel()
        out = list(lines)
        task.output = out[-80:]
        ok = code == 0
        if name == "tests":
            task.summary = pytest_summary(out) or ("All tests passed" if ok else "Tests failed")
        elif name == "selftest":
            ok = ok and (self.work_dir / "selftest.png").is_file()
            task.summary = ("Every step worked" if ok
                            else (out[-1] if out else "The self-test stopped with an error"))
        else:
            self.setup = check_setup()
            task.summary = ("Everything is installed" if ok and self.setup["ok"]
                            else (out[-1] if out else "pip stopped with an error"))
            ok = ok and self.setup["ok"]
        task.state, task.finished = ("passed" if ok else "failed"), time.time()

    # ---- staying alive while the page is open
    def seen(self):
        self.last_seen = time.monotonic()
        self.bye_at = None

    def bye(self):
        self.bye_at = time.monotonic() + BYE_GRACE_S  # a reload pings again within a second

    def should_stop(self) -> bool:
        if self.stop_event.is_set():
            return True
        busy = self.busy or any(t.state == "running" for t in self.tasks.values())
        now = time.monotonic()
        if self.bye_at is not None and now > self.bye_at and not busy:
            return True
        return now - self.last_seen > IDLE_EXIT_S and not busy

    def _clean_old_logs(self):
        cutoff = time.time() - 7 * 24 * 3600
        for f in self.work_dir.glob("app-*.log"):
            try:
                if f.stat().st_mtime < cutoff:
                    f.unlink()
            except OSError:
                pass


# ---------------------------------------------------------------------------------------------- web server
FAVICON = PKG / "icons" / "app.svg"  # the app icon, for the browser tab and the page
PAGE_CSP = ("default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src 'self' blob: data:; "
            "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")


class Handler(BaseHTTPRequestHandler):
    server_version = "PostTerraLauncher"
    protocol_version = "HTTP/1.1"

    @property
    def launcher(self) -> Launcher:
        return self.server.launcher

    def log_message(self, *args):  # quiet (and there is no console under pythonw)
        pass

    # ---- checks
    def _allowed_hosts(self):
        port = self.server.server_address[1]
        return {f"127.0.0.1:{port}", f"localhost:{port}"}

    def _host_ok(self) -> bool:  # stops "DNS rebinding" (another site's name pointed at 127.0.0.1)
        return self.headers.get("Host", "") in self._allowed_hosts()

    def _origin_ok(self) -> bool:  # stops other websites sending requests from your browser
        origin = self.headers.get("Origin")
        return origin is None or origin in {f"http://{h}" for h in self._allowed_hosts()}

    def _token_ok(self, query: dict) -> bool:
        given = self.headers.get("X-PostTerra-Token") or (query.get("t") or [""])[0]
        return secrets.compare_digest(given.encode(), self.launcher.token.encode())

    # ---- replies
    def _send(self, code: int, body: bytes, ctype: str, extra: dict | None = None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, code: int, data):
        self._send(code, json.dumps(data).encode(), "application/json; charset=utf-8")

    def _file(self, path: Path, ctype: str, extra: dict | None = None):
        try:
            body = path.read_bytes()
        except OSError:
            return self._json(404, {"error": "not found"})
        self._send(200, body, ctype, extra)

    def _route(self):
        url = urlsplit(self.path)
        query = parse_qs(url.query)
        if not self._host_ok():
            return self._json(403, {"error": "wrong host"})
        path = url.path
        if not path.startswith("/api/"):
            if self.command != "GET":
                return self._json(405, {"error": "method not allowed"})
            if path in ("/", "/index.html"):
                return self._file(PAGE, "text/html; charset=utf-8", {"Content-Security-Policy": PAGE_CSP})
            if path == "/checklist" and CHECKLIST.is_file():
                return self._file(CHECKLIST, "text/html; charset=utf-8", {"Content-Security-Policy": "frame-ancestors 'none'"})
            if path == "/favicon.svg":
                return self._file(FAVICON, "image/svg+xml")
            return self._json(404, {"error": "not found"})
        if not (self._origin_ok() and self._token_ok(query)):
            return self._json(403, {"error": "not allowed"})
        L = self.launcher
        if path == "/api/bye" and self.command == "POST":
            L.bye()
            return self._json(200, {"ok": True})
        L.seen()
        if self.command == "GET":
            if path == "/api/ping":
                return self._json(200, {"ok": True, "app": "postterra-launcher"})
            if path == "/api/status":
                return self._json(200, L.status())
            if path == "/api/selftest.png":
                return self._file(L.work_dir / "selftest.png", "image/png")
            return self._json(404, {"error": "not found"})
        body = self._body()
        if body is None:
            return self._json(400, {"error": "send JSON"})
        try:
            if path == "/api/launch":
                return self._json(200, L.launch(file=body.get("file"), demo=body.get("demo"),
                                                open_dialog=bool(body.get("open"))))
            if path == "/api/run":
                return self._json(200, L.run_task(str(body.get("task"))))
            if path == "/api/quit":
                L.stop_event.set()
                return self._json(200, {"ok": True})
        except ValueError as e:
            return self._json(400, {"error": str(e)})
        except OSError as e:
            L.error = f"Couldn't start PostTerra SketchMapper: {e}"
            return self._json(500, {"error": L.error})
        return self._json(404, {"error": "not found"})

    def _body(self):
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            return None
        if n > 64 * 1024:
            return None
        raw = self.rfile.read(n) if n else b"{}"
        try:
            data = json.loads(raw or b"{}")
        except ValueError:
            return None
        return data if isinstance(data, dict) else None

    def do_GET(self):
        self._route()

    def do_HEAD(self):
        self._route()

    def do_POST(self):
        self._route()


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False  # on Windows this would let two programs share the port

    def __init__(self, launcher: Launcher, port: int):
        self.launcher = launcher
        super().__init__(("127.0.0.1", port), Handler)

    def handle_error(self, request, client_address):
        _log_error()


def make_server(launcher: Launcher, port: int = DEFAULT_PORT) -> Server:
    try:
        return Server(launcher, port)
    except OSError:
        return Server(launcher, 0)  # the usual port is taken: use any free one


def serve(server: Server):
    """Serve until the page says goodbye, the user clicks Close, or nobody has looked for a while."""
    launcher = server.launcher

    def watchdog():
        while not launcher.should_stop():
            time.sleep(0.5)
        launcher.stop_event.set()
        server.shutdown()

    threading.Thread(target=watchdog, daemon=True).start()
    try:
        server.serve_forever(poll_interval=0.25)
    finally:
        server.server_close()


def _log_error():
    try:
        WORK_DIR.mkdir(parents=True, exist_ok=True)
        with open(WORK_DIR / "launcher-errors.log", "a", encoding="utf-8") as f:
            f.write(f"--- {time.strftime('%Y-%m-%d %H:%M:%S')}\n{traceback.format_exc()}\n")
    except OSError:
        pass


def page_url(port: int, token: str) -> str:
    return f"http://127.0.0.1:{port}/?t={token}"


def running_launcher() -> tuple | None:
    """(port, token) of a launcher that is already running, so a second double-click reuses it."""
    try:
        state = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        port, token = int(state["port"]), str(state["token"])
        req = Request(f"http://127.0.0.1:{port}/api/ping", headers={"X-PostTerra-Token": token})
        with build_opener(ProxyHandler({})).open(req, timeout=1.5) as r:
            if json.loads(r.read()).get("app") == "postterra-launcher":
                return port, token
    except Exception:
        pass
    return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m postterra_sketchmapper.launcher",
                                 description="Open the PostTerra SketchMapper launcher page in your web browser.")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"port to use (default {DEFAULT_PORT})")
    ap.add_argument("--no-browser", action="store_true", help="print the page address instead of opening it")
    args = ap.parse_args(argv)

    existing = running_launcher()
    if existing:
        url = page_url(*existing)
        print(url) if args.no_browser else webbrowser.open(url)
        return 0
    launcher = Launcher()
    server = make_server(launcher, args.port)
    port = server.server_address[1]
    url = page_url(port, launcher.token)
    try:
        STATE_FILE.write_text(json.dumps({"port": port, "token": launcher.token, "pid": os.getpid()}), encoding="utf-8")
        if args.no_browser:
            print(url, flush=True)
        else:
            webbrowser.open(url)
        serve(server)
    except Exception:
        _log_error()
        return 1
    finally:
        try:
            if json.loads(STATE_FILE.read_text(encoding="utf-8")).get("pid") == os.getpid():
                STATE_FILE.unlink()
        except (OSError, ValueError):
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
