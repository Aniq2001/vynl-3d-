"""tools/package/launcher.c: a staged update is swapped in at the start, and a new version that fails to start
twice is replaced by the previous one again.

The launcher is built once into a temp folder (the way tools/build_package.py builds it) and run from fake installs
with POSTTERRA_LAUNCHER_SWAP_ONLY=1: it moves the folders, then exits without loading Python, so no runtime is
needed and no window can open.
"""
import ctypes
import os
import re
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import build_package as bp  # noqa: E402

from postterra_sketchmapper import liveupdate as lu  # noqa: E402

EXE = "PostTerra SketchMapper.exe"
OLD, NEW, OLDER = "2026-12-10T0815Z-aaaaaaa", "2026-12-10T1505Z-bbbbbbb", "2026-12-09T1200Z-ccccccc"
WINDOWS = sys.platform.startswith("win")
# the launchers started here watch a mutex of their own: an app open on this PC (or a handle another test leaked)
# holds the real one, Local\PostTerraSketchMapper.App, and must not change what these tests see
TEST_MUTEX = f"Local\\PostTerraSketchMapper.Test{os.getpid()}"

if WINDOWS:
    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _k32.CreateFileW.restype = ctypes.c_void_p
    _k32.CreateFileW.argtypes = [ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p,
                                 ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p]
    _k32.CloseHandle.argtypes = [ctypes.c_void_p]


# ---------------------------------------------------------------------------------------------- helpers
@pytest.fixture(scope="module")
def launcher_exe(tmp_path_factory):
    if not WINDOWS or bp.find_vcvars() is None:
        pytest.skip("no MSVC")
    return bp.compile_launcher(tmp_path_factory.mktemp("launcher"))


@pytest.fixture
def app_mutex(monkeypatch):
    """liveupdate.hold_running_mutex() makes the mutex these launchers watch: this test process plays the open app."""
    monkeypatch.setattr(lu, "MUTEX_NAME", TEST_MUTEX)
    return lu.hold_running_mutex


@pytest.fixture
def install(tmp_path, launcher_exe):
    """An installed app: the launcher and app\\ holding build OLD (no runtime: the launcher never loads Python)."""
    top = tmp_path / "PostTerra SketchMapper"
    top.mkdir()
    shutil.copy2(launcher_exe, top / EXE)
    make_app(top / "app", OLD)
    return top


def make_app(folder: Path, build: str):
    pkg = folder / "postterra_sketchmapper"
    (pkg / "ui").mkdir(parents=True)
    bp.write_build_info(pkg, build, "0123456789abcdef0123456789abcdef01234567", "2026-12-10T15:05:00Z")
    (pkg / "__init__.pyc").write_bytes(b"code of " + build.encode())
    (pkg / "ui" / "chip.pyc").write_bytes(b"more code")


def stage(top: Path, build: str = NEW):
    """What the app's updater leaves: app.next\\ with READY written last."""
    make_app(top / "app.next", build)
    (top / "app.next" / "READY").write_text(build, encoding="utf-8")


def build_in(folder: Path) -> str | None:
    try:
        text = (folder / "postterra_sketchmapper" / "BUILD.txt").read_text(encoding="utf-8")
    except OSError:
        return None
    m = re.search(r"^build=(.*)$", text, re.M)
    return m.group(1).strip() if m else None


def pending(top: Path) -> str | None:
    p = top / "app" / "PENDING"
    return p.read_text(encoding="utf-8").strip() if p.exists() else None


def env_for(wait_ms: int, mutex: str | None = TEST_MUTEX) -> dict:
    env = dict(os.environ, POSTTERRA_LAUNCHER_SWAP_ONLY="1", POSTTERRA_LAUNCHER_WAIT_MS=str(wait_ms))
    env.pop("POSTTERRA_LAUNCHER_MUTEX", None)
    if mutex:
        env["POSTTERRA_LAUNCHER_MUTEX"] = mutex
    return env


def start(top: Path, *args, wait_ms: int = 500, mutex: str | None = TEST_MUTEX) -> float:
    """Start the launcher as a click (or with *args) would; returns the seconds it took."""
    t = time.perf_counter()
    r = subprocess.run([str(top / EXE), *args], env=env_for(wait_ms, mutex), capture_output=True, timeout=60)
    assert r.returncode == 0
    return time.perf_counter() - t


@contextmanager
def held_open(path: Path):
    """An exclusive handle on *path*, as a running app holds its loaded files: its folder can't be renamed."""
    h = _k32.CreateFileW(str(path), 0x80000000, 0, None, 3, 0x80, None)  # GENERIC_READ, no sharing, OPEN_EXISTING
    assert h and h != ctypes.c_void_p(-1).value, ctypes.get_last_error()
    try:
        yield h
    finally:
        _k32.CloseHandle(h)


# ---------------------------------------------------------------------------------------------- the swap
def test_staged_update_is_swapped_in(install):
    make_app(install / "app.prev", OLDER)  # left from an earlier update
    stage(install)

    start(install)

    assert build_in(install / "app") == NEW
    assert build_in(install / "app.prev") == OLD
    assert not (install / "app.next").exists()
    assert pending(install) == "1"  # the swap writes 0, this same start counts 1
    assert (install / "app" / "postterra_sketchmapper" / "ui" / "chip.pyc").is_file()


def test_failed_second_move_keeps_the_old_app(install):
    stage(install)
    with held_open(install / "app.next" / "postterra_sketchmapper" / "__init__.pyc"):
        start(install)

    assert build_in(install / "app") == OLD
    assert not (install / "app.prev").exists()  # moved aside and back again
    assert lu.staged_build(install) == NEW  # still staged: tried again at the next start
    assert pending(install) is None


def test_pending_moves_in_with_the_new_folder(install):
    """PENDING is written into app.next\\ before app.next\\ becomes app\\: no moment has a new app uncounted (a
    crash between the move and a later write would have left it so)."""
    stage(install)
    with held_open(install / "app.next" / "postterra_sketchmapper" / "__init__.pyc"):
        start(install)  # app\ moved aside, PENDING written into app.next\, then app.next\ could not move

    assert build_in(install / "app") == OLD and pending(install) is None
    assert (install / "app.next" / "PENDING").read_text(encoding="utf-8") == "0"  # written first, in app.next\

    start(install)  # let go: it moves in with its PENDING, and this start counts it
    assert build_in(install / "app") == NEW and pending(install) == "1"
    assert not (install / "app.next").exists()


def test_old_app_missing_takes_the_staged_one(install):
    shutil.rmtree(install / "app")
    stage(install)

    start(install)

    assert build_in(install / "app") == NEW and pending(install) == "1"
    assert not (install / "app.next").exists()


# ---------------------------------------------------------------------------------------------- no app\ left
# a swap or a roll-back cut off half-way (the PC lost power, a move failed): the next start puts an app back
def test_cut_off_swap_is_finished(install):
    shutil.move(install / "app", install / "app.prev")  # app -> app.prev done, app.next -> app never happened
    stage(install)

    start(install)

    assert build_in(install / "app") == NEW and build_in(install / "app.prev") == OLD
    assert pending(install) == "1" and not (install / "app.next").exists()


def test_cut_off_rollback_is_finished(install):
    shutil.move(install / "app", install / "app.prev")
    make_app(install / "app.bad", NEW)  # app -> app.bad done, app.prev -> app never happened
    (install / "app.bad" / "PENDING").write_text("2", encoding="utf-8")

    start(install)

    assert build_in(install / "app") == OLD and pending(install) is None
    assert not (install / "app.prev").exists() and not (install / "app.bad").exists()
    assert lu.bad_builds(install) == {NEW}


def test_only_the_previous_app_left_comes_back(install):
    shutil.move(install / "app", install / "app.prev")

    start(install)

    assert build_in(install / "app") == OLD and not (install / "app.prev").exists()
    assert pending(install) is None


def test_no_app_and_the_staged_one_stuck_takes_the_previous(install):
    shutil.move(install / "app", install / "app.prev")
    stage(install)
    with held_open(install / "app.next" / "postterra_sketchmapper" / "__init__.pyc"):
        start(install)

    assert build_in(install / "app") == OLD and lu.staged_build(install) == NEW
    assert pending(install) is None

    start(install)  # let go: the next start swaps as usual
    assert build_in(install / "app") == NEW and build_in(install / "app.prev") == OLD and pending(install) == "1"


def test_only_the_bad_app_left_comes_back(install):
    shutil.move(install / "app", install / "app.bad")
    (install / "app.bad" / "PENDING").write_text("2", encoding="utf-8")

    start(install)

    assert build_in(install / "app") == OLD and not (install / "app.bad").exists()
    assert pending(install) is None  # nothing to go back to: it stays, uncounted


# ---------------------------------------------------------------------------------------------- counting, going back
def test_good_start_count_rises_until_cleared(install):
    stage(install)
    start(install)
    assert pending(install) == "1"
    start(install)
    assert pending(install) == "2"

    (install / "app" / "PENDING").unlink()  # the app's main window stayed open 10 s: it started fine
    start(install)
    start(install)

    assert pending(install) is None
    assert build_in(install / "app") == NEW and build_in(install / "app.prev") == OLD
    assert not (install / "updates").exists()


@pytest.mark.parametrize("before", [None, f"{OLDER}\n", OLDER])
def test_two_failed_starts_go_back(install, before):
    shutil.move(install / "app", install / "app.prev")
    make_app(install / "app", NEW)
    (install / "app" / "PENDING").write_text("2", encoding="utf-8")
    if before is not None:
        (install / "updates").mkdir()
        (install / "updates" / "bad.txt").write_text(before, encoding="utf-8")

    start(install)

    assert build_in(install / "app") == OLD
    assert not (install / "app.prev").exists() and not (install / "app.bad").exists()
    assert pending(install) is None
    lines = (install / "updates" / "bad.txt").read_text(encoding="utf-8").splitlines()
    assert lines == ([OLDER] if before else []) + [NEW]
    assert lu.bad_builds(install) == ({OLDER, NEW} if before else {NEW})


def test_rollback_comes_at_the_third_start_after_a_swap(install):
    stage(install)
    start(install)  # swap: PENDING 0 -> 1; the new app fails
    start(install)  # 1 -> 2; fails again
    assert build_in(install / "app") == NEW

    start(install)  # 2: back to the old app

    assert build_in(install / "app") == OLD and pending(install) is None
    assert lu.bad_builds(install) == {NEW}


def test_going_back_without_a_previous_app_keeps_this_one(install):
    (install / "app" / "PENDING").write_text("2", encoding="utf-8")

    start(install)

    assert build_in(install / "app") == OLD and pending(install) is None
    assert not (install / "updates").exists()


def test_going_back_waits_while_the_new_app_is_in_use(install):
    shutil.move(install / "app", install / "app.prev")
    make_app(install / "app", NEW)
    (install / "app" / "PENDING").write_text("2", encoding="utf-8")

    with held_open(install / "app" / "postterra_sketchmapper" / "__init__.pyc"):
        start(install)

    assert build_in(install / "app") == NEW and build_in(install / "app.prev") == OLD
    assert pending(install) == "2"  # tried again at the next start
    assert not (install / "app.bad").exists()
    assert lu.bad_builds(install) == {NEW}  # noted before the moves: never taken again, however far they got

    start(install)
    assert build_in(install / "app") == OLD and lu.bad_builds(install) == {NEW}


def test_the_bad_build_is_noted_before_the_moves(install):
    """Going back: the failing build goes into updates\\bad.txt first, so a roll-back cut off half-way (or one that
    can't move the folders yet) never lets the updater download that build again."""
    shutil.move(install / "app", install / "app.prev")
    make_app(install / "app", NEW)
    (install / "app" / "PENDING").write_text("2", encoding="utf-8")
    make_app(install / "app.bad", OLDER)  # left over, and in use: app\ can't become app.bad\ now
    with held_open(install / "app.bad" / "postterra_sketchmapper" / "__init__.pyc"):
        start(install)

    assert build_in(install / "app") == NEW and build_in(install / "app.prev") == OLD and pending(install) == "2"
    assert (install / "updates" / "bad.txt").read_text(encoding="utf-8").splitlines() == [NEW]

    start(install)  # free again: the roll-back goes through; the build may be listed twice
    assert build_in(install / "app") == OLD and pending(install) is None
    assert set((install / "updates" / "bad.txt").read_text(encoding="utf-8").splitlines()) == {NEW}


# ---------------------------------------------------------------------------------------------- when not to swap
def test_no_swap_while_the_app_is_open(install, app_mutex):
    stage(install)
    h = app_mutex()  # liveupdate.hold_running_mutex(): this test process plays the open app
    assert h
    try:
        took = start(install, wait_ms=500)
        assert build_in(install / "app") == OLD and lu.staged_build(install) == NEW
        assert took >= 0.4  # it waited for the app to close first

        (install / "app" / "PENDING").write_text("1", encoding="utf-8")
        shutil.rmtree(install / "app.next")
        took = start(install, wait_ms=10000)
        assert pending(install) == "1"  # another copy is open: its start is not counted
        assert took < 5  # and nothing staged: no waiting
    finally:
        _k32.CloseHandle(h)


def test_waits_for_the_closing_app_then_swaps(install, app_mutex):
    """Restart: the new exe starts while the old app is still closing, with its files in app\\ still loaded."""
    stage(install)
    h = app_mutex()
    assert h
    with held_open(install / "app" / "postterra_sketchmapper" / "__init__.pyc") as f:
        p = subprocess.Popen([str(install / EXE)], env=env_for(10000))
        try:
            time.sleep(0.8)
            _k32.CloseHandle(h)  # the old app lets go of its mutex...
            h = None
            time.sleep(0.6)
            assert p.poll() is None  # ...but its files are still loaded: still waiting
        finally:
            if h:
                _k32.CloseHandle(h)
    assert p.wait(timeout=30) == 0  # ...then they are let go too

    assert build_in(install / "app") == NEW and build_in(install / "app.prev") == OLD
    assert pending(install) == "1"


def test_wait_runs_out_starts_the_old_app(install):
    stage(install)
    with held_open(install / "app" / "postterra_sketchmapper" / "__init__.pyc"):
        took = start(install, wait_ms=500)

    assert 0.4 <= took < 10
    assert build_in(install / "app") == OLD and lu.staged_build(install) == NEW
    assert not (install / "app.prev").exists() and pending(install) is None


def test_python_flag_start_never_swaps(install):
    stage(install)
    (install / "app" / "PENDING").write_text("1", encoding="utf-8")

    start(install, "-c", "pass")
    start(install, "-m", "postterra_sketchmapper.warmup")

    assert build_in(install / "app") == OLD and lu.staged_build(install) == NEW
    assert pending(install) == "1"


def test_the_launcher_watches_the_apps_own_mutex(install):
    """Without the tests' override the launcher watches the mutex the app makes, liveupdate.MUTEX_NAME."""
    src = (ROOT / "tools" / "package" / "launcher.c").read_text(encoding="utf-8")
    assert lu.MUTEX_NAME == "Local\\PostTerraSketchMapper.App"
    assert '#define APP_MUTEX L"Local\\\\PostTerraSketchMapper.App"' in src
    stage(install)
    h = lu.hold_running_mutex()  # the real name (an app open on this PC would hold it too: the same outcome)
    assert h
    try:
        start(install, mutex=None)
    finally:
        _k32.CloseHandle(h)
    assert build_in(install / "app") == OLD and lu.staged_build(install) == NEW


def test_a_copy_still_loading_holds_the_mutex(install):
    """From the folders' check on, an app start holds the mutex itself (the app makes its own only once its window is
    up, 5-40 s later): extra double-clicks meanwhile count no start, swap nothing and never go back."""
    newest = "2026-12-11T0900Z-ddddddd"
    stage(install)
    env = dict(env_for(500), POSTTERRA_LAUNCHER_HOLD_MS="6000")
    first = subprocess.Popen([str(install / EXE)], env=env)  # swaps NEW in, counts its start, then "loads" for 6 s
    try:
        deadline = time.monotonic() + 5
        while pending(install) != "1" and time.monotonic() < deadline:
            time.sleep(0.05)
        assert build_in(install / "app") == NEW and pending(install) == "1"
        assert first.poll() is None, "it should still be loading"

        stage(install, newest)  # an update got ready meanwhile
        start(install, wait_ms=300)  # a second double-click
        assert build_in(install / "app") == NEW and lu.staged_build(install) == newest  # nothing swapped
        assert pending(install) == "1"  # not counted

        (install / "app" / "PENDING").write_text("2", encoding="utf-8")
        start(install, wait_ms=300)  # a third one: at 2 it would go back, under the first copy's feet
        assert build_in(install / "app") == NEW and build_in(install / "app.prev") == OLD
        assert pending(install) == "2" and not (install / "updates").exists()
        assert first.poll() is None, "the checks above ran while the first copy still held the mutex"
    finally:
        assert first.wait(timeout=30) == 0

    (install / "app" / "PENDING").unlink()  # the first copy started fine
    start(install)  # it has gone: the next start swaps as usual
    assert build_in(install / "app") == newest and build_in(install / "app.prev") == NEW and pending(install) == "1"


def _locked_mutex(name: str):
    """A mutex nobody may open (an empty access list), as one made by another user or a stricter process."""
    advapi = ctypes.WinDLL("advapi32", use_last_error=True)
    advapi.ConvertStringSecurityDescriptorToSecurityDescriptorW.argtypes = [
        ctypes.c_wchar_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
    sd = ctypes.c_void_p()
    assert advapi.ConvertStringSecurityDescriptorToSecurityDescriptorW("D:", 1, ctypes.byref(sd), None)

    class SecurityAttributes(ctypes.Structure):
        _fields_ = [("nLength", ctypes.c_uint32), ("lpSecurityDescriptor", ctypes.c_void_p),
                    ("bInheritHandle", ctypes.c_int)]

    sa = SecurityAttributes(ctypes.sizeof(SecurityAttributes), sd, 0)
    _k32.CreateMutexW.restype = ctypes.c_void_p
    _k32.CreateMutexW.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_wchar_p]
    h = _k32.CreateMutexW(ctypes.byref(sa), False, name)
    assert h, ctypes.get_last_error()
    _k32.OpenMutexW.restype = ctypes.c_void_p
    _k32.OpenMutexW.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_wchar_p]
    probe = _k32.OpenMutexW(0x00100000, False, name)  # SYNCHRONIZE, as the launcher asks
    if probe:
        _k32.CloseHandle(probe)
        _k32.CloseHandle(h)
        pytest.skip("this account may open any mutex")
    assert ctypes.get_last_error() == 5  # ERROR_ACCESS_DENIED
    return h


def test_a_mutex_it_may_not_open_still_means_the_app_is_open(install):
    name = TEST_MUTEX + ".Locked"
    (install / "app" / "PENDING").write_text("1", encoding="utf-8")
    stage(install)
    h = _locked_mutex(name)
    try:
        start(install, wait_ms=300, mutex=name)
        assert build_in(install / "app") == OLD and lu.staged_build(install) == NEW  # open: no swap...
        assert pending(install) == "1"  # ...and no count
    finally:
        _k32.CloseHandle(h)
    start(install, mutex=name)  # gone: the swap goes ahead
    assert build_in(install / "app") == NEW and pending(install) == "1"


def _attributes(path: Path) -> int:
    _k32.GetFileAttributesW.argtypes = [ctypes.c_wchar_p]
    _k32.GetFileAttributesW.restype = ctypes.c_uint32
    return _k32.GetFileAttributesW(str(path))


def test_a_link_in_an_old_folder_goes_but_never_what_it_points_at(install, tmp_path):
    """Deleting app.prev\\: a read-only file in it goes (only its read-only flag is taken away first, keeping its other
    flags); a link in it (here a junction) is removed as a link: the read-only folder it points at, outside the
    install, keeps its file and its flags."""
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep.txt").write_text("keep", encoding="utf-8")
    make_app(install / "app.prev", OLDER)
    old_file = install / "app.prev" / "postterra_sketchmapper" / "ui" / "chip.pyc"
    link = install / "app.prev" / "postterra_sketchmapper" / "link"
    r = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(outside)], capture_output=True)
    if r.returncode:
        pytest.skip("no junctions on this drive")
    try:
        subprocess.run(["attrib", "+R", "+H", str(old_file)], check=True, capture_output=True)
        subprocess.run(["attrib", "+R", str(outside / "keep.txt")], check=True, capture_output=True)
        subprocess.run(["attrib", "+R", str(outside)], check=True, capture_output=True)
        assert _attributes(link) & 0x400 and _attributes(old_file) & 3 == 3
        assert _attributes(outside) & 1 and _attributes(outside / "keep.txt") & 1
        stage(install)

        # a read-only link: its flag is never touched (that could reach what it points at), so app.prev\ can't go
        # yet and the swap waits, with nothing lost
        subprocess.run(["attrib", "+R", str(link), "/L"], check=True, capture_output=True)
        start(install)
        assert build_in(install / "app") == OLD and lu.staged_build(install) == NEW
        assert (outside / "keep.txt").read_text(encoding="utf-8") == "keep"
        assert _attributes(outside) & 1 and _attributes(outside / "keep.txt") & 1
        subprocess.run(["attrib", "-R", str(link), "/L"], check=True, capture_output=True)

        start(install)  # app.prev\ (with the link) is deleted to make room for the swap

        assert build_in(install / "app") == NEW and build_in(install / "app.prev") == OLD
        assert not (install / "app.prev" / "postterra_sketchmapper" / "link").exists()
        assert (outside / "keep.txt").read_text(encoding="utf-8") == "keep"
        assert _attributes(outside) & 1, "the folder the link pointed at lost its read-only flag"
        assert _attributes(outside / "keep.txt") & 1
    finally:
        subprocess.run(["attrib", "-R", str(outside / "keep.txt")], capture_output=True)
        subprocess.run(["attrib", "-R", str(outside)], capture_output=True)


# ---------------------------------------------------------------------------------------------- the setup
def _section(iss: str, name: str) -> list[str]:
    m = re.search(rf"^\[{name}\]\s*$(.*?)(?=^\[|\Z)", iss, re.M | re.S)
    assert m, name
    return [ln.strip() for ln in m.group(1).splitlines() if ln.strip() and not ln.strip().startswith(";")]


def test_setup_script_is_per_user_only():
    iss = (ROOT / "tools" / "package" / "setup.iss").read_text(encoding="utf-8")
    assert "PrivilegesRequired=lowest" in iss
    assert "PrivilegesRequiredOverridesAllowed" not in iss  # no "for all users" choice: those installs can't update
    header = "\n".join(ln for ln in iss.splitlines()[:8] if ln.startswith(";")).lower()
    assert "everyone" not in header and "all users" not in header and "current user" in header
    for section in ("InstallDelete", "UninstallDelete"):
        lines = _section(iss, section)
        for name in ("runtime", "app", "app.next", "app.next.tmp", "app.prev", "app.bad", "updates"):
            assert f'Type: filesandordirs; Name: "{{app}}\\{name}"' in lines, (section, name)
