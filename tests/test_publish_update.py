"""tools/publish_update.py: build, check, pack, sign and upload a code update.

Everything runs on a throw-away git repository, a FolderTarget and a stand-in check: no network, never the real app
data folder, never this repository's .git."""
from __future__ import annotations

import base64
import hashlib
import io
import json
import marshal
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import build_package as bp  # noqa: E402
import build_rust  # noqa: E402
import publish_update as pu  # noqa: E402
from postterra_sketchmapper import ed25519, liveupdate  # noqa: E402

SEED = bytes(range(1, 33))  # a throw-away signing key for these tests only
PUBLIC = ed25519.public_key(SEED)
TOKEN = "ghp_TestOnlyToken0123456789abcdefABCDEF"
RUNTIME_ID = "ab" * 32
T0 = datetime(2026, 12, 10, 15, 5, 12, tzinfo=timezone.utc)
REAL_UPDATER_CHECK = pu.updater_check  # the env fixture puts a stand-in in its place


# ---------------------------------------------------------------------------------------------- helpers
def git(cwd, *args):
    r = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return r.stdout.strip()


def commit_all(repo, message):
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", message)
    return git(repo, "rev-parse", "HEAD")


def change_app(repo, n):
    (repo / "postterra_sketchmapper" / "core.py").write_text(f"def answer():\n    return {n}\n")
    return commit_all(repo, f"answer {n}")


def make_packaged(folder, runtime_id=RUNTIME_ID):
    """A packaged app's exe and runtime\\ (stand-ins: the stand-in check never starts them)."""
    (folder / "runtime").mkdir(parents=True)
    (folder / f"{pu.NAME}.exe").write_bytes(b"MZ stand-in launcher")
    (folder / "runtime" / "python.exe").write_bytes(b"MZ stand-in python")
    (folder / "runtime" / "runtime-id.txt").write_text(runtime_id + "\n")
    return folder


def passing_check(app, check_dir):
    """What check() leaves behind when the app passed: the checked app in check_dir\\app and its file list."""
    target = check_dir / "app"
    shutil.rmtree(target, ignore_errors=True)
    shutil.copytree(app, target)
    pu.record_files(check_dir)
    return True, "UPDATE CHECK OK"


def failing_check(app, check_dir):
    return False, "Traceback (most recent call last):\nRuntimeError: boom"


def passing_updater(check_dir, data, signature, expect_url, build):
    """Stands in for updater_check: it gets the signed list of *build* and is asked for the public address (no
    Python is started)."""
    assert json.loads(data)["build"] == build and re.fullmatch(rb"[0-9a-f]{128}", signature)
    assert expect_url == liveupdate.BASE_URL == pu.UPDATES_URL
    UPDATER_CALLS.append((Path(check_dir), build))
    return True, "UPDATER CHECK OK"


UPDATER_CALLS: list = []


@pytest.fixture
def env(tmp_path, monkeypatch):
    appdata = tmp_path / "appdata"
    monkeypatch.setattr(pu, "APP_DATA", appdata)
    monkeypatch.setattr(pu, "KEY_PATH", appdata / "update-signing.key")
    monkeypatch.setattr(pu, "LIVE_DIR", appdata / "live-update")
    monkeypatch.setattr(pu, "busy", lambda: None)  # this test run itself is a pytest process
    monkeypatch.setattr(pu, "updater_check", passing_updater)  # tests of it start the checked app's Python below
    UPDATER_CALLS.clear()
    repo = tmp_path / "repo"
    pkg = repo / "postterra_sketchmapper"
    pkg.mkdir(parents=True)
    git(repo, "init", "-q", "-b", "master")
    git(repo, "config", "user.name", "Tester")
    git(repo, "config", "user.email", "tester@example.com")
    git(repo, "config", "core.autocrlf", "false")
    (repo / ".gitignore").write_text("*.pyd\n*.pyd.stamp\ndist/\n")
    (pkg / "__init__.py").write_text('__version__ = "0.1.0"\n')
    (pkg / "core.py").write_text("def answer():\n    return 42\n")
    (repo / "tests").mkdir()
    (repo / "tests" / "test_core.py").write_text("def test_answer():\n    pass\n")
    (repo / "pyproject.toml").write_text('[project]\nname = "postterra-sketchmapper"\nversion = "0.1.0"\n')
    commit_all(repo, "start")
    make_packaged(pu.LIVE_DIR / "reference")  # as after a --setup
    assert tmp_path in pu.KEY_PATH.parents and tmp_path in pu.LIVE_DIR.parents
    return SimpleNamespace(repo=repo, target=pu.FolderTarget(tmp_path / "release"), tmp=tmp_path,
                           gitdir=repo / ".git")


def run(env, minutes=0, check=passing_check, **kw):
    return pu.publish(env.repo, env.target, SEED, check_fn=check, now=T0 + timedelta(minutes=minutes), **kw)


def released(env):
    return sorted(p.name for p in env.target.path.iterdir())


def record(env):
    p = env.gitdir / "live-update.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def log_lines(env):
    return (env.gitdir / "live-update.log").read_text(encoding="utf-8").splitlines()


def manifest(env):
    folder = env.target.path
    return liveupdate.parse_manifest((folder / "manifest.json").read_bytes(),
                                     (folder / "manifest.json.sig").read_bytes(), public=PUBLIC)


# ---------------------------------------------------------------------------------------------- when it runs
def test_unchanged_commit_is_skipped(env):
    assert run(env).startswith("published "), log_lines(env)
    assert run(env, 1) == "skipped: unchanged"
    assert run(env, 2) == "skipped: unchanged"  # said once: the log keeps one line until something changes
    # tests and docs are no change to the app
    (env.repo / "tests" / "test_core.py").write_text("def test_answer():\n    assert True\n")
    commit_all(env.repo, "tests only")
    assert run(env, 3) == "skipped: unchanged"
    change_app(env.repo, 43)
    assert run(env, 4).startswith("published ")
    lines = log_lines(env)
    assert len(lines) == 4 and lines[1].endswith("skipped: unchanged") and lines[2].endswith("skipped: unchanged")
    assert lines[1].split()[2] != lines[2].split()[2]  # two commits, one line each


def test_the_same_skip_is_logged_once(env, monkeypatch):
    monkeypatch.setattr(pu, "busy", lambda: "a pytest run")
    for i in range(3):
        assert run(env, i) == "skipped: busy: a pytest run"
    monkeypatch.setattr(pu, "busy", lambda: "low memory (0.9 GB free)")
    run(env, 3)
    monkeypatch.setattr(pu, "busy", lambda: "a pytest run")
    run(env, 4)
    assert [ln.split(" ", 3)[3] for ln in log_lines(env)] == [
        "skipped: busy: a pytest run", "skipped: busy: low memory (0.9 GB free)", "skipped: busy: a pytest run"]


def test_a_note_in_the_app_folder_is_no_change_but_is_never_shipped(env):
    assert run(env).startswith("published ")
    (env.repo / "postterra_sketchmapper" / "NOTES.md").write_text("notes\n")
    commit_all(env.repo, "notes only")
    assert run(env, 1) == "skipped: unchanged"
    change_app(env.repo, 43)
    out = run(env, 2)
    assert out.startswith("failed: files the app never ships") and "NOTES.md" in out, out
    assert released(env) == ["app-" + record(env)["build"] + ".zip", "manifest.json", "manifest.json.sig"]
    (env.repo / "postterra_sketchmapper" / "NOTES.md").unlink()
    commit_all(env.repo, "notes moved out")
    assert run(env, 3).startswith("published ")


@pytest.mark.parametrize("stray", [".env", "readme.md", "scan.las"])
def test_a_stray_file_stops_the_publish_and_is_named(env, stray):
    (env.repo / "postterra_sketchmapper" / "data").mkdir()
    (env.repo / "postterra_sketchmapper" / "data" / stray).write_text("not for the public\n")
    commit_all(env.repo, "a file dropped in by mistake")
    out = run(env)
    assert out.startswith("failed: files the app never ships") and f"data/{stray}" in out, out
    assert released(env) == [] and record(env) is None and UPDATER_CALLS == []
    assert f"data/{stray}" in log_lines(env)[-1]


def test_an_odd_file_left_by_the_check_is_refused(env):
    def leaving(app, check_dir):
        (app / "postterra_sketchmapper" / "dump.las").write_bytes(b"points")  # then listed as checked
        return passing_check(app, check_dir)

    out = run(env, check=leaving)
    assert out.startswith("failed: files the app never ships are in the update") and "dump.las" in out, out
    assert released(env) == []


def test_app_changed_looks_at_the_app_only(env):
    first = git(env.repo, "rev-parse", "HEAD")
    assert pu.app_changed(env.repo, None, first)
    (env.repo / "postterra_sketchmapper" / "NOTES.md").write_text("x\n")
    notes = commit_all(env.repo, "notes")
    assert not pu.app_changed(env.repo, first, notes)
    code = change_app(env.repo, 7)
    assert pu.app_changed(env.repo, first, code)
    assert pu.app_changed(env.repo, "0" * 40, code)  # a commit git doesn't know: publish again


def test_busy_pc_is_skipped(env, monkeypatch):
    monkeypatch.setattr(pu, "busy", lambda: "a pytest run")
    assert run(env) == "skipped: busy: a pytest run"
    assert released(env) == [] and record(env) is None
    assert log_lines(env)[-1].endswith("skipped: busy: a pytest run")


def procs(*rows) -> str:
    """Lines as busy()'s process list gives them: pid, image name and command line, tab-separated."""
    return "".join(f"{pid}\t{name}\t{cmd}\n" for pid, name, cmd in rows)


def test_busy_sees_test_runs_and_package_builds():
    assert pu.busy_in(procs((12, "python.exe", "C:\\Python313\\python.exe -m pytest tests/test_x.py -q")),
                      own_pid=99) == "a pytest run"
    assert pu.busy_in(procs((13, "python.exe", "python.exe tools\\build_package.py --no-setup")),
                      own_pid=99) == "a package build"
    assert pu.busy_in(procs((15, "python3.13.exe", "python -m PyInstaller app.spec")), own_pid=99) == \
        "a PyInstaller build"
    assert pu.busy_in(procs((14, "pythonw.exe", "pythonw.exe tools\\autosync.py"),
                            (99, "python.exe", "python.exe -m pytest")), own_pid=99) is None  # this run itself
    assert pu.busy_in("", own_pid=99) is None


@pytest.mark.parametrize("image", ["cargo.exe", "RUSTC.EXE", "cl.exe", "link.exe", "MSBuild.exe", "ISCC.exe",
                                   "pyinstaller.exe", "pt_gate.exe", "PT_All_Tools.exe"])
def test_busy_sees_builds_and_cloudmapper_tests_by_name(image):
    text = procs((7, "explorer.exe", "C:\\Windows\\explorer.exe"), (8, image, f'"C:\\x\\{image}" --some args'))
    why = pu.busy_in(text, own_pid=99)
    assert why and image in why, why


def test_the_apps_the_owner_keeps_open_are_no_heavy_job():
    text = procs((1, "PostTerraCloudMapper.exe", "PostTerraCloudMapper.exe"), (2, "CloudCompare.exe", ""),
                 (3, "PostTerra SketchMapper.exe", '"PostTerra SketchMapper.exe" -m postterra_sketchmapper'),
                 (4, "chrome.exe", "chrome.exe --type=renderer"), (5, "python.exe", "python -m postterra_sketchmapper"),
                 (6, "Code.exe", "Code.exe pytest.ini"), (7, "pythonw.exe", "pythonw tools\\publish_update.py"))
    assert pu.busy_in(text, own_pid=99) is None


def test_busy_cant_tell_counts_as_busy(monkeypatch):
    monkeypatch.setattr(pu, "free_memory_gb", lambda: 8.0)

    def slow(cmd, **kw):
        raise subprocess.TimeoutExpired(cmd, kw.get("timeout"))

    monkeypatch.setattr(pu.subprocess, "run", slow)
    assert pu.busy().startswith("can't tell")
    monkeypatch.setattr(pu.subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1, "", "denied"))
    assert pu.busy().startswith("can't tell")
    monkeypatch.setattr(pu.subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, "", ""))
    assert pu.busy().startswith("can't tell")  # an empty list: something went wrong
    quiet = procs((4, "System", ""), (5, "explorer.exe", "explorer.exe"))
    monkeypatch.setattr(pu.subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, quiet, ""))
    assert pu.busy() is None
    busy_list = procs((4, "System", ""), (5, "cl.exe", "cl /O2 launcher.c"))
    monkeypatch.setattr(pu.subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, busy_list, ""))
    assert pu.busy() == "cl.exe runs"


def test_busy_when_memory_is_low(monkeypatch):
    asked = []
    monkeypatch.setattr(pu.subprocess, "run", lambda cmd, **kw: asked.append(cmd))
    monkeypatch.setattr(pu, "free_memory_gb", lambda: 0.94)
    assert pu.busy() == "low memory (0.9 GB free)" and asked == []  # no need to ask for the process list
    monkeypatch.setattr(pu, "free_memory_gb", lambda: None)
    if os.name == "nt":  # Windows always says: not saying means something is wrong
        assert pu.busy().startswith("can't tell")
    assert pu.MIN_FREE_GB == 1.2  # ruling R12: this PC often has only 1-2 GB free with its sessions open


def test_free_memory_is_read_from_windows():
    if os.name != "nt":
        pytest.skip("Windows only")
    free = pu.free_memory_gb()
    assert free is not None and 0 < free < 4096


def test_busy_reads_the_real_process_list(monkeypatch):
    """The real query (PowerShell, every process with its name): a Python running pytest other than this one is
    seen."""
    if os.name != "nt":
        pytest.skip("Windows only")
    monkeypatch.setattr(pu, "free_memory_gb", lambda: 8.0)
    stand_in = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)  # a pytest stand-in"])
    try:
        time.sleep(0.5)
        why = pu.busy()  # "a pytest run" (the stand-in), unless another heavy job on this PC comes first in the list
        assert why and not why.startswith("can't tell"), why
    finally:
        stand_in.kill()
        stand_in.wait(10)


def test_a_store_python_uses_its_package_folder_that_other_programs_see():
    """The Store Python hides its AppData writes from cargo and the checked app (12-11: 'Cargo.toml does not exist')."""
    roaming, local = Path(r"C:\U\AppData\Roaming"), Path(r"C:\U\AppData\Local")
    fam = "PythonSoftwareFoundation.Python.3.13_qbz5n2kfra8p0"
    assert pu.real_roaming(roaming, local, "") == roaming
    assert pu.real_roaming(roaming, local, fam) == local / "Packages" / fam / "LocalCache" / "Roaming"
    assert isinstance(pu.package_family(), str)


def test_the_work_folder_is_short_and_outside_app_data():
    """12-11: copying the runtime into the Store package folder hit the 260-character limit ('WinError 3')."""
    live = str(pu.LIVE_DIR).lower()
    for var in ("APPDATA", "LOCALAPPDATA"):
        if os.environ.get(var):
            assert not live.startswith(os.environ[var].lower()), live
    deepest = pu.LIVE_DIR / "check" / "runtime" / "Lib" / "site-packages" / ("x" * 150)
    assert len(str(deepest)) < 260, len(str(deepest))


def test_what_the_publisher_writes_is_seen_by_the_programs_it_starts(tmp_path):
    """A file under the publisher's own folder is there for a child process too (as cargo and the check need)."""
    fam = pu.package_family()
    base = pu.real_roaming(tmp_path / "Roaming", Path(os.environ.get("LOCALAPPDATA", tmp_path)), fam)
    if fam:  # this Python is a Store Python: prove it on the real package folder, then clean up
        probe = base / pu.NAME / f"child-view-{os.getpid()}.txt"
    else:
        probe = tmp_path / "Roaming" / pu.NAME / "child-view.txt"
    probe.parent.mkdir(parents=True, exist_ok=True)
    probe.write_text("seen", encoding="utf-8")
    try:
        r = subprocess.run(["cmd", "/c", "type", str(probe)], capture_output=True, text=True)
        assert r.stdout.strip() == "seen", r.stderr
    finally:
        probe.unlink()


def test_not_on_master_is_skipped(env):
    git(env.repo, "checkout", "-q", "-b", "trial")
    assert run(env) == "skipped: not on the main branch"
    assert released(env) == []


def test_a_main_branch_publishes_like_master(env):
    """The real code repository's main line is called "main" (the publisher once looked for "master" only)."""
    git(env.repo, "branch", "-m", "main")
    assert run(env).startswith("published")
    assert any(n.endswith(".zip") for n in released(env))


def test_no_reference_runtime_is_skipped(env):
    shutil.rmtree(pu.LIVE_DIR / "reference")  # before the first --setup
    make_packaged(env.repo / "dist" / pu.NAME, "cd" * 32)  # a package built in dist\ is no reference: only --setup's
    assert pu.reference_runtime() == pu.LIVE_DIR / "reference"
    assert run(env) == "skipped: no reference runtime"
    (pu.LIVE_DIR / "reference" / "runtime").mkdir(parents=True)  # a reference folder without the exe and Python
    assert run(env, 1) == "skipped: no reference runtime"
    assert released(env) == [] and record(env) is None
    assert log_lines(env)[-1].endswith("skipped: no reference runtime")
    other = make_packaged(env.tmp / "other", "ef" * 32)  # --reference <folder> overrides it
    assert run(env, 2, reference=other).startswith("published ")
    assert manifest(env).runtime_id == "ef" * 32


def test_stale_lock_is_taken_over(env):
    lock = env.gitdir / "live-update.lock"
    lock.write_text("4242 left over")
    assert run(env) == "skipped: busy: another publish runs"  # a fresh lock: another run is at it
    old = time.time() - 16 * 60
    os.utime(lock, (old, old))
    assert run(env, 1).startswith("published ")
    assert not lock.exists()


# ---------------------------------------------------------------------------------------------- the check
def test_failed_check_uploads_nothing(env):
    out = run(env, check=failing_check)
    assert out.startswith("check failed: ") and "boom" in out
    assert released(env) == [] and record(env) is None
    assert "check failed" in log_lines(env)[-1] and len(log_lines(env)) == 1
    change_app(env.repo, 43)
    assert run(env, 1).startswith("published ")
    before = {n: (env.target.path / n).read_bytes() for n in released(env)}
    rec = record(env)
    change_app(env.repo, 44)
    assert run(env, 2, check=failing_check).startswith("check failed: ")
    assert record(env) == rec
    assert {n: (env.target.path / n).read_bytes() for n in released(env)} == before


def test_a_failed_commit_is_tried_again_after_an_hour(env):
    assert run(env, check=failing_check).startswith("check failed: ")
    calls = []

    def counting(app, check_dir):
        calls.append(app)
        return passing_check(app, check_dir)

    out = run(env, 1, check=counting)
    assert out.startswith("skipped: ") and "check failed" in out and calls == []
    failed = env.gitdir / "live-update-failed.json"
    data = json.loads(failed.read_text(encoding="utf-8"))
    data["at"] -= 3601
    failed.write_text(json.dumps(data), encoding="utf-8")
    assert run(env, 2, check=counting).startswith("published ") and len(calls) == 1
    assert not failed.exists()


def test_a_file_changed_during_the_check_is_not_published(env):
    def changing(app, check_dir):
        passing_check(app, check_dir)
        with open(check_dir / "app" / "postterra_sketchmapper" / "core.py", "a", encoding="utf-8") as f:
            f.write("# changed by the run\n")
        return True, "UPDATE CHECK OK"

    out = run(env, check=changing)
    assert out.startswith("failed: ") and "core.py" in out
    assert released(env) == [] and record(env) is None


def test_files_the_check_wrote_are_not_packed(env):
    def writing(app, check_dir):
        passing_check(app, check_dir)
        (check_dir / "app" / "postterra_sketchmapper" / "drawn_ahead.png").write_bytes(b"png")
        return True, "UPDATE CHECK OK"

    assert run(env, check=writing).startswith("published ")
    with zipfile.ZipFile(env.target.path / manifest(env).zip) as z:
        names = z.namelist()
    assert "postterra_sketchmapper/core.py" in names and "postterra_sketchmapper/drawn_ahead.png" not in names


MAIN_OK = """\
import os
from pathlib import Path
Path(os.environ["POSTTERRA_START_CHECK"]).write_text("START CHECK OK\\n", encoding="utf-8")
"""


@pytest.fixture
def standin(monkeypatch, tmp_path):
    """check() with this Python standing in for the packaged runtime: it compiles the app and starts it as
    `-m postterra_sketchmapper` would (the stand-in app's __main__ plays gui.main's check, START_OK by default)."""
    monkeypatch.setattr(pu, "_check_python", lambda check_dir: Path(sys.executable))

    def start(check_dir):
        app = str(Path(check_dir) / "app")
        return [sys.executable, "-c", f"import sys, runpy; sys.path.insert(0, {app!r}); "
                                      "runpy.run_module('postterra_sketchmapper', run_name='__main__', alter_sys=True)"]

    monkeypatch.setattr(pu, "_check_command", start)
    app = tmp_path / "build" / "app"
    pkg = app / "postterra_sketchmapper"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    (pkg / "core.py").write_text("X = 1\n")
    (pkg / "__main__.py").write_text(MAIN_OK)
    (pkg / "BUILD.txt").write_text("build=b\ncommit=c\nbuilt_at=t\n")
    check_dir = tmp_path / "check"
    check_dir.mkdir()
    return SimpleNamespace(app=app, check_dir=check_dir, main=pkg / "__main__.py")


def test_check_compiles_starts_and_lists_the_files(standin):
    (standin.check_dir / "app" / "old").mkdir(parents=True)  # the last check's app goes
    ok, text = pu.check(standin.app, standin.check_dir)
    assert ok, text
    assert text == "START CHECK OK"
    assert sorted(pu.checked_files(standin.check_dir)) == [
        "postterra_sketchmapper/BUILD.txt", "postterra_sketchmapper/__init__.pyc", "postterra_sketchmapper/__main__.pyc",
        "postterra_sketchmapper/core.pyc"]
    assert not list((standin.check_dir / "app").rglob("*.py"))


def test_check_starts_the_app_the_real_way():
    """The packaged exe with python's -m: __main__.py, the start card and gui.main, as a click starts it (the
    launcher passes -m on untouched: no swap, no counting)."""
    assert pu._check_command(Path("C:/check")) == [str(Path("C:/check") / f"{pu.NAME}.exe"), "-m",
                                                   "postterra_sketchmapper"]
    assert pu.START_CHECK_ENV == "POSTTERRA_START_CHECK" and pu.START_OK == "START CHECK OK"
    from postterra_sketchmapper import start_check

    assert (start_check.ENV, start_check.OK) == (pu.START_CHECK_ENV, pu.START_OK)


def test_check_runs_offscreen_with_updates_off(standin):
    standin.main.write_text(MAIN_OK.replace(
        '"START CHECK OK\\n"', '"START CHECK OK\\nenv " + os.environ["QT_QPA_PLATFORM"] + " " + '
                               'os.environ["POSTTERRA_NO_UPDATES"]'))
    ok, text = pu.check(standin.app, standin.check_dir)
    assert ok and "env offscreen 1" in text, text


def test_a_broken_main_is_refused(standin):
    """A slip in __main__.py (before gui.main) is caught: the build is not published."""
    standin.main.write_text('raise RuntimeError("this build is broken on purpose")\n' + MAIN_OK)
    ok, text = pu.check(standin.app, standin.check_dir)
    assert not ok and "broken on purpose" in text and "before its check had run" in text, text


def test_a_failed_start_check_is_refused_with_what_it_said(standin):
    standin.main.write_text(MAIN_OK.replace(
        "START CHECK OK\\n", "START CHECK FAILED\\nAssertionError: the saved project opened with 0 buildings\\n") +
        "raise SystemExit(1)\n")
    ok, text = pu.check(standin.app, standin.check_dir)
    assert not ok and text.startswith("START CHECK FAILED") and "0 buildings" in text, text


def test_a_start_that_ends_without_its_check_is_refused(standin):
    standin.main.write_text("print('started, but never checked')\n")
    ok, text = pu.check(standin.app, standin.check_dir)
    assert not ok and "never checked" in text and "before its check had run" in text, text
    standin.main.write_text("")
    ok, text = pu.check(standin.app, standin.check_dir)
    assert not ok and "wrote no result" in text, text
    standin.main.write_text(MAIN_OK + "raise SystemExit(5)\n")
    ok, text = pu.check(standin.app, standin.check_dir)
    assert not ok and "code 5 after its check had passed" in text, text


def test_check_says_a_new_setup_is_needed(standin):
    standin.main.write_text("import a_library_the_runtime_lacks\n")
    assert pu.check(standin.app, standin.check_dir) == (False, "needs a new setup: a_library_the_runtime_lacks")


def test_the_apps_own_missing_module_is_a_normal_failure(standin):
    """M4: a module of the app itself that is missing is a slip in the code, not a library a new setup brings."""
    standin.main.write_text("import postterra_sketchmapper.gone_away\n")
    ok, text = pu.check(standin.app, standin.check_dir)
    assert not ok and not text.startswith("needs a new setup") and "gone_away" in text, text
    assert pu._missing_library("ModuleNotFoundError: No module named 'postterra_sketchmapper.ui.x'") is None
    assert pu._missing_library("ModuleNotFoundError: No module named 'pyproj'") == "pyproj"


def test_check_fails_when_the_run_changes_the_apps_files(standin):
    build_txt = standin.check_dir / "app" / "postterra_sketchmapper" / "BUILD.txt"
    standin.main.write_text(f"open(r'{build_txt}', 'a').write('x')\n" + MAIN_OK)
    ok, text = pu.check(standin.app, standin.check_dir)
    assert not ok and "BUILD.txt" in text


def test_check_fails_when_the_code_does_not_compile(standin):
    (standin.app / "postterra_sketchmapper" / "core.py").write_text("def broken(:\n")
    ok, text = pu.check(standin.app, standin.check_dir)
    assert not ok and "compile" in text


def test_check_has_a_time_limit(standin):
    standin.main.write_text("import time; time.sleep(60)\n")
    t = time.monotonic()
    ok, text = pu.check(standin.app, standin.check_dir, timeout=2)
    assert not ok and "longer than" in text and time.monotonic() - t < 40


@pytest.mark.skipif(os.environ.get("POSTTERRA_SLOW_TESTS") != "1",
                    reason="opens the app offscreen on the packaged runtime for minutes (POSTTERRA_SLOW_TESTS=1)")
def test_real_check_on_the_packaged_runtime(tmp_path):
    """The real thing on dist\\'s packaged exe and runtime with this folder's app: the start check (the exe with
    -m postterra_sketchmapper, gui.main's check mode), then the updater check (the exe's -c mode)."""
    dist = ROOT / "dist" / pu.NAME
    if not pu.is_packaged(dist):
        pytest.skip("no packaged app in dist")
    check_dir = tmp_path / "check"
    pu.sync_check_dir(dist, check_dir, pu.reference_id(dist))
    work = tmp_path / "work"
    bp.build_app(work, ROOT / "postterra_sketchmapper")
    t = time.monotonic()
    ok, text = pu.check(work / "app", check_dir)
    assert ok, text
    assert text == pu.START_OK and time.monotonic() - t < 180
    assert pu.checked_files(check_dir)
    for pyc in (check_dir / "app").rglob("*.pyc"):  # I2: no folder of this PC in the compiled files
        name = marshal.loads(pyc.read_bytes()[16:]).co_filename
        assert name.startswith("app\\") and str(tmp_path) not in name, (pyc, name)
    data, sig, build = signed_list()
    ok, text = pu.updater_check(check_dir, data, sig, pu.UPDATES_URL, build)
    if not any(liveupdate.PUBLIC_KEY):  # the source still has the all-zero placeholder: no build may go out yet
        assert not ok and "built-in key does not take" in text, text
    # with this run's key built in (liveupdate compiled again by the packaged Python) the same build passes
    fix = tmp_path / "fix" / "app" / "postterra_sketchmapper"
    fix.mkdir(parents=True)
    src = (ROOT / "postterra_sketchmapper" / "liveupdate.py").read_text(encoding="utf-8")
    src = re.sub(r"^PUBLIC_KEY\b.*$", f'PUBLIC_KEY: bytes = bytes.fromhex("{PUBLIC.hex()}")', src, count=1, flags=re.M)
    (fix / "liveupdate.py").write_text(src, encoding="utf-8")
    bp.make_sourceless(fix.parent, check_dir / "runtime" / "python.exe")
    shutil.copy2(fix / "liveupdate.pyc", check_dir / "app" / "postterra_sketchmapper" / "liveupdate.pyc")
    ok, text = pu.updater_check(check_dir, data, sig, pu.UPDATES_URL, build)
    assert ok and pu.UPDATER_OK in text, text


# ---------------------------------------------------------------------------------------------- can it update?
LIVEUPDATE_FILES = ("__init__.py", "ed25519.py", "liveupdate.py", "ui/__init__.py", "ui/store.py", "ui/updatechip.py")


@pytest.fixture
def checked(monkeypatch, tmp_path):
    """check_dir\\app as a check leaves it (compiled, no source) with the app's own liveupdate, ed25519 and updater,
    its built-in key set to this run's key; updater_check runs it on this Python (the packaged exe's -c mode)."""
    def build(key: bytes = PUBLIC, url: str | None = None, updatechip: str | None = None):
        check_dir = tmp_path / f"check{len(list(tmp_path.glob('check*')))}"
        pkg = check_dir / "app" / "postterra_sketchmapper"
        for rel in LIVEUPDATE_FILES:
            (pkg / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / "postterra_sketchmapper" / rel, pkg / rel)
        lu = (pkg / "liveupdate.py").read_text(encoding="utf-8")
        lu, n = re.subn(r"^PUBLIC_KEY\b.*$", f'PUBLIC_KEY: bytes = bytes.fromhex("{key.hex()}")', lu, count=1,
                        flags=re.M)
        assert n == 1 and f'BASE_URL = "{pu.UPDATES_URL}"' in lu
        if url is not None:
            lu = lu.replace(f'BASE_URL = "{pu.UPDATES_URL}"', f'BASE_URL = "{url}"')
        (pkg / "liveupdate.py").write_text(lu, encoding="utf-8")
        if updatechip is not None:
            (pkg / "ui" / "updatechip.py").write_text(updatechip, encoding="utf-8")
        bp.make_sourceless(check_dir / "app", Path(sys.executable))
        return check_dir

    def run_it(check_dir):
        app = str(Path(check_dir) / "app")
        return [sys.executable, "-c", f"import sys; sys.path.insert(0, {app!r})\n" + pu.UPDATER_CODE]

    monkeypatch.setattr(pu, "_updater_command", run_it)
    return build


def signed_list(build="2026-12-10T1505Z-abcdef0", seed=SEED):
    data = (json.dumps({"format": 1, "build": build, "version": "0.1.0", "commit": "abcdef0" * 5,
                        "built_at": "2026-12-10T15:05:12Z", "runtime_id": RUNTIME_ID, "zip": f"app-{build}.zip",
                        "size": 10, "sha256": "0" * 64, "setup": None}, indent=1) + "\n").encode()
    return data, ed25519.sign(seed, data).hex().encode("ascii"), build


def test_updater_check_passes_a_build_that_can_update(checked):
    data, sig, build = signed_list()
    ok, text = pu.updater_check(checked(), data, sig, pu.UPDATES_URL, build)
    assert ok and pu.UPDATER_OK in text, text


def test_updater_check_refuses_a_key_that_does_not_match_the_signing_key(checked):
    data, sig, build = signed_list()
    other = ed25519.public_key(bytes(range(2, 34)))
    ok, text = pu.updater_check(checked(key=other), data, sig, pu.UPDATES_URL, build)
    assert not ok and "built-in key does not take" in text, text
    ok, text = pu.updater_check(checked(key=bytes(32)), data, sig, pu.UPDATES_URL, build)  # the all-zero placeholder
    assert not ok and "built-in key does not take" in text, text


def test_updater_check_refuses_another_address(checked):
    data, sig, build = signed_list()
    ok, text = pu.updater_check(checked(url="https://example.invalid/updates/"), data, sig, pu.UPDATES_URL, build)
    assert not ok and "looks for updates at https://example.invalid/updates/" in text, text
    # a --folder run may expect another address: whatever the run is set up to expect
    ok, text = pu.updater_check(checked(url="http://127.0.0.1:8765/"), data, sig, "http://127.0.0.1:8765/", build)
    assert ok, text


def test_updater_check_refuses_an_updater_that_does_not_import(checked):
    data, sig, build = signed_list()
    broken = 'raise ImportError("the updater is broken on purpose")\n'
    ok, text = pu.updater_check(checked(updatechip=broken), data, sig, pu.UPDATES_URL, build)
    assert not ok and "broken on purpose" in text, text


def test_a_build_that_cannot_update_is_not_published(env, checked, monkeypatch):
    """The whole run: after signing, the checked build's own updater is asked; on a refusal nothing goes up."""
    monkeypatch.setattr(pu, "updater_check", REAL_UPDATER_CHECK)

    def check_with_its_updater(key):
        def check_fn(app, check_dir):
            ok, text = passing_check(app, check_dir)
            made = checked(key=key)
            shutil.copytree(made / "app", check_dir / "app", dirs_exist_ok=True)  # its updater beside the app
            pu.record_files(check_dir)
            return ok, text
        return check_fn

    out = run(env, check=check_with_its_updater(ed25519.public_key(bytes(range(2, 34)))))
    assert out.startswith("check failed: the new build could not take later updates: ") and "built-in key" in out
    assert released(env) == [] and record(env) is None
    assert "could not take later updates" in log_lines(env)[-1]
    change_app(env.repo, 43)  # the key put right
    out = run(env, 1, check=check_with_its_updater(PUBLIC))
    assert out.startswith("published "), out
    assert manifest(env).build == record(env)["build"]


# ---------------------------------------------------------------------------------------------- what is published
def test_upload_order_zip_sig_manifest(env):
    assert run(env).startswith("published ")
    zip1 = next(n for n in released(env) if n.endswith(".zip"))
    assert env.target.calls == [("upload", zip1), ("upload", "manifest.json.sig"), ("upload", "manifest.json")]
    env.target.calls.clear()
    change_app(env.repo, 43)
    assert run(env, 1).startswith("published ")
    zip2 = manifest(env).zip
    assert zip2 != zip1
    assert env.target.calls == [("upload", zip2), ("delete", "manifest.json.sig"), ("upload", "manifest.json.sig"),
                                ("delete", "manifest.json"), ("upload", "manifest.json")]


def test_the_updater_is_asked_after_signing_and_before_any_upload(env):
    seen = []

    class Watching(pu.FolderTarget):
        def upload(self, name, data):
            seen.append(("upload", name, len(UPDATER_CALLS)))
            super().upload(name, data)

    env.target = Watching(env.target.path)
    assert run(env).startswith("published ")
    assert len(UPDATER_CALLS) == 1 and UPDATER_CALLS[0] == (pu.LIVE_DIR / "check", manifest(env).build)
    assert seen and all(n == 1 for *_, n in seen)  # every upload came after the updater said yes


def test_the_order_of_builds_never_goes_back(env):
    """M7: built_at is at least a minute after the last published one (a PC clock set back, two runs a minute)."""
    assert run(env, 10).startswith("published ")
    first = manifest(env)
    assert first.built_at == "2026-12-10T15:15:12Z" and record(env)["built_at"] == first.built_at
    change_app(env.repo, 43)
    assert run(env, 0).startswith("published ")  # the clock went back ten minutes
    second = manifest(env)
    assert second.built_at == "2026-12-10T15:16:12Z" and second.build.startswith("2026-12-10T1516Z-")
    assert liveupdate.newer(second, first.built_at)  # installed apps take it
    change_app(env.repo, 44)
    assert run(env, 11).startswith("published ")  # the same minute as the one before
    assert manifest(env).built_at == "2026-12-10T15:17:12Z" and liveupdate.newer(manifest(env), second.built_at)
    change_app(env.repo, 45)
    assert run(env, 30).startswith("published ")  # later: its own time
    assert manifest(env).built_at == "2026-12-10T15:35:12Z"
    assert pu.built_at_after(T0, None) == T0 and pu.built_at_after(T0, "not a time") == T0


def test_the_expected_address_is_the_apps_own(env):
    assert pu.UPDATES_URL == liveupdate.BASE_URL == \
        f"https://github.com/{pu.UPDATES_REPO}/releases/download/{pu.UPDATES_TAG}/"
    asked = []
    out = pu.publish(env.repo, env.target, SEED, check_fn=passing_check, now=T0, expect_url="http://127.0.0.1:9/",
                     updater_fn=lambda *a: asked.append(a[3]) or (False, "it looks for updates elsewhere"))
    assert asked == ["http://127.0.0.1:9/"] and out.startswith("check failed: the new build could not take")
    assert released(env) == []


def test_only_three_zips_kept(env):
    zips = []
    for i in range(5):
        if i:
            change_app(env.repo, 100 + i)
        assert run(env, 10 * i).startswith("published ")
        zips.append(manifest(env).zip)
    assert [n for n in released(env) if n.endswith(".zip")] == sorted(zips[-3:])
    assert ("delete", zips[0]) in env.target.calls and ("delete", zips[1]) in env.target.calls
    assert sorted(released(env)) == sorted(zips[-3:] + ["manifest.json", "manifest.json.sig"])


def test_manifest_is_signed_and_parses(env):
    out = run(env)
    data = (env.target.path / "manifest.json").read_bytes()
    sig = (env.target.path / "manifest.json.sig").read_bytes()
    assert re.fullmatch(rb"[0-9a-f]{128}", sig)
    m = liveupdate.parse_manifest(data, sig, public=PUBLIC)
    head = git(env.repo, "rev-parse", "HEAD")
    assert m.build == bp.build_stamp(head, T0) == f"2026-12-10T1505Z-{head[:7]}"
    assert out.startswith(f"published {m.build} ")
    assert (m.commit, m.built_at, m.version, m.runtime_id, m.setup) == (
        head, "2026-12-10T15:05:12Z", "0.1.0", RUNTIME_ID, None)
    z = env.target.path / m.zip
    assert z.stat().st_size == m.size and hashlib.sha256(z.read_bytes()).hexdigest() == m.sha256
    with pytest.raises(liveupdate.UpdateError):
        liveupdate.parse_manifest(data.replace(b"0.1.0", b"0.1.1"), sig, public=PUBLIC)
    # the zip unpacks as the app folder, with this build's BUILD.txt
    liveupdate.safe_unpack(z, env.tmp / "install" / "app")
    assert liveupdate.current_build(env.tmp / "install") == {"build": m.build, "commit": head,
                                                             "built_at": m.built_at}
    assert (env.tmp / "install" / "app" / "postterra_sketchmapper" / "core.py").is_file()
    assert record(env)["commit"] == head and record(env)["build"] == m.build


def test_pack_is_repeatable(tmp_path):
    app = tmp_path / "app"
    (app / "postterra_sketchmapper" / "ui").mkdir(parents=True)
    (app / "postterra_sketchmapper" / "b.pyc").write_bytes(b"b" * 500)
    (app / "postterra_sketchmapper" / "a.pyc").write_bytes(b"a" * 500)
    (app / "postterra_sketchmapper" / "ui" / "c.pyc").write_bytes(b"c" * 500)
    one = pu.pack(app, tmp_path / "one.zip")
    later = time.time() + 5000
    for p in app.rglob("*"):
        os.utime(p, (later, later))
    two = pu.pack(app, tmp_path / "two.zip")
    assert one == two
    assert one == ((tmp_path / "one.zip").stat().st_size,
                   hashlib.sha256((tmp_path / "one.zip").read_bytes()).hexdigest())
    with zipfile.ZipFile(tmp_path / "one.zip") as z:
        names = z.namelist()
        assert names == sorted(names) == ["postterra_sketchmapper/a.pyc", "postterra_sketchmapper/b.pyc",
                                          "postterra_sketchmapper/ui/c.pyc"]
        assert all(i.date_time == (1980, 1, 1, 0, 0, 0) and i.compress_type == zipfile.ZIP_DEFLATED
                   for i in z.infolist())


def test_setup_is_in_every_manifest(env):
    setup = {"file": "PostTerra-SketchMapper-Setup-0.1.0.exe", "runtime_id": RUNTIME_ID, "size": 10,
             "sha256": "0" * 64}
    (pu.LIVE_DIR / "reference" / "setup.json").write_text(json.dumps(setup), encoding="utf-8")
    assert run(env).startswith("published ")
    assert manifest(env).setup == setup
    change_app(env.repo, 43)
    assert run(env, 1).startswith("published ")
    assert manifest(env).setup == setup


def test_setup_option_uploads_the_setup_and_publishes_on_its_runtime(env):
    assert run(env).startswith("published ")
    dist = env.tmp / "copy" / "dist"
    make_packaged(dist / pu.NAME, "cd" * 32)
    exe = dist / "PostTerra-SketchMapper-Setup-0.2.0.exe"
    exe.write_bytes(b"setup bytes")
    out = pu.add_setup(exe, env.repo, env.target, SEED, check_fn=passing_check, now=T0 + timedelta(minutes=5))
    assert out.startswith("published "), out  # the same commit, but a new runtime and setup: published again
    assert (env.target.path / exe.name).read_bytes() == b"setup bytes"
    m = manifest(env)
    assert m.runtime_id == "cd" * 32
    assert m.setup == {"file": exe.name, "runtime_id": "cd" * 32, "size": 11,
                       "sha256": hashlib.sha256(b"setup bytes").hexdigest()}
    ref = pu.LIVE_DIR / "reference"
    assert pu.reference_runtime() == ref and pu.is_packaged(ref)
    assert json.loads((ref / "setup.json").read_text(encoding="utf-8")) == m.setup
    assert (ref / "runtime" / "runtime-id.txt").read_text().strip() == "cd" * 32
    assert run(env, 6) == "skipped: unchanged"
    assert any("PostTerra-SketchMapper-Setup-0.2.0.exe" in ln for ln in log_lines(env))


def test_setup_waits_for_a_running_publish(env):
    dist = env.tmp / "copy" / "dist"
    make_packaged(dist / pu.NAME, "cd" * 32)
    exe = dist / "PostTerra-SketchMapper-Setup-0.2.0.exe"
    exe.write_bytes(b"setup bytes")
    (env.gitdir / "live-update.lock").write_text("4242 a publish at work")
    with pytest.raises(pu.PublishError, match="try --setup again"):
        pu.add_setup(exe, env.repo, env.target, SEED, check_fn=passing_check)
    assert released(env) == [] and pu.reference_id(pu.LIVE_DIR / "reference") == RUNTIME_ID


def test_command_line_publishes_into_a_folder(env, monkeypatch, capsys):
    monkeypatch.setattr(pu, "check", passing_check)
    assert pu.main(["--make-key"]) == 0
    pub = capsys.readouterr().out
    seed = pu.read_key()
    assert ed25519.public_key(seed).hex() in pub and seed.hex() not in pub
    folder = env.tmp / "served"
    assert pu.main([str(env.repo), "--folder", str(folder)]) == 0
    assert capsys.readouterr().out.splitlines()[-1].startswith("published ")  # after build_package's own lines
    data, sig = (folder / "manifest.json").read_bytes(), (folder / "manifest.json.sig").read_bytes()
    assert liveupdate.parse_manifest(data, sig, public=ed25519.public_key(seed)).commit == git(env.repo, "rev-parse",
                                                                                              "HEAD")


# ---------------------------------------------------------------------------------------------- the build
def test_prepare_builds_the_commit_and_takes_the_matching_engine(env, monkeypatch):
    crate = env.repo / "rust"
    (crate / "src").mkdir(parents=True)
    (crate / "Cargo.toml").write_text('[package]\nname = "core"\n')
    (crate / "src" / "lib.rs").write_text("// engine\n")
    head = commit_all(env.repo, "engine")
    pkg = env.repo / "postterra_sketchmapper"
    (pkg / "_core.pyd").write_bytes(b"engine built from this source")  # not in git, like the real one
    (pkg / "_core.pyd.stamp").write_text(build_rust.rust_source_hash(crate) + "\n")
    (pkg / "core.py").write_text("def answer():\n    return 'not committed'\n")
    built = []

    def cargo(crate_dir, dest):
        built.append(crate_dir)
        dest.write_bytes(b"fresh build")

    monkeypatch.setattr(pu, "_cargo_build", cargo)
    app = pu.prepare(env.repo, head, env.tmp / "work1", now=T0)
    out = app / "postterra_sketchmapper"
    assert (out / "_core.pyd").read_bytes() == b"engine built from this source" and built == []
    assert "return 42" in (out / "core.py").read_text()  # the commit, not the working folder
    with zipfile.ZipFile(out / bp.SOURCE_ZIP) as z:  # GPL: the source of the commit goes with the update
        names = set(z.namelist())
        assert "return 42" in z.read("postterra-sketchmapper/postterra_sketchmapper/core.py").decode()
    assert "postterra-sketchmapper/rust/src/lib.rs" in names and not any(n.endswith(".pyd") for n in names)
    assert liveupdate.current_build(app.parent) == {"build": bp.build_stamp(head, T0), "commit": head,
                                                    "built_at": "2026-12-10T15:05:12Z"}
    (crate / "src" / "lib.rs").write_text("// engine 2\n")
    head2 = commit_all(env.repo, "engine 2")
    app2 = pu.prepare(env.repo, head2, env.tmp / "work2", now=T0)
    assert (app2 / "postterra_sketchmapper" / "_core.pyd").read_bytes() == b"fresh build" and len(built) == 1


def commit_dated(repo, message, when):
    """Commit everything with this author and committer time (git archive dates the files with it)."""
    env = dict(os.environ, GIT_AUTHOR_DATE=when, GIT_COMMITTER_DATE=when)
    for args in (["add", "-A"], ["commit", "-q", "-m", message]):
        r = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, env=env)
        assert r.returncode == 0, r.stderr
    return git(repo, "rev-parse", "HEAD")


def test_engine_is_built_from_each_commits_rust_even_when_dated_earlier(env, monkeypatch):
    crate = env.repo / "rust"
    (crate / "src").mkdir(parents=True)
    (crate / "Cargo.toml").write_text('[package]\nname = "core"\n')
    lib = crate / "src" / "lib.rs"

    def rust_commit(n, when):
        lib.write_text(f"// engine {n}\n")
        return commit_dated(env.repo, f"engine {n}", when)

    first = rust_commit(1, "2026-12-01T12:00:00+00:00")
    second = rust_commit(2, "2026-12-01T11:00:00+00:00")  # e.g. rebased onto, or a PC whose clock is behind
    cargo = {"runs": 0}

    def fake_cargo(crate_dir, dest):
        """Like cargo: the last build's output stays unless a source file is newer than that build."""
        newest = max(p.stat().st_mtime for p in crate_dir.rglob("*") if p.is_file())
        if "built" not in cargo or newest > cargo["built"]:
            cargo["dll"] = f"engine for {build_rust.rust_source_hash(crate_dir)}"
            cargo["built"] = time.time()
            cargo["runs"] += 1
        dest.write_text(cargo["dll"])

    monkeypatch.setattr(pu, "_cargo_build", fake_cargo)

    def engine(commit, work):
        app = pu.prepare(env.repo, commit, env.tmp / work, now=T0)
        src = env.tmp / work / "src" / "rust"
        return (app / "postterra_sketchmapper" / "_core.pyd").read_text(), build_rust.rust_source_hash(src)

    got, want = engine(first, "w1")
    assert got == f"engine for {want}"
    got2, want2 = engine(second, "w2")
    assert want2 != want and got2 == f"engine for {want2}", "the first commit's engine shipped with the second"
    assert cargo["runs"] == 2
    assert engine(first, "w3") == (got, want) and cargo["runs"] == 2  # the same source again: from the cache
    cache = pu.LIVE_DIR / "rust-cache"
    assert sorted(d.name for d in cache.iterdir()) == sorted([want, want2])
    want3 = engine(rust_commit(3, "2026-12-01T13:00:00+00:00"), "w4")[1]
    want4 = engine(rust_commit(4, "2026-12-01T14:00:00+00:00"), "w5")[1]
    # the newest three stay: engines 4 and 3, and engine 1 (used again since engine 2 was built)
    assert sorted(d.name for d in cache.iterdir()) == sorted([want4, want3, want])


# ---------------------------------------------------------------------------------------------- keys and secrets
def test_make_key_refuses_to_overwrite(env):
    pub = pu.make_key()
    text = pu.KEY_PATH.read_text(encoding="ascii")
    assert re.fullmatch(r"[0-9a-f]{64}", text)
    assert ed25519.public_key(bytes.fromhex(text)).hex() == pub
    assert pu.read_key() == bytes.fromhex(text)
    with pytest.raises(pu.PublishError) as e:
        pu.make_key()
    assert text not in str(e.value)
    assert pu.KEY_PATH.read_text(encoding="ascii") == text


class FakeResponse:
    def __init__(self, body: bytes):
        self.body, self.status = body, 200

    def read(self):
        return self.body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeGitHub:
    """Stands in for urllib's urlopen: answers from a table, 404 for anything else."""

    def __init__(self, routes):
        self.routes, self.calls = routes, []

    def __call__(self, req, timeout=None):
        method, url = req.get_method(), req.full_url
        self.calls.append(SimpleNamespace(method=method, url=url, data=req.data,
                                          headers={k.lower(): v for k, v in req.header_items()}))
        status, body = self.routes.get((method, url), (404, {"message": "Not Found"}))
        raw = b"" if body is None else json.dumps(body).encode()
        if status >= 400:
            raise urllib.error.HTTPError(url, status, "Not Found", {}, io.BytesIO(raw))
        return FakeResponse(raw)


API = "https://api.github.com"
UPDATES = f"{API}/repos/Anthony03s/postterra-sketchmapper-updates"


def test_github_target_speaks_the_release_api():
    upload_url = ("https://uploads.github.com/repos/Anthony03s/postterra-sketchmapper-updates/releases/77/assets"
                  "?name=manifest.json.sig")
    gh = FakeGitHub({
        ("GET", f"{UPDATES}/releases/tags/live"): (200, {"id": 77, "assets": [{"name": "manifest.json", "id": 5}]}),
        ("POST", upload_url): (201, {"id": 9}),
        ("DELETE", f"{UPDATES}/releases/assets/5"): (204, None),
    })
    t = pu.GitHubTarget(TOKEN, opener=gh)
    assert t.assets() == {"manifest.json": 5}
    t.upload("manifest.json.sig", b"ab" * 64)
    t.delete(5)
    assert [(c.method, c.url) for c in gh.calls] == [("GET", f"{UPDATES}/releases/tags/live"), ("POST", upload_url),
                                                     ("DELETE", f"{UPDATES}/releases/assets/5")]
    assert gh.calls[1].headers["content-type"] == "application/octet-stream" and gh.calls[1].data == b"ab" * 64
    assert all(c.headers["authorization"] == f"Bearer {TOKEN}" for c in gh.calls)
    with pytest.raises(pu.PublishError) as e:
        t.delete(6)
    assert "404" in str(e.value) and TOKEN not in str(e.value)


def test_create_is_idempotent():
    fresh = FakeGitHub({
        ("GET", f"{API}/user"): (200, {"login": "Anthony03s"}),
        ("POST", f"{API}/user/repos"): (201, {"full_name": "Anthony03s/postterra-sketchmapper-updates"}),
        ("PUT", f"{UPDATES}/contents/README.md"): (201, {}),
        ("POST", f"{UPDATES}/releases"): (201, {"id": 1}),
    })
    pu.create_updates_repo(TOKEN, opener=fresh)
    sent = {(c.method, c.url): c.data for c in fresh.calls if c.method != "GET"}
    assert set(sent) == {("POST", f"{API}/user/repos"), ("PUT", f"{UPDATES}/contents/README.md"),
                         ("POST", f"{UPDATES}/releases")}
    made = json.loads(sent["POST", f"{API}/user/repos"])
    assert made["name"] == "postterra-sketchmapper-updates" and made["private"] is False
    readme = base64.b64decode(json.loads(sent["PUT", f"{UPDATES}/contents/README.md"])["content"]).decode()
    assert "PostTerra SketchMapper" in readme and "SOURCE-CODE.zip" in readme  # GPL: the source goes with each update
    assert json.loads(sent["POST", f"{UPDATES}/releases"])["tag_name"] == "live"
    there = FakeGitHub({
        ("GET", UPDATES): (200, {"private": False}),
        ("GET", f"{UPDATES}/contents/README.md"): (200, {}),
        ("GET", f"{UPDATES}/releases/tags/live"): (200, {"id": 1, "assets": []}),
    })
    pu.create_updates_repo(TOKEN, opener=there)
    assert there.calls and all(c.method == "GET" for c in there.calls)
    other_user = FakeGitHub({("GET", f"{API}/user"): (200, {"login": "someone-else"})})
    with pytest.raises(pu.PublishError):
        pu.create_updates_repo(TOKEN, opener=other_user)
    assert all(c.method == "GET" for c in other_user.calls)


def test_token_comes_from_git_credential(monkeypatch):
    seen = {}

    def fake_run(cmd, **kw):
        seen.update(cmd=cmd, input=kw.get("input"), env=kw.get("env"))
        return subprocess.CompletedProcess(cmd, 0, f"protocol=https\nhost=github.com\nusername=a\npassword={TOKEN}\n",
                                           "")

    monkeypatch.setattr(pu.subprocess, "run", fake_run)
    assert pu.token_from_git() == TOKEN
    assert seen["cmd"][-2:] == ["credential", "fill"] and seen["input"] == "protocol=https\nhost=github.com\n\n"
    assert seen["env"]["GIT_TERMINAL_PROMPT"] == "0"
    monkeypatch.setattr(pu.subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(cmd, 128, "", "fatal"))
    with pytest.raises(pu.PublishError, match="no GitHub sign-in"):
        pu.token_from_git()


def test_secrets_never_logged(env):
    assert run(env).startswith("published ")
    change_app(env.repo, 43)

    def refusing(req, timeout=None):
        raise urllib.error.HTTPError(req.full_url, 401, "Unauthorized", {}, io.BytesIO(b'{"message": "Bad creds"}'))

    out = pu.publish(env.repo, pu.GitHubTarget(TOKEN, opener=refusing), SEED, check_fn=passing_check,
                     now=T0 + timedelta(minutes=1))
    assert out.startswith("failed: ") and "401" in out

    class Leaky(pu.FolderTarget):  # a target that puts secrets into its own error message
        def upload(self, name, data):
            raise pu.PublishError(f"refused {name}: {TOKEN} {SEED.hex()}")

    out2 = pu.publish(env.repo, Leaky(env.tmp / "leaky"), SEED, check_fn=passing_check,
                      now=T0 + timedelta(minutes=2))
    assert out2.startswith("failed: ")
    log = (env.gitdir / "live-update.log").read_text(encoding="utf-8")
    for secret in (TOKEN, SEED.hex(), SEED.hex().upper()):
        assert secret not in log and secret not in out and secret not in out2
    assert record(env)["commit"] != git(env.repo, "rev-parse", "HEAD")  # a failed upload is not recorded
