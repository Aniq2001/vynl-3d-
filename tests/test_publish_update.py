"""tools/publish_update.py: build, check, pack, sign and upload a code update.

Everything runs on a throw-away git repository, a FolderTarget and a stand-in check: no network, never the real app
data folder, never this repository's .git."""
from __future__ import annotations

import base64
import hashlib
import io
import json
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


@pytest.fixture
def env(tmp_path, monkeypatch):
    appdata = tmp_path / "appdata"
    monkeypatch.setattr(pu, "APP_DATA", appdata)
    monkeypatch.setattr(pu, "KEY_PATH", appdata / "update-signing.key")
    monkeypatch.setattr(pu, "LIVE_DIR", appdata / "live-update")
    monkeypatch.setattr(pu, "busy", lambda: None)  # this test run itself is a pytest process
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
    (pkg / "NOTES.md").write_text("notes\n")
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
    # tests, docs and notes are no change to the app
    (env.repo / "tests" / "test_core.py").write_text("def test_answer():\n    assert True\n")
    (env.repo / "postterra_sketchmapper" / "NOTES.md").write_text("more notes\n")
    commit_all(env.repo, "tests and notes only")
    assert run(env, 2) == "skipped: unchanged"
    change_app(env.repo, 43)
    assert run(env, 3).startswith("published ")
    lines = log_lines(env)
    assert len(lines) == 4 and lines[1].endswith("skipped: unchanged") and lines[2].endswith("skipped: unchanged")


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


def test_busy_sees_test_runs_and_package_builds():
    assert pu.busy_in("12 C:\\Python313\\python.exe -m pytest tests/test_x.py -q\n", own_pid=99) == "a pytest run"
    assert pu.busy_in("13 python.exe tools\\build_package.py --no-setup\n", own_pid=99) == "a package build"
    assert pu.busy_in("14 pythonw.exe tools\\autosync.py\n99 python.exe -m pytest\n", own_pid=99) is None
    assert pu.busy_in("", own_pid=99) is None


def test_not_on_master_is_skipped(env):
    git(env.repo, "checkout", "-q", "-b", "trial")
    assert run(env) == "skipped: not on master"
    assert released(env) == []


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


@pytest.fixture
def standin(monkeypatch, tmp_path):
    """check() with this Python standing in for the packaged runtime (compiles and runs CHECK_CODE)."""
    monkeypatch.setattr(pu, "_check_python", lambda check_dir: Path(sys.executable))
    monkeypatch.setattr(pu, "_check_command", lambda check_dir: [sys.executable, "-c", pu.CHECK_CODE])
    app = tmp_path / "build" / "app"
    pkg = app / "postterra_sketchmapper"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    (pkg / "core.py").write_text("X = 1\n")
    (pkg / "BUILD.txt").write_text("build=b\ncommit=c\nbuilt_at=t\n")
    check_dir = tmp_path / "check"
    check_dir.mkdir()
    return SimpleNamespace(app=app, check_dir=check_dir)


def test_check_compiles_runs_and_lists_the_files(standin, monkeypatch):
    monkeypatch.setattr(pu, "CHECK_CODE", "print('starting'); print('UPDATE CHECK OK')")
    (standin.check_dir / "app" / "old").mkdir(parents=True)  # the last check's app goes
    ok, text = pu.check(standin.app, standin.check_dir)
    assert ok, text
    assert "UPDATE CHECK OK" in text
    assert sorted(pu.checked_files(standin.check_dir)) == [
        "postterra_sketchmapper/BUILD.txt", "postterra_sketchmapper/__init__.pyc", "postterra_sketchmapper/core.pyc"]
    assert not list((standin.check_dir / "app").rglob("*.py"))


def test_check_runs_offscreen_with_updates_off(standin, monkeypatch):
    monkeypatch.setattr(pu, "CHECK_CODE", "import os; print('env', os.environ.get('QT_QPA_PLATFORM'), "
                                          "os.environ.get('POSTTERRA_NO_UPDATES')); print('UPDATE CHECK OK')")
    ok, text = pu.check(standin.app, standin.check_dir)
    assert ok and "env offscreen 1" in text, text


def test_check_says_a_new_setup_is_needed(standin, monkeypatch):
    monkeypatch.setattr(pu, "CHECK_CODE", "import a_library_the_runtime_lacks")
    assert pu.check(standin.app, standin.check_dir) == (False, "needs a new setup: a_library_the_runtime_lacks")


def test_check_fails_when_the_run_changes_the_apps_files(standin, monkeypatch):
    build_txt = standin.check_dir / "app" / "postterra_sketchmapper" / "BUILD.txt"
    monkeypatch.setattr(pu, "CHECK_CODE", f"open(r'{build_txt}', 'a').write('x'); print('UPDATE CHECK OK')")
    ok, text = pu.check(standin.app, standin.check_dir)
    assert not ok and "BUILD.txt" in text


def test_check_fails_without_the_ok_line_or_when_the_code_does_not_compile(standin, monkeypatch):
    monkeypatch.setattr(pu, "CHECK_CODE", "print('half way'); raise SystemExit(3)")
    ok, text = pu.check(standin.app, standin.check_dir)
    assert not ok and "half way" in text
    (standin.app / "postterra_sketchmapper" / "core.py").write_text("def broken(:\n")
    ok, text = pu.check(standin.app, standin.check_dir)
    assert not ok and "compile" in text


def test_check_has_a_time_limit(standin, monkeypatch):
    monkeypatch.setattr(pu, "CHECK_CODE", "import time; time.sleep(60)")
    t = time.monotonic()
    ok, text = pu.check(standin.app, standin.check_dir, timeout=2)
    assert not ok and "longer than" in text and time.monotonic() - t < 40


@pytest.mark.skipif(os.environ.get("POSTTERRA_SLOW_TESTS") != "1",
                    reason="opens the app offscreen on the packaged runtime for minutes (POSTTERRA_SLOW_TESTS=1)")
def test_real_check_on_the_packaged_runtime(tmp_path):
    dist = ROOT / "dist" / pu.NAME
    if not pu.is_packaged(dist):
        pytest.skip("no packaged app in dist")
    check_dir = tmp_path / "check"
    pu.sync_check_dir(dist, check_dir, pu.reference_id(dist))
    work = tmp_path / "work"
    bp.build_app(work, ROOT / "postterra_sketchmapper")
    ok, text = pu.check(work / "app", check_dir)
    assert ok, text
    assert pu.checked_files(check_dir)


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
    assert "PostTerra SketchMapper" in readme and "no source code" in readme.lower()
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
