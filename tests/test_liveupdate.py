import hashlib
import json
import zipfile
from pathlib import Path

import pytest

from postterra_sketchmapper import ed25519, liveupdate as lu

SEED = b"\x01" * 32
PUB = ed25519.public_key(SEED)


def manifest_dict(**over):
    d = {
        "format": 1, "build": "2026-12-10T1505Z-a1b2c3d", "version": "1.0",
        "commit": "a1b2c3d", "built_at": "2026-12-10T15:05:12Z",
        "runtime_id": "abc123", "zip": "app-2026-12-10T1505Z-a1b2c3d.zip",
        "size": 10, "sha256": "0" * 64, "setup": None,
    }
    d.update(over)
    return d


def signed(d):
    data = json.dumps(d).encode()
    return data, ed25519.sign(SEED, data).hex().encode() + b"\n"


def parse(**over):
    data, sig = signed(manifest_dict(**over))
    return lu.parse_manifest(data, sig, PUB)


def test_good_manifest_parses():
    m = parse()
    assert m.build == "2026-12-10T1505Z-a1b2c3d" and m.format == 1
    assert m.setup is None and m.size == 10


def test_bad_signature_refused():
    data, sig = signed(manifest_dict())
    with pytest.raises(lu.UpdateError):
        lu.parse_manifest(data + b" ", sig, PUB)
    with pytest.raises(lu.UpdateError):
        lu.parse_manifest(data, b"zz" * 64, PUB)


def test_built_in_key_is_real_and_refuses_other_keys():
    data, sig = signed(manifest_dict())
    assert len(lu.PUBLIC_KEY) == 32 and lu.PUBLIC_KEY != bytes(32)
    assert ed25519.verify(bytes(32), data, ed25519.sign(SEED, data)) is False
    with pytest.raises(lu.UpdateError):
        lu.parse_manifest(data, sig)


def test_wrong_format_refused():
    with pytest.raises(lu.UpdateError):
        parse(format=2)


def test_missing_field_and_not_json():
    d = manifest_dict()
    del d["sha256"]
    data, sig = signed(d)
    with pytest.raises(lu.UpdateError):
        lu.parse_manifest(data, sig, PUB)
    junk = b"not json"
    with pytest.raises(lu.UpdateError):
        lu.parse_manifest(junk, ed25519.sign(SEED, junk).hex().encode(), PUB)


def test_zip_name_with_slash_refused():
    for bad in ("../app-2026-12-10T1505Z-a1b2c3d.zip", "sub/app-2026-12-10T1505Z-a1b2c3d.zip",
                "app-other.zip", "app-2026-12-10T1505Z-a1b2c3d.zip "):
        with pytest.raises(lu.UpdateError):
            parse(zip=bad)


def test_never_takes_an_older_or_same_build():
    m = parse()
    assert lu.newer(m, "2026-12-10T15:05:12Z") is False
    assert lu.newer(m, "2026-12-11T00:00:00Z") is False
    assert lu.newer(m, "2026-12-10T15:05:11Z") is True
    assert lu.newer(m, None) is True


def test_dev_copy_is_not_an_install(monkeypatch):
    assert lu.install_dir() is None
    repo = Path(lu.__file__).resolve().parent.parent  # even run by an exe that sits in the dev folder
    monkeypatch.setattr(lu.sys, "executable", str(repo / "PostTerra SketchMapper.exe"))
    assert lu.install_dir() is None


def installed_layout(tmp_path, monkeypatch, exe: str, package_under: str = "app"):
    """<top>\\<exe> beside runtime\\ and app\\postterra_sketchmapper\\, this module seen from there."""
    top = tmp_path / "PostTerra SketchMapper"
    pkg = top / package_under / "postterra_sketchmapper"
    pkg.mkdir(parents=True)
    (top / "runtime").mkdir()
    (pkg / "liveupdate.pyc").write_bytes(b"")
    (top / exe).parent.mkdir(parents=True, exist_ok=True)
    (top / exe).write_bytes(b"MZ")
    monkeypatch.setattr(lu, "__file__", str(pkg / "liveupdate.pyc"))
    monkeypatch.setattr(lu.sys, "executable", str(top / exe))
    return top


# the launcher runs Python inside its own process (Py_Main): sys.executable is the exe itself; background jobs may run
# runtime\python.exe or pythonw.exe
@pytest.mark.parametrize("exe", ["PostTerra SketchMapper.exe", "PostTerra SketchMapper (safe graphics).exe",
                                 "runtime/python.exe", "runtime/pythonw.exe"])
def test_installed_app_is_found(tmp_path, monkeypatch, exe):
    top = installed_layout(tmp_path, monkeypatch, exe)
    assert lu.install_dir() == top.resolve()


@pytest.mark.skipif(not lu.sys.platform.startswith("win"), reason="Windows paths ignore case")
def test_installed_app_is_found_whatever_the_case(tmp_path, monkeypatch):
    top = installed_layout(tmp_path, monkeypatch, "PostTerra SketchMapper.exe")
    monkeypatch.setattr(lu.sys, "executable", str(top / "PostTerra SketchMapper.exe").upper())
    assert lu.install_dir() == top.resolve()


def test_not_an_install_without_its_layout(tmp_path, monkeypatch):
    top = installed_layout(tmp_path, monkeypatch, "PostTerra SketchMapper.exe")
    (top / "runtime").rmdir()  # no runtime\ beside the exe
    assert lu.install_dir() is None
    (top / "runtime").mkdir()
    monkeypatch.setattr(lu.sys, "executable", str(tmp_path / "elsewhere" / "PostTerra SketchMapper.exe"))
    assert lu.install_dir() is None  # an exe in another folder


def test_not_an_install_when_the_code_is_not_in_app(tmp_path, monkeypatch):
    installed_layout(tmp_path, monkeypatch, "PostTerra SketchMapper.exe", package_under="src")
    assert lu.install_dir() is None


def make_zip(path, files):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in files.items():
            z.writestr(name, data)
    return path


def test_unpack_refuses_dotdot_and_absolute(tmp_path):
    for name in ("../evil.txt", "/abs.txt", "C:/abs.txt", "a/../../evil.txt"):
        z = make_zip(tmp_path / "x.zip", {"ok.txt": b"1", name: b"2"})
        dest = tmp_path / "dest"
        with pytest.raises(lu.UpdateError):
            lu.safe_unpack(z, dest)
        assert not (tmp_path / "evil.txt").exists()
        assert not dest.exists() or not any(dest.rglob("*"))


def test_unpack_refuses_too_big(tmp_path):
    z = make_zip(tmp_path / "big.zip", {"a.bin": bytes(65 * 2**20)})
    dest = tmp_path / "dest"
    with pytest.raises(lu.UpdateError):
        lu.safe_unpack(z, dest)
    assert not dest.exists() or not any(dest.rglob("*"))


def test_unpack_too_many_files(tmp_path):
    z = make_zip(tmp_path / "m.zip", {f"f{i}.txt": b"x" for i in range(6)})
    with pytest.raises(lu.UpdateError):
        lu.safe_unpack(z, tmp_path / "d", max_files=5)


def test_unpack_writes_files(tmp_path):
    z = make_zip(tmp_path / "ok.zip", {"p/a.txt": b"hi", "p/q/b.txt": b"yo"})
    assert lu.safe_unpack(z, tmp_path / "d") == 2
    assert (tmp_path / "d/p/q/b.txt").read_bytes() == b"yo"


def staged_setup(tmp_path, wrong_sha=False):
    install = tmp_path / "inst"
    install.mkdir()
    z = make_zip(tmp_path / "app.zip", {"postterra_sketchmapper/a.py": b"x=1"})
    sha = hashlib.sha256(z.read_bytes()).hexdigest()
    if wrong_sha:
        sha = "f" * 64
    m = parse(size=z.stat().st_size, sha256=sha)
    return install, z, m


def test_stage_checks_sha(tmp_path):
    install, z, m = staged_setup(tmp_path, wrong_sha=True)
    with pytest.raises(lu.UpdateError):
        lu.stage(install, z, m)
    assert not (install / "app.next").exists()
    assert not (install / "app.next.tmp").exists()
    assert not lu.pending(install)


def test_stage_checks_size(tmp_path):
    install, z, m = staged_setup(tmp_path)
    bad = parse(size=m.size + 1, sha256=m.sha256)
    with pytest.raises(lu.UpdateError):
        lu.stage(install, z, bad)


def test_stage_writes_ready_last(tmp_path):
    install, z, m = staged_setup(tmp_path)
    (install / "app.next").mkdir()
    (install / "app.next" / "stale.txt").write_text("old")
    (install / "app.next.tmp").mkdir()
    out = lu.stage(install, z, m)
    assert out == install / "app.next"
    assert (out / "READY").read_text().strip() == m.build
    assert not (out / "stale.txt").exists()
    assert (out / "postterra_sketchmapper" / "a.py").exists()
    assert not (install / "app.next.tmp").exists()
    assert lu.staged_build(install) == m.build and lu.pending(install)
    lu.clear_pending(install)
    assert lu.staged_build(install) is None and not lu.pending(install)


def test_staged_build_none_without_ready(tmp_path):
    (tmp_path / "app.next").mkdir()
    assert lu.staged_build(tmp_path) is None


def test_bad_builds_round_trip(tmp_path):
    assert lu.bad_builds(tmp_path) == set()
    lu.mark_bad(tmp_path, "b1")
    lu.mark_bad(tmp_path, "b2")
    lu.mark_bad(tmp_path, "b1")
    assert lu.bad_builds(tmp_path) == {"b1", "b2"}


def test_current_build_and_runtime_id(tmp_path):
    assert lu.current_build(tmp_path) is None and lu.runtime_id(tmp_path) == ""
    p = tmp_path / "app" / "postterra_sketchmapper"
    p.mkdir(parents=True)
    (p / "BUILD.txt").write_text("build=b1\ncommit=abc\nbuilt_at=2026-12-10T15:05:12Z\n")
    assert lu.current_build(tmp_path) == {"build": "b1", "commit": "abc", "built_at": "2026-12-10T15:05:12Z"}
    (tmp_path / "runtime").mkdir()
    (tmp_path / "runtime" / "runtime-id.txt").write_text("deadbeef\n")
    assert lu.runtime_id(tmp_path) == "deadbeef"


def test_carry_over_copies_tiles_once(tmp_path):
    from postterra_sketchmapper import khubaib
    pkg = Path(lu.__file__).parent
    cut_rel = (khubaib.FIGURES / "cut").relative_to(pkg)
    prev = tmp_path / "app.prev" / "postterra_sketchmapper"
    (prev / "icons" / "design_tiles").mkdir(parents=True)
    (prev / "icons" / "design_tiles" / "t1.png").write_bytes(b"1")
    (prev / "icons" / "design_tiles" / "t2.png").write_bytes(b"2")
    (prev / cut_rel).mkdir(parents=True)
    (prev / cut_rel / "c1.png").write_bytes(b"c")
    new = tmp_path / "app" / "postterra_sketchmapper" / "icons" / "design_tiles"
    new.mkdir(parents=True)
    (new / "t1.png").write_bytes(b"NEW")
    lu.carry_over(tmp_path)
    assert (new / "t1.png").read_bytes() == b"NEW"
    assert (new / "t2.png").read_bytes() == b"2"
    assert (tmp_path / "app" / "postterra_sketchmapper" / cut_rel / "c1.png").read_bytes() == b"c"
    lu.carry_over(tmp_path)  # again: no error
    # no app.prev: nothing happens
    lu.carry_over(tmp_path / "nowhere")


def test_base_url_env(monkeypatch):
    monkeypatch.delenv("POSTTERRA_UPDATE_URL", raising=False)
    assert lu.base_url() == lu.BASE_URL
    monkeypatch.setenv("POSTTERRA_UPDATE_URL", "http://127.0.0.1:1/")
    assert lu.base_url() == "http://127.0.0.1:1/"


def test_mutex_is_held():
    import sys

    h = lu.hold_running_mutex()
    try:
        assert h is not None or not sys.platform.startswith("win")
    finally:
        if h:  # let go of it: a held real mutex would make the launcher tests' (and any launcher's) app look open
            import ctypes

            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.CloseHandle.argtypes = [ctypes.c_void_p]
            assert k32.CloseHandle(h)
