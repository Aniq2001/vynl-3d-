"""sourcehash.code_bytes and the stamps that use it."""
import importlib.util
import py_compile
from pathlib import Path

from postterra_sketchmapper import sourcehash


def test_code_bytes_of_hash_pyc_is_the_source_hash(tmp_path):
    src = tmp_path / "m.py"
    src.write_text("X = 1\n", encoding="utf-8")
    pyc = tmp_path / "m.pyc"
    py_compile.compile(str(src), cfile=str(pyc), doraise=True,
                       invalidation_mode=py_compile.PycInvalidationMode.UNCHECKED_HASH)
    assert sourcehash.code_bytes(pyc) == importlib.util.source_hash(src.read_bytes())
    assert sourcehash.code_bytes(src) == src.read_bytes()


def test_code_bytes_of_other_files(tmp_path):
    p = tmp_path / "t.pyc"
    p.write_bytes(b"\x00" * 16 + b"body")  # flags 0: a timestamp pyc, whole bytes
    assert sourcehash.code_bytes(p) == p.read_bytes()
    gone = tmp_path / "gone.py"
    assert sourcehash.code_bytes(gone) == str(gone).encode()


def test_drawing_stamp_follows_the_pyc_when_the_py_is_gone(tmp_path, monkeypatch):
    from postterra_sketchmapper.ui import designs_panel as dp
    (tmp_path / "ui").mkdir()
    names = ("a.py", "ui/b.py")
    for n in names:
        (tmp_path / n).write_text("x = 1\n", encoding="utf-8")
    monkeypatch.setattr(dp, "_DRAWN_BY", names)
    monkeypatch.setattr(dp, "__file__", str(tmp_path / "ui" / "designs_panel.py"))
    dp.drawing_stamp.cache_clear()
    with_py = dp.drawing_stamp()
    for n in names:
        p = tmp_path / n
        py_compile.compile(str(p), cfile=str(p) + "c", doraise=True,
                           invalidation_mode=py_compile.PycInvalidationMode.UNCHECKED_HASH)
        p.unlink()
    dp.drawing_stamp.cache_clear()
    after = dp.drawing_stamp()
    dp.drawing_stamp.cache_clear()
    assert after != "" and after != with_py  # the stamp now comes from the .pyc (source hash), not the bytes of .py
    (tmp_path / "ui" / "b.pyc").unlink()
    dp.drawing_stamp.cache_clear()
    assert dp.drawing_stamp() != after  # a missing file falls back to its name
    dp.drawing_stamp.cache_clear()


def test_app_version_shows_the_build(tmp_path, monkeypatch):
    from postterra_sketchmapper import feedback
    assert feedback.app_version() == "0.1.0"
    monkeypatch.setattr(feedback, "__file__", str(tmp_path / "feedback.py"))
    assert feedback.app_version() == "0.1.0"
    (tmp_path / "BUILD.txt").write_text("build=2026-12-10T1505Z-a1b2c3d\ncommit=a1b2c3d9\nbuilt_at=2026-12-10T15:05:12Z\n",
                                        encoding="utf-8")
    assert feedback.app_version() == "0.1.0 (build 2026-12-10 15:05, a1b2c3d)"
