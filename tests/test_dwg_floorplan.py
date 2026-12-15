"""Tests for binary AutoCAD DWG export/import across floor plans, drawing sheets, and CAD import."""
from __future__ import annotations

import os
import stat
import sys
from pathlib import Path

import pytest

from postterra_sketchmapper import dwg, dxf_import

FIXTURE_PLAN = Path(__file__).parent / "data" / "floorplans" / "line_apartment.png"


def _make_mock_oda(tmp_path: Path, *, fail: bool = False, bad_magic: bool = False) -> Path:
    """Create a real runnable mock ODAFileConverter executable in *tmp_path*."""
    helper = tmp_path / "_mock_oda_impl.py"
    helper.write_text(
        "import pathlib, sys\n"
        f"FAIL = {fail!r}\n"
        f"BAD_MAGIC = {bad_magic!r}\n"
        "in_dir = pathlib.Path(sys.argv[1])\n"
        "out_dir = pathlib.Path(sys.argv[2])\n"
        "version = sys.argv[3]\n"
        "fmt = sys.argv[4].upper()\n"
        "fname = sys.argv[7]\n"
        "if FAIL:\n"
        "    sys.stderr.write('simulated oda error\\n')\n"
        "    sys.exit(2)\n"
        "src = in_dir / fname\n"
        "raw = src.read_bytes()\n"
        "stem = src.stem\n"
        "if fmt == 'DWG':\n"
        "    hdr = b'XXXX00' if BAD_MAGIC else b'AC1032'\n"
        "    (out_dir / f'{stem}.dwg').write_bytes(hdr + b'\\x00\\x00' + raw)\n"
        "elif fmt == 'DXF':\n"
        "    payload = raw[8:] if raw.startswith(b'AC10') else raw\n"
        "    (out_dir / f'{stem}.dxf').write_bytes(payload)\n"
        "else:\n"
        "    sys.exit(3)\n",
        encoding="utf-8",
    )
    if sys.platform.startswith("win"):
        exe = tmp_path / "ODAFileConverter.bat"
        exe.write_text(f'@echo off\r\n"{sys.executable}" "{helper}" %*\r\n', encoding="utf-8")
    else:
        exe = tmp_path / "ODAFileConverter"
        exe.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{helper}" "$@"\n', encoding="utf-8")
        exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    return exe


def _touch(path: Path) -> Path:
    path.write_bytes(b"stub")
    return path


def test_identify_and_find_converters(tmp_path, monkeypatch):
    monkeypatch.delenv(dwg.ENV_CONVERTER, raising=False)

    oda = _touch(tmp_path / "ODAFileConverter.exe")
    c_oda = dwg.identify_converter(oda)
    assert c_oda is not None and c_oda.kind == "oda" and c_oda.can_write and c_oda.can_read

    qcad = _touch(tmp_path / "dwg2dwg.bat")
    c_qcad = dwg.identify_converter(qcad)
    assert c_qcad is not None and c_qcad.kind == "qcad" and c_qcad.supports("write") and c_qcad.supports("read")

    # Read-only LibreDWG (dwg2dxf without sibling dxf2dwg)
    ro_dir = tmp_path / "ro"
    ro_dir.mkdir()
    ro = _touch(ro_dir / "dwg2dxf.exe")
    c_ro = dwg.identify_converter(ro)
    assert c_ro is not None and c_ro.kind == "libredwg" and c_ro.can_read and not c_ro.can_write

    # Paired LibreDWG (both dxf2dwg and dwg2dxf)
    pair_dir = tmp_path / "pair"
    pair_dir.mkdir()
    w = _touch(pair_dir / "dxf2dwg.exe")
    r = _touch(pair_dir / "dwg2dxf.exe")
    c_pair = dwg.identify_converter(w)
    assert c_pair is not None and c_pair.can_write and c_pair.can_read and c_pair.read_exe == r

    # Unrecognised file is rejected even when ENV_CONVERTER points to a valid tool
    monkeypatch.setenv(dwg.ENV_CONVERTER, str(oda))
    bogus = _touch(tmp_path / "notepad.exe")
    assert dwg.identify_converter(bogus) is None
    assert dwg.find_converter(None) == c_oda
    assert dwg.available(None, mode="write")
    assert dwg.identify_converter(tmp_path) == c_oda


def test_dwg_missing_converter_raises_unavailable(tmp_path, monkeypatch):
    monkeypatch.delenv(dwg.ENV_CONVERTER, raising=False)
    monkeypatch.setattr(dwg, "find_converter", lambda _=None: None)
    dxf = tmp_path / "in.dxf"
    dxf.write_text("0\nEOF\n", encoding="utf-8")
    assert not dwg.available()
    with pytest.raises(dwg.DwgUnavailable):
        dwg.dxf_to_dwg(dxf, tmp_path / "out.dwg")
    with pytest.raises(dwg.DwgUnavailable):
        dwg.dwg_to_dxf(dxf, tmp_path / "out.dxf")


def test_is_dwg_file_checks_binary_magic(tmp_path):
    good = tmp_path / "good.dwg"
    good.write_bytes(b"AC1032\x00\x00payload")
    fake = tmp_path / "fake.dwg"
    fake.write_text("0\nSECTION\n2\nHEADER\n", encoding="utf-8")
    assert dwg.is_dwg_file(good) is True
    assert dwg.is_dwg_file(fake) is False
    assert dwg.is_dwg_file(tmp_path / "missing.dwg") is False


def test_dxf_dwg_roundtrip_and_error_handling(tmp_path):
    oda = _make_mock_oda(tmp_path)
    src_dxf = tmp_path / "sample.dxf"
    src_dxf.write_text("0\nSECTION\n2\nENTITIES\n0\nENDSEC\n0\nEOF\n", encoding="utf-8")
    out_dwg = tmp_path / "nested" / "floor.dwg"

    written = dwg.dxf_to_dwg(src_dxf, out_dwg, converter=oda)
    assert written == out_dwg and out_dwg.is_file()
    assert dwg.is_dwg_file(out_dwg)
    assert not list(out_dwg.parent.glob("*.part"))

    roundtrip_dxf = tmp_path / "back.dxf"
    dwg.dwg_to_dxf(out_dwg, roundtrip_dxf, converter=oda)
    assert roundtrip_dxf.read_text(encoding="utf-8") == src_dxf.read_text(encoding="utf-8")

    # Failing converter must raise RuntimeError and preserve any existing destination file
    bad_dir = tmp_path / "fail_tool"
    bad_dir.mkdir()
    bad_oda = _make_mock_oda(bad_dir, fail=True)
    before = out_dwg.read_bytes()
    with pytest.raises(RuntimeError, match="failed to write DWG"):
        dwg.dxf_to_dwg(src_dxf, out_dwg, converter=bad_oda)
    assert out_dwg.read_bytes() == before

    # Invalid magic header (not binary DWG) must be rejected
    magic_dir = tmp_path / "bad_magic"
    magic_dir.mkdir()
    magic_oda = _make_mock_oda(magic_dir, bad_magic=True)
    with pytest.raises(RuntimeError, match="valid binary DWG"):
        dwg.dxf_to_dwg(src_dxf, tmp_path / "bad.dwg", converter=magic_oda)


def test_planpic_write_dwg_and_dxf_import_roundtrip(tmp_path):
    from postterra_sketchmapper.planpic import convert
    from postterra_sketchmapper.planpic.dxf import write_dwg

    oda = _make_mock_oda(tmp_path)
    plan = convert(FIXTURE_PLAN)
    out_dwg = tmp_path / "apartment.dwg"
    written = write_dwg(plan, out_dwg, converter=oda)

    assert written == out_dwg
    assert dwg.is_dwg_file(out_dwg)

    drawing = dxf_import.read_dxf(out_dwg, converter=oda)
    assert drawing.path == str(out_dwg)
    assert "WALLS" in drawing.layers
    assert "ROOMS" in drawing.layers
    assert len(drawing.shapes) >= 1


def test_sheets_export_dwg(tmp_path):
    from shapely.geometry import Polygon
    from postterra_sketchmapper.project import Project
    from postterra_sketchmapper.sheets import dxfout, model

    oda = _make_mock_oda(tmp_path)
    prj = Project()
    prj.add_building(Polygon([(0, 0), (10, 0), (10, 8), (0, 8)]), height=3.2)
    sh = model.Sheet(
        name="A101",
        views=[model.ViewSpec(kind="plan", title="Ground Floor", scale=100, options={"cut_above": 1.2})],
    )
    out_dwg = tmp_path / "sheets.dwg"
    written = dxfout.export_dwg(prj, [sh], out_dwg, project_name="Test House", converter=oda)
    assert written == out_dwg
    assert dwg.is_dwg_file(out_dwg)
    assert out_dwg.stat().st_size > 200


def test_gui_registers_dwg_extension():
    from postterra_sketchmapper import gui

    assert ".dwg" in gui.DRAWING_EXTS
    assert "*.dwg" in gui.OPEN_FILTER


def test_ui_floorplan_save_dwg_and_fallback(tmp_path, monkeypatch):
    from PySide6 import QtWidgets
    from postterra_sketchmapper.ui import dwg_dialog
    from postterra_sketchmapper.ui.floorplan_dialog import FloorPlanDialog

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    oda = _make_mock_oda(tmp_path)

    dlg = FloorPlanDialog()
    try:
        assert not dlg.save_dwg_btn.isEnabled()
        assert not dlg.save_dwg(tmp_path / "empty.dwg")

        dlg.load_picture(FIXTURE_PLAN)
        assert dlg.save_dwg_btn.isEnabled()

        # Direct DWG save with configured converter
        monkeypatch.setattr(dwg_dialog, "configured_converter", lambda: str(oda))
        out_dwg = tmp_path / "plan.dwg"
        assert dlg.save_dwg(out_dwg) is True
        assert dwg.is_dwg_file(out_dwg)
        assert "Saved DWG" in dlg.notes_label.text()

        # Interactive fallback: no converter -> user picks "Save as DXF instead"
        called_dxf = []
        monkeypatch.setattr(dwg_dialog, "ensure_dwg_converter", lambda *a, **kw: "dxf")
        monkeypatch.setattr(dlg, "save_dxf", lambda *a, **kw: (called_dxf.append(True) or True))
        assert dlg.save_dwg() is True
        assert called_dxf == [True]
    finally:
        dlg.close()
        app.processEvents()


def test_ui_sheets_window_export_dwg(tmp_path, monkeypatch):
    from PySide6 import QtWidgets
    from shapely.geometry import Polygon
    from postterra_sketchmapper.project import Project
    from postterra_sketchmapper.ui import dwg_dialog
    from postterra_sketchmapper.ui.sheets_window import SheetsWindow

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    oda = _make_mock_oda(tmp_path)

    class _DummyWin(QtWidgets.QMainWindow):
        def __init__(self):
            super().__init__()
            self.project = Project()
            self.project.add_building(Polygon([(0, 0), (8, 0), (8, 6), (0, 6)]), height=3.0)
            self.project_path = None

    win = _DummyWin()
    sw = SheetsWindow(win)
    try:
        assert sw.dwg_btn.text() == "Export DWG…"
        out_dwg = tmp_path / "sheet_out.dwg"
        monkeypatch.setattr(dwg_dialog, "configured_converter", lambda: str(oda))
        monkeypatch.setattr(dwg_dialog, "ensure_dwg_converter", lambda *a, **kw: "ready")
        monkeypatch.setattr(sw, "_ask_path", lambda *a, **kw: str(out_dwg))
        monkeypatch.setattr(sw, "_remember_folder", lambda *a, **kw: None)

        res = sw.export_dwg()
        assert res == str(out_dwg)
        assert dwg.is_dwg_file(out_dwg)

        # Fallback to DXF
        dxf_called = []
        monkeypatch.setattr(dwg_dialog, "ensure_dwg_converter", lambda *a, **kw: "dxf")
        monkeypatch.setattr(sw, "export_dxf", lambda: (dxf_called.append(True) or "fallback.dxf"))
        assert sw.export_dwg() == "fallback.dxf"
        assert dxf_called == [True]
    finally:
        sw.close()
        win.close()
        app.processEvents()


def test_ui_dwg_setup_dialog_actions(tmp_path, monkeypatch):
    from PySide6 import QtWidgets
    from postterra_sketchmapper.ui import dwg_dialog

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    saved: list[str] = []
    monkeypatch.setattr(dwg_dialog, "save_converter", lambda p: saved.append(str(p)))

    dlg = dwg_dialog.DwgSetupDialog(offer_dxf_fallback=True, mode="write")
    try:
        assert dlg.dxf_btn.isVisibleTo(dlg)

        # Picking an unrecognised file shows a helpful error and does not accept
        bogus = _touch(tmp_path / "readme.txt")
        monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName", lambda *a, **kw: (str(bogus), ""))
        dlg._locate_converter()
        assert dlg.choice == "cancel"
        assert "not a recognised" in dlg.status_lbl.text()

        # Picking a read-only converter in write mode is rejected with clear reason
        ro_dir = tmp_path / "ro_ui"
        ro_dir.mkdir()
        ro = _touch(ro_dir / "dwg2dxf.exe")
        monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName", lambda *a, **kw: (str(ro), ""))
        dlg._locate_converter()
        assert dlg.choice == "cancel"
        assert "only open DWG" in dlg.status_lbl.text()

        # Picking ODA accepts and persists path
        oda = _touch(tmp_path / "ODAFileConverter.exe")
        monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName", lambda *a, **kw: (str(oda), ""))
        dlg._locate_converter()
        assert dlg.choice == "ready"
        assert saved == [str(oda)]
    finally:
        dlg.close()

    dlg2 = dwg_dialog.DwgSetupDialog(offer_dxf_fallback=True)
    try:
        dlg2._choose_dxf()
        assert dlg2.choice == "dxf"
    finally:
        dlg2.close()
        app.processEvents()


def _make_mock_cli(tmp_path: Path, name: str, script_body: str) -> Path:
    """Create a runnable mock CLI wrapper script in *tmp_path* for LibreDWG or QCAD testing."""
    helper = tmp_path / f"_{Path(name).stem}_impl.py"
    helper.write_text(script_body, encoding="utf-8")
    if sys.platform.startswith("win"):
        exe = tmp_path / f"{name}.bat"
        exe.write_text(f'@echo off\r\n"{sys.executable}" "{helper}" %*\r\n', encoding="utf-8")
    else:
        exe = tmp_path / name
        exe.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{helper}" "$@"\n', encoding="utf-8")
        exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    return exe


def test_converter_mode_fallback_and_non_exe_rejection(tmp_path, monkeypatch):
    monkeypatch.delenv(dwg.ENV_CONVERTER, raising=False)
    monkeypatch.setattr(dwg, "_windows_candidates", lambda: [])
    monkeypatch.setattr(dwg, "_unix_candidates", lambda: [])
    monkeypatch.setattr(dwg.shutil, "which", lambda _cmd: None)

    # Installers and non-executable files must never be accepted as converters
    for bad_name in ("ODAFileConverter_QT6_setup.exe", "ODAFileConverter.msi", "ODAFileConverter.txt", "dxf2dwg.dll"):
        assert dwg.identify_converter(_touch(tmp_path / bad_name)) is None

    # macOS .app bundle directory layout is recognized
    app_dir = tmp_path / "ODAFileConverter.app"
    macos_bin = app_dir / "Contents" / "MacOS" / "ODAFileConverter"
    macos_bin.parent.mkdir(parents=True)
    _touch(macos_bin)
    c_app = dwg.identify_converter(app_dir)
    assert c_app is not None and c_app.kind == "oda" and c_app.exe == macos_bin

    # If configured converter is read-only (dwg2dxf) and ENV has full ODA, mode="write" finds ODA
    ro_dir = tmp_path / "ro_only"
    ro_dir.mkdir()
    ro = _touch(ro_dir / "dwg2dxf.exe")
    oda_dir = tmp_path / "oda_dir"
    oda_dir.mkdir()
    oda = _touch(oda_dir / "ODAFileConverter.exe")

    monkeypatch.setenv(dwg.ENV_CONVERTER, str(oda_dir))
    assert dwg.find_converter(ro, mode="read").exe == ro
    assert dwg.find_converter(ro, mode="write").exe == oda
    assert dwg.available(ro, mode="write") is True

    # Without a fallback converter, read-only tool raises a specific DwgUnavailable on write
    monkeypatch.delenv(dwg.ENV_CONVERTER, raising=False)
    sample = tmp_path / "plan.dxf"
    sample.write_text("0\nEOF\n", encoding="utf-8")
    with pytest.raises(dwg.DwgUnavailable, match="dxf2dwg is needed"):
        dwg.dxf_to_dwg(sample, tmp_path / "out.dwg", converter=ro)


def test_libredwg_and_qcad_cli_paths(tmp_path):
    src_dxf = tmp_path / "sample.dxf"
    src_dxf.write_text("0\nSECTION\n2\nENTITIES\n0\nENDSEC\n0\nEOF\n", encoding="utf-8")

    # LibreDWG dwgwrite (-I DXF) + dwgread (-O DXF) paired siblings
    lw_dir = tmp_path / "libredwg"
    lw_dir.mkdir()
    dwgwrite = _make_mock_cli(
        lw_dir,
        "dwgwrite",
        "import pathlib, sys\n"
        "args = sys.argv[1:]\n"
        "assert '-I' in args and args[args.index('-I') + 1] == 'DXF', args\n"
        "out = pathlib.Path(args[args.index('-o') + 1])\n"
        "src = pathlib.Path(args[-1])\n"
        "out.write_bytes(b'AC1032\\x00\\x00' + src.read_bytes())\n",
    )
    dwgread = _make_mock_cli(
        lw_dir,
        "dwgread",
        "import pathlib, sys\n"
        "args = sys.argv[1:]\n"
        "assert '-O' in args and args[args.index('-O') + 1] == 'DXF', args\n"
        "out = pathlib.Path(args[args.index('-o') + 1])\n"
        "src = pathlib.Path(args[-1])\n"
        "out.write_bytes(src.read_bytes()[8:])\n",
    )
    conv_lw = dwg.identify_converter(dwgwrite)
    assert conv_lw is not None and conv_lw.can_write and conv_lw.can_read and conv_lw.read_exe == dwgread
    lw_dwg = tmp_path / "lw.dwg"
    lw_back = tmp_path / "lw_back.dxf"
    dwg.dxf_to_dwg(src_dxf, lw_dwg, converter=dwgwrite)
    assert dwg.is_dwg_file(lw_dwg)
    dwg.dwg_to_dxf(lw_dwg, lw_back, converter=dwgwrite)
    assert lw_back.read_text(encoding="utf-8") == src_dxf.read_text(encoding="utf-8")

    # QCAD dwg2dwg (-f -r R27 -o <out> <in>)
    qcad_dir = tmp_path / "qcad"
    qcad_dir.mkdir()
    qcad = _make_mock_cli(
        qcad_dir,
        "dwg2dwg",
        "import pathlib, sys\n"
        "args = sys.argv[1:]\n"
        "assert '-f' in args and args[args.index('-r') + 1] == 'R27', args\n"
        "out = pathlib.Path(args[args.index('-o') + 1])\n"
        "src = pathlib.Path(args[-1])\n"
        "raw = src.read_bytes()\n"
        "if out.suffix.lower() == '.dwg':\n"
        "    out.write_bytes(b'AC1027\\x00\\x00' + raw)\n"
        "else:\n"
        "    out.write_bytes(raw[8:])\n",
    )
    q_dwg = tmp_path / "qcad.dwg"
    q_back = tmp_path / "qcad_back.dxf"
    dwg.dxf_to_dwg(src_dxf, q_dwg, version="ACAD2013", converter=qcad)
    assert dwg.is_dwg_file(q_dwg)
    dwg.dwg_to_dxf(q_dwg, q_back, version="ACAD2013", converter=qcad)
    assert q_back.read_text(encoding="utf-8") == src_dxf.read_text(encoding="utf-8")


def test_unicode_spaces_empty_invalid_and_no_temp_leaks(tmp_path):
    oda = _make_mock_oda(tmp_path)

    # Spaces, '&', and Unicode in paths plus a filename close to Windows MAX_PATH
    fancy_dir = tmp_path / "Floor Plans & Café 平面图"
    fancy_dir.mkdir()
    src_dxf = fancy_dir / "my floor plan (v1).dxf"
    src_dxf.write_text("0\nSECTION\n2\nENTITIES\n0\nENDSEC\n0\nEOF\n", encoding="utf-8")
    pad_len = max(16, 245 - len(str(fancy_dir)) - 10)
    out_dwg = fancy_dir / ("a" * pad_len + " 平面图.dwg")

    dwg.dxf_to_dwg(src_dxf, out_dwg, converter=oda)
    assert dwg.is_dwg_file(out_dwg)
    assert not list(fancy_dir.glob("*.part"))

    back_dxf = fancy_dir / "round trip & back.dxf"
    dwg.dwg_to_dxf(out_dwg, back_dxf, converter=oda)
    assert back_dxf.read_text(encoding="utf-8") == src_dxf.read_text(encoding="utf-8")

    # Truncated 4-byte or non-numeric AC10 header must not pass is_dwg_file
    short = tmp_path / "short.dwg"
    short.write_bytes(b"AC10")
    bad_ver = tmp_path / "bad_ver.dwg"
    bad_ver.write_bytes(b"AC10XXrest")
    assert dwg.is_dwg_file(short) is False
    assert dwg.is_dwg_file(bad_ver) is False

    # Empty files fail cleanly
    empty_dxf = tmp_path / "empty.dxf"
    empty_dxf.write_bytes(b"")
    with pytest.raises(RuntimeError, match="empty"):
        dwg.dxf_to_dwg(empty_dxf, tmp_path / "never.dwg", converter=oda)
    empty_dwg = tmp_path / "empty.dwg"
    empty_dwg.write_bytes(b"")
    with pytest.raises(RuntimeError, match="empty"):
        dwg.dwg_to_dxf(empty_dwg, tmp_path / "never.dxf", converter=oda)

    # Destination that is an existing directory raises OSError and leaves no .part file
    dest_dir = tmp_path / "existing_dir.dwg"
    dest_dir.mkdir()
    with pytest.raises(OSError):
        dwg.dxf_to_dwg(src_dxf, dest_dir, converter=oda)
    assert not list(tmp_path.glob("*.part"))

    # Non-UTF8 stderr bytes + corrupt partial output still preserves error detail without UnicodeDecodeError
    err_dir = tmp_path / "bad_stderr"
    err_dir.mkdir()
    bad_err = _make_mock_cli(
        err_dir,
        "ODAFileConverter",
        "import pathlib, sys\n"
        "out_dir = pathlib.Path(sys.argv[2])\n"
        "(out_dir / 'drawing.dwg').write_bytes(b'corrupt')\n"
        "sys.stderr.buffer.write(b'boom \\xff\\xfe detail\\n')\n"
        "sys.exit(1)\n",
    )
    with pytest.raises(RuntimeError, match="failed to write DWG.*boom"):
        dwg.dxf_to_dwg(src_dxf, tmp_path / "err_out.dwg", converter=bad_err)


def test_import_dxf_dialog_multi_dwg_prompts_once_when_cancelled(tmp_path, monkeypatch):
    from postterra_sketchmapper.ui import cadtools, dwg_dialog

    class _StubHost(cadtools.CadTools):
        def __init__(self):
            self.is_presenting = False
            self.opened_many: list[str] = []
            self.ran_tasks: list[str] = []

        def _ask_open_paths(self, _title, _filt):
            return [str(tmp_path / "a.dwg"), str(tmp_path / "b.dwg"), str(tmp_path / "c.dxf")]

        def open_many(self, paths, _fn):
            self.opened_many = list(paths)

        def cancel_command(self, quiet=False):
            pass

        def run_task(self, label, _fn, _done):
            self.ran_tasks.append(label)

        def error(self, msg):
            raise AssertionError(msg)

    prompts = []
    monkeypatch.setattr(dwg_dialog, "ensure_dwg_converter", lambda *a, **kw: (prompts.append(kw) or "cancel"))
    host = _StubHost()
    host.import_dxf_dialog()
    assert len(prompts) == 1
    assert host.opened_many == [str(tmp_path / "c.dxf")]


def test_run_tool_timeout_kills_process_tree(tmp_path):
    import time

    sleeper = _make_mock_cli(
        tmp_path,
        "dwg2dwg",
        "import time\ntime.sleep(10)\n",
    )
    t0 = time.monotonic()
    with pytest.raises(RuntimeError, match="timed out"):
        dwg._run_tool([str(sleeper)], timeout=0.4, cwd=tmp_path)
    elapsed = time.monotonic() - t0
    assert elapsed < 3.5, f"timeout blocked for {elapsed:.2f}s waiting on child process"


def test_nonzero_exit_rejected_with_partial_output_and_corrupt_dwg_input(tmp_path):
    src_dxf = tmp_path / "sample.dxf"
    src_dxf.write_text("0\nSECTION\n2\nENTITIES\n0\nENDSEC\n0\nEOF\n", encoding="utf-8")

    # Truncated 6-byte AC1032 + exit code 1 must fail and preserve existing target
    trunc_dir = tmp_path / "trunc"
    trunc_dir.mkdir()
    trunc_oda = _make_mock_cli(
        trunc_dir,
        "ODAFileConverter",
        "import pathlib, sys\n"
        "(pathlib.Path(sys.argv[2]) / 'drawing.dwg').write_bytes(b'AC1032')\n"
        "sys.stderr.write('truncated write\\n')\n"
        "sys.exit(1)\n",
    )
    existing = tmp_path / "keep.dwg"
    existing.write_bytes(b"AC1032\x00\x00original-good-data")
    with pytest.raises(RuntimeError, match="failed to write DWG.*truncated write"):
        dwg.dxf_to_dwg(src_dxf, existing, converter=trunc_oda)
    assert existing.read_bytes() == b"AC1032\x00\x00original-good-data"

    # Junk output + exit code 1 on dwg_to_dxf must fail (not silently return empty drawing)
    junk_dir = tmp_path / "junk"
    junk_dir.mkdir()
    junk_oda = _make_mock_cli(
        junk_dir,
        "ODAFileConverter",
        "import pathlib, sys\n"
        "(pathlib.Path(sys.argv[2]) / 'drawing.dxf').write_bytes(b'CORRUPT')\n"
        "sys.stderr.write('corrupt input\\n')\n"
        "sys.exit(1)\n",
    )
    with pytest.raises(RuntimeError, match="failed to read DWG.*corrupt input"):
        dwg.dwg_to_dxf(existing, tmp_path / "bad.dxf", converter=junk_oda)
    with pytest.raises(ValueError, match="Could not convert"):
        dxf_import.read_dxf(existing, converter=junk_oda)

    # Non-binary text file named .dwg must be rejected before invoking converter
    marker = tmp_path / "converter_was_invoked"
    spy_dir = tmp_path / "spy"
    spy_dir.mkdir()
    spy_oda = _make_mock_cli(
        spy_dir,
        "ODAFileConverter",
        f"import pathlib\npathlib.Path({str(marker)!r}).write_text('ran', encoding='utf-8')\n",
    )
    fake_dwg = tmp_path / "corrupt.dwg"
    fake_dwg.write_bytes(b"NOT_A_DWG_FILE_AT_ALL")
    with pytest.raises(RuntimeError, match="not a valid binary AutoCAD DWG"):
        dwg.dwg_to_dxf(fake_dwg, tmp_path / "never.dxf", converter=spy_oda)
    with pytest.raises(ValueError, match="not a valid binary AutoCAD DWG"):
        dxf_import.read_dxf(fake_dwg, converter=spy_oda)
    assert not marker.exists()


def test_floorplan_dialog_export_buttons_fit_without_clipping():
    from PySide6 import QtWidgets
    from postterra_sketchmapper.ui.floorplan_dialog import FloorPlanDialog

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    dlg = FloorPlanDialog()
    try:
        dlg.show()
        app.processEvents()
        for btn in (dlg.save_dxf_btn, dlg.save_dwg_btn, dlg.add_model_btn):
            if btn.isVisibleTo(dlg):
                assert btn.width() >= btn.sizeHint().width(), (
                    f"{btn.text()!r} clipped: width={btn.width()} < sizeHint={btn.sizeHint().width()}"
                )
    finally:
        dlg.close()
        app.processEvents()
