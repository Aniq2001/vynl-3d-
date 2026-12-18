"""The reading order of skp.load_skp with the "skp_open" switch on and off."""
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from skp_helpers import DATA  # noqa: E402

from postterra_sketchmapper import features, skp, skp_native, skp_open  # noqa: E402
from postterra_sketchmapper.project import Project  # noqa: E402

CHURCH = next((p for p in (Path.home() / "Downloads" / "Telegram Desktop" / "ST_PETER_CHURCH.skp",
                            Path("D:/tele download/ST_PETER_CHURCH.skp")) if p.is_file()),
              Path.home() / "Downloads" / "Telegram Desktop" / "ST_PETER_CHURCH.skp")
SENTINEL = object()


@pytest.fixture
def on(monkeypatch):
    monkeypatch.setenv("POSTTERRA_FEATURES", "skp_open")


@pytest.fixture
def off(monkeypatch):
    monkeypatch.delenv("POSTTERRA_FEATURES", raising=False)
    monkeypatch.setitem(features.DEFAULTS, "skp_open", False)


@pytest.fixture
def no_sdk(monkeypatch):
    monkeypatch.setattr(skp, "find_dll", lambda: None)
    monkeypatch.setattr(skp, "_api_instance", None)


def fail(*a, **k):
    raise AssertionError("this reader must not be called")


def raise_(exc):
    def f(*a, **k):
        raise exc
    return f


def spy(monkeypatch, module, name):
    """Wrap module.name; returns the list of (args, time) of its calls."""
    real = getattr(module, name)
    calls = []

    def wrapper(*a, **k):
        calls.append((a, time.perf_counter()))
        return real(*a, **k)

    monkeypatch.setattr(module, name, wrapper)
    return calls


def test_switch_off_an_old_file_still_asks_for_the_sdk(off, no_sdk):
    with pytest.raises(skp.SketchUpUnavailable, match="2020 or older"):
        skp.load_skp(DATA / "nesting_2013.skp")


def test_switch_on_an_old_file_opens_without_the_sdk(on, no_sdk):
    m = Project().import_model(DATA / "nesting_2013.skp")
    assert sum(len(p.faces) for p in m.parts) > 0


def test_2021_files_with_no_textures_still_go_through_skp_native(on, monkeypatch):
    monkeypatch.setattr(skp_open, "load", fail)
    calls = spy(monkeypatch, skp_native, "load")
    assert skp.load_skp(DATA / "nesting_2021.skp").parts
    assert len(calls) == 1 and Path(calls[0][0][0]) == DATA / "nesting_2021.skp"


def test_a_2021_file_skp_native_cant_follow_goes_to_openskp(on, monkeypatch):
    monkeypatch.setattr(skp_native, "load", raise_(skp_native.SkpFormatError("odd")))
    calls = spy(monkeypatch, skp_open, "load")
    assert skp.load_skp(DATA / "nesting_2021.skp").parts
    assert len(calls) == 1


def test_the_sdk_is_only_the_last_try(on, monkeypatch):
    monkeypatch.setattr(skp, "find_dll", lambda: Path("SketchUpAPI.dll"))
    monkeypatch.setattr(skp, "_load_with_sdk", lambda path: SENTINEL)
    assert skp.load_skp(DATA / "nesting_2013.skp") is not SENTINEL  # OpenSKP read it, SDK untouched
    monkeypatch.setattr(skp_open, "load", raise_(skp_open.SkpOpenError("odd")))
    assert skp.load_skp(DATA / "nesting_2013.skp") is SENTINEL


def test_a_damaged_file_says_so_in_plain_words(on, no_sdk, tmp_path):
    cut = tmp_path / "half.skp"
    cut.write_bytes((DATA / "nesting_2017.skp").read_bytes()[:3000])
    with pytest.raises(skp_open.SkpOpenError):  # the cut must really stop OpenSKP, or this test proves nothing
        skp_open.load(cut)
    with pytest.raises(skp.SketchUpUnavailable, match="half.skp.*damaged"):
        Project().import_model(cut)  # not wrapped: the import window shows the (optional) SDK help


def test_when_the_sdk_tried_too_the_message_does_not_offer_it_again(on, monkeypatch, tmp_path):
    path = tmp_path / "odd.skp"
    path.write_bytes(b"not a SketchUp file")
    monkeypatch.setattr(skp_open, "load", raise_(skp_open.SkpOpenError("odd")))
    monkeypatch.setattr(skp, "find_dll", lambda: Path("SketchUpAPI.dll"))
    monkeypatch.setattr(skp, "_load_with_sdk", raise_(skp.SketchUpError("SketchUp could not open odd.skp (error 3).")))
    with pytest.raises(skp.SketchUpUnavailable) as e:
        skp.load_skp(path)
    text = str(e.value)
    assert text.count("odd.skp") == 1 and "SketchUp C SDK could not open it either" in text
    assert "can try it too" not in text


def _crc_damaged(tmp_path):
    """A copy of nesting_2021.skp with one byte changed inside its model.dat member (zipfile: Bad CRC-32)."""
    import zipfile
    data = bytearray((DATA / "nesting_2021.skp").read_bytes())
    with zipfile.ZipFile(DATA / "nesting_2021.skp") as z:
        info = z.getinfo("model.dat")
    data[info.header_offset + 30 + len(info.filename) + len(info.extra) + 1000] ^= 0xFF
    path = tmp_path / "crc.skp"
    path.write_bytes(bytes(data))
    return path


def test_a_2021_file_damaged_beyond_skp_native_says_damaged_in_plain_words(on, no_sdk, tmp_path):
    path = _crc_damaged(tmp_path)
    with pytest.raises(Exception) as native:  # the damage must stop skp_native with something that is not its own error
        skp_native.load(path)
    assert not isinstance(native.value, skp_native.SkpFormatError)
    with pytest.raises(skp.SketchUpUnavailable, match="crc.skp.*damaged"):
        skp.load_skp(path)


def test_a_2021_file_damaged_beyond_skp_native_goes_on_to_the_sdk(on, monkeypatch, tmp_path):
    path = _crc_damaged(tmp_path)
    monkeypatch.setattr(skp_open, "load", raise_(skp_open.SkpOpenError("odd")))
    monkeypatch.setattr(skp, "find_dll", lambda: Path("SketchUpAPI.dll"))
    monkeypatch.setattr(skp, "_load_with_sdk", lambda p: SENTINEL)
    assert skp.load_skp(path) is SENTINEL


def test_skp_natives_no_faces_stops_the_chain(on, monkeypatch):
    monkeypatch.setattr(skp_native, "can_read", lambda p: True)
    monkeypatch.setattr(skp_native, "load", raise_(ValueError("No faces found in x.skp")))
    monkeypatch.setattr(skp_open, "load", fail)
    monkeypatch.setattr(skp, "find_dll", lambda: Path("SketchUpAPI.dll"))
    monkeypatch.setattr(skp, "_load_with_sdk", fail)
    with pytest.raises(ValueError, match="No faces found"):
        skp.load_skp(DATA / "nesting_2021.skp")


def test_an_empty_file_says_it_has_no_faces(on, no_sdk):
    with pytest.raises(ValueError, match="No faces found"):
        skp.load_skp(DATA / "legacy_empty_2020.skp")


@pytest.mark.skipif(not CHURCH.is_file(), reason="the user's own SketchUp 2024 file is not on this computer")
def test_st_peter_opens_with_its_textures_read_once(on, monkeypatch):
    monkeypatch.setattr(skp_native, "load", fail)  # textured, so OpenSKP reads it, and only OpenSKP
    calls = spy(monkeypatch, skp_open, "load")
    t0 = time.perf_counter()
    m = skp.load_skp(CHURCH)
    assert len(calls) == 1 and calls[0][1] - t0 < 0.05 and m.note == ""
    assert sum(len(p.faces) for p in m.parts) > 4_000_000
    assert sum(1 for p in m.parts if p.image is not None and p.uv is not None) >= 10


# --------------------------------------------------------------------------- importing in the window
@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path / "home"))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    w.map_wanted = False  # no satellite tiles from the internet here
    yield w
    w._may_close = lambda *a: True
    w.close()


def test_a_file_read_in_part_says_so_in_the_import_status_line(on, no_sdk, win):
    win.import_model_dialog(DATA / "classic_scenes_2018.skp")
    text = win.statusBar().currentMessage()
    assert text.startswith("Imported 'classic_scenes_2018' (") and "(65 items of the file could not be read)" in text


def test_a_whole_file_says_nothing_more(on, no_sdk, win):
    win.import_model_dialog(DATA / "nesting_2013.skp")
    assert "could not be read" not in win.statusBar().currentMessage()


def test_a_file_no_reader_can_open_is_named_once(on, no_sdk, win, tmp_path):
    path = tmp_path / "broken.skp"
    path.write_bytes(b"not a SketchUp file at all")
    said = []
    win.show_sketchup_setup = lambda reason="": said.append(reason)
    win.import_model_dialog(path)
    assert len(said) == 1 and said[0].startswith("SketchMapper could not open broken.skp (")
    assert said[0].count("broken.skp") == 1


# --------------------------------------------------------------------------- the SketchUp set-up window
@pytest.fixture
def host(qapp):
    from test_ui_maptools import Host
    w = Host()
    yield w
    w.deleteLater()


def test_switch_on_the_sketchup_window_is_optional_help(on, no_sdk, host):
    from PySide6 import QtWidgets
    dlg = host.sketchup_setup_dialog()
    text = " ".join(l.text() for l in dlg.findChildren(QtWidgets.QLabel))
    assert "not needed any more" in text and "Optional, not set up" in dlg.state.text()
    assert "Not set up yet" not in dlg.state.text()
    assert "Then Import 3D model" not in text


def test_switch_off_the_sketchup_window_is_unchanged(off, no_sdk, host):
    from PySide6 import QtWidgets
    dlg = host.sketchup_setup_dialog()
    assert "Not set up yet" in dlg.state.text()
    text = " ".join(l.text() for l in dlg.findChildren(QtWidgets.QLabel))
    assert "Then Import 3D model" in text
