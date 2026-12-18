"""A SketchUp 2021+ file with textured materials opens with its textures (OpenSKP first), and still opens, as plain
colours with a note, when OpenSKP can't read it whole. Files with no textures stay on the quick skp_native path."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from skp_helpers import DATA  # noqa: E402

from postterra_sketchmapper import skp, skp_native, skp_open  # noqa: E402
from postterra_sketchmapper.loaders import MeshModel  # noqa: E402
from postterra_sketchmapper.project import Project  # noqa: E402
from test_skp_routing import SENTINEL, fail, raise_, spy  # noqa: E402

TEXTURED = DATA / "texture_tiff_2021.skp"  # one material with a TIFF picture
PLAIN = DATA / "nesting_2021.skp"  # colours only


@pytest.fixture(autouse=True)
def on(monkeypatch):
    monkeypatch.setenv("POSTTERRA_FEATURES", "skp_open")


@pytest.fixture
def no_sdk(monkeypatch):
    monkeypatch.setattr(skp, "find_dll", lambda: None)
    monkeypatch.setattr(skp, "_api_instance", None)


def textured(m):
    return [p for p in m.parts if p.image is not None and p.uv is not None]


def test_the_quick_reader_tells_which_files_have_textures():
    assert skp_native.has_textures(TEXTURED)
    assert not skp_native.has_textures(PLAIN)
    assert not skp_native.has_textures(DATA / "nesting_2013.skp")  # not a 2021+ file: nothing to tell


def test_a_textured_2021_file_comes_in_with_its_textures(no_sdk, monkeypatch):
    native = spy(monkeypatch, skp_native, "load")
    m = skp.load_skp(TEXTURED)
    assert len(textured(m)) == 1 and m.note == ""
    assert native == []  # read once, not twice


def test_a_2021_file_with_no_textures_stays_on_the_quick_reader(no_sdk, monkeypatch):
    monkeypatch.setattr(skp_open, "load", fail)
    assert skp.load_skp(PLAIN).parts


def test_when_openskp_cant_follow_it_the_file_still_opens_as_colours_and_says_so(no_sdk, monkeypatch):
    monkeypatch.setattr(skp_open, "load", raise_(skp_open.SkpOpenError("odd")))
    m = skp.load_skp(TEXTURED)
    assert m.parts and not textured(m)
    assert m.note == "textures came in as plain colours: their reader could not follow this file"


def test_when_openskp_reads_only_part_of_it_the_whole_file_comes_in_as_colours(no_sdk, monkeypatch):
    part = skp_open.load(TEXTURED)
    part.note = "3 items of the file could not be read"
    monkeypatch.setattr(skp_open, "load", lambda p: part)
    m = skp.load_skp(TEXTURED)
    assert m is not part and not textured(m)
    assert m.note == "textures came in as plain colours: their reader could read only part of this file"


def test_when_memory_runs_out_reading_textures_the_file_still_opens(no_sdk, monkeypatch):
    monkeypatch.setattr(skp_open, "load", raise_(MemoryError()))
    m = skp.load_skp(TEXTURED)
    assert m.parts and not textured(m)
    assert m.note == "textures came in as plain colours: not enough memory to read them"


def test_openskp_finding_no_faces_lets_the_quick_reader_decide(no_sdk, monkeypatch):
    monkeypatch.setattr(skp_open, "load", raise_(ValueError("No faces found in texture_tiff_2021.skp")))
    m = skp.load_skp(TEXTURED)
    assert m.parts and not textured(m)


def test_a_part_read_beats_nothing_when_the_quick_reader_fails_too(no_sdk, monkeypatch):
    part = MeshModel(parts=skp_open.load(TEXTURED).parts, note="3 items of the file could not be read")
    monkeypatch.setattr(skp_open, "load", lambda p: part)
    monkeypatch.setattr(skp_native, "load", raise_(skp_native.SkpFormatError("odd")))
    assert skp.load_skp(TEXTURED) is part


def test_openskp_is_not_tried_twice_and_the_sdk_is_still_last(monkeypatch):
    calls = []

    def openskp(p):
        calls.append(p)
        raise skp_open.SkpOpenError("odd")

    monkeypatch.setattr(skp_open, "load", openskp)
    monkeypatch.setattr(skp_native, "load", raise_(skp_native.SkpFormatError("odd")))
    monkeypatch.setattr(skp, "find_dll", lambda: Path("SketchUpAPI.dll"))
    monkeypatch.setattr(skp, "_load_with_sdk", lambda p: SENTINEL)
    assert skp.load_skp(TEXTURED) is SENTINEL
    assert len(calls) == 1


def test_when_no_reader_can_open_it_the_message_names_the_file_once(no_sdk, monkeypatch):
    monkeypatch.setattr(skp_open, "load", raise_(skp_open.SkpOpenError("odd record")))
    monkeypatch.setattr(skp_native, "load", raise_(skp_native.SkpFormatError("odd")))
    with pytest.raises(skp.SketchUpUnavailable) as e:
        skp.load_skp(TEXTURED)
    assert str(e.value).count("texture_tiff_2021.skp") == 1 and "odd record" in str(e.value)


def test_the_model_imported_into_a_design_keeps_its_textures(no_sdk):
    m = Project().import_model(TEXTURED)
    assert textured(m) and m.import_note == ""
