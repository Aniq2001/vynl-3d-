"""The vendored OpenSKP reader and writer (postterra_sketchmapper/third_party/openskp)."""
import ast
import importlib
import sys
from pathlib import Path

import pytest
from skp_helpers import CROSS_CHECK, DATA, header_major, header_version

from postterra_sketchmapper import open_source

PKG = Path(open_source.__file__).parent
OPENSKP = PKG / "third_party" / "openskp"

VENDORED = {"__init__.py", "_safe_xml.py", "errors.py", "model.py", "_core.py", "legacy.py", "_blank_document.py",
            "_vff_records.py", "_packed_geometry.py", "_face_groups.py", "create.py"}
BILLION_LAUGHS = (b'<?xml version="1.0"?><!DOCTYPE lolz [<!ENTITY lol "lol">'
                  + b"".join(b'<!ENTITY lol%d "%s">' % (i, b"&lol%d;" % (i - 1) * 10) for i in range(1, 10))
                  + b"]><lolz>&lol9;</lolz>")


def _import_all():
    from postterra_sketchmapper.third_party.openskp import _safe_xml  # noqa: F401
    mods = {}
    for name in sorted(VENDORED):
        mod = "postterra_sketchmapper.third_party.openskp" + ("" if name == "__init__.py" else "." + name[:-3])
        mods[name] = importlib.import_module(mod)
    return mods


def test_only_the_reader_and_writer_modules_are_vendored():
    assert {p.name for p in OPENSKP.iterdir() if p.is_file()} == VENDORED


def test_vendored_code_needs_no_new_packages(monkeypatch):
    monkeypatch.setitem(sys.modules, "defusedxml", None)
    monkeypatch.setitem(sys.modules, "mapbox_earcut", None)
    for key in [k for k in sys.modules if k.startswith("postterra_sketchmapper.third_party")]:
        monkeypatch.delitem(sys.modules, key)
    _import_all()
    for name in VENDORED:
        tree = ast.parse((OPENSKP / name).read_bytes())
        for node in ast.walk(tree):
            names = ([a.name for a in node.names] if isinstance(node, ast.Import)
                     else [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
            assert not any(n.split(".")[0] in ("defusedxml", "mapbox_earcut") for n in names), name


def test_copied_files_name_their_source():
    for name in VENDORED - {"__init__.py", "_safe_xml.py"}:
        head = (OPENSKP / name).read_text(encoding="utf-8").splitlines()[:3]
        assert any("OpenSKP python-v1.8.0" in line for line in head), name


def test_licence_file_and_open_source_entry():
    text = (PKG / "LICENSE-openskp.txt").read_text(encoding="utf-8")
    assert "MIT License" in text and "Copyright (c) 2024-2026 Ahsan Mehmood" in text
    assert ("OpenSKP (SketchUp file reader and writer)", "MIT", "file:LICENSE-openskp.txt") in open_source.PARTS


@pytest.fixture
def _safe_xml():
    from postterra_sketchmapper.third_party.openskp import _safe_xml
    return _safe_xml


def test_safe_xml_reads_a_material(_safe_xml):
    xml = b'<mat:material xmlns:mat="http://sketchup.google.com/schemas/sketchup/1.0/material" name="Brick"/>'
    assert _safe_xml.fromstring(xml).get("name") == "Brick"


@pytest.mark.parametrize("xml", [BILLION_LAUGHS, b'<!DOCTYPE x SYSTEM "file:///c:/windows/win.ini"><x/>',
                                 b'<!DOCTYPE x [<!ENTITY e SYSTEM "file:///c:/windows/win.ini">]><x>&e;</x>'])
def test_safe_xml_refuses_dtds_and_entities(_safe_xml, xml):
    with pytest.raises(_safe_xml.DefusedXmlException):
        _safe_xml.fromstring(xml)


def test_safe_xml_refuses_huge_input(_safe_xml):
    with pytest.raises(_safe_xml.DefusedXmlException):
        _safe_xml.fromstring(b"<a>" + b"x" * _safe_xml.MAX_BYTES + b"</a>")


def test_safe_xml_broken_xml_is_a_parse_error(_safe_xml):
    with pytest.raises(_safe_xml.ParseError):
        _safe_xml.fromstring(b"<a>")


def test_the_fixtures_are_2013_to_2020_files_with_the_licence():
    for f in DATA.glob("*.skp"):
        assert f.name in CROSS_CHECK or 13 <= header_major(f) <= 20, f.name
    assert (DATA / "LICENSE-openskp.txt").is_file()
    readme = (DATA / "README.txt").read_text(encoding="utf-8")
    assert "python-v1.8.0" in readme and all(f.name in readme for f in DATA.glob("*.skp"))


def test_the_vendored_reader_reads_a_2013_file():
    from postterra_sketchmapper.third_party.openskp.model import SkpFile
    model = SkpFile.open(DATA / "nesting_2013.skp").parse()
    assert sum(len(d.faces) for d in [model.root, *model.definitions.values()]) > 0


def test_the_vendored_writer_writes_a_2017_file(tmp_path):
    from postterra_sketchmapper.third_party.openskp import create
    from postterra_sketchmapper.third_party.openskp.model import SkpFile
    b = create.create()
    with b.add_group("Box") as g:
        g.add_face([(0, 0, 0), (10, 0, 0), (10, 10, 0), (0, 10, 0)])
    b.save(str(tmp_path / "box.skp"))
    assert header_version(tmp_path / "box.skp").startswith("{17.")
    model = SkpFile.open(tmp_path / "box.skp").parse()
    assert sum(len(d.faces) for d in [model.root, *model.definitions.values()]) == 1
