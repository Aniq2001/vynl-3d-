"""The component-definition writer/reader shared by project files and presets (projectzip.py): definitions go
through a zip and come back with the same buildings, models, pictures, stickers, textures and copies inside them,
file names can sit under a folder (presets use "content/"), and a project file is written exactly as before the
writer moved out of Project.save."""
import io
import json
import zipfile
from pathlib import Path

import numpy as np

from postterra_sketchmapper.groups import content_signature
from postterra_sketchmapper.project import Project, _building_row
from postterra_sketchmapper.projectzip import ZipReader, ZipWriter
from projectzip_fixture import make_fixture

EXPECTED = Path(__file__).parent / "data" / "projectzip_expected.json"


def _through_zip(definitions, prefix="content/"):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        w = ZipWriter(z, prefix)
        rows = [w.definition(d) for d in definitions]
        z.writestr(prefix + "content.json", json.dumps(rows))
    with zipfile.ZipFile(io.BytesIO(buf.getvalue())) as z:
        names = z.namelist()
        r = ZipReader(z)
        back = [r.definition(row) for row in json.loads(z.read(prefix + "content.json"))]
    return rows, names, back


def _rgb(img):
    return np.asarray(img)[..., :3]


def test_definition_round_trip_through_zip():
    prj = make_fixture()
    _rows, names, back = _through_zip(prj.definitions)
    assert all(n.startswith("content/") for n in names)
    assert [d.name for d in back] == ["Panel door", "Palm tree", "Casement window", "Shop"]
    for d, e in zip(prj.definitions, back):
        assert e.signature == content_signature(e.content)
        assert (e.glue, e.cut_opening, e.attributes) == (d.glue, d.cut_opening, d.attributes)
        a, b = d.content, e.content
        assert [_building_row(x) for x in a["buildings"]] == [_building_row(x) for x in b["buildings"]]
        for x, y in zip(a["buildings"], b["buildings"]):
            if x.solid is not None:
                assert abs(x.solid.volume() - y.solid.volume()) < 1e-9
        assert len(a["models"]) == len(b["models"])
        for m, n in zip(a["models"], b["models"]):
            assert (m.id, m.name, m.color) == (n.id, n.name, n.color) and np.allclose(m.matrix, n.matrix)
            for p, q in zip(m.parts, n.parts):
                assert p.name == q.name and p.color == q.color
                assert np.array_equal(p.vertices, q.vertices) and np.array_equal(p.faces, q.faces)
                assert (p.image is None) == (q.image is None)
                if p.image is not None:
                    assert np.array_equal(_rgb(p.image), _rgb(q.image))
        assert len(a["stickers"]) == len(b["stickers"])
        for s, t in zip(a["stickers"], b["stickers"]):
            assert s.name == t.name and np.allclose(s.center, t.center)
            assert np.array_equal(_rgb(s.image), _rgb(t.image))
        assert sorted(a["textures"]) == sorted(b["textures"])
        for bid in a["textures"]:
            for k, t in a["textures"][bid].items():
                u = b["textures"][bid][k]
                assert (t.name, t.tile_w, t.tile_h) == (u.name, u.tile_w, u.tile_h)
                assert np.array_equal(_rgb(t.image), _rgb(u.image))
        assert [{k: v for k, v in r.items() if k != "matrix"} for r in a["groups"]] == \
               [{k: v for k, v in r.items() if k != "matrix"} for r in b["groups"]]
    shop = back[3].content
    assert len(shop["stickers"]) == 1 and len(shop["textures"]) == 1
    assert any(r["ref"] and r["definition"] == "Casement window" for r in shop["groups"])


def test_project_file_unchanged_by_refactor(tmp_path):
    expected = json.loads(EXPECTED.read_text())
    path = tmp_path / "fixture.ptsm"
    make_fixture().save(str(path))
    with zipfile.ZipFile(path) as z:
        assert sorted(z.namelist()) == expected["names"]
        assert json.loads(z.read("project.json")) == expected["project"]


def test_project_opens_the_same_after_refactor(tmp_path):
    path = tmp_path / "fixture.ptsm"
    prj = make_fixture()
    prj.save(str(path))
    back = Project.open(str(path))
    assert [d.name for d in back.definitions] == [d.name for d in prj.definitions]
    assert len(back.models) == len(prj.models) and len(back.stickers) == len(prj.stickers)
    assert sorted(back.building_textures) == sorted(prj.building_textures)
    shop = back.definition("Shop").content
    assert len(shop["stickers"]) == 1 and len(shop["textures"]) == 1 and len(shop["buildings"]) == 1
