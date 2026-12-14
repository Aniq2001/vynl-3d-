"""The speed benchmark harness (tools/speed_bench.py): its numbers and its built scene. No window is opened here."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))

import speed_bench  # noqa: E402

from postterra_sketchmapper.project import Project  # noqa: E402


def test_summarise_median_and_95th_percentile():
    assert speed_bench.summarise([10] * 94 + [100] * 6) == {"median_ms": 10.0, "p95_ms": 100.0}


def test_built_copies_open_with_500_copies_of_one_component(tmp_path):
    path = speed_bench.build_copies(tmp_path / "copies.ptsm")
    prj = Project.open(path)
    assert [d.name for d in prj.definitions] == ["Post"]
    assert len(prj.instances("Post")) == 500
    assert len(prj.models) == 500
    parts = prj.models[0].parts
    assert len(parts) == 3
    assert sum(p.image is not None and p.uv is not None for p in parts) == 1
    assert 2700 <= sum(len(p.faces) for p in parts) <= 3300
    assert 1_350_000 <= sum(len(p.faces) for m in prj.models for p in m.parts) <= 1_650_000
    assert len({tuple(m.matrix[:3, 3].round(3)) for m in prj.models}) == 500
