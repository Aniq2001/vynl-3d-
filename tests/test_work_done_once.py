"""Second speed pass (12-09): work that was done again and again is done once.
Extract outlines builds its neighbour tree in under half the time; a loaded scan keeps its bounds and middle (the map
under the design asked for them a second after every edit); Khubaib's cut-out is kept on disk instead of being cut
from his drawing at every start."""
import types

import numpy as np
import pytest

from postterra_sketchmapper import khubaib as kb
from postterra_sketchmapper import outlines as ol
from postterra_sketchmapper.loaders import PointCloud
from postterra_sketchmapper.project import Project


def _scan(n=20000, seed=3):
    rng = np.random.default_rng(seed)
    pts = rng.random((n, 3)) * [80.0, 50.0, 12.0] + [-20.0, 5.0, 0.0]
    return PointCloud(points=pts)


# ------------------------------------------------------------------ outlines
def test_the_grid_over_a_scan_is_the_same_as_before():
    pts = _scan().points
    g = ol._Grid.covering(pts[:, :2], 0.5, margin_cells=6)  # a (N, 2) slice of (N, 3) points, as the app gives it
    origin = pts[:, :2].min(axis=0) - 6 * 0.5
    shape = np.floor((pts[:, :2].max(axis=0) - origin) / 0.5).astype(int) + 6 + 1
    assert np.array_equal(g.origin, origin) and np.array_equal(g.shape, shape)


def test_the_quicker_tree_finds_the_same_neighbours():
    from scipy.spatial import cKDTree

    pts = _scan(5000).points
    samples = pts[::7]
    _, a = cKDTree(pts).query(samples, k=12)
    _, b = cKDTree(pts, balanced_tree=False, compact_nodes=False).query(samples, k=12)
    assert np.array_equal(np.sort(a, axis=1), np.sort(b, axis=1))


# ------------------------------------------------------------------ a scan keeps its bounds and middle
def test_a_scan_keeps_its_bounds_and_middle_until_its_points_are_replaced():
    pc = _scan()
    p = pc.points
    assert pc.xy_bounds() == (p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max())
    assert np.array_equal(pc.xy_middle(), p[:, :2].mean(axis=0))  # the very number ground_z always used
    kept = pc._kept_summary
    pc.xy_bounds()
    pc.xy_middle()[0] = 1e9  # a copy: the kept middle stays
    assert pc._kept_summary is kept and pc.xy_middle()[0] != 1e9
    pc.points = p + [100.0, 0.0, 0.0]  # a new array: worked out again
    assert pc.xy_bounds()[0] == pytest.approx(p[:, 0].min() + 100.0)
    assert PointCloud(points=np.zeros((0, 3))).xy_bounds() == (0.0, 0.0, 0.0, 0.0)


def test_ground_height_under_a_scan_is_unchanged():
    prj = Project()
    prj.data = _scan()
    middle = prj.data.points[:, :2].mean(axis=0)
    prj.ground_z()  # builds the ground model
    assert prj.ground_z() == float(prj._ground.sample(middle[None, :])[0])


def test_the_map_finds_a_scan_by_its_kept_bounds():
    from postterra_sketchmapper.ui.maplayer import MapLayer

    prj = Project()
    prj.data = _scan()
    win = types.SimpleNamespace(project=prj)
    pts = prj.data.points
    x0, y0, x1, y1 = MapLayer._design_xy(win)
    assert (x0, y0) == tuple(pts[:, :2].min(axis=0)) and (x1, y1) == tuple(pts[:, :2].max(axis=0))
    prj.data.points = np.zeros((0, 3))
    assert MapLayer._design_xy(win) == (0.0, 0.0, 0.0, 0.0)


# ------------------------------------------------------------------ Khubaib's cut-out is kept
@pytest.fixture
def fresh_cutouts():
    kb._cutout.cache_clear()
    yield
    kb._cutout.cache_clear()


def test_khubaib_is_cut_once_then_read_back(fresh_cutouts, monkeypatch):
    shipped, own = kb.cut_files()
    assert not shipped.exists() and not own.exists()  # a fresh app data folder (conftest), no packaged copy
    rgb, him = kb.cutout()
    assert own.is_file()
    kb._cutout.cache_clear()
    monkeypatch.setattr(kb, "cut_now", lambda outfit="": pytest.fail("cut again instead of read back"))
    rgb2, him2 = kb.cutout()
    assert np.array_equal(rgb, rgb2) and np.array_equal(him, him2) and him2.dtype == bool


def test_a_damaged_kept_cutout_is_cut_again_and_old_ones_go(fresh_cutouts):
    own = kb.cut_files()[1]
    own.parent.mkdir(parents=True, exist_ok=True)
    own.write_bytes(b"not a zip")
    stale = own.parent / "everyday-0123456789abcdef.npz"  # from an older drawing or code
    stale.write_bytes(b"old")
    other = own.parent / "cny-0123456789abcdef.npz"  # another outfit's: stays
    other.write_bytes(b"other")
    rgb, him = kb.cutout()
    assert him.any() and own.stat().st_size > 1000
    assert not stale.exists() and other.exists()


def test_a_new_drawing_gets_a_new_name(monkeypatch, tmp_path):
    before = kb.cut_files()[1].name
    art = tmp_path / "khubaib.png"
    art.write_bytes(kb.ART.read_bytes() + b"\0")
    monkeypatch.setattr(kb, "art_path", lambda outfit="": art)
    assert kb.cut_files()[1].name != before


def test_the_package_cuts_him_ahead():
    from pathlib import Path

    src = (Path(__file__).resolve().parent.parent / "tools" / "build_package.py").read_text(encoding="utf-8")
    assert "kb.save_cutout(kb.cut_files(o)[0], *kb.cut_now(o))" in src


# ------------------------------------------------------------------ the setup gets the app ready
def test_the_warmup_loads_everything_it_lists_and_never_fails():
    from postterra_sketchmapper import warmup

    done = warmup.load()
    assert set(done) == set(warmup.MODULES)
    assert all(isinstance(took, float) for took in done.values()), done  # every one of them loads here
    assert warmup.load(("no_such_module_here",)) == {"no_such_module_here": "ModuleNotFoundError"}


def test_the_warmup_reads_the_program_files_only_of_an_installed_copy(tmp_path):
    from postterra_sketchmapper import warmup

    assert warmup.package_root() is None  # from the source folder: nothing new to check
    (tmp_path / "runtime").mkdir()
    (tmp_path / "runtime" / "python313.dll").write_bytes(b"x" * 10)
    (tmp_path / "runtime" / "Lib" / "site").mkdir(parents=True)
    (tmp_path / "runtime" / "Lib" / "site" / "_core.pyd").write_bytes(b"y" * (3 << 20))  # read in pieces
    (tmp_path / "runtime" / "Lib" / "site" / "notes.py").write_bytes(b"z" * 7)
    (tmp_path / "App.EXE").write_bytes(b"e" * 5)
    here = tmp_path / "app" / "postterra_sketchmapper" / "warmup.py"
    assert warmup.package_root(here) == tmp_path
    assert warmup.read_program_files(tmp_path) == (3, 10 + (3 << 20) + 5)
    assert warmup.package_root(tmp_path / "elsewhere" / "app" / "pkg" / "warmup.py") is None


def test_the_warmup_draws_one_picture_and_always_ends_well(qapp, monkeypatch, capsys):
    from postterra_sketchmapper import warmup
    from postterra_sketchmapper.ui import graphics

    monkeypatch.setattr(warmup, "quiet_errors", lambda: None)  # the error mode of the test process stays
    assert warmup.draw_once() == "drawn"
    monkeypatch.setattr(graphics, "probe", lambda: {"ok": False})
    assert warmup.draw_once() == "skipped (no working OpenGL)"  # a PC whose OpenGL is broken: not even tried
    monkeypatch.setattr(graphics, "probe", lambda: 1 / 0)
    assert warmup.draw_once() == "skipped (ZeroDivisionError)"
    assert warmup.main(["--report"]) == 0
    out = capsys.readouterr().out
    assert "program files: from source" in out and "3D picture: skipped" in out


def test_the_setup_runs_the_warmup_hidden_before_it_offers_to_start():
    from pathlib import Path

    iss = (Path(__file__).resolve().parent.parent / "tools" / "package" / "setup.iss").read_text(encoding="utf-8")
    run = iss[iss.index("[Run]"):iss.index("[UninstallDelete]")]
    warm = run.index('Parameters: "-m postterra_sketchmapper.warmup"')
    assert warm < run.index("postinstall") and "runhidden waituntilterminated" in run[warm:run.index("\n", warm)]
