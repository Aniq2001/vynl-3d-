"""The Facade from photos window: corners dragged, boxes drawn and removed, walls chosen, nothing changed until
the placements are put on the model (in one Undo step)."""
import numpy as np
import pytest
from PIL import Image
from PySide6 import QtCore
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from shapely.geometry import box

from postterra_sketchmapper import facade as fc
from postterra_sketchmapper.project import Project
from postterra_sketchmapper.ui.facade_dialog import FacadeDialog


@pytest.fixture
def scene():
    prj = Project()
    b = prj.add_building(box(0, 0, 12, 8), 10.0, base_z=0.0)
    south = next(w for w in fc.facade_walls(b) if w.name == "South wall")
    return prj, b, south


@pytest.fixture
def dlg(qapp, scene):
    prj, b, south = scene
    d = FacadeDialog(prj, b.id, south.index)
    d.resize(1200, 720)
    d.show()
    QTest.qWait(20)
    yield d
    d.close()
    d.deleteLater()


def _point(view, x, y) -> QtCore.QPoint:
    return view.to_widget(x, y).toPoint()


def test_nothing_changes_until_put_on_the_wall(dlg, scene):
    prj, _b, south = scene
    steps = len(prj._undo)
    assert not dlg.ok_btn.isEnabled()  # no photo yet
    job = dlg.add_sample()
    assert dlg.ok_btn.isEnabled() and job.wall_index == south.index
    assert np.abs(job.corners - np.array(fc.SAMPLE_CORNERS)).max() < 0.02 * job.image.shape[1]
    assert dlg.detail_list.count() == len(job.details) == len(fc.SAMPLE_DETAILS)
    assert "10 windows" in dlg.detail_note.text() and "1 door" in dlg.detail_note.text()
    assert dlg.mode == "details" and dlg.replace_old
    assert prj.stickers == [] and len(prj._undo) == steps


def test_dragging_a_corner_straightens_the_facade_again(dlg):
    job = dlg.add_sample()
    before = job.preview.copy()
    view = dlg.corner_view
    x, y = job.corners[0]
    QTest.mousePress(view, Qt.LeftButton, Qt.NoModifier, _point(view, x, y))
    QTest.mouseMove(view, _point(view, x + 120, y + 90))
    QTest.mouseRelease(view, Qt.LeftButton, Qt.NoModifier, _point(view, x + 120, y + 90))
    dlg.flush()
    assert job.corners[0][0] > x + 60 and job.corners[0][1] > y + 40, job.corners[0]
    assert job.preview.shape == before.shape and not np.array_equal(job.preview, before)
    dlg.find_corners()  # back where they were found
    dlg.flush()
    assert np.abs(job.corners[0] - (x, y)).max() < 1e-6
    dlg.use_whole_photo()
    assert np.allclose(job.corners, fc.whole_photo(job.image))


def test_a_box_drawn_by_hand_stays_when_the_corners_move(dlg):
    job = dlg.add_sample()
    n = len(job.details)
    view = dlg.detail_view
    dlg.kind_box.setCurrentIndex(fc.DETAIL_KINDS.index("sign"))
    w, h = job.preview.shape[1], job.preview.shape[0]
    a, b = _point(view, 0.02 * w, 0.02 * h), _point(view, 0.3 * w, 0.08 * h)  # on the bare wall at the top
    QTest.mousePress(view, Qt.LeftButton, Qt.NoModifier, a)
    QTest.mouseMove(view, b)
    QTest.mouseRelease(view, Qt.LeftButton, Qt.NoModifier, b)
    assert len(job.details) == n + 1 and job.edited
    new = job.details[-1]
    assert new.kind == "sign" and view.selected == n and dlg.detail_list.currentRow() == n
    dlg.set_corners(job.corners + 5)  # a corner moved: the hand-made boxes stay
    dlg.flush()
    assert any(d is new for d in job.details) and len(job.details) == n + 1
    QTest.keyClick(view, Qt.Key_Delete)  # Delete takes the picked box away
    assert len(job.details) == n and all(d is not new for d in job.details)
    dlg.find_details()  # found again: the hand edits are dropped
    assert not job.edited and len(job.details) == n


def test_a_click_on_a_box_picks_it_and_the_kind_can_be_changed(dlg):
    job = dlg.add_sample()
    door = next(i for i, d in enumerate(job.details) if d.kind == "door")
    x0, y0, x1, y1 = job.details[door].box
    w, h = job.preview.shape[1], job.preview.shape[0]
    QTest.mouseClick(dlg.detail_view, Qt.LeftButton, Qt.NoModifier,
                     _point(dlg.detail_view, (x0 + x1) / 2 * w, (y0 + y1) / 2 * h))
    assert dlg.detail_view.selected == door and dlg.kind_box.currentData() == "door"
    dlg.kind_box.setCurrentIndex(fc.DETAIL_KINDS.index("window"))
    assert job.details[door].kind == "window" and job.edited


def test_unticked_details_and_the_chosen_mode_reach_the_model(dlg, scene):
    prj, b, south = scene
    job = dlg.add_sample()
    dlg.detail_list.item(0).setCheckState(Qt.Unchecked)
    assert not job.details[0].keep
    dlg.set_mode("both")
    (p,) = dlg.placements()
    assert p.mode == "both" and p.wall.index == south.index and abs(p.facade.shape[1] / p.facade.shape[0] - 1.2) < 0.01
    steps = len(prj._undo)
    made = fc.apply_facades(prj, dlg.placements(), dlg.replace_old)
    assert len(prj._undo) == steps + 1
    assert len(made) == 1 + len(job.details) - 1 and sum(st.backdrop for st in made) == 1


def test_each_photo_goes_on_its_own_wall(dlg, scene):
    prj, b, south = scene
    first, second = dlg.add_sample(), dlg.add_sample()
    assert first.wall_index == south.index and second.wall_index != south.index
    assert dlg.wall(second.wall_index).length == 12.0  # the next longest wall: the north one
    assert dlg.photo_list.currentRow() == 1 and dlg.wall_box.currentData() == second.wall_index
    east = next(w for w in fc.facade_walls(b) if w.name == "East wall")
    dlg.set_wall(east.index)
    assert second.wall_index == east.index
    assert abs(second.preview.shape[1] / second.preview.shape[0] - 0.8) < 0.02  # the 8 x 10 m east wall
    assert {p.wall.index for p in dlg.placements()} == {south.index, east.index}
    dlg.set_wall(south.index)  # two photos on one wall: only the last one is used
    assert "only the last one" in dlg.wall_note.text()
    assert [p.wall.index for p in dlg.placements()] == [south.index]
    dlg.remove_photo()
    assert len(dlg.jobs) == 1 and dlg.wall_note.text() == ""


def test_a_photo_that_cannot_be_read_is_reported(dlg, tmp_path):
    bad = tmp_path / "broken.jpg"
    bad.write_bytes(b"not a picture")
    assert dlg.add_photo(str(bad)) is None
    assert dlg.errors and "broken.jpg" in dlg.wall_note.text() and not dlg.jobs
    good = tmp_path / "facade.png"
    Image.fromarray(fc.sample_photo()).save(good)
    job = dlg.add_photo(str(good))
    assert job is not None and job.name == "facade.png" and dlg.photo_list.count() == 1


def test_old_facade_stickers_on_the_wall_are_mentioned(dlg, scene):
    prj, b, south = scene
    fc.apply_facades(prj, [fc.Placement(south, fc.sample_facade(), [], "whole")])
    dlg.add_sample()
    assert "1 facade sticker from before" in dlg.wall_note.text()


def test_a_building_without_walls_is_refused(qapp):
    prj = Project()
    with pytest.raises(ValueError):
        FacadeDialog(prj, 99)
