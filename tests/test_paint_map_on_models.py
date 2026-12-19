"""19 December, "test all texture and paints": the copied map pasted on a 3D model squeezed the whole map on it. It
takes the photo of its own place, as a roof does: by a click, in a closed group, and with Ctrl+Shift+V."""
from __future__ import annotations

from unittest import mock

import numpy as np
import pytest
from shapely.geometry import box

from test_map_texture_copy import _add_geotiff_ground_model
from test_model_texture import _add_model, _unit_box_part
from test_paint_paste_unselected import _b, _click, _map

EAST, WEST = (40, 160, 60), (200, 50, 50)


@pytest.fixture
def win(qapp, tmp_path):
    from postterra_sketchmapper.gui import MainWindow

    w = MainWindow()
    w.synchronous = True
    w._may_close = lambda *a: True
    img = np.zeros((200, 200, 3), np.uint8)
    img[:, :100], img[:, 100:] = WEST, EAST
    w.gm = _add_geotiff_ground_model(w.project, tmp_path, img=img, lock_group=True)  # 40 x 40 m round the origin
    w.m = _add_model(w.project, "Crate", [_unit_box_part(0.0), _unit_box_part(2.0)])
    w.m.matrix[:3, 3] = (10.0, 5.0, 0.0)  # all of it in the green half
    w._after_model_change()
    qapp.processEvents()
    _b(w)
    assert _click(w, _map(w)) and w._map_piece.place is not None
    yield w
    w.close()


def _hit(m, part=0):
    return {"bid": None, "mid": m.id, "pos": np.array([10.5, 5.5, 1.0]), "normal": np.array([0.0, 0.0, 1.0]),
            "obj": None, "cell": None, "part": part, "roof": False, "face_key": None}


def _green(part):
    return part.image is not None and np.abs(np.asarray(part.image)[..., :3].astype(int) - EAST).max() < 12


def _orig(part):
    return getattr(part, "orig", None)


def test_a_click_gives_the_part_the_photo_of_its_own_place(win):
    prj, steps = win.project, len(win.project._undo)
    assert _click(win, _hit(win.m))
    m = prj.model(win.m.id)
    assert _green(m.parts[0]) and m.parts[1].image is None and len(prj._undo) == steps + 1
    win.use_no_texture()
    _click(win, _hit(m))
    assert prj.model(m.id).parts[0].image is None  # No texture brings its own look back


def test_shift_click_takes_the_whole_model(win):
    with mock.patch.object(win, "_mpc_keys", return_value=(False, True)):
        assert _click(win, _hit(win.m))
    assert all(_green(p) for p in win.project.model(win.m.id).parts)


def test_paste_texture_takes_selected_models_and_roofs_in_one_step(win):
    prj = win.project
    b = prj.add_building(box(4, -8, 8, -4), height=4.0, base_z=0.0)
    prj.build_3d()
    steps = len(prj._undo)
    assert win.paste_texture_to_selection([b.id], [win.m.id])
    assert all(_green(p) for p in prj.model(win.m.id).parts) and len(prj._undo) == steps + 1
    assert prj.face_texture_at(b.id, face_key="roof:0") is not None
    win.undo()
    assert prj.face_texture_at(b.id, face_key="roof:0") is None and prj.model(win.m.id).parts[0].image is None


def test_a_closed_group_takes_it_as_a_whole(win):
    prj = win.project
    b = prj.add_building(box(4, -8, 8, -4), height=4.0, base_z=0.0)
    own = _add_model(prj, "Own colours", [_unit_box_part(0.0)])
    prj.build_3d()
    prj.make_group([b.id], [win.m.id, own.id], name="yard")
    win._after_model_change()
    steps = len(prj._undo)
    assert _click(win, _hit(win.m))
    assert all(_green(p) for p in prj.model(win.m.id).parts) and prj.face_texture_at(b.id, face_key="roof:0") is not None
    assert prj.model(own.id).parts[0].image is None  # a model with its own colours keeps them
    assert len(prj._undo) == steps + 1


def test_a_locked_model_stays_as_it_is(win):
    win.project.set_group_locked(win.project.make_group([], [win.m.id], name="held").id, True)
    _click(win, _hit(win.m))
    assert win.project.model(win.m.id).parts[0].image is None
