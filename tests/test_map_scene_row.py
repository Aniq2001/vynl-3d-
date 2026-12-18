"""The owner, 18 December: the satellite map under the design has its own row in the Scene list, to tick and untick
like the models. Off-screen, no network (the fake map service of test_map_under_tif)."""
from PySide6.QtCore import Qt

from postterra_sketchmapper.ui.maplayer import MAP_ROW
from test_map_under_tif import _location_lock, _map_on, _somewhere, _tif, win  # noqa: F401


def _row(win):
    win._refresh_scene_tree()
    return win._map_tree_item()


def test_the_satellite_map_has_a_row_in_the_scene_list_to_tick_and_untick(win):  # noqa: F811
    assert _row(win) is None  # no place on Earth: no map, no row
    _somewhere(win)
    win.map_follow(now=True)
    assert _map_on(win)
    row = _row(win)
    assert row is not None and row.text(0) == MAP_ROW and row.checkState(0) == Qt.Checked
    row.setCheckState(0, Qt.Unchecked)  # untick: the map goes
    assert not _map_on(win) and not win.map_wanted and not win.map_act.isChecked()
    row = _row(win)
    assert row.checkState(0) == Qt.Unchecked
    row.setCheckState(0, Qt.Checked)  # tick: the map is back
    win.map_follow(now=True)
    assert _map_on(win) and win.map_wanted and win.map_act.isChecked()
    win.map_act.setChecked(False)  # Show > Map under the design: the row follows
    assert _row(win).checkState(0) == Qt.Unchecked
    win.map_act.setChecked(True)


def test_ticking_the_map_under_a_locked_tif_shows_it_round_the_photo(win):  # noqa: F811
    _somewhere(win)
    m = _tif(win.project)
    _location_lock(win.project, m)
    win._after_model_change()
    win.map_follow(now=True)
    assert not _map_on(win)  # the locked TIF is the map
    row = _row(win)
    assert row.checkState(0) == Qt.Unchecked
    row.setCheckState(0, Qt.Checked)
    win.map_follow(now=True)
    assert win.project.map_round_photo and _map_on(win)
    assert _row(win).checkState(0) == Qt.Checked
