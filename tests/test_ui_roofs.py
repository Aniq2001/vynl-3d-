"""Select a roof piece (ui/roofsel.py): a click on a roof selects just the roof, its labels say its type, pitch,
ridge height and eaves, and Delete takes just the roof off. A stand-in window stands for the main window."""
import numpy as np
import pytest
import shiboken6
from PySide6 import QtWidgets
from shapely.geometry import box

from postterra_sketchmapper.project import Project
from postterra_sketchmapper.roofs import RoofSpec
from postterra_sketchmapper.ui.roofsel import RoofSelect, roof_labels

MADE = []


class Host(RoofSelect, QtWidgets.QWidget):
    """What RoofSelect uses of the main window."""

    def __init__(self, prj):
        QtWidgets.QWidget.__init__(self)
        MADE.append(self)
        self.project = prj
        self.selected, self.status, self.hints = [], [], []
        self.changes = self.outline_calls = 0
        self._init_roof_select()

    def _select_building(self, bid, toggle=False):
        self.selected = [bid]

    def _selected_building_ids(self):
        return list(self.selected)

    def render_outlines(self):
        self.outline_calls += 1

    def statusBar(self):
        return self

    def showMessage(self, text):
        self.status.append(text)

    def _hint(self, text):
        self.hints.append(text)

    def _after_model_change(self, select=None):
        self.changes += 1


@pytest.fixture
def host(qapp):
    prj = Project()
    b = prj.add_building(box(0, 0, 10, 6), 6.0, base_z=0.0)
    prj.set_roof(b.id, RoofSpec("gable"))
    w = Host(prj)
    yield w
    shiboken6.delete(w)


def test_select_roof_selects_the_roof_and_its_building(host):
    assert host.select_roof(1) and host.selected_roof == 1 and host.selected == [1]
    assert host.selected_roof_building().id == 1 and host.outline_calls >= 1
    assert "Gable roof" in host.hints[-1]


def test_a_roof_is_no_longer_selected_once_its_building_is_not(host):
    host.select_roof(1)
    host.selected = []
    assert host.selected_roof_building() is None and host.selected_roof is None


def test_a_building_without_a_roof_piece_has_no_roof_to_select(qapp):
    prj = Project()
    prj.add_building(box(0, 0, 10, 6), 6.0, base_z=0.0)
    w = Host(prj)
    try:
        assert not w.select_roof(1) and w.selected_roof is None
    finally:
        shiboken6.delete(w)


def test_roof_labels_of_a_gable(host):
    labels = roof_labels(host.project.building(1).roof)
    assert [t for _p, t in labels] == ["Gable roof", "pitch 30°", "ridge 1.73 m", "eaves 0.40 m"]
    assert all(np.asarray(p, float).shape == (3,) for p, _t in labels)


def test_roof_labels_of_a_flat_roof_with_a_parapet():
    prj = Project()
    b = prj.add_building(box(0, 0, 10, 6), 6.0, base_z=0.0)
    nb = prj.set_roof(b.id, RoofSpec("flat", parapet=1.0))
    assert [t for _p, t in roof_labels(nb.roof)] == ["Flat roof", "thick 0.20 m", "parapet 1.00 m",
                                                     f"eaves {nb.roof.spec.overhang:.2f} m"]


def test_delete_selected_roof_takes_just_the_roof_off(host):
    prj = host.project
    walls = prj.building(1).solid
    steps = len(prj._undo)
    host.select_roof(1)
    assert host.delete_selected_roof()
    b = prj.building(1)
    assert b.roof is None and b.solid is walls and len(prj._undo) == steps + 1
    assert host.selected_roof is None and host.changes == 1
    assert not host.delete_selected_roof()  # nothing selected now


def test_clear_roof_selection(host):
    host.select_roof(1)
    host.clear_roof_selection()
    assert host.selected_roof is None


def test_a_roof_is_selected_only_while_its_building_is_selected_alone(host):
    host.select_roof(1)
    host.selected = [1, 2]  # Ctrl added another building: a roof alone is no longer what is selected
    assert host.selected_roof_building() is None and host.selected_roof is None
