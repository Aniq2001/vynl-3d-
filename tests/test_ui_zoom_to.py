"""Zoom to in the Scene list (groups and components, buildings, models, stickers) and in the Tags (layers) list:
the views fit what was picked, keeping their direction."""
import numpy as np
import pytest
from PySide6 import QtWidgets
from PySide6.QtCore import Qt
from shapely.geometry import box

from postterra_sketchmapper.loaders import MeshPart
from postterra_sketchmapper.project import ModelObject, Project, Sticker, _translation
from postterra_sketchmapper.ui.cadtools import CadTools
from postterra_sketchmapper.ui.components import ComponentTools


class _Status:
    def __init__(self):
        self.text = ""

    def showMessage(self, text, *_):
        self.text = text


class _Plotter:
    def render(self):
        pass


class Host(ComponentTools, CadTools, QtWidgets.QWidget):
    """The Scene / Tags list parts of the window, with views that record what they were fitted to."""

    def __init__(self):
        QtWidgets.QWidget.__init__(self)
        self.project = Project()
        self.project.new_scene()
        self.order = ["3D", "Plan"]
        self.fitted = []
        self.plotter = _Plotter()
        self.status = _Status()
        self.picked = None

    def _fit_view(self, view, bounds=None):
        self.fitted.append((view, tuple(float(v) for v in bounds)))

    def statusBar(self):
        return self.status

    def _set_selection(self, bids, mids):
        self.picked = (set(bids), set(mids))


def _model(prj, x, y, layer="0"):
    v = np.array([[-2, -2, 0], [2, -2, 0], [2, 2, 0], [-2, 2, 0], [0, 0, 3]], float)
    f = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]])
    m = ModelObject(id=prj._next_model_id(), name="Kiosk", parts=[MeshPart(vertices=v, faces=f, name="p")],
                    matrix=_translation(x, y, 0), layer=layer)
    prj.models.append(m)
    return m.id


@pytest.fixture
def host(qapp):
    h = Host()
    yield h
    h.deleteLater()


def _last_bounds(host):
    assert {v for v, _b in host.fitted[-2:]} == {"3D", "Plan"}  # every view
    return host.fitted[-1][1]


def test_the_box_covers_buildings_models_and_stickers():
    prj = Project()
    prj.new_scene()
    b = prj.add_building(box(0, 0, 10, 5), 6.0)
    mid = _model(prj, 50.0, 0.0)
    st = Sticker(name="sign", image=np.zeros((2, 2, 4), np.uint8), center=np.array([20.0, -3.0, 2.0]),
                 normal=np.array([0.0, -1.0, 0.0]), width=4.0, height=2.0)
    lo, hi = CadTools.items_box(prj, [b.id], [mid], [st])
    assert lo == pytest.approx((0.0, -5.0, 0.0)) and hi == pytest.approx((52.0, 5.0, 6.0))
    assert CadTools.items_box(prj, [999], [999]) is None  # gone: nothing to show


def test_zoom_to_layer_fits_the_views_to_what_is_on_it_and_says_when_it_is_empty(host):
    prj = host.project
    prj.add_building(box(0, 0, 10, 10), 5.0)  # on layer 0
    prj.add_layer("Trees")
    prj.add_layer("Empty")
    mid = _model(prj, 100.0, 40.0, layer="Trees")
    assert host.layer_items("Trees") == ([], [mid])
    assert host.zoom_to_layer("Trees")
    x0, x1, y0, y1, z0, z1 = _last_bounds(host)
    assert (x0 + x1) / 2 == pytest.approx(100.0) and (y0 + y1) / 2 == pytest.approx(40.0)
    assert x1 - x0 < 10.0  # the kiosk, not the building 100 m away
    assert "Zoomed to layer Trees" in host.status.text
    n = len(host.fitted)
    assert not host.zoom_to_layer("Empty") and len(host.fitted) == n
    assert "Layer Empty has nothing on it" in host.status.text


def test_the_layer_menu_starts_with_zoom_to_layer(host):
    prj = host.project
    b = prj.add_building(box(0, 0, 10, 10), 5.0)
    prj.add_layer("Empty")
    item = QtWidgets.QTreeWidgetItem(["0"])
    item.setData(0, Qt.UserRole, "0")
    menu = host.layer_menu_for(item)
    acts = [a for a in menu.actions() if not a.isSeparator()]
    assert acts[0].text() == "Zoom to layer" and acts[0].isEnabled()
    assert "Rename" not in [a.text() for a in acts]  # layer 0 keeps its name
    acts[0].trigger()
    x0, x1, y0, y1, _z0, _z1 = _last_bounds(host)
    assert (x0 + x1) / 2 == pytest.approx(5.0) and (y0 + y1) / 2 == pytest.approx(5.0)
    next(a for a in acts if a.text() == "Select everything on it").trigger()
    assert host.picked == ({b.id}, set())
    empty = QtWidgets.QTreeWidgetItem(["Empty"])
    empty.setData(0, Qt.UserRole, "Empty")
    acts = [a for a in host.layer_menu_for(empty).actions() if not a.isSeparator()]
    assert acts[0].text() == "Zoom to layer" and not acts[0].isEnabled()  # nothing on it
    assert "Rename" in [a.text() for a in acts] and "Delete layer" in [a.text() for a in acts]


def test_a_group_or_component_row_has_zoom_to_first(host):
    prj = host.project
    a = prj.add_building(box(0, 0, 4, 4), 3.0)
    b = prj.add_building(box(6, 0, 9, 3), 5.0)
    prj.add_building(box(200, 200, 204, 204), 6.0)  # not in the group
    g = prj.make_group([a.id, b.id], [], "Houses")
    menu = QtWidgets.QMenu(host)
    host._group_tree_menu(menu, g.id)
    acts = [x for x in menu.actions() if not x.isSeparator()]
    assert [x.text() for x in acts[:2]] == ["Zoom to", "Select"]
    acts[0].trigger()
    x0, x1, y0, y1, z0, z1 = _last_bounds(host)
    assert x0 < 0.0 < 9.0 < x1 < 20.0 and y1 < 20.0  # the two houses, padded, not the far one
    assert z0 == pytest.approx(0.0) and z1 > 5.0
