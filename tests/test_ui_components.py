"""The naming boxes (Create Component, group / model name), the facing helper and face-the-camera shadows."""
import math

import numpy as np
from PySide6.QtCore import Qt

from postterra_sketchmapper.ui.components import CreateComponentDialog, NameDialog, facing_angle


def test_create_component_box_gives_every_setting(qapp):
    d = CreateComponentDialog(None, "Component#1", taken=["Window"])
    assert d.create_btn.isEnabled() and not d.cut.isEnabled()  # no opening without glue
    d.name_edit.setText("Window")
    assert d.name_note.text()  # warns the name is taken
    d.name_edit.setText("Door")
    d.desc_edit.setPlainText("Front door")
    d.glue.setCurrentIndex(d.glue.findData("vertical"))
    assert d.cut.isEnabled()
    d.cut.setChecked(True)
    assert not d.shadows_sun.isEnabled()
    d.face_camera.setChecked(True)
    assert d.shadows_sun.isEnabled()
    d.price.setText("300")
    d.kind.setCurrentText("Part")
    d.replace.setChecked(False)
    a = np.eye(4)
    a[:3, 3] = (1, 2, 0)
    d.set_axes(a)
    v = d.values()
    assert v["name"] == "Door" and v["description"] == "Front door" and v["glue"] == "vertical"
    assert v["cut_opening"] and v["face_camera"] and v["shadows_face_sun"] and not v["replace_selection"]
    assert v["attributes"] == {"price": "300", "size": "", "url": "", "type": "Part"}
    assert np.allclose(v["axes"], a) and "origin (1.00, 2.00, 0.00)" in d.axes_label.text()
    d.name_edit.setText("  ")
    assert not d.create_btn.isEnabled()
    d.glue.setCurrentIndex(d.glue.findData("none"))
    assert not d.values()["cut_opening"]


def test_name_box_needs_a_name(qapp):
    d = NameDialog(None, "Make Group", "Name the group", "Group#1", description="")
    assert d.ok_button.isEnabled() and d.name() == "Group#1"
    d.name_edit.setText("")
    assert not d.ok_button.isEnabled()
    d.name_edit.setText(" Houses ")
    d.desc_edit.setPlainText("row of shops")
    assert d.name() == "Houses" and d.description() == "row of shops"


def test_facing_angle_turns_the_front_to_the_camera():
    m = np.eye(4)  # front = -green = -Y
    assert math.isclose(facing_angle(m, (0, -5, 0)), 0.0, abs_tol=1e-9)
    assert math.isclose(facing_angle(m, (5, 0, 0)), math.pi / 2)
    assert math.isclose(abs(facing_angle(m, (0, 5, 0))), math.pi)


def test_face_camera_model_shadow_turns_to_the_sun():
    from postterra_sketchmapper.gui import model_shadow_polygon

    # a 1 m wide, 2 m tall flat figure in the XZ plane, the sun low in the south (-Y)
    V = np.array([[-0.5, 0, 0], [0.5, 0, 0], [0.5, 0, 2], [-0.5, 0, 2]], float)
    F = np.array([[0, 1, 2], [0, 2, 3]])
    sun = np.array([0.0, -1.0, 1.0]) / math.sqrt(2)
    facing = model_shadow_polygon(V, F, sun, 0.0)
    assert math.isclose(facing.area, 2.0, rel_tol=1e-6)  # 1 m wide, 2 m long
    edge_on = model_shadow_polygon(V, F, sun, 0.0, origin=(0, 0, 0), angle=math.pi / 2)
    assert edge_on.area < 1e-6  # turned side-on to the sun: no shadow
