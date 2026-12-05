"""Smooth orbiting on huge scenes: light copies of big point clouds and models while the camera moves."""
import time

import numpy as np
import pyvista as pv
import vtk
from PySide6 import QtWidgets
from PySide6.QtTest import QTest

from postterra_sketchmapper.ui.lod import (BIG_MODEL_TRIS, LIGHT_POINTS, MODEL_KEEP, RESTORE_MS, LevelOfDetail,
                                           light_mesh, light_points)


def _wait_until(cond, timeout=20.0):
    end = time.monotonic() + timeout
    while not cond():
        if time.monotonic() > end:
            raise AssertionError("timed out")
        QtWidgets.QApplication.processEvents()
        QTest.qWait(20)


def test_the_limits():
    assert (LIGHT_POINTS, BIG_MODEL_TRIS, MODEL_KEEP, RESTORE_MS) == (300_000, 200_000, 0.15, 250)


def test_light_points_keep_300k_points_and_their_colours():
    cloud = pv.PolyData(np.random.default_rng(1).random((1_000_000, 3)))
    cloud["RGB"] = np.arange(3_000_000, dtype=np.uint32).reshape(-1, 3) % 256
    lite = light_points(cloud)
    assert lite.n_points == 300_000 and lite["RGB"].shape == (300_000, 3)
    # each kept point keeps its own colour
    pts = np.asarray(cloud.points)
    for k in (0, 1234, 299_999):
        p = np.asarray(lite.points)[k]
        i = int(np.flatnonzero((pts == p).all(axis=1))[0])
        assert (np.asarray(cloud["RGB"])[i] == np.asarray(lite["RGB"])[k]).all()


def test_light_points_are_the_same_every_time():
    cloud = pv.PolyData(np.random.default_rng(3).random((400_000, 3)))
    assert np.array_equal(light_points(cloud).points, light_points(cloud).points)


def test_a_small_cloud_is_left_as_it_is():
    cloud = pv.PolyData(np.zeros((1000, 3)))
    assert light_points(cloud) is cloud


def test_a_big_model_is_cut_to_about_15_percent():
    s = pv.Sphere(theta_resolution=500, phi_resolution=500)
    lite = light_mesh(s)
    assert 0.10 * s.n_cells <= lite.n_cells <= 0.20 * s.n_cells
    assert np.allclose(lite.bounds, s.bounds, atol=0.01)


def test_a_textured_model_keeps_its_texture_coordinates():
    s = pv.Sphere(theta_resolution=300, phi_resolution=300).texture_map_to_sphere(inplace=False)
    assert light_mesh(s).active_texture_coordinates is not None


def _cloud_actor(n, seed=2):
    cloud = pv.PolyData(np.random.default_rng(seed).random((n, 3)))
    return cloud, pv.Actor(mapper=pv.DataSetMapper(cloud))


def test_the_light_copy_shows_while_the_camera_moves_and_full_detail_returns(qapp):
    iren = vtk.vtkRenderWindowInteractor()
    cloud, actor = _cloud_actor(400_000)
    renders = []
    lod = LevelOfDetail(iren, render=lambda: renders.append(1))
    lod.register("points", actor, light_points)
    _wait_until(lambda: lod.light_copy("points") is not None)
    iren.InvokeEvent("StartInteractionEvent")
    assert actor.mapper.GetInput().GetNumberOfPoints() == 300_000 and lod.is_light()
    iren.InvokeEvent("EndInteractionEvent")
    assert lod.is_light()  # still light between the ticks of a wheel zoom
    iren.InvokeEvent("StartInteractionEvent")
    iren.InvokeEvent("EndInteractionEvent")
    QTest.qWait(RESTORE_MS + 150)
    assert actor.mapper.GetInput().GetNumberOfPoints() == 400_000 and not lod.is_light() and renders


def test_the_window_s_own_camera_moves_make_it_light_too(qapp):
    # the window's navigation (orbit, pan, the wheel) moves the camera itself, with no VTK interaction events
    iren = vtk.vtkRenderWindowInteractor()
    cloud, actor = _cloud_actor(400_000)
    lod = LevelOfDetail(iren, render=lambda: None)
    lod.register("points", actor, light_points)
    _wait_until(lambda: lod.light_copy("points") is not None)
    lod.moving()
    assert actor.mapper.GetInput().GetNumberOfPoints() == 300_000 and lod.is_light()
    lod.stopped()
    assert lod.is_light()
    QTest.qWait(RESTORE_MS + 150)
    assert actor.mapper.GetInput().GetNumberOfPoints() == 400_000 and not lod.is_light()


def test_light_copies_are_made_once_per_change(qapp):
    iren = vtk.vtkRenderWindowInteractor()
    cloud, actor = _cloud_actor(350_000)
    lod = LevelOfDetail(iren, render=lambda: None)
    lod.register("points", actor, light_points)
    lod.register("points", actor, light_points)
    _wait_until(lambda: lod.light_copy("points") is not None)
    assert lod.built == 1
    other, actor2 = _cloud_actor(360_000, seed=5)  # new data under the same name: a new light copy
    lod.register("points", actor2, light_points)
    _wait_until(lambda: lod.built == 2)


def test_forgetting_a_name_keeps_the_full_mesh_in_its_actor(qapp):
    iren = vtk.vtkRenderWindowInteractor()
    cloud, actor = _cloud_actor(320_000)
    lod = LevelOfDetail(iren, render=lambda: None)
    lod.register("model_0", actor, light_points)
    _wait_until(lambda: lod.light_copy("model_0") is not None)
    iren.InvokeEvent("StartInteractionEvent")
    lod.forget("model_")  # the model was redrawn while the camera moved
    assert actor.mapper.GetInput().GetNumberOfPoints() == 320_000 and lod.light_copy("model_0") is None
    iren.InvokeEvent("EndInteractionEvent")
    QTest.qWait(RESTORE_MS + 100)
    assert not lod.is_light()


def test_a_copy_that_finishes_after_the_name_was_forgotten_is_dropped(qapp):
    iren = vtk.vtkRenderWindowInteractor()
    cloud, actor = _cloud_actor(330_000)
    lod = LevelOfDetail(iren, render=lambda: None)
    lod.register("points", actor, light_points)
    lod.forget("points")
    QTest.qWait(1500)
    QtWidgets.QApplication.processEvents()
    assert lod.light_copy("points") is None


def test_the_same_data_in_a_new_mesh_object_is_not_made_light_again(qapp):
    # every edit redraws the models from new mesh objects: an unchanged big model must not be cut down again
    iren = vtk.vtkRenderWindowInteractor()
    pts = np.random.default_rng(7).random((340_000, 3))
    lod = LevelOfDetail(iren, render=lambda: None)
    first = pv.Actor(mapper=pv.DataSetMapper(pv.PolyData(pts)))
    lod.register("model_0", first, light_points)
    _wait_until(lambda: lod.light_copy("model_0") is not None)
    lod.forget("model_")
    again = pv.Actor(mapper=pv.DataSetMapper(pv.PolyData(pts.copy())))
    lod.register("model_0", again, light_points)
    assert lod.light_copy("model_0") is not None and lod.built == 1
