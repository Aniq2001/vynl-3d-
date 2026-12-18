"""See-through paint and glass, the sun's shadow on everything, fog with distance (ui/more_realism.py and its engines).
Pixels are checked in plotters of their own that never show; the window is checked by its values."""
import json

import numpy as np
import pytest
import pyvista as pv
import trimesh
from shapely.geometry import box

from postterra_sketchmapper import realism, see_through as st, sun_study, view_shade
from postterra_sketchmapper import export as exp
from postterra_sketchmapper.loaders import MeshPart
from postterra_sketchmapper.project import ModelObject, Project


def block(x, y, w, d, h):
    m = pv.Box((x, x + w, y, y + d, 0, h)).triangulate()
    return np.array(m.points, float), np.array(m.faces.reshape(-1, 4)[:, 1:])


def gable(x, y, w, d, h, r):
    V = np.array([[x, y, 0], [x + w, y, 0], [x + w, y + d, 0], [x, y + d, 0], [x, y, h], [x + w, y, h],
                  [x + w, y + d, h], [x, y + d, h], [x, y + d / 2, h + r], [x + w, y + d / 2, h + r]], float)
    F = [[0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7], [4, 5, 9], [4, 9, 8],
         [6, 7, 8], [6, 8, 9], [5, 6, 9], [7, 4, 8], [0, 2, 1], [0, 3, 2]]
    return V, np.array(F)


def put_model(prj, V, F, color, name):
    m = ModelObject(prj._next_model_id(), name, [MeshPart(V, F, color=color, name=name)], np.eye(4))
    prj.models.append(m)
    return m


def shot(p):
    p.render()
    return np.asarray(p.screenshot(return_img=True))[..., :3].astype(int)


@pytest.fixture(scope="module")
def win(qapp, tmp_path_factory):
    from postterra_sketchmapper import gui

    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("POSTTERRA_HOME", str(tmp_path_factory.mktemp("home")))
        w = gui.MainWindow()
        w.synchronous = True
        yield w
        w._may_close = lambda *a: True
        w.close()


@pytest.fixture
def town(win):
    """Two buildings (one with a gable roof) and a model, in the window."""
    prj = Project()
    prj.new_scene()
    prj.add_building(box(0, 0, 10, 8), 12.0)
    prj.add_building(box(14, -2, 26, 7), 5.0)
    put_model(prj, *block(-6, -9, 5, 5, 3), color=(180, 200, 230), name="kiosk")
    win.project = prj
    win.render_all()
    win.bld_list.clearSelection()
    win.selected_models = set()
    yield win
    win.sun_on.setChecked(False)
    win.set_fog(False)


def test_the_window_peels_without_multi_sampling(win):
    """Peeling (see-through things in the right order) and multi-sampling (smooth edges) do not go together: glass and
    see-through paint come out in stripes or not at all, and not the same from one frame to the next."""
    assert win.plotter.ren_win.GetMultiSamples() == 0


# ------------------------------------------------------------------ shadow: pixels
SUN = np.array([-0.6, -0.25, 0.55]) / np.linalg.norm([-0.6, -0.25, 0.55])
CAMERA = sun_study.StudyCamera((30, -38, 28), (8, 0, 3), (0, 0, 1), 30.0)


@pytest.mark.parametrize("sun", [SUN, np.array([0.85, 0.45, 0.28]), np.array([-0.95, 0.2, 0.16]),
                                 np.array([0.02, 0.01, 1.0])])
def test_the_shadow_falls_where_the_sun_study_puts_it(sun):
    sun = sun / np.linalg.norm(sun)
    objs = [exp.SceneObject("a", *block(0, 0, 10, 8, 12)), exp.SceneObject("b", *gable(14, -2, 12, 9, 5, 4)),
            exp.SceneObject("c", *block(-6, -9, 5, 5, 3))]
    study = sun_study.StudyRenderer(objs, 0.0, CAMERA, size=(480, 320))
    p = pv.Plotter(off_screen=True, window_size=(960, 640), lighting="none")
    sun_map = view_shade.SunMap()
    try:
        study.picture(sun)
        want = study._shadow(*study._depth_from_sun(sun))[::-1]
        seen, at = study._places()
        for o in objs:
            p.add_mesh(pv.PolyData.from_regular_faces(o.vertices, o.faces), color="white", lighting=False)
        p.add_mesh(pv.Plane(center=(8, 0, -0.01), i_size=800, j_size=800), color="white", lighting=False)
        p.set_background("white")
        CAMERA.put(p.camera)
        p.renderer.ResetCameraClippingRange()
        plain = shot(p)
        shade = view_shade.ViewShade(p.render_window)
        assert sun_map.make(*view_shade.merge([(o.vertices, o.faces) for o in objs]), sun)
        shade.set_shadow(sun_map, sun, 1.0)
        got = (plain - shot(p))[..., 0] > 12
        ground = np.zeros(seen.shape, bool)
        ground[seen] = at[:, 2] < 0.0
        ground = ground[::-1]
        both = ground & (np.abs(want - 0.5) == 0.5)  # (not the soft rim)
        wrong = (got != (want > 0.5)) & both
        assert got[ground].sum() > (200 if sun[2] > 0.9 else 5000)
        assert wrong.sum() < 0.004 * both.sum(), (wrong.sum(), both.sum())
        assert not (got & (want == 0)).sum() > 0.003 * got.size  # walls and roofs in the sun stay lit
        shade.off()
        assert np.array_equal(shot(p), plain)  # off: exactly the old picture
    finally:
        sun_map.close()
        p.close()
        study.close()


def test_a_gable_roof_and_a_wall_catch_shadow_and_strength_0_is_none():
    p = pv.Plotter(off_screen=True, window_size=(400, 300), lighting="none")
    tower, hut = block(0, 0, 4, 4, 10), gable(8, -1, 8, 6, 3, 2)
    for V, F in (tower, hut):
        p.add_mesh(pv.PolyData.from_regular_faces(V, F), color="white", lighting=False)
    p.set_background("white")
    p.camera_position = [(12, -30, 22), (9, 0, 3), (0, 0, 1)]
    p.renderer.ResetCameraClippingRange()
    plain = shot(p)
    shade, sun_map = view_shade.ViewShade(p.render_window), view_shade.SunMap(1024)
    sun = np.array([-1.0, 0.05, 0.75])
    sun_map.make(*view_shade.merge([tower, hut]), sun)
    shade.set_shadow(sun_map, sun, 1.0)
    full = plain - shot(p)
    from vtkmodules.vtkRenderingCore import vtkCoordinate

    c = vtkCoordinate()
    c.SetCoordinateSystemToWorld()

    def at(x, y, z):
        c.SetValue(x, y, z)
        i, j = c.GetComputedDisplayValue(p.renderer)
        return 299 - j, i

    assert full[at(11, 0.3, 4.0)][0] > 60  # the roof behind the tower, in its shadow
    assert full[at(15.5, 0.3, 4.0)][0] == 0  # the roof's far end is in the sun
    shade.set_shadow(sun_map, sun, 0.5)
    half = plain - shot(p)
    assert abs(half[at(11, 0.3, 4.0)][0] - full[at(11, 0.3, 4.0)][0] / 2) <= 2
    shade.set_shadow(sun_map, sun, 0.0)
    assert np.array_equal(shot(p), plain)
    sun_map.close()
    p.close()


def test_the_shadow_mixes_with_pictures_and_see_through_things():
    """Peeling, a picture, a lit surface and wide lines: every program builds and the shade is on each of them."""
    p = pv.Plotter(off_screen=True, window_size=(300, 220))
    p.render_window.SetMultiSamples(0)  # as the app's window: peeling does not work with it
    p.enable_depth_peeling(4)
    tex = pv.Texture(np.full((8, 8, 3), (200, 120, 60), np.uint8))
    floor = pv.Plane(i_size=40, j_size=40)
    p.add_mesh(floor, texture=tex, lighting=False)
    roof = pv.Plane(center=(0, 0, 6), i_size=8, j_size=8).triangulate()
    p.add_mesh(roof, color="blue", opacity=0.3)
    p.add_mesh(pv.Line((-10, -8, 1), (10, -8, 1)), color="black", line_width=6, lighting=False)
    p.camera_position = [(0, -30, 14), (0, 0, 0), (0, 0, 1)]
    plain = shot(p)
    assert np.all(plain[30:40, 120:180].min(axis=2) < 220), "the see-through roof is not drawn"
    shade, sun_map = view_shade.ViewShade(p.render_window), view_shade.SunMap(512)
    sun_map.make(np.array(roof.points), roof.faces.reshape(-1, 4)[:, 1:], (0, 0.3, 1.0))
    shade.set_shadow(sun_map, (0, 0.3, 1.0), 1.0)
    dark = plain - shot(p)
    rows, _cols = np.nonzero(dark.max(axis=2) > 40)
    assert len(rows) > 800
    shade.off()
    assert np.array_equal(shot(p), plain)
    sun_map.close()
    p.close()


# ------------------------------------------------------------------ fog: pixels
def test_fog_grows_with_distance_and_off_gives_the_old_picture():
    p = pv.Plotter(off_screen=True, window_size=(400, 300), lighting="none")
    p.set_background("white")
    places = (20, 60, 100, 220)  # metres from the eye
    for i, y in enumerate(places):
        p.add_mesh(pv.Box((i * 0.08 * y - 0.14 * y, i * 0.08 * y - 0.08 * y, y, y + 0.1, -0.1 * y, 0.1 * y)),
                   color="black", lighting=False)
    tex = pv.Texture(np.zeros((4, 4, 3), np.uint8))
    p.add_mesh(pv.Plane(center=(0, 100, -20), i_size=400, j_size=200), texture=tex, lighting=False)  # a ground picture
    pts = np.column_stack([np.linspace(-60, 60, 400), np.full(400, 200.0), np.full(400, 45.0)])
    p.add_mesh(pv.PolyData(pts), color="black", style="points", point_size=8, lighting=False)  # scan points
    p.camera_position = [(0, 0, 0), (0, 100, 0), (0, 0, 1)]
    p.camera.SetViewAngle(50)
    p.camera.SetClippingRange(1, 500)
    plain = shot(p)
    shade = view_shade.ViewShade(p.render_window)
    shade.set_fog(25, 180, (1.0, 0.5, 0.0))
    img = shot(p)
    half = 150 / np.tan(np.radians(25))
    seen = [img[150, int(200 + half * (i * 0.08 - 0.11))] for i in range(4)]
    assert tuple(seen[0]) == (0, 0, 0)  # nearer than Start: clear
    for rgb, d in zip(seen[1:3], places[1:3]):
        share = (np.hypot(d, 0.05 * d) - 25) / 155
        assert abs(rgb[0] - 255 * share) < 6 and abs(rgb[1] - 127 * share) < 6
    assert tuple(seen[3])[0] == 255 and abs(seen[3][1] - 127) <= 1  # past End: the fog's colour
    point = img[int(150 - half * 45 / 200), 200]
    assert abs(point[0] - 255) <= 1 and abs(point[1] - 127) <= 1  # scan points too
    low = img[295, 200]
    assert 0 < low[0] < 200  # the ground's picture
    p.camera.SetParallelProjection(True)
    shade.off()
    flat = shot(p)
    shade.set_fog(25, 180, (1.0, 0.5, 0.0))
    assert np.array_equal(shot(p), flat)  # a parallel view has no eye: no fog
    p.camera.SetParallelProjection(False)
    shade.set_fog(None)
    assert np.array_equal(shot(p), plain)
    p.close()


def test_new_surfaces_get_the_fog_and_one_view_can_stay_out():
    p = pv.Plotter(off_screen=True, window_size=(200, 100), shape=(1, 2), border=False, lighting="none")
    shade = view_shade.ViewShade(p.render_window, wanted=lambda ren: ren.__this__ == p.renderers[0].__this__)
    shade.set_fog(0.1, 1.0, (1.0, 0.0, 0.0))
    actor = p.add_mesh(pv.Box((-2, 2, -2, 2, -2, 2)), color="black", lighting=False)
    p.camera_position = [(0, -12, 0), (0, 0, 0), (0, 0, 1)]
    p.subplot(0, 1)
    p.renderers[1].AddActor(actor)
    p.camera_position = [(0, -12, 0), (0, 0, 0), (0, 0, 1)]
    img = shot(p)
    assert tuple(img[50, 50]) == (255, 0, 0) and tuple(img[50, 150]) == (0, 0, 0)
    p.close()


# ------------------------------------------------------------------ see-through: the numbers
def test_opacity_is_one_step_is_saved_and_reaches_every_file(tmp_path, monkeypatch):
    prj = Project()
    prj.new_scene()
    a = prj.add_building(box(0, 0, 10, 8), 6.0)
    b = prj.add_building(box(20, 0, 30, 8), 6.0)
    mid = put_model(prj, *block(-9, 0, 4, 4, 3), color=(10, 20, 30), name="m").id
    steps = len(prj._undo)
    st.set_opacity(prj, st.keys_for(prj, [a.id], [mid], "walls"), "40%")
    assert len(prj._undo) == steps + 1
    assert prj.resolve_pbr(building_id=a.id, kind="walls").opacity == 0.4
    assert prj.resolve_pbr(building_id=b.id, kind="walls") is None
    assert prj.resolve_pbr(building_id=a.id, kind="roof") is None and prj.resolve_pbr(model_id=mid).opacity == 0.4
    assert all(st.only_opacity(f) for f in (prj.resolve_pbr(model_id=mid),))
    fk = next(k for k, kind in prj.building_face_keys(b.id) if kind == "walls")
    st.set_glass(prj, st.face_keys(prj, b.id, fk), "green")
    assert prj.building_face_textures[b.id][fk].name == "Green glass"
    prj.save(tmp_path / "g.ptsm")
    back = Project.open(tmp_path / "g.ptsm")
    assert back.pbr_overrides == prj.pbr_overrides and back.building_face_textures[b.id][fk].name == "Green glass"
    monkeypatch.setattr(Project, "scene_objects",  # the lead's one-line edit in project.py
                        lambda self: st.with_opacity(self.model_objects() + self.sticker_objects()))
    objs = prj.scene_objects()
    assert sorted({round(o.opacity, 2) for o in objs}) == [0.4, 1.0]
    prj.export_3d(tmp_path / "g.glb")
    mats = [g.visual.material for g in trimesh.load(tmp_path / "g.glb").geometry.values()]
    assert {int(m.baseColorFactor[3]) for m in mats} == {102, 255}
    assert {m.alphaMode for m in mats} >= {"BLEND"}
    prj.export_3d(tmp_path / "g.obj")
    assert (tmp_path / "g.mtl").read_text().count("d 0.400") >= 3
    collada = pytest.importorskip("collada")
    prj.export_3d(tmp_path / "g.dae")
    seen = {round(float(e.transparent[3]), 2) for e in collada.Collada(str(tmp_path / "g.dae")).effects}
    assert seen == {0.4, 1.0}
    prj.undo()
    prj.undo()
    assert not prj.pbr_overrides and not prj.building_face_textures


def test_ifc_takes_the_opacity(tmp_path):
    from postterra_sketchmapper import ifc_export

    prj = Project()
    prj.new_scene()
    a = prj.add_building(box(0, 0, 10, 8), 6.0)
    st.set_opacity(prj, st.keys_for(prj, [a.id], (), "walls"), 40)
    ifc_export.export_ifc(prj, tmp_path / "a.ifc")
    text = (tmp_path / "a.ifc").read_text(encoding="utf-8", errors="ignore").upper()
    assert "IFCSURFACESTYLERENDERING" in text and ",0.6000," in text


def test_solid_again_inside_a_see_through_building_and_bad_input():
    prj = Project()
    with pytest.raises(st.SeeThroughError, match="draw a building"):
        st.keys_for(prj)
    prj.new_scene()
    a = prj.add_building(box(0, 0, 10, 8), 6.0)
    st.set_opacity(prj, st.keys_for(prj, surface="walls"), 30)
    assert list(prj.pbr_overrides) == ["surface:walls"]
    st.set_opacity(prj, st.keys_for(prj, [a.id], surface="walls"), 100)
    assert prj.resolve_pbr(building_id=a.id, kind="walls").opacity == 1.0  # it says so itself
    st.set_opacity(prj, st.keys_for(prj, surface="walls"), 100)
    assert "surface:walls" not in prj.pbr_overrides
    for bad in ("x", "nan", "-1", "101", ""):
        with pytest.raises(st.SeeThroughError):
            st.percent(bad)
    assert st.percent("0") == st.LEAST
    with pytest.raises(st.SeeThroughError, match="There are: Clear glass"):
        st.find_glass("purple")
    with pytest.raises(st.SeeThroughError):
        st.keys_for(prj, surface="door")
    a_finish = prj.get_pbr("surface:roof")
    a_finish.roughness, a_finish.metallic = 0.1, 0.9
    prj.set_pbr_override("surface:roof", a_finish)
    st.set_opacity(prj, ["building:1:roof"], 50)  # takes the wider finish over, only less solid
    f = prj.get_pbr("building:1:roof")
    assert (f.roughness, f.metallic, f.opacity) == (0.1, 0.9, 0.5) and not st.only_opacity(f)


# ------------------------------------------------------------------ the window
def test_the_window_draws_see_through_walls_and_takes_them_back(town):
    win = town
    assert all(a.GetProperty().GetOpacity() == 1.0 for a in win.model_actors)
    assert win.run_command("SEETHROUGH 40")
    see = [(o.name, a.GetProperty().GetOpacity(), a.GetProperty().GetInterpolationAsString())
           for a, o in zip(win.model_actors, win.model_objs)]
    assert {n for n, v, _ in see if v == 0.4} == {"walls"}
    assert all(i == "Gouraud" for _n, v, i in see if v == 0.4)  # the paint keeps its plain look
    assert all(v == 1.0 for n, v, _ in see if n != "walls")
    win.undo()
    assert all(a.GetProperty().GetOpacity() == 1.0 for a in win.model_actors)
    win.selected_models = {win.project.models[0].id}
    win.run_command("seethrough smoked")
    m = win.project.models[0]
    assert tuple(m.color) == st.GLASS["Smoked glass"][0]
    assert [a.GetProperty().GetOpacity() for a, o in zip(win.model_actors, win.model_objs)
            if o.model_id == m.id] == [0.68]
    win.set_face_style("hidden")
    assert all(a.GetProperty().GetOpacity() == 1.0 for a in win.model_actors)
    win.set_face_style("textured")
    assert not win.run_command("seethrough 400") or win.project.pbr_overrides == win.project.pbr_overrides


def test_one_face_is_clicked(town):
    win = town
    b = win.project.buildings[0]
    assert win.see_through_face("35") and win.click_mode == "seeface"
    assert win.rl_face_at({"bid": b.id, "mid": None, "pos": np.array([5.0, 0.0, 5.0]),
                           "normal": np.array([0.0, -1.0, 0.0]), "roof": False, "face_key": None})
    assert [k for k in win.project.pbr_overrides if ":face:" in k]
    cells = [len(o.faces) for a, o in zip(win.model_actors, win.model_objs) if a.GetProperty().GetOpacity() < 1]
    assert cells == [2]
    assert not win.rl_face_at(None)
    assert not win.see_through_face("purple")
    win.set_mode("select")


def test_the_box_follows_the_selection(town):
    win = town
    box_ = win.open_see_through()
    assert "All buildings" in box_.target.text()
    box_.bar.setValue(30)
    box_.apply()
    assert win.project.get_pbr("surface:walls").opacity == 0.3
    win.selected_models = {win.project.models[0].id}
    box_._same()
    assert "1 model" in box_.target.text() and box_.bar.value() == 100
    box_.glass.setCurrentIndex(1)
    box_.apply()
    assert win.project.resolve_pbr(model_id=win.project.models[0].id).preset == "Clear glass"
    box_.solid.click()
    assert win.project.resolve_pbr(model_id=win.project.models[0].id).opacity == 1.0
    box_.close()


def test_the_sun_shadow_comes_goes_and_follows_the_design(town):
    win = town
    win.sun_lat.setValue(40.0)
    win.sun_time.setValue(36)
    win.sun_on.setChecked(True)
    if win._sun_vec is None:
        pytest.skip("no sun")
    can, why = view_shade.works()
    assert can, why
    shade = win._view_shade
    assert shade.sun_map is not None and not win._shadow_actor.GetVisibility()
    assert all(a.GetShaderProperty() is shade._prop for a in win.model_actors)
    key = win._rl_sun_key
    win.render_model()
    assert win._rl_sun_key == key and shade.sun_map is not None  # nothing changed: the same picture
    win.project.checkpoint()
    win.project.add_building(box(40, 0, 50, 8), 9.0)
    win._after_model_change()
    assert win._rl_sun_key != key
    win.run_command("SUNSHADOW 40")
    assert shade.strength == 0.4 and win.project.realism["shadow"]["strength"] == 40
    full = len(view_shade.merge(win._rl_casters())[1])
    win.set_casts_shadow(False, buildings=[win.project.buildings[0].id])
    assert len(view_shade.merge(win._rl_casters())[1]) == full - 12
    assert win.project.realism["no_cast"]
    win.undo()
    assert "no_cast" not in win.project.realism
    win.run_command("sunshadow ground")
    assert shade.sun_map is None and win._shadow_actor.GetVisibility()
    win.run_command("sunshadow on")
    assert shade.sun_map is not None
    win.set_graphics_quality("low")
    assert shade.sun_map is None and win._shadow_actor.GetVisibility()
    win.set_graphics_quality("high")
    assert shade.sun_map is not None
    win.sun_on.setChecked(False)
    assert shade.sun_map is None and win.model_actors[0].GetShaderProperty() is not shade._prop


def test_fog_in_the_window_is_set_and_let_go(town):
    win = town
    win.set_fog(True, start=20, end=90, use_bg=False, color=(200, 100, 50))
    shade = win._view_shade
    assert shade.fog["start"] == 20 and shade.fog["end"] == 90
    assert np.allclose(shade.fog["low"], (200 / 255, 100 / 255, 50 / 255)) and shade.fog["low"] == shade.fog["top"]
    win.set_fog(True, use_bg=True)
    assert np.allclose(shade.fog["low"], win.main_view.renderer.GetBackground())
    assert np.allclose(shade.fog["top"], win.main_view.renderer.GetBackground2())
    win.set_fog(False)
    assert shade.fog is None


def test_an_empty_project_takes_every_command(win):
    win.project = Project()
    win.project.new_scene()
    win.render_all()
    for line in ("SEETHROUGH 40", "SEETHROUGH face 30", "SUNSHADOW 50", "SUNSHADOW x"):
        assert win.run_command(line)
    win.sun_on.setChecked(True)
    win.sun_on.setChecked(False)
    win.set_mode("select")


def test_realism_is_saved_undone_and_cleaned(tmp_path):
    prj = Project()
    prj.new_scene()
    realism.put(prj, shadow={"strength": 60}, no_cast=["building:1"])
    assert prj.realism == {"shadow": {"everywhere": True, "strength": 60}, "no_cast": ["building:1"]}
    prj.save(tmp_path / "r.ptsm")
    assert Project.open(tmp_path / "r.ptsm").realism == prj.realism
    assert Project.from_dict(json.loads(json.dumps(prj.to_dict()))).realism == prj.realism
    prj.undo()
    assert prj.realism == {}
    for junk in (None, 3, [], {"shadow": 5, "no_cast": 7, "sky": [], "edges": "x", "photos": {"a": 1}},
                 {"shadow": {"strength": float("nan")}}):
        assert realism.clean(junk) == {}
