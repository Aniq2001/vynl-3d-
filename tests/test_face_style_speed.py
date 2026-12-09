"""Changing the face style keeps every surface's actor and only recolours it: making ~500 actors anew took about a
second on St Peter's, for a change of colour."""
import numpy as np
import pytest
from shapely.geometry import box

STYLES = ("textured", "mono", "xray", "wire", "hidden", "shaded", "textured")


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path))
    from postterra_sketchmapper import designs as ds
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    bid = w.project.add_building(box(0, 0, 30, 10), 9.0).id
    for x in (6.0, 12.0):  # stained glass and timber: surfaces with pictures
        ds.place_in_wall(w.project, "window_lancet", bid, (x, 0.0, 4.0), (0.0, -1.0, 0.0))
    w.render_model()
    yield w
    w._may_close = lambda: True
    w.close()


def _looks(w) -> list:
    """Each surface's (picture, colour, see-through, ambient, diffuse), in drawing order."""
    out = []
    for a in w.model_actors:
        p = a.GetProperty()
        tex = a.GetTexture()
        out.append((None if tex is None else tex.GetAddressAsString(""), tuple(np.round(p.GetColor(), 6)),
                    round(p.GetOpacity(), 6), round(p.GetAmbient(), 6), round(p.GetDiffuse(), 6)))
    return out


def test_a_new_face_style_keeps_every_surface(win):
    for style in STYLES:
        before = {id(a) for a in win.model_actors}
        win.set_face_style(style)
        assert {id(a) for a in win.model_actors} == before, style


def test_kept_surfaces_look_as_surfaces_drawn_anew_would(win):
    for style in STYLES:
        win.set_face_style(style)
        kept = _looks(win)
        win._model_meta = []  # nothing to keep: every surface is drawn anew
        win.render_model()
        assert kept == _looks(win), style
        if style == "textured":
            assert any(look[0] is not None for look in kept)
        else:
            assert all(look[0] is None for look in kept), style
