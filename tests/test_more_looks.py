"""The parts without a window behind View > Looks, Sun study, Shortcut keys and Command scripts."""
import datetime as dt
import importlib.util
import json
from types import SimpleNamespace

import numpy as np
import pytest
import pyvista as pv
from PIL import Image

from postterra_sketchmapper import command_scripts as cs
from postterra_sketchmapper import own_keys as ok
from postterra_sketchmapper import saved_looks, soft_shading, sun_study, view_mark


def _obj(mesh, color=(220, 220, 220)):
    mesh = mesh.triangulate()
    return SimpleNamespace(vertices=np.asarray(mesh.points, float), faces=mesh.faces.reshape(-1, 4)[:, 1:], uv=None,
                           image=None, color=color, opacity=1.0)


# ------------------------------------------------------------------ the sun
@pytest.mark.parametrize("lat, lon, day, clock, zone, el, az", [
    (39.742476, -105.1786, dt.date(2003, 10, 17), 12.5083, -7, 39.888, 194.34),  # NREL's published example
])
def test_the_sun_is_where_it_is(lat, lon, day, clock, zone, el, az):
    got = sun_study.sun_at(lat, lon, day, clock, zone)
    assert got[0] == pytest.approx(el, abs=0.05) and got[1] == pytest.approx(az, abs=0.1)


def test_clock_time_is_not_solar_time():
    # Kuching keeps UTC+8 at 110.35 E, so the sun is highest at about 12:35 to 12:55 on the clock
    solar = sun_study.solar_time(110.35, dt.date(2026, 2, 11), 12.0, 8)
    assert solar == pytest.approx(12 - (120 - 110.35) / 15 - 14.2 / 60, abs=0.01)
    assert [sun_study.season_day(2026, s) for s in sun_study.SEASONS] == [
        dt.date(2026, 3, 20), dt.date(2026, 6, 21), dt.date(2026, 9, 23), dt.date(2026, 12, 21)]


def test_time_zones_and_hours():
    day = dt.date(2026, 6, 21)
    assert sun_study.guess_zone(1.55, 110.35, day) == 8 and sun_study.guess_zone(51.5, -0.1, day, 1.0) == 1.0
    assert sun_study.guess_zone(40.7, -74.0, day, 8.0) == -5 and sun_study.zone_text(5.5) == "UTC+5:30"
    assert sun_study.hours_between(8, 18, 2) == [8, 10, 12, 14, 16, 18] and sun_study.clock_text(13.5) == "13:30"
    for bad in ((18, 8, 1), (8, 18, 0), (-1, 5, 1)):
        with pytest.raises(sun_study.StudyError):
            sun_study.hours_between(*bad)
    for kw in (dict(lat=95), dict(days=[]), dict(hours=[]), dict(hours=list(range(24)) * 5)):
        with pytest.raises(sun_study.StudyError):
            sun_study.Study(**{**dict(lat=1, lon=110, zone=8, days=[(day, "")], hours=[9]), **kw}).check()


def test_shadows_fall_where_they_should():
    """A 10 m cube with the sun 45 degrees high: its shadow is 10 m long, away from the sun, also on a lower roof."""
    things = [_obj(pv.Box((0, 10, 0, 10, 0, 10))), _obj(pv.Box((0, 10, 13, 18, 0, 4)))]
    cam = sun_study.StudyCamera((5, 9, 200), (5, 9, 0), (0, 1, 0), parallel=True, scale=20.0)
    r = sun_study.StudyRenderer(things, 0.0, cam, (400, 400))
    try:
        def at(img, x, y):
            return float(img[int(round(200 - (y - 9) * 10)), int(round(200 + (x - 5) * 10))].mean())

        img = r.picture(sun_study.sun_vector(45, 180))  # the sun in the south
        lit, dark = at(img, 20, 5), at(img, 5, 11)
        assert dark < 0.75 * lit
        assert at(img, -1, 5) == pytest.approx(lit, abs=3) and at(img, 5, -2) == pytest.approx(lit, abs=3)
        assert at(img, 5, 12.7) == pytest.approx(dark, abs=3)
        assert at(img, 5, 15.6) < 0.8 * at(img, 5, 16.4)  # the roof 4 m up is in the shade for 16 - 10 = 6 m
        assert at(img, 9.5, 21) < 0.8 * lit and at(img, 5, 22.4) == pytest.approx(lit, abs=3)  # the low block's own
        east = r.picture(sun_study.sun_vector(45, 90))
        assert at(east, -9, 5) == pytest.approx(dark, abs=3) and at(east, -10.7, 5) > 1.3 * dark
        turned = r.picture(sun_study.sun_vector(45, 180, north=90))  # the drawing's +Y points east
        assert at(turned, 19, 5) > 1.3 * dark and at(turned, -9, 5) == pytest.approx(dark, abs=3)
        night = r.picture(None)
        assert night.mean() < 0.6 * img.mean()
        assert r.north_on_picture(90.0) == pytest.approx((-1.0, 0.0), abs=1e-6)
    finally:
        r.close()


def test_the_page_is_read_back(tmp_path):
    study = sun_study.Study(1.55, 110.35, 8, 0, [(dt.date(2026, 6, 21), "June solstice"), (dt.date(2026, 12, 21), "")],
                            [12.0, 22.0], "Our house").check()
    shots = study.shots()
    assert shots[0]["sun"] is not None and shots[1]["sun"] is None
    tex = _obj(pv.Box((0, 4, 0, 4, 0, 4)))
    tex.uv, tex.image = tex.vertices[:, :2] / 4, np.full((8, 8, 4), (200, 40, 40, 255), np.uint8)
    r = sun_study.StudyRenderer([tex], 0.0, None, (160, 120))
    pics = [r.picture(s["sun"]) for s in shots]
    arrow = r.north_on_picture(0.0)
    r.close()
    assert arrow == pytest.approx((0, 1), abs=1e-6)
    page = sun_study.lay_out(study, shots, pics, arrow)
    png, pdf = (sun_study.save_page(page, tmp_path / n) for n in ("s.png", "s.pdf"))
    assert Image.open(png).size == page.size
    if importlib.util.find_spec("fitz") is not None:  # another reader, where there is one
        import fitz

        with fitz.open(pdf) as doc:
            assert doc.page_count == 1
    else:
        assert pdf.read_bytes().startswith(b"%PDF") and b"/Type /Page" in pdf.read_bytes()
    with pytest.raises(sun_study.StudyError):
        sun_study.save_page(page, tmp_path / "s.gif")
    with pytest.raises(sun_study.StudyError):
        sun_study.save_page(page, tmp_path / "no folder" / "s.png")
    with pytest.raises(sun_study.StudyError):
        sun_study.StudyRenderer([], 0.0)


# ------------------------------------------------------------------ shading and watermark, as pixels
@pytest.fixture
def view():
    p = pv.Plotter(off_screen=True, window_size=(320, 240))
    p.set_background("#203040", top="#8090a0")
    p.add_mesh(pv.Box((-5, 5, -5, 5, -1, 0)), color="white")
    p.add_mesh(pv.Box((0, 4, 0, 4, 0, 4)), color="white")
    p.camera_position = [(-12, -14, 10), (0, 0, 0), (0, 0, 1)]

    def shot():
        p.render()
        return np.asarray(p.screenshot(return_img=True))[..., :3].astype(int)

    yield p, shot
    p.close()


def test_soft_shading_darkens_corners_and_leaves_no_trace(view):
    p, shot = view
    plain, props = shot(), p.renderer.GetViewProps().GetNumberOfItems()
    shade = soft_shading.SoftShading()
    shade.apply([p.renderer], 60, 15.0)
    on = shot()
    assert (plain - on).max() > 10 and np.abs(plain[:20, :90] - on[:20, :90]).max() <= 2  # the sky stays
    p.window_size = (400, 300)
    shot()
    p.window_size = (320, 240)
    shade.off()
    assert np.array_equal(shot(), plain) and p.renderer.GetViewProps().GetNumberOfItems() == props
    assert p.renderer.GetPass() is None and not shade.active
    assert soft_shading.works() == (True, "")


def test_a_watermark_is_in_the_picture_in_its_corner(view, tmp_path):
    p, shot = view
    plain, mark = shot(), view_mark.ViewMark(p.renderer)
    logo = tmp_path / "logo.png"
    Image.new("RGBA", (60, 30), (255, 0, 0, 255)).save(logo)
    mark.show({"kind": "picture", "path": str(logo), "corner": "bottom left", "size": 25, "opacity": 100})
    diff = np.abs(shot() - plain).sum(axis=2) > 30
    rows, cols = np.nonzero(diff)
    assert rows.min() > 180 and cols.max() < 100 and cols.max() - cols.min() == pytest.approx(80, abs=3)
    mark.show({"kind": "text", "text": "Draft", "corner": "top right", "opacity": 50, "color": "#ff0000"})
    rows, cols = np.nonzero(np.abs(shot() - plain).sum(axis=2) > 10)
    assert rows.max() < 80 and cols.min() > 200
    with pytest.raises(view_mark.MarkError):
        mark.show({"kind": "picture", "path": str(tmp_path / "none.png")})
    mark.clear()
    assert np.array_equal(shot(), plain)
    assert view_mark.clean_mark({"text": "  "}) is None and view_mark.clean_mark(5) is None
    assert view_mark.clean_mark({"text": "a", "color": "#010203"})["color"] == [1, 2, 3]


# ------------------------------------------------------------------ looks
def test_the_look_book():
    kept = [""]
    book = saved_looks.LookBook(lambda: kept[0], lambda t: kept.__setitem__(0, t))
    assert book.names() == list(saved_looks.READY)
    book.add(" My   look ", {"face_style": "xray", "fog": {"enabled": True, "start": "x", "end": 1e99}})
    for bad in (lambda: book.add("my LOOK", {}), lambda: book.add("", {}), lambda: book.add("x" * 99, {}),
                lambda: book.delete("Night"), lambda: book.rename("Blueprint", "Z"), lambda: book.rename("My look", "night"),
                lambda: book.get("none"), lambda: book.update("none", {})):
        with pytest.raises(saved_looks.LookError):
            bad()
    book.rename("my look", "Other")
    book.update("Other", {"face_style": "mono"})
    again = saved_looks.LookBook(lambda: kept[0])
    assert again.names()[-1] == "Other" and again.get("other")["face_style"] == "mono"
    book.delete("Other")
    assert json.loads(kept[0]) == []
    for junk in ("{", "5", '[1, {"name": 3}, {"name": "A", "look": 7}]', "null"):
        assert set(saved_looks.READY) <= set(saved_looks.LookBook(lambda j=junk: j).names())
    look = saved_looks.clean_look({"face_style": "frog", "colours": {"top": "red"}, "soft_shading": 3, "fog": 4})
    assert look["face_style"] == "textured" and look == saved_looks.clean_look(look)


# ------------------------------------------------------------------ keys
def _book(saved=""):
    rows = (("Tools", "Move", ["M"]), ("Tools", "Push/Pull", ["P"]), ("Tools", "Measure", ["T"]),
            ("Tools", "Polygon", ["Shift+L"]), ("Tools", "Equal-sided Polygon", []), ("Tools", "Select", ["Space"]),
            ("Edit > Unhide", "Unhide All", []), ("Extensions", "Unhide All", []),
            ("View > Camera > Standard Views", "Top", []), ("View > Camera", "Zoom Extents", ["Shift+Z", "Home"]))
    return ok.KeyBook([ok.Command(ok.command_id([*w.split(" > "), n]), n, w, d) for w, n, d in rows], saved)


def test_one_key_never_runs_two_commands():
    b = _book()
    with pytest.raises(ok.KeysError, match="already runs “Move”"):
        b.give("tools > measure", "m")
    assert b.give("tools > measure", "m", take=True) == ["tools > move"]
    assert b.keys("tools > move") == [] and b.keys("tools > measure") == ["M"] and not b.clashes()
    assert _book(b.text()).own == b.own
    assert b.reset("tools > move") == ["M"] and not b.clashes()
    b.clear("view > camera > zoom extents")
    assert b.keys("view > camera > zoom extents") == []
    b.reset_all()
    assert b.keys("view > camera > zoom extents") == ["Shift+Z", "Home"] and b.text() == "{}"
    for junk in ("{", "[]", '{"tools > move": 3, "x": ["Q"], "tools > measure": ["5", "Frog"]}'):
        assert _book(junk).keys("tools > move") == ["M"] and _book(junk).keys("tools > measure") == ["T"]


@pytest.mark.parametrize("data", [
    b"P\tTools/Move\r\nShift+U\tEdit/Unhide/All\r\nF8\tCamera/Standard Views/Top\r\nG\tDraw/Shapes/Polygon\r\nQ\tFile/Print...\r\n",
    json.dumps({"a": [{"Shortcuts": {"Tools/Move": "P", "Edit/Unhide/All": "Shift+U", "File/Print...": "Q",
                                     "Camera/Standard Views/Top": ["F8"], "Draw/Shapes/Polygon": "G"}}], "Pi": 3}).encode(),
    json.dumps(["P\tTools/Move", "Shift+U\tEdit/Unhide/All", "F8\tCamera/Standard Views/Top",
                "G\tDraw/Shapes/Polygon", "Q\tFile/Print..."]).encode("utf-16"),
    b'<p><s command="Tools/Move" key="P"/><s command="Edit/Unhide/All" key="U" modifiers="Shift"/>'
    b'<s command="Camera/Standard Views/Top" key="F8"/><s command="Draw/Shapes/Polygon" key="G"/>'
    b'<s command="File/Print..." key="Q"/></p>'])
def test_sketchup_lists_are_read_in_any_shape(data):
    b = _book()
    good, bad = ok.match_commands(ok.read_shortcut_file(data), b.commands.values())
    assert {c: k for _n, k, c in good} == {
        "tools > move": ["P"], "edit > unhide > unhide all": ["Shift+U"],
        "view > camera > standard views > top": ["F8"], "tools > equal-sided polygon": ["G"]}
    assert [n for n, _k, _w in bad] == ["File/Print..."]
    assert ok.take_in(b, good) == [("Push/Pull", "P")] and not b.clashes()


@pytest.mark.parametrize("data", [b"", b"hello there", bytes(range(256)), b"{" * 5000, b"[" * 200000, b"<a><b></a>",
                                  b'<!DOCTYPE x [<!ENTITY a "b">]><x k="&a;"/>', b'{"a": 1}'])
def test_files_that_hold_no_keys_say_so(data):
    with pytest.raises(ok.KeysError):
        ok.read_shortcut_file(data)


# ------------------------------------------------------------------ scripts
def test_script_lines_there_and_back():
    made = [("building", 4), ("model", 2), ("building", 7)]
    assert cs.pick_line({1, 7}, {2}, made) == "pick building 1 new building 2 new model 1"
    line, = cs.parse_script("pick building 1 new building 2 new model 1")
    assert line.picks == [("building", 1, False), ("building", 2, True), ("model", 1, True)]
    for values in (["a;b", 'say "hi"', " lead", "enter", ""], ["1,2", "@3,4"]):
        line, = cs.parse_script(cs.command_line("text", values))
        assert line.values[:4] == [v or "enter" for v in values][:4]
    assert cs.shape_line([(10, 8), (0, 8), (0, 0), (10, 0)]) == "rectangle ; 0,0 ; @10,8"
    assert cs.point_text((1, 2, 3), (1, 1, 0)) == "@0,1,3" and cs.number_text(-0.00001) == "0"
    ring = [(np.cos(t) * 50 / 3, np.sin(t) * 50 / 3) for t in np.linspace(0, 2 * np.pi, 97)[:-1]]
    steps = cs.shape_line(ring).split(" ; ")[2:]
    end = np.array(ring[0]) + sum(np.array([float(c) for c in s[1:].split(",")]) for s in steps)
    assert np.allclose(end, ring[-1], atol=2e-4)  # rounding does not add up


@pytest.mark.parametrize("line", ['text ; "open', "pick", "pick frog", "pick building", "menu:", "set: x", "script ; a",
                                  "menu: Help > About", "menu: View > A = perhaps", "rectangle 0,0 ; 1,1", "../../x",
                                  "__import__('os').system('x')", "import os; os.system('x')"])
def test_lines_that_make_no_sense_are_named(line):
    with pytest.raises(cs.ScriptError) as e:
        cs.parse_script("# one\n\northo\n" + line)
    assert e.value.line == 4 and e.value.told().startswith("Line 4: ")


def test_files_are_only_text(tmp_path):
    f = tmp_path / "a.txt"
    f.write_bytes(b"\x00\x01")
    with pytest.raises(cs.ScriptError):
        cs.read_script_file(f)
    with pytest.raises(cs.ScriptError):
        cs.read_script_file(tmp_path / "none.txt")
    f.write_text("ortho\n", encoding="utf-16")
    assert cs.parse_script(cs.read_script_file(f))[0].name == "ortho"
    assert cs.parse_script("save")[0].outside and cs.parse_script("menu: File > Save project")[0].outside
