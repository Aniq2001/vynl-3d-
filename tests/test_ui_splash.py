"""The start-up card: the app's logo drawing itself, shown while the 3D engine loads."""
import subprocess
import sys
import time
from pathlib import Path

import pytest
from PySide6 import QtTest, QtWidgets

from postterra_sketchmapper.ui import motion, splash
from postterra_sketchmapper.ui import theme as th
from postterra_sketchmapper.ui.splash import MIN_SHOW_MS, StartCard, wants_card


def test_the_card_module_loads_without_the_3d_libraries():
    code = ("import sys; import postterra_sketchmapper.ui.splash; "
            "print([m for m in ('vtk', 'pyvista', 'postterra_sketchmapper.gui') if m in sys.modules])")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip()
    assert out == "[]"


def test_no_card_for_the_selftest():
    assert wants_card(["x", "--selftest", "a.png"]) is False
    assert wants_card(["x"]) is True
    assert wants_card(["x", "model.obj"]) is True


@pytest.mark.parametrize("theme,fill", [("light", "#1747e6"), ("dark", "#1747e6"), ("contrast", "#000000")])
def test_the_card_shows_the_blue_logo_in_every_theme(qapp, theme, fill):
    # the user's own logo: white lines on its blue, in the light theme too; black in high contrast
    card = StartCard(theme, animate=False)
    assert card.accessibleName() == "PostTerra SketchMapper" and card.title.isHidden()  # the logo says it
    assert card.logo is not None and card.fill.name() == fill
    assert card.logo.ink.name() == "#ffffff"
    assert card._muted.lightness() > 180  # "Loading the 3D engine…" stays readable on the blue
    card.close()


def test_the_card_is_the_upright_stacked_logo():
    # the picture with POSTTERRA SKETCHMAPPER under the arm: 1005 x 1012
    r = splash.LOGO_RECT
    assert r.width() / r.height() == pytest.approx(1005 / 1012, abs=0.005)
    assert splash.SIZE.height() > splash.SIZE.width()
    assert r.left() >= 0 and r.right() <= splash.SIZE.width() and r.bottom() <= splash.SIZE.height()


def test_without_the_logo_files_the_card_names_the_app(qapp, monkeypatch):
    monkeypatch.setattr(splash, "LOGO", Path("missing.svg"))
    card = StartCard("dark", animate=False)
    assert card.logo is None and card.title.text() == "PostTerra SketchMapper" and not card.title.isHidden()
    assert card.fill == th.qcolor(th.PALETTES["dark"]["glass_strong"])
    card.close()


def _ink(card, fx0, fy0, fx1, fy1):
    """How many pixels in that part of the logo (fractions of its box) differ from the card's colour."""
    img = card.grab().toImage()
    r = splash.LOGO_RECT
    dpr = img.devicePixelRatio()
    bg = card.fill
    count = 0
    for y in range(int((r.top() + fy0 * r.height()) * dpr), int((r.top() + fy1 * r.height()) * dpr), 2):
        for x in range(int((r.left() + fx0 * r.width()) * dpr), int((r.left() + fx1 * r.width()) * dpr), 2):
            c = img.pixelColor(x, y)
            if abs(c.red() - bg.red()) + abs(c.green() - bg.green()) + abs(c.blue() - bg.blue()) > 60:
                count += 1
    return count


ARM = (0.20, 0.07, 0.30, 0.17)  # the arm's mount, top left
BOX = (0.63, 0.47, 0.78, 0.68)  # the solid box, right of the drawing
NAME = (0.08, 0.80, 0.92, 0.94)  # POSTTERRA SKETCHMAPPER, under the drawing


def test_the_logo_draws_itself_arm_first_then_the_box_then_the_name(qapp):
    card = StartCard("light", animate=False)
    card.resize(splash.SIZE)
    card.progress = 0.0
    assert _ink(card, *ARM) == 0 and _ink(card, *BOX) == 0 and _ink(card, *NAME) == 0
    card.progress = 0.2
    assert _ink(card, *ARM) > 20 and _ink(card, *BOX) == 0 and _ink(card, *NAME) == 0
    card.progress = 1.0
    assert _ink(card, *ARM) > 20 and _ink(card, *BOX) > 200 and _ink(card, *NAME) > 200
    card.close()


def test_with_animations_off_the_logo_is_whole_at_once(qapp):
    card = StartCard("light", animate=False)
    assert card.progress == 1.0
    card.close()


def test_the_libraries_load_while_the_logo_draws(qapp, monkeypatch):
    monkeypatch.setattr(motion, "_enabled", True)
    monkeypatch.setattr(splash, "DRAW_MS", 250)
    sys.modules.pop("colorsys", None)
    card = StartCard("light", animate=True)
    card.show_card()
    clock = time.perf_counter()
    card.preload(["colorsys", "no_such_module_here"])  # one that fails must not stop it
    assert "colorsys" in sys.modules and card.progress == 1.0
    assert time.perf_counter() - clock > 0.15  # it waited for the drawing
    card.close()


def test_a_slow_import_is_waited_for_past_the_time_limit(qapp, tmp_path, monkeypatch):
    # on a busy PC the libraries took longer than the limit, and the app then imported pyvista while the helper still
    # was: half loaded, and the start ended
    (tmp_path / "pt_slow_library.py").write_text("import time\ntime.sleep(0.6)\nREADY = True\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    card = StartCard("light", animate=False)
    card.show_card()
    card.preload(["pt_slow_library"], timeout_s=0.05)
    assert getattr(sys.modules.get("pt_slow_library"), "READY", False)
    card.close()


def test_without_animations_loading_does_not_wait(qapp):
    card = StartCard("light", animate=False)
    card.show_card()
    clock = time.perf_counter()
    card.preload(["json"])
    assert time.perf_counter() - clock < 1.0
    card.close()


def test_what_a_first_click_needs_loads_on_a_helper_thread_after_start():
    sys.modules.pop("colorsys", None)
    made = []
    thread = splash.load_later(["colorsys", "no_such_module_here"], then=(lambda: 1 / 0, lambda: made.append(1)))
    thread.join(10)  # one that fails must not stop the rest
    assert not thread.is_alive() and thread.daemon and "colorsys" in sys.modules and made == [1]


def test_placing_a_first_window_finds_its_libraries_loaded():
    """Placing a first window loads scipy's k-d tree and image filters (about 0.7 s on a laptop) otherwise."""
    assert {"scipy.spatial", "scipy.ndimage"} <= set(splash.LATER) and 0 < splash.LATER_MS <= 5000


def test_with_animations_off_there_is_no_shine(qapp):
    card = StartCard("light", animate=False)
    card.show_card()
    assert card.shine == -1 and not motion.is_running(card, b"shine")
    card.close()


def test_with_animations_on_the_shine_sweeps_once_the_logo_is_drawn(qapp, monkeypatch):
    monkeypatch.setattr(motion, "_enabled", True)
    monkeypatch.setattr(splash, "DRAW_MS", 120)
    card = StartCard("light", animate=True)
    card.show_card()
    assert motion.is_running(card, b"progress") and not motion.is_running(card, b"shine")
    QtTest.QTest.qWait(400)
    assert card.progress == 1.0 and motion.is_running(card, b"shine")
    card.close()


def test_the_card_stays_up_at_least_the_minimum_time(qapp):
    card = StartCard("light", animate=False)
    card.show_card()
    win = QtWidgets.QWidget()
    win.show()
    card.finish(win)
    assert card.isVisible()
    QtTest.QTest.qWait(MIN_SHOW_MS + 200)
    assert not card.isVisible()
    win.close()
