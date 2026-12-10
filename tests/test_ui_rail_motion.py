"""How the tool bars move (right-click a bar › Animation): Glide (the glass pill glides to the chosen tool), Bounce
(the tool you pick hops like an app in a dock and the pill lands with a bounce), Spotlight (a soft light follows the
mouse along the bar) or both. The choice is remembered; View › Animations off still stops all of it."""
import pytest
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtTest import QTest

from postterra_sketchmapper.ui import motion, store
from postterra_sketchmapper.ui.toolrail import RailBar, RailButton, ToolRail, hop_lift


@pytest.fixture
def moving(qapp):
    motion.set_enabled(True, remember=False)
    yield
    motion.set_rail_effect("glide")


@pytest.fixture
def still(qapp):
    motion.set_enabled(False, remember=False)
    yield
    motion.set_enabled(True, remember=False)
    motion.set_rail_effect("glide")


def _rail():
    owner = QtWidgets.QWidget()
    group = QtGui.QActionGroup(owner)
    tools = []
    for name in ("Select", "Rectangle", "Polygon"):
        act = QtGui.QAction(name, owner, checkable=True)
        group.addAction(act)
        tools.append(act)
    tools[0].setChecked(True)
    rail = ToolRail(tools, bottom=[QtGui.QAction("Sun", owner, checkable=True)])
    rail.resize(60, 300)
    rail.show()
    QtWidgets.QApplication.processEvents()
    rail._owner = owner  # keep the actions alive with the rail
    return rail


def _move(widget, pos):
    e = QtGui.QMouseEvent(QtCore.QEvent.MouseMove, QtCore.QPointF(pos), QtCore.QPointF(widget.mapToGlobal(pos)),
                          QtCore.Qt.NoButton, QtCore.Qt.NoButton, QtCore.Qt.NoModifier)
    QtWidgets.QApplication.sendEvent(widget, e)


def test_the_choice_is_glide_until_picked_and_is_remembered(qapp):
    assert motion.rail_effect() == "glide"
    motion.set_rail_effect("spotlight")
    assert store.rail_effect() == "spotlight" and motion.rail_effect() == "spotlight"
    motion.set_rail_effect("sparkles")  # not one of the choices
    assert motion.rail_effect() == "glide"


def test_bounce_and_spotlight_follow_the_choice(moving):
    for key, bounce, light in (("glide", False, False), ("bounce", True, False), ("spotlight", False, True),
                               ("both", True, True)):
        motion.set_rail_effect(key)
        assert (motion.bounces(), motion.spotlights()) == (bounce, light), key


def test_animations_off_stops_the_bounce_and_the_light(still):
    motion.set_rail_effect("both")
    assert not motion.bounces() and not motion.spotlights()


def test_the_hop_starts_and_ends_on_the_bar_and_rises_a_few_pixels():
    assert hop_lift(0.0) == pytest.approx(0.0, abs=0.01) and hop_lift(1.0) == pytest.approx(0.0, abs=0.01)
    lifts = [hop_lift(i / 100) for i in range(101)]
    assert 3.0 <= max(lifts) <= 6.0  # a clear hop that stays inside the button (5 px above a normal icon)
    assert min(lifts) >= -2.0  # it may land with a little squash, but not drop out of the bar


def test_picking_a_tool_makes_it_hop_when_bounce_is_chosen(moving):
    motion.set_rail_effect("bounce")
    rail = _rail()
    b = rail.buttons()[1]
    assert isinstance(b, RailButton) and b.lift() == 0.0
    b.click()
    assert motion.is_running(b, b"hop")
    QTest.qWait(RailButton.HOP_MS + 200)
    assert not motion.is_running(b, b"hop") and b.lift() == 0.0


def test_no_hop_with_glide_or_with_animations_off(moving):
    rail = _rail()
    b = rail.buttons()[2]
    b.click()
    assert not motion.is_running(b, b"hop")
    motion.set_rail_effect("bounce")
    motion.set_enabled(False, remember=False)
    try:
        rail.buttons()[1].click()
        assert not motion.is_running(rail.buttons()[1], b"hop") and rail.buttons()[1].lift() == 0.0
    finally:
        motion.set_enabled(True, remember=False)


def test_the_spotlight_follows_the_mouse_over_the_buttons_and_fades_when_it_leaves(moving):
    motion.set_rail_effect("spotlight")
    rail = _rail()
    b = rail.buttons()[1]
    _move(b, QtCore.QPoint(5, 6))
    spot = rail.spotlight
    assert spot.isVisible() and spot.center() == QtCore.QPointF(b.mapTo(rail, QtCore.QPoint(5, 6)))
    kids = rail.children()
    assert kids.index(rail.pill.widget) < kids.index(spot) < kids.index(rail.buttons()[0])  # over the pill, under icons
    _move(rail, QtCore.QPoint(20, 250))  # over the bar between buttons
    assert spot.center() == QtCore.QPointF(20, 250)
    QtWidgets.QApplication.sendEvent(rail, QtCore.QEvent(QtCore.QEvent.Leave))
    QTest.qWait(500)
    assert not spot.isVisible()


def test_no_light_with_glide_or_bounce(moving):
    rail = _rail()
    for key in ("glide", "bounce"):
        motion.set_rail_effect(key)
        _move(rail.buttons()[0], QtCore.QPoint(4, 4))
        assert not rail.spotlight.isVisible(), key


def test_the_pill_lands_with_a_bigger_bounce_when_bounce_is_chosen(moving):
    peak = lambda curve: max(curve.valueForProgress(i / 400) for i in range(401))  # noqa: E731
    assert peak(motion.BOUNCY) > peak(motion.SPRING) + 0.05
    assert motion.BOUNCY.valueForProgress(1.0) == pytest.approx(1.0)
    motion.set_rail_effect("bounce")
    rail = _rail()
    rail.buttons()[2].setChecked(True)
    anim = motion.running(rail.pill.widget, b"geometry")
    assert anim is not None and anim.easingCurve().type() == motion.BOUNCY.type()


def test_the_chosen_tool_draws_no_background_of_its_own_so_only_the_pill_shows(qapp):
    from postterra_sketchmapper.ui import theme as th

    rail = _rail()
    rail.setStyleSheet(th.stylesheet("light"))  # the rail's own #ToolRail rules, as in the window
    QtWidgets.QApplication.processEvents()
    chosen = rail.buttons()[0]
    assert chosen.isChecked() and chosen.property("pilled") is True
    img = chosen.grab().toImage()
    corner_in = QtGui.QColor.fromRgba(img.pixel(img.width() // 2, 3))  # inside the button, above the icon
    assert corner_in.alpha() == 0, "the chosen tool paints its own background over the glass pill"


def test_the_animation_menu_offers_the_choices_and_ticks_the_current_one(moving):
    motion.set_rail_effect("bounce")
    menu = motion.effect_menu()
    acts = [a for a in menu.actions() if a.isCheckable()]
    assert [a.text() for a in acts] == ["Glide", "Bounce", "Spotlight", "Bounce + spotlight"]
    assert [a.isChecked() for a in acts] == [False, True, False, False]
    acts[2].trigger()
    assert motion.rail_effect() == "spotlight"


def test_right_clicking_the_tool_bar_offers_the_animation_choices(moving):
    bar = RailBar("Tools", _rail())
    menu = bar.place_menu()
    subs = [a.menu() for a in menu.actions() if a.menu() is not None]
    assert [m.title() for m in subs] == ["Animation"]
