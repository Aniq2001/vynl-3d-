"""Festive themes follow the calendar: the theme picker's tick, and the window wearing the theme of the day."""
from PySide6 import QtGui

from postterra_sketchmapper.ui import appearance as ap


def test_the_theme_picker_has_the_follow_the_festivals_tick(qapp):
    from postterra_sketchmapper.ui.theme_picker import ThemePicker

    picker = ThemePicker(None, ap.preset("light"), following=False)
    try:
        act = picker.findChild(QtGui.QAction, "FollowFestivals")
        assert act is not None and act.isCheckable() and not act.isChecked()
        assert act.text() == "Follow the festivals" and "Hari Raya" in act.toolTip()
        names = [a.text() for a in picker.actions()]
        assert names.index("Follow the festivals") < names.index("Customize theme…")
        seen = []
        picker.followToggled.connect(seen.append)
        act.trigger()
        assert seen == [True]
    finally:
        picker.deleteLater()
