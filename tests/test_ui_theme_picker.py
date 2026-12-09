"""The theme picker under the top bar's theme button."""
from dataclasses import replace
from PySide6 import QtWidgets
from postterra_sketchmapper.ui import appearance as ap
from postterra_sketchmapper.ui.theme_picker import ThemePicker

def test_picker_lists_presets_then_own_themes(qapp):
    ap.save_theme(replace(ap.preset("ocean"), name="Sea", builtin=False))
    names = [b.objectName() for b in ThemePicker(None, ap.preset("light")).findChildren(QtWidgets.QToolButton)
             if b.objectName().startswith("swatch:")]
    assert names == [f"swatch:{ap.preset(p).name}" for p in ap.PRESET_ORDER] + ["swatch:Sea"]

def test_clicking_a_swatch_chooses_it(qapp):
    m = ThemePicker(None, ap.preset("light")); got = []
    m.chosen.connect(got.append)
    m.findChild(QtWidgets.QToolButton, "swatch:Christmas").click()
    assert got == [ap.preset("christmas")]

def test_customize_asks_for_the_studio(qapp):
    m = ThemePicker(None, ap.preset("light")); got = []
    m.studioWanted.connect(lambda: got.append(1))
    next(a for a in m.actions() if a.text() == "Customize theme…").trigger()
    assert got == [1]

def test_picker_has_a_festive_section(qapp):
    m = ThemePicker(None, ap.preset("light"))
    heads = [l.text() for l in m.findChildren(QtWidgets.QLabel) if l.text().endswith("themes")]
    assert heads == ["Preset themes", "Festive themes"]
    names = [b.objectName() for b in m.findChildren(QtWidgets.QToolButton) if b.objectName().startswith("swatch:")]
    assert names[-7:] == ["swatch:Chinese New Year", "swatch:Hari Raya", "swatch:Gawai", "swatch:Halloween",
                          "swatch:Christmas", "swatch:Sakura", "swatch:Autumn"]
