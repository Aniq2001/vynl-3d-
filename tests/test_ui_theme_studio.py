"""The Theme studio: live edits on the real window, copies of presets, Undo changes, files."""
from dataclasses import replace

from PySide6 import QtWidgets

from postterra_sketchmapper.ui import appearance as ap
from postterra_sketchmapper.ui.theme_studio import ThemeStudio

LAYOUT = {"mirror": False, "spacing": "normal", "icons": "normal", "tool_names": False}


def _studio(start="christmas"):
    applied, layouts = [], []
    s = ThemeStudio(None, applied.append, lambda: dict(LAYOUT), layouts.append, ap.preset(start))
    return s, applied, layouts


def test_editing_a_preset_makes_and_saves_a_copy(qapp):
    s, applied, _ = _studio()
    s.set_value("accent", "#ff0000"); s.flush()
    assert applied[-1].name == "Christmas (my copy)" and applied[-1].accent == "#ff0000"
    assert [t.name for t in ap.own_themes()] == ["Christmas (my copy)"]
    assert ap.preset("christmas").accent != "#ff0000"


def test_undo_changes_restores_and_removes_copies(qapp):
    s, applied, layouts = _studio()
    s.set_value("roundness", 0.0); s.findChild(QtWidgets.QCheckBox, "layout_mirror").setChecked(True)
    s.findChild(QtWidgets.QPushButton, "undo_changes").click()
    assert applied[-1] == ap.preset("christmas") and layouts[-1] == LAYOUT and ap.own_themes() == []


def test_selecting_a_preset_applies_it_without_a_copy(qapp):
    s, applied, _ = _studio("light")
    item = next(s.list.item(i) for i in range(s.list.count()) if s.list.item(i).text() == "Ocean")
    s.list.setCurrentItem(item)
    assert applied[-1] == ap.preset("ocean") and ap.own_themes() == []


def test_readability_warning_shows_for_low_contrast(qapp):
    s, _, _ = _studio("light")
    assert not s.warning.isVisibleTo(s)
    s.set_value("text", ap.preset("light").panel)
    assert s.warning.isVisibleTo(s) and "hard to read" in s.warning.text()


def test_delete_and_rename_are_off_for_presets(qapp):
    s, _, _ = _studio("dark")
    assert not s.findChild(QtWidgets.QPushButton, "delete").isEnabled()
    assert not s.findChild(QtWidgets.QPushButton, "rename").isEnabled()


def test_import_of_a_bad_file_says_so(qapp, tmp_path, monkeypatch):
    bad = tmp_path / "x.pttheme"; bad.write_text("[]", encoding="utf-8")
    monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName", lambda *a, **k: (str(bad), ""))
    said = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", lambda *a, **k: said.append(a[2]))
    s, _, _ = _studio("light")
    s.findChild(QtWidgets.QPushButton, "import").click()
    assert said and "not a SketchMapper theme" in said[0]


def test_layout_controls_only_change_the_layout(qapp):
    s, applied, layouts = _studio("light")
    s.findChild(QtWidgets.QComboBox, "layout_spacing").setCurrentText("Roomy")
    assert layouts[-1]["spacing"] == "roomy" and applied == []


def test_opening_applies_nothing_and_shows_the_current_theme(qapp):
    s, applied, layouts = _studio("ocean")
    assert applied == [] and layouts == []
    assert s.list.currentItem().text() == "Ocean" and s.current == ap.preset("ocean")


def test_reset_takes_the_preset_back_and_keeps_the_name(qapp):
    s, applied, _ = _studio("sunset")
    s.set_value("accent", "#123456"); s.set_value("snow", True)
    s.findChild(QtWidgets.QPushButton, "reset").click(); s.flush()
    got = applied[-1]
    assert got.name == "Sunset (my copy)" and not got.builtin
    assert got.accent == ap.preset("sunset").accent and got.snow is False
    assert ap.own_themes() == [got]


def test_reset_is_off_for_presets_and_for_themes_without_one(qapp):
    s, _, _ = _studio("light")
    assert not s.findChild(QtWidgets.QPushButton, "reset").isEnabled()
    mine = replace(ap.preset("ocean"), name="Mine", builtin=False, preset="")
    ap.save_theme(mine)
    s2 = ThemeStudio(None, lambda t: None, lambda: dict(LAYOUT), lambda d: None, mine)
    assert not s2.findChild(QtWidgets.QPushButton, "reset").isEnabled()


def test_deleting_the_active_theme_goes_back_to_its_preset(qapp, monkeypatch):
    monkeypatch.setattr(QtWidgets.QMessageBox, "question",
                        lambda *a, **k: QtWidgets.QMessageBox.StandardButton.Yes)
    s, applied, _ = _studio("forest")
    s.set_value("accent", "#00ff00"); s.flush()
    assert [t.name for t in ap.own_themes()] == ["Forest (my copy)"]
    s.findChild(QtWidgets.QPushButton, "delete").click()
    assert ap.own_themes() == [] and applied[-1] == ap.preset("forest") and s.current == ap.preset("forest")


def test_rename_keeps_the_edits_under_the_new_name(qapp, monkeypatch):
    monkeypatch.setattr(QtWidgets.QInputDialog, "getText", lambda *a, **k: ("Winter", True))
    s, applied, _ = _studio("christmas")
    s.set_value("accent", "#3366aa")
    s.findChild(QtWidgets.QPushButton, "rename").click(); s.flush()
    assert [t.name for t in ap.own_themes()] == ["Winter"] and applied[-1].name == "Winter"
    assert applied[-1].accent == "#3366aa"


def test_follow_shows_a_theme_picked_elsewhere_without_applying(qapp):
    s, applied, _ = _studio("light")
    s.follow(ap.preset("lavender"))
    assert applied == [] and s.current == ap.preset("lavender") and s.list.currentItem().text() == "Lavender"
    s.set_value("accent", "#111111")
    assert applied[-1].name == "Lavender (my copy)"


def test_high_contrast_is_shown_but_not_edited(qapp):
    from postterra_sketchmapper.ui import theme as th
    hc = th.contrast_theme()
    applied, layouts = [], []
    s = ThemeStudio(None, applied.append, lambda: dict(LAYOUT), layouts.append, hc)
    s.set_value("accent", "#123456")
    assert applied == [] and ap.own_themes() == [] and s.current == hc
    assert not s.findChild(QtWidgets.QPushButton, "field_accent").isEnabled()
    s.findChild(QtWidgets.QCheckBox, "layout_mirror").setChecked(True)  # the layout still changes
    assert layouts[-1] == {"mirror": True}
    s.follow(ap.preset("dark"))
    assert s.findChild(QtWidgets.QPushButton, "field_accent").isEnabled()
    s.follow(hc)  # picked from View > Theme while the studio is open
    assert s.current == hc and s.list.currentItem() is None


def test_opening_again_starts_undo_from_the_theme_showing_then(qapp):
    s, applied, layouts = _studio("christmas")
    s.set_value("accent", "#ff0000")
    s.close()
    s.restart(ap.preset("ocean"))
    assert s.current == ap.preset("ocean") and s.list.currentItem().text() == "Ocean"
    s.set_value("accent", "#00ff00")
    s.findChild(QtWidgets.QPushButton, "undo_changes").click()
    assert applied[-1] == ap.preset("ocean")
    names = [t.name for t in ap.own_themes()]
    assert names == ["Christmas (my copy)"]  # kept from the first opening; the Ocean copy is gone
    assert ap.own_themes()[0].accent == "#ff0000"


def test_switching_light_or_dark_brings_that_bases_colours(qapp):
    s, applied, _ = _studio("christmas")
    s.set_value("base", "light")
    got, light = applied[-1], ap.preset("light")
    assert got.base == "light" and (got.text, got.muted, got.panel, got.backdrop) == \
        (light.text, light.muted, light.panel, light.backdrop)
    assert got.accent == ap.preset("christmas").accent and got.snow and ap.readable(got)
    assert not s.warning.isVisibleTo(s)


def test_extras_choose_decorations_outfit_and_dragon(qapp):
    s, applied, _ = _studio("light")
    decor = s.findChild(QtWidgets.QComboBox, "field_decor")
    outfit = s.findChild(QtWidgets.QComboBox, "field_outfit")
    drag = s.findChild(QtWidgets.QCheckBox, "field_dragon")
    decor.setCurrentIndex(decor.findData("gawai"))
    outfit.setCurrentIndex(outfit.findData("halloween"))
    drag.setChecked(True)
    t = applied[-1]
    assert (t.decor, t.outfit, t.dragon) == ("gawai", "halloween", True) and not t.builtin
    s._switch(ap.preset("cny"))
    assert decor.currentData() == "cny" and outfit.currentData() == "cny" and drag.isChecked()


def test_studio_lists_festive_themes_in_their_own_section(qapp):
    s, _a, _l = _studio("light")
    texts = [s.list.item(i).text() for i in range(s.list.count())]
    f = texts.index("Festive themes")
    assert texts[f + 1:f + 8] == ["Chinese New Year", "Hari Raya", "Gawai", "Halloween", "Christmas", "Sakura",
                                  "Autumn"]
    assert texts.index("Preset themes") < f < texts.index("My themes")


def test_falling_petals_is_an_extra_and_sakura_a_decoration(qapp):
    s, applied, _ = _studio("light")
    petals = s.findChild(QtWidgets.QCheckBox, "field_petals")
    decor = s.findChild(QtWidgets.QComboBox, "field_decor")
    assert petals is not None and decor.findData("sakura") >= 0
    petals.setChecked(True)
    decor.setCurrentIndex(decor.findData("sakura"))
    t = applied[-1]
    assert t.petals and t.decor == "sakura" and not t.builtin
    s._switch(ap.preset("sakura"))
    assert petals.isChecked() and decor.currentData() == "sakura"


def test_falling_leaves_is_an_extra_and_autumn_a_decoration(qapp):
    s, applied, _ = _studio("light")
    leaves = s.findChild(QtWidgets.QCheckBox, "field_leaves")
    decor = s.findChild(QtWidgets.QComboBox, "field_decor")
    assert leaves is not None and decor.findData("autumn") >= 0
    leaves.setChecked(True)
    decor.setCurrentIndex(decor.findData("autumn"))
    t = applied[-1]
    assert t.leaves and t.decor == "autumn" and not t.builtin
    s._switch(ap.preset("autumn"))
    assert leaves.isChecked() and decor.currentData() == "autumn"


def test_ghosts_is_an_extra(qapp):
    s, applied, _ = _studio("dark")
    ghosts = s.findChild(QtWidgets.QCheckBox, "field_ghosts")
    assert ghosts is not None
    ghosts.setChecked(True)
    assert applied[-1].ghosts and not applied[-1].builtin
    s._switch(ap.preset("halloween"))
    assert ghosts.isChecked()


def test_rising_lights_is_an_extra(qapp):
    s, applied, _ = _studio("light")
    box = s.findChild(QtWidgets.QCheckBox, "field_rising_lights")
    assert box is not None
    box.setChecked(True)
    assert applied[-1].rising_lights and not applied[-1].builtin
    s._switch(ap.preset("raya"))
    assert box.isChecked()


def test_falling_feathers_is_an_extra(qapp):
    s, applied, _ = _studio("dark")
    box = s.findChild(QtWidgets.QCheckBox, "field_feathers")
    assert box is not None
    box.setChecked(True)
    assert applied[-1].feathers and not applied[-1].builtin
    s._switch(ap.preset("gawai"))
    assert box.isChecked()


def test_extras_has_the_pet_switch_and_choice(qapp):
    from postterra_sketchmapper.ui import pet

    s, _applied, layouts = _studio()
    box = s.findChild(QtWidgets.QCheckBox, "layout_pet")
    kind = s.findChild(QtWidgets.QComboBox, "layout_pet_kind")
    assert box is not None and kind is not None and not box.isChecked()  # off by default
    assert [kind.itemText(i) for i in range(kind.count())] == [label for _, label in pet.KINDS]
    box.setChecked(True)
    assert layouts[-1] == {"pet": True}
    kind.setCurrentIndex(kind.findData("penguin"))
    assert layouts[-1] == {"pet_kind": "penguin"}
    s._sync_layout({**LAYOUT, "pet": False, "pet_kind": "dog"})
    assert not box.isChecked() and kind.currentData() == "dog" and not kind.isEnabled()
