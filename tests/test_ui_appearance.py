"""Themes: the presets, own themes on disk, shared .pttheme files and readability."""
import json
from dataclasses import replace
import pytest
from postterra_sketchmapper.ui import appearance as ap, theme

def test_light_and_dark_presets_give_todays_palettes():
    for base in ("light", "dark"):
        p = ap.palette_for(ap.preset(base))
        assert all(p[k] == v for k, v in theme.PALETTES[base].items())

def test_every_preset_is_complete_and_readable():
    keys = set(theme.PALETTES["light"]) | {"highlight"}
    for pid in ap.PRESET_ORDER:
        t = ap.preset(pid)
        assert t.builtin and t.preset == pid and keys <= set(ap.palette_for(t)) and ap.readable(t), pid

def test_christmas_preset():
    t = ap.preset("christmas")
    assert t.base == "dark" and t.snow and t.lights and t.snow_caps and t.star and t.name == "Christmas"

def test_graphite_is_solid():
    assert ap.preset("graphite").glass_style == "solid"

def test_changed_accent_changes_the_accent_family_only():
    base = ap.palette_for(ap.preset("light"))
    p = ap.palette_for(replace(ap.preset("light"), accent="#c0392b"))
    assert p["accent"] == "#c0392b" and p["accent_hover"] != base["accent_hover"] and p["accent_soft"] != base["accent_soft"]
    assert p["panel"] == base["panel"] and p["glass"] == base["glass"] and p["text"] == base["text"]

def test_see_through_zero_makes_glass_nearly_opaque():
    p = ap.palette_for(replace(ap.preset("light"), see_through=0))
    assert theme.qcolor(p["glass"]).alphaF() >= 0.95

def test_json_round_trip():
    t = replace(ap.preset("christmas"), name="Mine", builtin=False, roundness=1.5)
    assert ap.from_json(ap.to_json(t)) == t

def test_bad_values_are_clamped_or_fall_back():
    fb = ap.preset("light")
    t = ap.from_json({"postterra_theme": 1, "name": "X", "roundness": 9, "font_size": 30, "see_through": -4,
                      "accent": "red-ish", "text": None, "glass_style": "wobbly", "blobs": ["#fff"], "base": 3,
                      "snow": "yes", "zzz": 1}, fallback=fb)
    assert (t.roundness, t.font_size, t.see_through) == (2.0, 12.0, 0)
    assert t.accent == fb.accent and t.text == fb.text and t.blobs == fb.blobs
    assert t.glass_style == "liquid" and t.base == "light" and t.builtin is False

def test_not_a_theme_file_is_refused(tmp_path):
    for text in ("[1, 2]", '{"name": "x"}', "not json"):
        f = tmp_path / "t.pttheme"
        f.write_text(text, encoding="utf-8")
        with pytest.raises(ap.ThemeFileError):
            ap.import_theme(f)

def test_own_themes_saved_listed_renamed_deleted():
    t = replace(ap.preset("ocean"), name="Sea", builtin=False)
    ap.save_theme(t)
    assert [x.name for x in ap.own_themes()] == ["Sea"]
    r = ap.rename_theme(t, "Deep sea")
    assert [x.name for x in ap.own_themes()] == ["Deep sea"] and r.name == "Deep sea"
    ap.delete_theme("Deep sea")
    assert ap.own_themes() == []

def test_names_with_illegal_characters_and_duplicates():
    for n in ("a<b>:c?", "CON", "dot."):
        ap.save_theme(replace(ap.preset("light"), name=n, builtin=False))
    files = list(ap.themes_dir().glob("*.pttheme"))
    assert len(files) == 3 and all(f.parent == ap.themes_dir() for f in files)
    assert sorted(x.name for x in ap.own_themes()) == sorted(["a<b>:c?", "CON", "dot."])
    assert ap.unique_name("CON") == "CON 2" and ap.unique_name("New") == "New"

def test_editable_copy_of_a_preset_is_saved_once():
    c = ap.editable_copy(ap.preset("christmas"))
    assert c.name == "Christmas (my copy)" and not c.builtin and c.preset == "christmas"
    assert [x.name for x in ap.own_themes()] == ["Christmas (my copy)"]
    assert ap.editable_copy(ap.preset("christmas")).name == "Christmas (my copy) 2"
    assert ap.preset("christmas").builtin  # the preset itself is untouched

def test_export_and_import(tmp_path):
    t = replace(ap.preset("sunset"), name="Warm", builtin=False)
    ap.export_theme(t, tmp_path / "warm.pttheme")
    ap.save_theme(t)
    got = ap.import_theme(tmp_path / "warm.pttheme")
    assert got.name == "Warm 2" and got.accent == t.accent and not got.builtin

def test_unreadable_files_are_skipped():
    ap.themes_dir().mkdir(parents=True, exist_ok=True)
    (ap.themes_dir() / "junk.pttheme").write_text("{{{", encoding="utf-8")
    assert ap.own_themes() == []

def test_contrast():
    assert ap.contrast("#000000", "#ffffff") == pytest.approx(21.0, abs=0.01)
    assert ap.contrast("#777777", "#777777") == pytest.approx(1.0)


def test_load_active_migrates_the_old_theme_setting():
    from postterra_sketchmapper.ui import store
    store.set_theme("dark")
    assert ap.load_active().name == "Dark"

def test_load_active_falls_back_when_the_saved_theme_is_gone():
    from postterra_sketchmapper.ui import store
    t = replace(ap.preset("forest"), name="Moss", builtin=False)
    ap.save_theme(t); ap.save_active(t)
    assert ap.load_active().name == "Moss"
    ap.delete_theme("Moss"); store.set_theme("light")
    assert ap.load_active().name == "Light"

def test_saved_preset_is_loaded():
    ap.save_active(ap.preset("christmas"))
    assert ap.load_active() == ap.preset("christmas")


def _rgb_hex(colour):
    c = theme.qcolor(colour)
    return "#%02x%02x%02x" % (c.red(), c.green(), c.blue())


def test_a_dark_panel_on_the_light_base_keeps_fields_and_glass_readable():
    for t in (replace(ap.preset("christmas"), base="light"), replace(ap.preset("ocean"), base="dark")):
        p = ap.palette_for(t)
        for key in ("field", "glass", "glass_strong", "glass_hover"):
            assert ap.contrast(t.text, _rgb_hex(p[key])) >= 4.5, (t.name, key, p[key])


def test_solid_glass_is_not_see_through_anywhere():
    for t in (replace(ap.preset("christmas"), glass_style="solid"), ap.preset("graphite")):
        p = ap.palette_for(t)
        assert all(theme.qcolor(p[k]).alpha() == 255 for k in ("glass", "glass_strong", "glass_hover")), t.name


def test_a_theme_file_saved_with_a_bom_is_read(tmp_path):
    t = replace(ap.preset("ocean"), name="Bom", builtin=False)
    text = json.dumps(ap.to_json(t))
    ap.themes_dir().mkdir(parents=True, exist_ok=True)
    (ap.themes_dir() / "Bom.pttheme").write_bytes(b"\xef\xbb\xbf" + text.encode("utf-8"))
    assert [x.name for x in ap.own_themes()] == ["Bom"]
    shared = tmp_path / "shared.pttheme"
    shared.write_bytes(b"\xef\xbb\xbf" + json.dumps(ap.to_json(replace(t, name="Shared"))).encode("utf-8"))
    assert ap.import_theme(shared).name == "Shared"


def test_font_names_from_files_are_cleaned():
    data = ap.to_json(ap.preset("ocean"))
    data["font_family"] = r'Seg\oe"; } {UI' + "\n"
    assert ap.from_json(data).font_family == "Segoe UI"
    data["font_family"] = r"\;{}"
    assert ap.from_json(data).font_family == ap.preset("ocean").font_family
    bad = replace(ap.preset("ocean"), font_family=r'A\B"; {x}')
    assert 'font-family: "AB x";' in theme.stylesheet(bad)


FESTIVE = {  # id: name, base, accent, highlight, panel, backdrop, decor, outfit, dragon
    "cny": ("Chinese New Year", "light", "#c8102e", "#e0a526", "#fff6ee", "#fde8dc", "cny", "cny", True),
    "raya": ("Hari Raya", "light", "#2f5fbd", "#d4a017", "#f7f9ff", "#e7eefc", "raya", "raya", False),
    "gawai": ("Gawai", "dark", "#c0392b", "#e9c46a", "#2a1d17", "#150e0a", "gawai", "gawai", False),
    "halloween": ("Halloween", "dark", "#e8731a", "#8a5cc9", "#1c1620", "#0f0b12", "halloween", "halloween", False),
}


def test_festive_presets():
    assert ap.FESTIVE_ORDER == ("cny", "raya", "gawai", "halloween", "christmas", "sakura", "autumn")
    assert ap.PRESET_ORDER == ap.EVERYDAY_ORDER + ap.FESTIVE_ORDER and "christmas" not in ap.EVERYDAY_ORDER
    for pid, (name, base, accent, hi, panel, back, decor, outfit, dragon) in FESTIVE.items():
        t = ap.preset(pid)
        assert (t.name, t.base, t.accent, t.highlight, t.panel, t.backdrop) == (name, base, accent, hi, panel, back)
        assert (t.decor, t.outfit, t.dragon) == (decor, outfit, dragon)
        assert ap.readable(t) and t.builtin and t.preset == pid and len(t.blobs) == 4
    c = ap.preset("christmas")
    assert (c.decor, c.outfit, c.dragon, c.snow, c.lights, c.snow_caps, c.star) == (
        "christmas", "christmas", False, True, True, True, True)
    assert c.accent == "#c62f2f"
    assert all((t.decor, t.outfit, t.dragon) == ("", "", False) for t in ap.everyday_presets())
    assert [t.preset for t in ap.festive_presets()] == list(ap.FESTIVE_ORDER)
    assert ap.unique_name("Halloween") == "Halloween 2"


def test_festive_fields_round_trip_and_old_files_load():
    t = replace(ap.preset("cny"), name="Mine", builtin=False)
    assert ap.from_json(ap.to_json(t)) == t
    old = ap.to_json(ap.preset("ocean"))
    for key in ("decor", "outfit", "dragon"):
        old.pop(key)
    got = ap.from_json(old)
    assert (got.decor, got.outfit, got.dragon) == ("", "", False)


def test_odd_festive_values_fall_back():
    data = ap.to_json(ap.preset("cny")) | {"decor": "easter", "outfit": 7, "dragon": "yes"}
    got = ap.from_json(data)
    assert (got.decor, got.outfit, got.dragon) == ("", "", False)


def test_sakura_preset():
    t = ap.preset("sakura")
    assert ap.FESTIVE_ORDER[-2] == "sakura" and t.name == "Sakura" and t.base == "light" and t.builtin
    assert t.petals and not t.snow and (t.decor, t.outfit, t.dragon) == ("sakura", "", False)
    assert ap.readable(t) and len(t.blobs) == 4
    assert not any(ap.preset(pid).petals for pid in ap.PRESET_ORDER if pid != "sakura")


def test_petals_round_trip_in_theme_files():
    t = replace(ap.preset("ocean"), name="Mine", builtin=False, petals=True, decor="sakura")
    assert ap.from_json(ap.to_json(t)) == t
    old = ap.to_json(ap.preset("ocean"))
    old.pop("petals")
    assert ap.from_json(old).petals is False  # a theme file from before the petals: none fall


def test_autumn_preset():
    t = ap.preset("autumn")
    assert ap.FESTIVE_ORDER[-1] == "autumn" and t.name == "Autumn" and t.base == "light" and t.builtin
    assert t.leaves and not t.snow and not t.petals and (t.decor, t.outfit, t.dragon) == ("autumn", "", False)
    assert ap.readable(t) and len(t.blobs) == 4
    assert not any(ap.preset(pid).leaves for pid in ap.PRESET_ORDER if pid != "autumn")


def test_leaves_round_trip_in_theme_files():
    t = replace(ap.preset("ocean"), name="Mine", builtin=False, leaves=True, decor="autumn")
    assert ap.from_json(ap.to_json(t)) == t
    old = ap.to_json(ap.preset("ocean"))
    old.pop("leaves")
    assert ap.from_json(old).leaves is False


def test_halloween_has_ghosts_and_they_round_trip():
    assert ap.preset("halloween").ghosts
    assert not any(ap.preset(pid).ghosts for pid in ap.PRESET_ORDER if pid != "halloween")
    t = replace(ap.preset("ocean"), name="Mine", builtin=False, ghosts=True)
    assert ap.from_json(ap.to_json(t)) == t
    old = ap.to_json(ap.preset("halloween"))
    old.pop("ghosts")
    assert ap.from_json(old).ghosts is False  # a file from before the ghosts: none


def test_raya_has_rising_lights_and_they_round_trip():
    assert ap.preset("raya").rising_lights
    assert not any(ap.preset(pid).rising_lights for pid in ap.PRESET_ORDER if pid != "raya")
    t = replace(ap.preset("ocean"), name="Mine", builtin=False, rising_lights=True)
    assert ap.from_json(ap.to_json(t)) == t
    old = ap.to_json(ap.preset("raya"))
    old.pop("rising_lights")
    assert ap.from_json(old).rising_lights is False


def test_gawai_has_feathers_and_they_round_trip():
    assert ap.preset("gawai").feathers
    assert not any(ap.preset(pid).feathers for pid in ap.PRESET_ORDER if pid != "gawai")
    t = replace(ap.preset("ocean"), name="Mine", builtin=False, feathers=True)
    assert ap.from_json(ap.to_json(t)) == t
    old = ap.to_json(ap.preset("gawai"))
    old.pop("feathers")
    assert ap.from_json(old).feathers is False
