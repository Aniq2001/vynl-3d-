"""Light and dark themes, readable outline colours and tinted icons."""
from postterra_sketchmapper.ui import theme
import re
from dataclasses import replace
from pathlib import Path
from postterra_sketchmapper.ui import appearance as ap


def _lum(rgb):
    return (0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]) / 255


def test_palettes_have_the_spec_colours():
    assert theme.PALETTES["light"]["accent"] == "#185FA5" and theme.PALETTES["dark"]["accent"] == "#378ADD"
    assert theme.PALETTES["light"]["bg"] == "#ffffff" and theme.PALETTES["dark"]["bg"] == "#16181d"


def test_stylesheet_uses_the_theme_colours():
    qss = theme.stylesheet("dark")
    # the dark panel (dialogs fall back to it), text and accent; menus, lists and tooltips are glass, not the bg
    assert "#1c1f26" in qss and "#e4e6ea" in qss and "#378ADD" in qss and "#185FA5" not in qss


def test_3d_view_colours_follow_the_theme():
    for name in ("light", "dark"):  # a white scene, as SketchUp's, whatever the panels wear
        assert theme.view_style(name).bg == "#ffffff" and theme.view_style(name).bg_top == "#ffffff"
    assert theme.view_style("contrast").bg == "#000000"


def test_light_theme_darkens_only_too_light_outline_colours():
    y = theme.readable_outline_rgb((255, 255, 0), "light")
    assert y != (255, 255, 0) and _lum(y) <= 0.6
    assert theme.readable_outline_rgb((200, 30, 30), "light") == (200, 30, 30)
    assert theme.readable_outline_rgb((255, 255, 0), "dark") == y  # dark panels, but the same white scene
    assert theme.readable_outline_rgb((255, 255, 0), "contrast") == (255, 255, 0)


def test_icons_are_tinted_and_a_missing_icon_gives_a_null_icon(qapp):
    assert theme.icon("no-such-icon", "#000000").isNull()
    assert (theme.ICON_DIR / "pointer.svg").exists()
    ico = theme.icon("pointer", "#185FA5")
    assert not ico.isNull()
    img = ico.pixmap(24, 24).toImage()
    solid = [img.pixelColor(x, y) for x in range(24) for y in range(24) if img.pixelColor(x, y).alpha() > 200]
    assert solid  # something is drawn
    assert all(abs(c.red() - 0x18) <= 6 and abs(c.green() - 0x5F) <= 6 and abs(c.blue() - 0xA5) <= 6 for c in solid)


def test_every_tool_has_an_icon_file():
    from postterra_sketchmapper.gui import TOOLS
    for mode, *_ in TOOLS:
        assert (theme.ICON_DIR / f"{theme.TOOL_ICONS[mode]}.svg").exists(), mode

PKG = Path(theme.__file__).resolve().parent.parent

def test_no_direct_palette_reads_left():
    bad = [f"{p.relative_to(PKG)}:{i}" for p in PKG.rglob("*.py") if p.name not in ("theme.py", "appearance.py")
           for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1) if "PALETTES[" in line]
    assert bad == []

def test_preset_stylesheet_is_todays():
    assert theme.stylesheet(ap.preset("dark")) == theme.stylesheet("dark")
    assert "border-radius: 16px" in theme.stylesheet("light") and 'font-family: "Segoe UI"' in theme.stylesheet("light")

def test_stylesheet_at_the_extremes():
    qss = theme.stylesheet(replace(ap.preset("light"), font_family="Comic Sans MS", font_size=12, roundness=0.0))
    assert 'font-family: "Comic Sans MS"' in qss and "font-size: 12pt" in qss
    assert not re.search(r"radius: [1-9]", qss)

def test_palette_follows_the_active_theme():
    try:
        theme.set_active(ap.preset("christmas"))
        assert theme.palette()["accent"] == ap.preset("christmas").accent
        assert theme.palette("dark")["accent"] == ap.preset("christmas").accent  # same base: the active one
        assert theme.palette("light") == ap.palette_for(ap.preset("light"))
    finally:
        theme.set_active(ap.preset("light"))

def test_backdrop_cache_stays_small(qapp):
    from PySide6 import QtCore
    try:
        for pid in ap.PRESET_ORDER:
            theme.set_active(ap.preset(pid))
            for w in (300, 400, 500):
                theme.backdrop(None, QtCore.QSize(w, 200))
        assert len(theme._backdrops) <= 6
    finally:
        theme.set_active(ap.preset("light"))

# ---------------------------------------------------------------- high contrast
from PySide6 import QtCore, QtGui  # noqa: E402


def _wcag_lum(hex_colour):
    c = QtGui.QColor(hex_colour)
    out = []
    for v in (c.redF(), c.greenF(), c.blueF()):
        out.append(v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4)
    return 0.2126 * out[0] + 0.7152 * out[1] + 0.0722 * out[2]


def _wcag_ratio(a, b):
    la, lb = sorted((_wcag_lum(a), _wcag_lum(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


def test_contrast_is_a_theme_of_its_own():
    assert "contrast" in theme.THEMES and theme.view_style("contrast").bg == "#000000"
    assert theme.palette("contrast")["accent"] == "#ffd400"
    assert theme.palette("nonsense") == theme.palette("light")


def test_contrast_text_reads_at_7_to_1_or_better():
    p = theme.palette("contrast")
    for fg in ("text", "muted", "accent"):
        assert _wcag_ratio(p[fg], p["panel"]) >= 7, fg
    assert _wcag_ratio(p["on_accent"], p["accent"]) >= 7


def test_contrast_has_no_see_through_glass_and_a_plain_backdrop(qapp):
    p = theme.palette("contrast")
    assert all(theme.qcolor(v).alpha() == 255 for k, v in p.items() if k.startswith("glass"))
    img = theme.backdrop("contrast", QtCore.QSize(64, 40))
    assert img.pixelColor(0, 0) == img.pixelColor(63, 39) == QtGui.QColor("#000000")
    assert theme.is_glass("light") and theme.is_glass("dark") and not theme.is_glass("contrast")


def test_the_contrast_stylesheet_adds_bold_text_thick_borders_and_a_yellow_focus():
    qss, dark = theme.stylesheet("contrast"), theme.stylesheet("dark")
    assert qss.count("font-weight: 600") > dark.count("font-weight: 600")
    assert qss.count("2px solid") > dark.count("2px solid")
    assert ":focus" in qss and "2px solid #ffd400" in qss


def test_hidden_line_edges_are_black_and_wire_edges_stay_readable_on_dark_views():
    from types import SimpleNamespace

    from postterra_sketchmapper.ui.sketchtools import SketchTools

    def edge(style, theme_name):
        return SketchTools._edge_colour_hex(SimpleNamespace(face_style=style, theme_name=theme_name), "#123456")

    assert edge("hidden", "light") == edge("hidden", "dark") == edge("hidden", "contrast") == "#000000"
    assert edge("wire", "dark") == edge("wire", "contrast") == "#e6e8eb"
    assert edge("wire", "light") == "#000000"


def test_high_contrast_is_the_theme_the_app_starts_with_after_it_was_chosen():
    from postterra_sketchmapper.ui import appearance as ap

    ap.save_active(theme.contrast_theme())
    assert theme.is_contrast(ap.load_active())


def test_the_readability_warning_band_reads_on_every_theme():
    themes = [replace(ap.preset("light"), text=ap.preset("light").panel), ap.preset("christmas"),
              replace(ap.preset("dark"), text=ap.preset("dark").panel)]
    for t in themes:
        rule = re.search(r"QLabel#ThemeWarning \{ color: (#[0-9a-fA-F]{6}); background: (#[0-9a-fA-F]{6});",
                         theme.stylesheet(t))
        assert rule, "the warning band has no solid colours of its own"
        assert ap.contrast(rule.group(1), rule.group(2)) >= 4.5
