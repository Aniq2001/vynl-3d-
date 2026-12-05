"""Light and dark themes, readable outline colours and tinted icons."""
from postterra_sketchmapper.ui import theme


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
    assert theme.view_style("dark").bg == "#1d2127" and theme.view_style("dark").bg_top == "#465061"
    assert theme.view_style("light").bg == "#eef1f4"


def test_light_theme_darkens_only_too_light_outline_colours():
    y = theme.readable_outline_rgb((255, 255, 0), "light")
    assert y != (255, 255, 0) and _lum(y) <= 0.6
    assert theme.readable_outline_rgb((200, 30, 30), "light") == (200, 30, 30)
    assert theme.readable_outline_rgb((255, 255, 0), "dark") == (255, 255, 0)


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
