"""Themes for the UI: ready-made presets and the user's own themes, kept as small JSON files.

A :class:`Theme` holds the few things a person picks (colours, glass, roundness, font, festive extras). Everything
else the stylesheet and the glass painters need is worked out from those and the theme's base (light or dark) by
:func:`palette_for`. A theme only dresses the UI: the 3D view keeps following the base light/dark look. The one
exception is Khubaib: a festive theme (``outfit``) dresses him in the 3D view too, and ``decor`` / ``dragon`` pick the
window's festive decorations.

Own themes live in ``app_data_dir()/themes`` as ``<name>.pttheme`` files (the name inside the file is the one shown, so
any name works on Windows). The same JSON is the shared file a person exports and another imports.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

from . import store
from .theme import PALETTES, qcolor

FILE_SUFFIX = ".pttheme"
MARKER = "postterra_theme"  # every theme file carries {"postterra_theme": 1}
GLASS_STYLES = ("liquid", "frosted", "solid")
EVERYDAY_ORDER = ("light", "dark", "ocean", "forest", "sunset", "lavender", "graphite")
FESTIVE_ORDER = ("cny", "raya", "gawai", "halloween", "christmas", "sakura", "autumn")  # Sakura: April; Autumn:
# November (seasons, not festivals; ui/festive_calendar.py)
PRESET_ORDER = EVERYDAY_ORDER + FESTIVE_ORDER
DECORS = ("", "cny", "raya", "gawai", "halloween", "christmas", "sakura", "autumn")  # decorations (and Khubaib's outfits): "" for
# none; Khubaib has no Sakura outfit (khubaib.OUTFITS): he wears his polo


class ThemeFileError(ValueError):
    """The file is not a SketchMapper theme."""


@dataclass(frozen=True)
class Theme:
    name: str
    base: str  # "light" | "dark": icon tints, readable-outline rules and the 3D view follow it
    accent: str
    highlight: str  # small touches: the active step marker, focus ring, the Christmas star and bulbs
    text: str
    muted: str
    panel: str
    backdrop: str
    blobs: tuple
    builtin: bool = False
    preset: str = ""  # the preset it came from ("" for none): Reset goes back to it
    see_through: int = 100  # 0..100; 100 = the glass as it always was
    blur: float = 1.0  # 0.5..2.0 times the usual blur
    glass_style: str = "liquid"  # liquid | frosted | solid
    roundness: float = 1.0  # 0..2 times every corner radius
    font_family: str = "Segoe UI"
    font_size: float = 9.0  # 8..12 pt
    snow: bool = False
    petals: bool = False  # pink cherry-blossom petals fall where the snow does (Sakura)
    leaves: bool = False  # red, orange and gold maple leaves fall where the snow does (Autumn)
    ghosts: bool = False  # little ghosts fade in and out where the snow falls (Halloween)
    rising_lights: bool = False  # little warm pelita lights float up where the snow falls (Hari Raya)
    feathers: bool = False  # black-and-white hornbill feathers drift down where the snow falls (Gawai)
    lights: bool = False
    snow_caps: bool = False
    star: bool = False
    decor: str = ""  # one of DECORS: the window's festive decorations
    outfit: str = ""  # one of DECORS: what Khubaib wears ("" = his PostTerra polo)
    dragon: bool = False  # the Chinese New Year dragon flies over the top bar


def _from_palette(name: str, base: str) -> Theme:
    p = PALETTES[base]
    return Theme(name=name, base=base, accent=p["accent"], highlight=p["accent_top"], text=p["text"], muted=p["muted"],
                 panel=p["panel"], backdrop=p["backdrop"], blobs=tuple(p["blobs"]))


_PRESETS = {
    "light": _from_palette("Light", "light"),
    "dark": _from_palette("Dark", "dark"),
    "christmas": Theme(name="Christmas", base="dark", accent="#c62f2f", highlight="#f2c14e", text="#f3efe6",
                       muted="#a9b8ad", panel="#0f2a1e", backdrop="#08140e",
                       blobs=("#b3122e", "#0f7a3d", "#d4a017", "#e8eef5"),
                       snow=True, lights=True, snow_caps=True, star=True, decor="christmas", outfit="christmas"),
    "cny": Theme(name="Chinese New Year", base="light", accent="#c8102e", highlight="#e0a526", text="#3a1a14",
                 muted="#7a4a3e", panel="#fff6ee", backdrop="#fde8dc",
                 blobs=("#f28b82", "#f2c96d", "#f7a76c", "#f7a8c4"), decor="cny", outfit="cny", dragon=True),
    "raya": Theme(name="Hari Raya", base="light", accent="#2f5fbd", highlight="#d4a017", text="#14233f",
                  muted="#56637d", panel="#f7f9ff", backdrop="#e7eefc",
                  blobs=("#8fb3f2", "#f2d27a", "#a8d98a", "#c9dcff"), decor="raya", outfit="raya",
                  rising_lights=True),
    "gawai": Theme(name="Gawai", base="dark", accent="#c0392b", highlight="#e9c46a", text="#f4ead9", muted="#b9a58f",
                   panel="#2a1d17", backdrop="#150e0a", blobs=("#6b4226", "#8e2a20", "#9c7a2e", "#2f5a34"),
                   decor="gawai", outfit="gawai", feathers=True),
    "halloween": Theme(name="Halloween", base="dark", accent="#e8731a", highlight="#8a5cc9", text="#f1e9f5",
                       muted="#a99bb3", panel="#1c1620", backdrop="#0f0b12",
                       blobs=("#a14a10", "#4b2a6e", "#6e1420", "#3a4a22"), decor="halloween", outfit="halloween",
                       ghosts=True),
    "sakura": Theme(name="Sakura", base="light", accent="#c94f7c", highlight="#f29bb8", text="#3b2530",
                    muted="#7c6070", panel="#fff7fa", backdrop="#fce8ef",
                    blobs=("#f7b6c8", "#fde4ec", "#f4a6bd", "#e6d3f2"), petals=True, decor="sakura"),
    "autumn": Theme(name="Autumn", base="light", accent="#b8501a", highlight="#e0a030", text="#3a2414",
                    muted="#7a5a44", panel="#fff8ef", backdrop="#fbe9d4",
                    blobs=("#f2a65a", "#f0d08a", "#d9774a", "#c9a27e"), leaves=True, decor="autumn"),
    "ocean": Theme(name="Ocean", base="light", accent="#0e7c86", highlight="#2bb3c0", text="#12323a", muted="#557078",
                   panel="#f3fafb", backdrop="#e2f1f4", blobs=("#7fd3e0", "#8fb8ff", "#a8f0d8", "#c9e7ff")),
    "forest": Theme(name="Forest", base="dark", accent="#4a8a3a", highlight="#c9a227", text="#e6eadf", muted="#97a38c",
                    panel="#18211a", backdrop="#0d140f", blobs=("#2f6b34", "#6b4f2a", "#1d5c4f", "#8a7a2e")),
    "sunset": Theme(name="Sunset", base="light", accent="#c9501f", highlight="#f29e4c", text="#3a2621", muted="#7a625a",
                    panel="#fffaf6", backdrop="#fbe9e1", blobs=("#ffb38a", "#ff9db5", "#ffd59e", "#f7a8d0")),
    "lavender": Theme(name="Lavender", base="light", accent="#7a5cc4", highlight="#a58be0", text="#2e2840",
                      muted="#6c6680", panel="#fbf9ff", backdrop="#ede8f8",
                      blobs=("#cbb8ff", "#f2c4f0", "#b8c9ff", "#e3d4ff")),
    "graphite": Theme(name="Graphite", base="dark", accent="#5d6b7e", highlight="#c0c7d1", text="#e6e8eb",
                      muted="#9097a1", panel="#24272c", backdrop="#17191c",
                      blobs=("#3a3f47", "#2c3036", "#454b54", "#30343a"), glass_style="solid", roundness=0.5),
}


def preset(pid: str) -> Theme:
    """The ready-made theme *pid* (one of PRESET_ORDER; anything else gives Light)."""
    pid = pid if pid in _PRESETS else "light"
    return replace(_PRESETS[pid], builtin=True, preset=pid)


def presets() -> list[Theme]:
    return [preset(pid) for pid in PRESET_ORDER]


def everyday_presets() -> list[Theme]:
    return [preset(pid) for pid in EVERYDAY_ORDER]


def festive_presets() -> list[Theme]:
    return [preset(pid) for pid in FESTIVE_ORDER]


# ---------------------------------------------------------------------------------------------- colours
def _rgb(colour: str) -> tuple[int, int, int]:
    c = qcolor(colour)
    return c.red(), c.green(), c.blue()


def _hex(rgb) -> str:
    return "#%02x%02x%02x" % tuple(max(0, min(255, round(v))) for v in rgb)


def _mix(a: str, b: str, t: float) -> str:
    """*a* moved the fraction *t* of the way to *b*."""
    ra, rb = _rgb(a), _rgb(b)
    return _hex(x + (y - x) * t for x, y in zip(ra, rb))


def _rgba(rgb, alpha: float) -> str:
    r, g, b = rgb
    return f"rgba({r}, {g}, {b}, {round(alpha * 100)}%)"


def palette_for(t: Theme) -> dict:
    """Every colour the UI uses, for *t*: its base's palette, with each family of colours worked out again only where
    the theme picked something different from that base (so the Light and Dark presets give exactly the old ones)."""
    base = PALETTES[t.base]
    # how far colours move (lighter fields, darker hover ...) follows the panel itself, not the base: a dark panel on
    # the light base (a hand-edited file) still gets dark fields under its light text
    light = _luminance(t.panel) >= 0.18
    p = dict(base)
    p["blobs"] = tuple(t.blobs)
    p["text"], p["muted"], p["backdrop"] = t.text, t.muted, t.backdrop
    p["highlight"] = t.highlight
    if t.accent != base["accent"]:
        a = t.accent
        p["accent"] = a
        p["accent_hover"] = _mix(a, "#000000", 0.12) if light else _mix(a, "#ffffff", 0.12)
        p["accent_text"] = _mix(a, "#000000", 0.35) if light else _mix(a, "#ffffff", 0.45)
        p["accent_top"] = _mix(a, "#ffffff", 0.20)
        p["accent_soft"] = _mix(t.panel, a, 0.12 if light else 0.30)
    if t.panel != base["panel"]:
        n = t.panel
        p["panel"] = n
        p["bg"] = _mix(n, "#ffffff", 0.5) if light else _mix(n, "#000000", 0.2)
        p["field"] = _mix(n, "#ffffff", 0.7) if light else _mix(n, "#ffffff", 0.04)
        p["chip"] = _mix(n, t.text, 0.06)
        p["line"] = _mix(n, t.text, 0.18)
        # the glass keeps the base's see-through amounts, tinted with the panel colour (lighter for buttons and hover)
        steps = (0.7, 0.85, 0.78) if light else (0.04, 0.15, 0.25)
        for key, toward in zip(("glass", "glass_strong", "glass_hover"), steps):
            p[key] = _rgba(_rgb(_mix(n, "#ffffff", toward)), qcolor(base[key]).alphaF())
    if t.see_through < 100:
        k = 1.0 - t.see_through / 100.0
        for key in ("glass", "glass_strong", "glass_hover"):
            c = qcolor(p[key])
            p[key] = _rgba((c.red(), c.green(), c.blue()), c.alphaF() + k * (0.96 - c.alphaF()))
    if t.glass_style == "solid":  # Solid: nothing is see-through, the bars and rails too (the painters do the cards)
        for key in ("glass", "glass_strong", "glass_hover"):
            c = qcolor(p[key])
            p[key] = _rgba((c.red(), c.green(), c.blue()), 1.0)
    return p


def _luminance(colour: str) -> float:
    def channel(v):
        v /= 255.0
        return v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4

    r, g, b = (channel(v) for v in _rgb(colour))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(a: str, b: str) -> float:
    """The WCAG contrast ratio of two colours: 1 (the same) .. 21 (black on white)."""
    la, lb = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


def readable(t: Theme) -> bool:
    return contrast(t.text, t.panel) >= 4.5


# ---------------------------------------------------------------------------------------------- JSON
def to_json(t: Theme) -> dict:
    data = {MARKER: 1}
    data.update(asdict(t))
    data["blobs"] = list(t.blobs)
    return data


def theme_key(t: Theme) -> str:
    """A short key that changes whenever anything about the theme does (for caches of pictures drawn in it)."""
    return hashlib.md5(json.dumps(to_json(t), sort_keys=True).encode()).hexdigest()[:12]


_HEX = re.compile(r"^#[0-9a-fA-F]{6}$")
_RANGES = {"see_through": (0, 100, int), "blur": (0.5, 2.0, float), "roundness": (0.0, 2.0, float),
           "font_size": (8.0, 12.0, float)}
_COLOURS = ("accent", "highlight", "text", "muted", "panel", "backdrop")
_FLAGS = ("snow", "petals", "leaves", "ghosts", "rising_lights", "feathers", "lights", "snow_caps", "star", "dragon")


def clean_font(name: str) -> str:
    """A font family name safe inside the Qt stylesheet: no backslash, quote, semicolon, brace or control character
    (any of them makes Qt drop the whole stylesheet), single spaces, at most 64 characters ("" when nothing is left)."""
    kept = "".join(" " if ch.isspace() else ch for ch in name if ch.isprintable() or ch.isspace())
    kept = re.sub(r'[\\";{}]', "", kept)
    return " ".join(kept.split())[:64]


def from_json(data, fallback: Theme | None = None) -> Theme:
    """The theme in *data* (as :func:`to_json` writes it). Unknown keys are ignored; a value of the wrong kind falls
    back to *fallback*'s (the preset of the file's base when not given), and numbers are kept in range. Raises
    ThemeFileError when *data* is not a theme at all. What comes from a file is never a built-in preset."""
    if not isinstance(data, dict) or data.get(MARKER) != 1:
        raise ThemeFileError("not a SketchMapper theme")
    base = data.get("base") if data.get("base") in ("light", "dark") else None
    fb = fallback or preset(base or "light")
    values = {"base": base or fb.base, "builtin": False}
    name = data.get("name")
    values["name"] = name.strip() if isinstance(name, str) and name.strip() else fb.name
    pid = data.get("preset")
    values["preset"] = pid if isinstance(pid, str) and (pid in _PRESETS or pid == "") else fb.preset
    for key in _COLOURS:
        v = data.get(key)
        values[key] = v if isinstance(v, str) and _HEX.match(v) else getattr(fb, key)
    blobs = data.get("blobs")
    ok = isinstance(blobs, (list, tuple)) and len(blobs) == 4 and all(isinstance(b, str) and _HEX.match(b)
                                                                        for b in blobs)
    values["blobs"] = tuple(blobs) if ok else tuple(fb.blobs)
    for key, (lo, hi, kind) in _RANGES.items():
        v = data.get(key)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and v == v:  # v == v: not NaN
            values[key] = kind(min(hi, max(lo, v)))
        else:
            values[key] = getattr(fb, key)
    style = data.get("glass_style")
    values["glass_style"] = style if style in GLASS_STYLES else fb.glass_style
    font = clean_font(data.get("font_family")) if isinstance(data.get("font_family"), str) else ""
    values["font_family"] = font or fb.font_family
    for key in _FLAGS:
        v = data.get(key)
        values[key] = v if isinstance(v, bool) else getattr(fb, key)
    for key in ("decor", "outfit"):
        v = data.get(key)
        values[key] = v if isinstance(v, str) and v in DECORS else getattr(fb, key)
    return Theme(**{f.name: values[f.name] for f in fields(Theme)})


# ---------------------------------------------------------------------------------------------- files
_RESERVED = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}


def themes_dir() -> Path:
    return store.app_data_dir() / "themes"


def safe_file_name(name: str) -> str:
    """*name* made safe as a Windows file name (without the suffix)."""
    stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).rstrip(". ").strip() or "theme"
    if stem.split(".")[0].upper() in _RESERVED:
        stem += "_"
    return stem[:80]


def _read(path: Path) -> Theme:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"))  # -sig: Notepad's "UTF-8 with BOM" too
    except (OSError, UnicodeDecodeError, ValueError) as e:
        raise ThemeFileError(str(e)) from e
    return from_json(data)


def _files() -> list[tuple[Path, Theme]]:
    folder = themes_dir()
    found = []
    if folder.is_dir():
        for path in sorted(folder.glob("*" + FILE_SUFFIX)):
            try:
                found.append((path, _read(path)))
            except ThemeFileError:
                continue  # a broken or foreign file is simply not listed
    return found


def own_themes() -> list[Theme]:
    """The user's own themes, by name."""
    return sorted((t for _p, t in _files()), key=lambda t: t.name.casefold())


def _file_of(name: str) -> Path | None:
    return next((p for p, t in _files() if t.name == name), None)


def _write(t: Theme, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(to_json(replace(t, builtin=False)), indent=2), encoding="utf-8")
    tmp.replace(path)


def save_theme(t: Theme) -> None:
    """Keep *t* among the own themes (replacing the one of the same name)."""
    path = _file_of(t.name)
    if path is None:
        stem = safe_file_name(t.name)
        path = themes_dir() / (stem + FILE_SUFFIX)
        n = 2
        while path.exists():  # another name made the same file name
            path = themes_dir() / f"{stem} ({n}){FILE_SUFFIX}"
            n += 1
    _write(t, path)


def delete_theme(name: str) -> None:
    path = _file_of(name)
    if path is not None:
        path.unlink(missing_ok=True)


def unique_name(wanted: str) -> str:
    """*wanted*, or "*wanted* 2", "3"... when a preset or an own theme already has that name."""
    wanted = wanted.strip() or "My theme"
    taken = {t.name.casefold() for t in own_themes()} | {t.name.casefold() for t in presets()}
    if wanted.casefold() not in taken:
        return wanted
    n = 2
    while f"{wanted} {n}".casefold() in taken:
        n += 1
    return f"{wanted} {n}"


def rename_theme(t: Theme, new_name: str) -> Theme:
    new_name = new_name.strip()
    if not new_name or new_name == t.name:
        return t
    renamed = replace(t, name=unique_name(new_name), builtin=False)
    delete_theme(t.name)
    save_theme(renamed)
    return renamed


def editable_copy(t: Theme) -> Theme:
    """A copy of *t* among the own themes, named "<name> (my copy)", saved at once."""
    copy = replace(t, name=unique_name(f"{t.name} (my copy)"), builtin=False)
    save_theme(copy)
    return copy


def export_theme(t: Theme, path) -> None:
    _write(t, Path(path))


def import_theme(path) -> Theme:
    """Add the theme in the file *path* to the own themes (under a free name) and return it. ThemeFileError when the
    file is not a theme."""
    t = _read(Path(path))
    t = replace(t, name=unique_name(t.name), builtin=False)
    save_theme(t)
    return t


# ---------------------------------------------------------------------------------------------- the chosen theme
def save_active(t: Theme) -> None:
    """Remember *t* as the theme to start with next time."""
    s = store.settings()
    s.setValue("ui_theme", f"preset:{t.preset}" if t.builtin else f"own:{t.name}")
    s.sync()


def load_active() -> Theme:
    """The theme the app was left in. Before any was chosen, the Light or Dark preset (as the old light/dark setting
    says); a saved own theme that has gone since falls back the same way."""
    value = str(store.settings().value("ui_theme", "") or "")
    if value == "preset:contrast":  # High contrast (ui/theme.py): built in, though not one of the studio's presets
        from .theme import contrast_theme

        return contrast_theme()
    if value.startswith("preset:") and value[7:] in _PRESETS:
        return preset(value[7:])
    if value.startswith("own:"):
        found = next((t for t in own_themes() if t.name == value[4:]), None)
        if found is not None:
            return found
    return preset(store.theme())


# ------------------------------------------------------------------------------- festive themes follow the calendar
def follows_festivals() -> bool:
    """Whether each festive theme comes on by itself in its festival's month ("Follow the festivals"; on until
    switched off)."""
    return bool(store.settings().value("festive_follow", True, type=bool))


def set_follows_festivals(on: bool) -> None:
    """Switch following the festivals on or off. On also forgets a festival month that was picked away from, so this
    month's festival shows at once."""
    s = store.settings()
    s.setValue("festive_follow", bool(on))
    if on:
        s.setValue("festive_kept", "")
    s.sync()


def _kept() -> str:
    return str(store.settings().value("festive_kept", "") or "")


def festival_due(day=None) -> str | None:
    """The festival whose month *day* (today when None) is in, when following the festivals and the person's own
    theme is not High contrast, whether or not they picked a theme by hand this month; else None."""
    from . import festive_calendar as fc
    from .theme import is_contrast

    if not follows_festivals() or is_contrast(load_active()):
        return None
    return fc.festival_on(fc.today() if day is None else day)


def theme_now(day=None) -> tuple[Theme, str | None]:
    """(the theme to wear on *day* (today when None), the festival it is for). The festival's preset in its month;
    the person's own theme (None) when not following the festivals, outside the festival months, in a festival month
    they picked a theme by hand, or when their own theme is High contrast (an accessibility choice, never replaced)."""
    from . import festive_calendar as fc

    day = fc.today() if day is None else day
    pid = festival_due(day)
    if pid is None or fc.season(day) == _kept():
        return load_active(), None
    return preset(pid), pid


def forget_kept_season() -> None:
    """This month's festival shows again (picked again, or put back): a theme picked away from it no longer stays."""
    s = store.settings()
    s.setValue("festive_kept", "")
    s.sync()


def own_state() -> tuple[Theme, str]:
    """The person's own theme as saved and the festival month they picked away from: for :func:`restore_own_state`
    (the Theme studio's Undo changes, and a shared theme only looked at)."""
    return load_active(), _kept()


def restore_own_state(state: tuple[Theme, str]) -> None:
    """Put back the person's own theme and kept festival month that :func:`own_state` gave."""
    from .theme import is_contrast

    theme, kept = state
    save_active(theme)
    store.set_theme("contrast" if is_contrast(theme) else theme.base)
    s = store.settings()
    s.setValue("festive_kept", kept)
    s.sync()


def keep_own_this_season(day=None) -> None:
    """A theme picked by hand: it stays until the next festival's month (or the other festival's part of a shared
    month) starts."""
    from . import festive_calendar as fc

    s = store.settings()
    s.setValue("festive_kept", fc.season(fc.today() if day is None else day) or "")
    s.sync()
