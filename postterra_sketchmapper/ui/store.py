"""Where the app keeps its settings and data (theme, recent files, sticker library).

Setting the environment variable ``POSTTERRA_HOME`` moves everything into that folder, so tests and the
window self-test never touch the user's real profile.

The app was called "Vynl 3D" before it became PostTerra SketchMapper. The first start after the rename copies the
settings and the sticker library from the old place, so nothing is lost; the old names below exist only for that.
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path

from PySide6 import QtCore

MAX_RECENT = 8
ORG, APP = "PostTerra", "PostTerra SketchMapper"
_OLD_ORG, _OLD_APP = "Vynl3D", "Vynl 3D"  # before the rename: only read, to copy settings and stickers over
_MIGRATED = "migrated_from_old_name"


def _home() -> Path | None:
    home = os.environ.get("POSTTERRA_HOME")
    return Path(home) if home else None


def settings() -> QtCore.QSettings:
    home = _home()
    if home is not None:
        home.mkdir(parents=True, exist_ok=True)
        return QtCore.QSettings(str(home / "settings.ini"), QtCore.QSettings.IniFormat)
    s = QtCore.QSettings(ORG, APP)
    if not s.value(_MIGRATED, False, type=bool):
        copy_old_settings(s, QtCore.QSettings(_OLD_ORG, _OLD_APP))
    return s


def copy_old_settings(new: QtCore.QSettings, old: QtCore.QSettings) -> None:
    """Once: copy every setting from the old name that the new one doesn't have yet."""
    for key in old.allKeys():
        if not new.contains(key):
            new.setValue(key, old.value(key))
    new.setValue(_MIGRATED, True)
    new.sync()


def _data_dir_for(app: str) -> Path:
    if os.name == "nt" and os.environ.get("APPDATA"):
        return Path(os.environ["APPDATA"]) / app
    loc = QtCore.QStandardPaths.writableLocation(QtCore.QStandardPaths.GenericDataLocation)
    return (Path(loc) if loc else Path.home() / ".local" / "share") / app


def app_data_dir() -> Path:
    home = _home()
    if home is not None:
        path = home / "data"
        path.mkdir(parents=True, exist_ok=True)
        return path
    path = _data_dir_for(APP)
    path.mkdir(parents=True, exist_ok=True)
    marker = path / ".migrated"
    if not marker.exists():
        old = _data_dir_for(_OLD_APP)
        if old.is_dir():  # bring the sticker library along; never overwrite anything already here
            for src in old.rglob("*"):
                dst = path / src.relative_to(old)
                if src.is_dir():
                    dst.mkdir(parents=True, exist_ok=True)
                elif not dst.exists():
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dst)
        try:
            marker.write_text("settings and stickers copied from the app's old name\n", encoding="utf-8")
        except OSError:
            pass
    return path


THEMES = ("light", "dark", "contrast")  # as ui.theme.THEMES (not imported here: this module stays Qt-core only)


def theme() -> str:
    value = settings().value("theme", "light")
    return value if value in THEMES else "light"


def set_theme(name: str) -> None:
    s = settings()
    s.setValue("theme", name if name in THEMES else "light")
    s.sync()


def motion() -> bool:
    """Animations on or off; until chosen, as Windows' own "Animation effects" setting says."""
    value = settings().value("motion", None)
    if value is None:
        from .motion import system_default

        return system_default()
    return str(value).lower() in ("true", "1")


def set_motion(on: bool) -> None:
    s = settings()
    s.setValue("motion", bool(on))
    s.sync()


RAIL_EFFECTS = ("glide", "bounce", "spotlight", "both")


def rail_effect() -> str:
    """How the tool bars move (right-click a bar › Animation): glide, bounce, spotlight or both; glide until picked."""
    value = str(settings().value("rail_effect", "glide"))
    return value if value in RAIL_EFFECTS else "glide"


def set_rail_effect(name: str) -> None:
    s = settings()
    s.setValue("rail_effect", name if name in RAIL_EFFECTS else "glide")
    s.sync()


def sounds() -> bool:
    """The app's small sounds (a tick on snaps, a chime after long jobs, a tone on errors): off until switched on."""
    return str(settings().value("sounds", False)).lower() in ("true", "1")


def set_sounds(on: bool) -> None:
    s = settings()
    s.setValue("sounds", bool(on))
    s.sync()


def block_colours() -> dict:
    """The colours new designs' blocks start in, {"walls": (r, g, b), "roof": (r, g, b)}: white until picked otherwise
    (Theme studio > Colours > Blocks)."""
    s, out = settings(), {}
    for key in ("walls", "roof"):
        text = str(s.value(f"block_colour_{key}", "") or "")
        ok = len(text) == 7 and text[0] == "#" and all(c in "0123456789abcdefABCDEF" for c in text[1:])
        out[key] = tuple(int(text[i:i + 2], 16) for i in (1, 3, 5)) if ok else (255, 255, 255)
    return out


def set_block_colours(**colours) -> None:
    """Remember *colours* (walls=, roof=, each (r, g, b)) for new designs."""
    s = settings()
    for key, rgb in colours.items():
        if key in ("walls", "roof"):
            s.setValue(f"block_colour_{key}", "#%02x%02x%02x" % tuple(max(0, min(255, int(c))) for c in rgb[:3]))
    s.sync()


def arch_plan() -> bool:
    """The Plan view's architectural look (hatching, dimension lines, striped scale bar): on until switched off."""
    return str(settings().value("arch_plan", True)).lower() in ("true", "1")


def set_arch_plan(on: bool) -> None:
    s = settings()
    s.setValue("arch_plan", bool(on))
    s.sync()


def map_on() -> bool:
    """The street map under a design that has a Location (Show > Map under the design): on until switched off."""
    return str(settings().value("map_on", True)).lower() in ("true", "1")


def set_map_on(on: bool) -> None:
    s = settings()
    s.setValue("map_on", bool(on))
    s.sync()


def rail_labels() -> bool:
    """Names under the tool icons (off: icons only, the compact rail)."""
    return str(settings().value("rail_labels", False)).lower() in ("true", "1")


def set_rail_labels(on: bool) -> None:
    s = settings()
    s.setValue("rail_labels", bool(on))
    s.sync()


RAIL_PLACES = ("left", "top", "right", "bottom")


def bar_place(which: str) -> str | None:
    """The edge the user put a movable bar on: *which* is "rail" (the tool bar) or "tray" (the panel icons). None:
    never moved, so it sits where the layout puts it."""
    value = str(settings().value(f"layout/{which}_place", ""))
    return value if value in RAIL_PLACES else None


def set_bar_place(which: str, place: str) -> None:
    """Keep a movable bar's edge for the next start (anything but the four edges is ignored)."""
    if place not in RAIL_PLACES or which not in ("rail", "tray", "lts"):  # lts: the Large Tool Set
        return
    s = settings()
    s.setValue(f"layout/{which}_place", place)
    s.sync()


def rail_place() -> str | None:
    """The edge the user put the tool bar on (None: never moved)."""
    return bar_place("rail")


def set_rail_place(place: str) -> None:
    set_bar_place("rail", place)


PET_KINDS = (
    "cat",
    "dog",
    "penguin",
    "waifu",
    "wolf",
    "capybara",
    "red_panda",
    "bunny",
    "fox",
    "hamster",
    "axolotl",
    "neko",
    "kitsune",
    "khubaib",
    "hornbill",
    "orangutan",
    "sun_bear",
    "baby_dragon",
    "drone",
    "slime",
)
PET_DOCKS = ("status", "window")
PET_SIZES = ("small", "medium", "large")
PET_HATS = ("none", "hardhat", "crown", "bow", "shades")
_UNSET = object()


def _parse_pet_pos(raw) -> list[int] | None:
    if isinstance(raw, (list, tuple)) and len(raw) == 2:
        try:
            return [int(round(float(raw[0]))), int(round(float(raw[1])))]
        except (TypeError, ValueError):
            return None
    if isinstance(raw, str) and "," in raw:
        parts = raw.split(",", 1)
        try:
            return [int(round(float(parts[0]))), int(round(float(parts[1])))]
        except (TypeError, ValueError):
            return None
    return None


def pet() -> dict:
    """The pet (Customize theme… › Extras): {"on": off unless switched on, "kind": cat, dog, penguin, waifu or wolf},
    plus optional placement keys ("dock": "window", "pos": [x, y]) when dragged away from the status row,
    and optional customization keys ("size": "small"|"large", "hat": "hardhat"|"crown"|"bow"|"shades") when non-default.
    One setting for the whole app, not per theme."""
    s = settings()
    kind = str(s.value("pet/kind", "cat"))
    out: dict = {
        "on": str(s.value("pet/on", False)).lower() in ("true", "1"),
        "kind": kind if kind in PET_KINDS else "cat",
    }
    dock = str(s.value("pet/dock", "") or "")
    pos = _parse_pet_pos(s.value("pet/pos", None))
    if dock == "window" and pos is not None:
        out["dock"] = "window"
        out["pos"] = pos
    size = str(s.value("pet/size", "") or "")
    if size in PET_SIZES and size != "medium":
        out["size"] = size
    hat = str(s.value("pet/hat", "") or "")
    if hat in PET_HATS and hat != "none":
        out["hat"] = hat
    return out


def set_pet(
    on: bool | None = None,
    kind: str | None = None,
    *,
    dock=_UNSET,
    pos=_UNSET,
    size=_UNSET,
    hat=_UNSET,
) -> None:
    """Keep the pet switch, kind, optional placement (dock="status"|"window", pos=(x, y)|None),
    and optional customization (size="small"|"medium"|"large", hat="none"|"hardhat"|"crown"|"bow"|"shades").
    Unknown values are ignored; omitted optional kwargs preserve existing saved values."""
    s = settings()
    if on is not None:
        s.setValue("pet/on", bool(on))
    if kind in PET_KINDS:
        s.setValue("pet/kind", kind)
    if dock is not _UNSET or pos is not _UNSET:
        parsed = None if pos is _UNSET or pos is None else _parse_pet_pos(pos)
        if dock == "status" or (pos is None and dock in (_UNSET, None, "status")):
            s.remove("pet/dock")
            s.remove("pet/pos")
        elif parsed is not None and dock in (_UNSET, None, "window"):
            s.setValue("pet/dock", "window")
            s.setValue("pet/pos", f"{parsed[0]},{parsed[1]}")
    if size is not _UNSET:
        if size is None or size == "medium":
            s.remove("pet/size")
        elif size in PET_SIZES:
            s.setValue("pet/size", size)
    if hat is not _UNSET:
        if hat is None or hat == "none":
            s.remove("pet/hat")
        elif hat in PET_HATS:
            s.setValue("pet/hat", hat)
    s.sync()


def set_sketchup_sdk(folder: str) -> None:
    """Where the SketchUp C SDK was unzipped ("" forgets it; skp.py reads the setting "sketchup_sdk")."""
    s = settings()
    s.setValue("sketchup_sdk", str(folder or ""))
    s.sync()


def panel_layout() -> dict:
    """The side panels as they were left: is each side open, and how wide (0: the app's default width)."""
    s = settings()

    def flag(key):
        return str(s.value(key, True)).lower() not in ("false", "0")

    def width(key):
        try:
            return max(0, int(s.value(key, 0)))
        except (TypeError, ValueError):
            return 0

    return {"left": flag("panels/left_open"), "right": flag("panels/right_open"),
            "left_width": width("panels/left_width"), "right_width": width("panels/right_width")}


def set_panel_layout(left: bool, right: bool, left_width: int, right_width: int) -> None:
    s = settings()
    s.setValue("panels/left_open", bool(left))
    s.setValue("panels/right_open", bool(right))
    s.setValue("panels/left_width", int(left_width))
    s.setValue("panels/right_width", int(right_width))
    s.sync()


EXPORT_DEFAULT = {"kinds": [".obj"], "folder": "", "zip_gdb": True, "real_coords": False}


def export_choice() -> dict:
    """What the Export window was last set to: the ticked formats, the folder, the zip and coordinates options."""
    import json

    try:
        saved = json.loads(str(settings().value("export/choice", "{}")))
    except (TypeError, ValueError):
        saved = {}
    out = dict(EXPORT_DEFAULT)
    if isinstance(saved, dict):
        if isinstance(saved.get("kinds"), list):
            out["kinds"] = [str(k) for k in saved["kinds"]]
        out["folder"] = str(saved.get("folder", out["folder"]) or "")
        out["zip_gdb"] = bool(saved.get("zip_gdb", out["zip_gdb"]))
        out["real_coords"] = bool(saved.get("real_coords", out["real_coords"]))
    return out


def set_export_choice(choice: dict) -> None:
    """Keep the Export window's choice (the file name is not kept: each design has its own)."""
    import json

    keep = {k: choice[k] for k in EXPORT_DEFAULT if k in choice}
    s = settings()
    s.setValue("export/choice", json.dumps(keep))
    s.sync()


def recent_files() -> list[str]:
    value = settings().value("recent", [])
    if isinstance(value, str):  # QSettings returns a single-item list as a plain string
        value = [value]
    return [str(v) for v in (value or [])]


def add_recent_file(path: str) -> None:
    key = os.path.normcase(str(Path(path)))
    files = [str(Path(path))] + [f for f in recent_files() if os.path.normcase(f) != key]
    s = settings()
    s.setValue("recent", files[:MAX_RECENT])
    s.sync()


LAYOUT_CHOICES = {"spacing": ("compact", "normal", "roomy"), "icons": ("small", "normal", "large")}


def ui_layout() -> dict:
    """The window's layout switches (Theme studio › Layout): mirrored left/right, card spacing and icon size."""
    s = settings()
    out = {"mirror": str(s.value("layout/mirror", False)).lower() in ("true", "1")}
    for key, choices in LAYOUT_CHOICES.items():
        value = str(s.value(f"layout/{key}", "normal"))
        out[key] = value if value in choices else "normal"
    return out


def set_ui_layout(**changes) -> None:
    """Keep some of the layout switches (mirror=, spacing=, icons=); other keys are ignored."""
    s = settings()
    for key, value in changes.items():
        if key == "mirror":
            s.setValue("layout/mirror", bool(value))
        elif key in LAYOUT_CHOICES:
            s.setValue(f"layout/{key}", str(value))
    s.sync()


ICON_PX_MIN = 12
ICON_PX_MAX = 36
ICON_PX_DEFAULT = 16
TOOLBAR_KINDS = ("rail", "tray")


def icon_px() -> int:
    """Saved custom icon pixel size (12..36), or 0 when using the layout preset (small/normal/large)."""
    raw = settings().value("ui/icon_px", None)
    if raw is None or raw == "":
        return 0
    try:
        px = int(raw)
    except (TypeError, ValueError):
        return 0
    if px <= 0:
        return 0
    return max(ICON_PX_MIN, min(ICON_PX_MAX, px))


def set_icon_px(px: int | None) -> None:
    """Save a custom icon size in pixels (clamped to 12..36), or clear it when None / <= 0."""
    s = settings()
    if px is None:
        s.remove("ui/icon_px")
    else:
        try:
            val = int(px)
        except (TypeError, ValueError):
            val = 0
        if val <= 0:
            s.remove("ui/icon_px")
        else:
            s.setValue("ui/icon_px", max(ICON_PX_MIN, min(ICON_PX_MAX, val)))
    s.sync()


def _clean_str_list(items) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    if not isinstance(items, (list, tuple)):
        return out
    for item in items:
        s = str(item or "").strip()
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out


def toolbar_config(which: str) -> dict:
    """Saved toolbar icon order and hidden keys for *which* ("rail" or "tray")."""
    import json

    if which not in TOOLBAR_KINDS:
        return {"order": [], "hidden": []}
    raw = settings().value(f"ui/toolbar/{which}", "")
    if not raw:
        return {"order": [], "hidden": []}
    try:
        data = json.loads(str(raw))
    except (TypeError, ValueError):
        data = {}
    if not isinstance(data, dict):
        return {"order": [], "hidden": []}
    return {
        "order": _clean_str_list(data.get("order", [])),
        "hidden": _clean_str_list(data.get("hidden", [])),
    }


def set_toolbar_config(which: str, order: list[str], hidden: list[str]) -> None:
    """Save custom toolbar icon order and hidden keys for *which* ("rail" or "tray")."""
    import json

    if which not in TOOLBAR_KINDS:
        return
    payload = {
        "order": _clean_str_list(order),
        "hidden": _clean_str_list(hidden),
    }
    s = settings()
    s.setValue(f"ui/toolbar/{which}", json.dumps(payload))
    s.sync()


def reset_toolbar_config(which: str | None = None) -> None:
    """Remove saved toolbar customization for *which* ("rail" / "tray"), or both when None."""
    s = settings()
    targets = TOOLBAR_KINDS if which is None else ((which,) if which in TOOLBAR_KINDS else ())
    for key in targets:
        s.remove(f"ui/toolbar/{key}")
    s.sync()
