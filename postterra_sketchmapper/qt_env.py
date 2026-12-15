"""Sanitize Qt platform environment variables before QApplication starts.

Prevents the Windows startup crash ("This application failed to start because no Qt platform
plugin could be initialized") caused by:
  * trailing/leading whitespace or stray quotes in ``QT_QPA_PLATFORM`` (for example from
    ``set QT_QPA_PLATFORM=offscreen && ...`` in Windows ``cmd.exe``);
  * invalid or non-native platform names (e.g. ``xcb`` leaking from WSL/Linux configs);
  * missing, stale, or conflicting ``QT_QPA_PLATFORM_PLUGIN_PATH`` / ``QT_PLUGIN_PATH``
    (e.g. from OpenCV, conda, PyQt5, or another Qt installation on the machine).

Uses only the Python standard library so it can run safely before PySide6 loads and inside the
stdlib-only launcher.
"""
from __future__ import annotations

import importlib.util
import os
import sys
from collections.abc import MutableMapping
from pathlib import Path

KNOWN_PLATFORMS: frozenset[str] = frozenset({
    "android",
    "bsdfb",
    "cocoa",
    "direct2d",
    "eglfs",
    "haiku",
    "ios",
    "linuxfb",
    "minimal",
    "minimalegl",
    "offscreen",
    "openwfd",
    "qnx",
    "vkkhrdisplay",
    "vnc",
    "wasm",
    "wayland",
    "wayland-egl",
    "windows",
    "xcb",
})

# Path components that indicate a different Qt distribution whose platform DLLs can conflict with PySide6.
_CONFLICTING_QT_PARTS: frozenset[str] = frozenset({
    "cv2",
    "pyqt5",
    "pyqt6",
    "pyside2",
    "qt5",
})


def _clean_token(value: str) -> str:
    """Strip surrounding whitespace and accidental outer single/double quotes."""
    cleaned = value.strip()
    while len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in ("'", '"'):
        cleaned = cleaned[1:-1].strip()
    return cleaned.strip("\"'").strip()


def _same_dir(a: str | Path, b: str | Path) -> bool:
    try:
        return os.path.normcase(os.path.abspath(str(a))) == os.path.normcase(os.path.abspath(str(b)))
    except OSError:
        return False


def _is_conflicting_qt_path(path: Path) -> bool:
    return any(part.lower() in _CONFLICTING_QT_PARTS for part in path.parts)


def _platform_name_from_file(filename: str) -> str | None:
    lower = filename.lower()
    if os.name == "nt":
        if lower.startswith("q") and lower.endswith(".dll") and len(lower) > 5:
            return lower[1:-4]
        return None
    if sys.platform == "darwin":
        if lower.startswith("libq") and lower.endswith(".dylib") and len(lower) > 10:
            return lower[4:-6]
        return None
    if lower.startswith("libq") and lower.endswith(".so") and len(lower) > 7:
        return lower[4:-3]
    return None


def discover_platforms(platforms_dir: str | Path) -> set[str]:
    """Return Qt QPA platform plugin names found in *platforms_dir* (e.g. ``{'windows', 'offscreen'}``)."""
    p = Path(platforms_dir)
    try:
        if not p.is_dir():
            return set()
        found: set[str] = set()
        for entry in p.iterdir():
            if entry.is_file():
                name = _platform_name_from_file(entry.name)
                if name:
                    found.add(name)
        return found
    except OSError:
        return set()


def has_platform_plugins(platforms_dir: str | Path) -> bool:
    """True when *platforms_dir* exists and contains at least one Qt platform plugin library."""
    return bool(discover_platforms(platforms_dir))


def find_pyside6_plugins() -> tuple[Path, Path] | None:
    """Locate installed PySide6's ``(plugins_dir, platforms_dir)`` without importing PySide6."""
    try:
        spec = importlib.util.find_spec("PySide6")
    except (ImportError, ValueError, AttributeError):
        return None
    if spec is None:
        return None
    roots: list[Path] = []
    if spec.submodule_search_locations:
        roots.extend(Path(loc) for loc in spec.submodule_search_locations)
    if spec.origin:
        parent = Path(spec.origin).parent
        if parent not in roots:
            roots.append(parent)
    for root in roots:
        for plugins_dir in (root / "plugins", root / "Qt" / "plugins", root / "Qt6" / "plugins"):
            platforms_dir = plugins_dir / "platforms"
            if has_platform_plugins(platforms_dir):
                return plugins_dir, platforms_dir
    return None


def sanitize_platform_value(
    raw: str,
    *,
    available_platforms: set[str] | frozenset[str] | None = None,
) -> str | None:
    """Clean whitespace/quotes from a ``QT_QPA_PLATFORM`` value and drop invalid platform names.

    Preserves Qt's ``platform:option`` and semicolon-separated fallback syntax. Returns ``None``
    when no valid platform remains.
    """
    allowed = available_platforms if available_platforms else KNOWN_PLATFORMS
    valid: list[str] = []
    for raw_part in raw.split(";"):
        part = _clean_token(raw_part)
        if not part:
            continue
        name, sep, opts = part.partition(":")
        name = _clean_token(name).lower()
        if not name or name not in allowed:
            continue
        opts = opts.strip()
        entry = f"{name}:{opts}" if (sep and opts) else name
        if entry not in valid:
            valid.append(entry)
    return ";".join(valid) if valid else None


def configure_qt_env(
    env: MutableMapping[str, str] | None = None,
    *,
    default_platform: str | None = None,
) -> MutableMapping[str, str]:
    """Sanitize ``QT_QPA_PLATFORM`` and ensure PySide6's platform plugins are discoverable.

    Mutates *env* in place (defaulting to ``os.environ``) and returns it.
    """
    target: MutableMapping[str, str] = os.environ if env is None else env
    pyside = find_pyside6_plugins()

    def _is_valid_qpa_dir(path_str: str) -> bool:
        if not path_str:
            return False
        p = Path(path_str)
        if pyside is not None and not _same_dir(p, pyside[1]) and _is_conflicting_qt_path(p):
            return False
        return has_platform_plugins(p)

    # 1. QT_QPA_PLATFORM_PLUGIN_PATH (single directory containing qwindows.dll / qoffscreen.dll / etc.)
    raw_qpa_path = target.get("QT_QPA_PLATFORM_PLUGIN_PATH")
    clean_qpa_path = _clean_token(raw_qpa_path) if raw_qpa_path is not None else ""
    active_platforms_dir: Path | None = None

    if _is_valid_qpa_dir(clean_qpa_path):
        target["QT_QPA_PLATFORM_PLUGIN_PATH"] = clean_qpa_path
        active_platforms_dir = Path(clean_qpa_path)
    elif pyside is not None:
        target["QT_QPA_PLATFORM_PLUGIN_PATH"] = str(pyside[1])
        active_platforms_dir = pyside[1]
    elif raw_qpa_path is not None:
        if clean_qpa_path:
            target["QT_QPA_PLATFORM_PLUGIN_PATH"] = clean_qpa_path
        else:
            target.pop("QT_QPA_PLATFORM_PLUGIN_PATH", None)

    # 2. QT_PLUGIN_PATH (os.pathsep-separated directories whose 'platforms' subdir holds platform plugins)
    raw_plugin_path = target.get("QT_PLUGIN_PATH")
    entries = [_clean_token(e) for e in raw_plugin_path.split(os.pathsep)] if raw_plugin_path is not None else []
    entries = [e for e in entries if e]

    valid_plugin_entries = [e for e in entries if _is_valid_qpa_dir(str(Path(e) / "platforms"))]
    if pyside is not None:
        pyside_plugins_str = str(pyside[0])
        if valid_plugin_entries:
            cleaned_entries = [
                e for e in entries
                if not (_is_conflicting_qt_path(Path(e)) and not _same_dir(e, pyside_plugins_str))
            ]
            target["QT_PLUGIN_PATH"] = os.pathsep.join(cleaned_entries)
        else:
            kept = [
                e for e in entries
                if Path(e).is_dir()
                and not _is_conflicting_qt_path(Path(e))
                and not _same_dir(e, pyside_plugins_str)
            ]
            target["QT_PLUGIN_PATH"] = os.pathsep.join([pyside_plugins_str, *kept])
    elif raw_plugin_path is not None:
        if entries:
            target["QT_PLUGIN_PATH"] = os.pathsep.join(entries)
        else:
            target.pop("QT_PLUGIN_PATH", None)

    # 3. QT_QPA_PLATFORM (strip whitespace/quotes, validate against available plugins, drop if empty/invalid)
    available = discover_platforms(active_platforms_dir) if active_platforms_dir is not None else set()
    cleaned_default: str | None = None
    if default_platform is not None:
        cleaned_default = (
            sanitize_platform_value(default_platform, available_platforms=available or None)
            or _clean_token(default_platform)
            or None
        )

    if "QT_QPA_PLATFORM" in target:
        cleaned = sanitize_platform_value(target["QT_QPA_PLATFORM"], available_platforms=available or None)
        if cleaned:
            target["QT_QPA_PLATFORM"] = cleaned
        elif cleaned_default:
            target["QT_QPA_PLATFORM"] = cleaned_default
        else:
            target.pop("QT_QPA_PLATFORM", None)
    elif cleaned_default:
        target["QT_QPA_PLATFORM"] = cleaned_default

    return target


APP_USER_MODEL_ID = "PostTerra.SketchMapper"


def set_windows_app_id(app_id: str = APP_USER_MODEL_ID) -> bool:
    """Register the Windows AppUserModelID before QApplication or any window is created.

    Without this call before the first window/QApplication, Windows groups Python-launched
    windows under python.exe / pythonw.exe and displays the Python icon on the taskbar.
    """
    if sys.platform != "win32":
        return False
    try:
        import ctypes
        shell32 = ctypes.windll.shell32
        shell32.SetCurrentProcessExplicitAppUserModelID.argtypes = [ctypes.c_wchar_p]
        shell32.SetCurrentProcessExplicitAppUserModelID.restype = ctypes.c_long
        return shell32.SetCurrentProcessExplicitAppUserModelID(app_id) == 0
    except (AttributeError, OSError):
        return False
