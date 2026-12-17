"""SketchUp-style Plugin SDK & Extension Manager Engine for PostTerra SketchMapper.

Pure Python, Qt-free, 100% offline, zero AI.
Supports:
- Built-in SketchUp-equivalent extensions (registered via ``PluginManager.register_builtin``)
- User extensions as packaged ``.ptx`` / ``.zip`` archives (with ``manifest.json`` + ``plugin.py``)
  or standalone ``.py`` scripts
- Hot enable/disable with JSON persistence (``_extensions_state.json``)
- Strict zip-slip path validation and clear error reporting for SketchUp ``.rbz`` Ruby archives
- Isolated loading so a broken user plugin never crashes the application
"""
from __future__ import annotations

import ast
import importlib.util
import inspect
import itertools
import json
import logging
import math
import os
import re
import shutil
import sys
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Callable

log = logging.getLogger(__name__)

__all__ = [
    "PLUGIN_CATEGORIES",
    "STATE_FILENAME",
    "SUPPORTED_EXTENSION_SUFFIXES",
    "PluginError",
    "UnsupportedRubyExtensionError",
    "PluginMenuItem",
    "PluginCommand",
    "PluginRecord",
    "PluginAPI",
    "PluginManager",
    "default_plugins_dir",
    "create_sample_plugin",
]

PLUGIN_CATEGORIES: tuple[str, ...] = (
    "Architecture",
    "Modeling",
    "Selection",
    "Analysis",
    "Utilities",
    "General",
)
SUPPORTED_EXTENSION_SUFFIXES: tuple[str, ...] = (".ptx", ".zip", ".py")
STATE_FILENAME = "_extensions_state.json"

_LOAD_COUNTER = itertools.count(1)
_META_KEYS = {
    "PLUGIN_ID": "id",
    "PLUGIN_NAME": "name",
    "PLUGIN_VERSION": "version",
    "PLUGIN_AUTHOR": "author",
    "PLUGIN_DESCRIPTION": "description",
    "PLUGIN_CATEGORY": "category",
}


class PluginError(Exception):
    """Base error raised for plugin installation, validation, or management failures."""


class UnsupportedRubyExtensionError(PluginError):
    """Raised when a user tries to install a SketchUp ``.rbz`` (Ruby) extension."""

    def __init__(
        self,
        message: str,
        rb_files: list[str] | None = None,
        path: str = "",
    ) -> None:
        self.rb_files: list[str] = list(rb_files or [])
        self.path: str = str(path)
        super().__init__(message)


@dataclass
class PluginMenuItem:
    """A menu entry contributed by a plugin to ``Extensions``."""

    plugin_id: str
    label: str
    callback: Callable
    submenu: str | None = None
    shortcut: str | None = None
    tooltip: str = ""


@dataclass
class PluginCommand:
    """A CAD command-line command contributed by a plugin."""

    plugin_id: str
    name: str
    callback: Callable
    help_text: str = ""


@dataclass
class PluginRecord:
    """Metadata and runtime state of one registered extension (built-in or user)."""

    id: str
    name: str
    version: str = "1.0.0"
    author: str = ""
    description: str = ""
    category: str = "General"
    builtin: bool = False
    source_path: str = ""
    entry: str = ""
    enabled: bool = True
    loaded: bool = False
    error: str = ""
    menu_items: list[PluginMenuItem] = field(default_factory=list)
    commands: list[PluginCommand] = field(default_factory=list)


class _CallbackList(list):
    """Listener collection supporting list methods, Qt-like ``connect``/``disconnect``, and call."""

    def connect(self, callback: Callable) -> None:
        if callable(callback) and callback not in self:
            self.append(callback)

    def disconnect(self, callback: Callable) -> None:
        if callback in self:
            self.remove(callback)

    def __call__(self, callback: Callable) -> Callable:
        self.connect(callback)
        return callback


def default_plugins_dir() -> Path:
    """Return the default per-user plugins directory (created lazily when written to)."""
    base = os.environ.get("LOCALAPPDATA") or str(Path.home())
    return Path(base) / "PostTerra SketchMapper" / "plugins"


def _slugify(text: str, fallback: str = "plugin") -> str:
    slug = re.sub(r"[^a-z0-9_-]+", "-", str(text or "").strip().lower()).strip("-_")
    return slug or fallback


def _safe_mod_ident(text: str) -> str:
    ident = re.sub(r"[^A-Za-z0-9_]+", "_", str(text or "plugin")).strip("_")
    if not ident or ident[0].isdigit():
        ident = f"p_{ident}"
    return ident


def _command_ident(text: str, fallback: str = "CUSTOMTOOL") -> str:
    ident = re.sub(r"[^A-Za-z0-9]+", "", str(text or "")).upper()
    if not ident or ident[0].isdigit():
        ident = f"CMD{ident}" if ident else fallback
    return ident


def _extract_py_metadata(source: str, fallback_stem: str) -> tuple[dict[str, str], str | None]:
    """Safely extract ``PLUGIN_*`` string constants and docstring via AST without executing code."""
    meta: dict[str, str] = {
        "id": _slugify(fallback_stem),
        "name": fallback_stem.replace("_", " ").replace("-", " ").strip().title() or fallback_stem,
        "version": "1.0.0",
        "author": "",
        "description": "",
        "category": "General",
    }
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return meta, f"SyntaxError: {exc}"

    doc = ast.get_docstring(tree)
    if doc:
        meta["description"] = doc.strip().splitlines()[0].strip()

    for node in tree.body:
        target_name: str | None = None
        value_node: ast.AST | None = None
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            target_name = node.targets[0].id
            value_node = node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            target_name = node.target.id
            value_node = node.value

        if target_name in _META_KEYS and value_node is not None:
            if isinstance(value_node, ast.Constant) and isinstance(value_node.value, str):
                val = value_node.value.strip()
                if val:
                    meta[_META_KEYS[target_name]] = val

    meta["id"] = _slugify(meta["id"], fallback=_slugify(fallback_stem))
    return meta, None


def _validate_relative_entry(entry: str) -> str:
    """Validate a manifest entry path is relative and cannot escape the plugin directory."""
    raw = str(entry or "plugin.py").strip().replace("\\", "/")
    if not raw or "\x00" in raw:
        raise PluginError("Invalid plugin entry path in manifest.json.")
    if raw.startswith("/") or re.match(r"^[A-Za-z]:", raw):
        raise PluginError(f"Plugin entry must be a relative path, got: {entry!r}")
    parts = [p for p in raw.split("/") if p and p != "."]
    if not parts or any(p == ".." for p in parts):
        raise PluginError(f"Unsafe plugin entry path: {entry!r}")
    return "/".join(parts)


def _validate_zip_member(info: zipfile.ZipInfo) -> list[str]:
    """Validate one ZIP entry against zip-slip traversal, absolute paths, and symlinks."""
    raw = info.filename
    if not raw or "\x00" in raw:
        raise PluginError("Archive contains an invalid empty or null member path.")
    # Reject POSIX symbolic links inside archives.
    unix_mode = (info.external_attr >> 16) & 0o170000
    if unix_mode == 0o120000:
        raise PluginError(f"Archive contains unsupported symbolic link: {raw}")

    if raw.startswith("/") or raw.startswith("\\") or re.match(r"^[A-Za-z]:", raw):
        raise PluginError(f"Unsafe absolute path in extension archive: {raw!r}")
    if PurePosixPath(raw).is_absolute() or PureWindowsPath(raw).is_absolute():
        raise PluginError(f"Unsafe absolute path in extension archive: {raw!r}")

    norm = raw.replace("\\", "/")
    parts = [p for p in norm.split("/") if p and p != "."]
    if any(p == ".." for p in parts):
        raise PluginError(f"Unsafe path traversal ('..') in extension archive: {raw!r}")
    return parts


def _build_ruby_error(src: Path, rb_files: list[str]) -> UnsupportedRubyExtensionError:
    sample_list = ", ".join(rb_files[:6])
    if len(rb_files) > 6:
        sample_list += f", ... (+{len(rb_files) - 6} more)"
    found_line = f" Detected Ruby files: {sample_list}." if rb_files else ""
    msg = (
        f"'{src.name}' is a SketchUp Ruby extension (.rbz), which cannot run directly in "
        f"PostTerra SketchMapper.{found_line}\n\n"
        "PostTerra SketchMapper uses native Python extensions (.ptx, .zip, or .py) instead of Ruby.\n"
        "Many popular SketchUp extensions are already built in under Extensions: "
        "Check and Fix Solids, Round Corners, Pipe & Copy Along Path, Curtain Wall & Lattice, "
        "Building Parts, Tidy the Model, Selection Helpers, Material Area & Volume Calculator, "
        "Push Faces Together, Quick Changes, and Kitchen & Interior Designer.\n"
        "You can also create custom Python tools via Extensions -> Developer -> Create Sample Plugin "
        "or run scripts directly in the Python Console."
    )
    return UnsupportedRubyExtensionError(msg, rb_files=rb_files, path=str(src))


def _invoke_command_callback(callback: Callable, arg: str = "") -> Any:
    """Call a plugin command callback with ``arg`` if it accepts one, else with no arguments."""
    try:
        sig = inspect.signature(callback)
    except (TypeError, ValueError):
        return callback(arg) if arg else callback()

    positional = [
        p for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
    if has_varargs or len(positional) >= 1:
        return callback(arg)
    return callback()


def _is_within(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


class PluginAPI:
    """Scoped SDK handle passed to each plugin's ``register(api)`` and ``unregister(api)``."""

    def __init__(self, manager: PluginManager, plugin_id: str, host_window: Any = None) -> None:
        self.manager = manager
        self.plugin_id = str(plugin_id)
        self._host_window = host_window

    # ------------------------------------------------------------------ host accessors
    @property
    def window(self) -> Any:
        return self._host_window if self._host_window is not None else self.manager.host_window

    @property
    def project(self) -> Any:
        win = self.window
        return getattr(win, "project", None) if win is not None else None

    # ------------------------------------------------------------------ registration
    def add_menu_item(
        self,
        label: str,
        callback: Callable,
        *,
        submenu: str | None = None,
        shortcut: str | None = None,
        tooltip: str = "",
    ) -> PluginMenuItem:
        clean_label = str(label or "").strip()
        if not clean_label:
            raise PluginError("Menu item label must not be empty.")
        if not callable(callback):
            raise PluginError(f"Menu item '{clean_label}' callback must be callable.")
        clean_sub = str(submenu).strip() if submenu is not None and str(submenu).strip() else None
        item = PluginMenuItem(
            plugin_id=self.plugin_id,
            label=clean_label,
            callback=callback,
            submenu=clean_sub,
            shortcut=str(shortcut).strip() if shortcut else None,
            tooltip=str(tooltip or ""),
        )
        self.manager._register_menu_item(self.plugin_id, item)
        return item

    def add_command(
        self,
        name: str,
        callback: Callable,
        help_text: str = "",
    ) -> PluginCommand:
        clean_name = str(name or "").strip().upper()
        if not clean_name:
            raise PluginError("Command name must not be empty.")
        if not callable(callback):
            raise PluginError(f"Command '{clean_name}' callback must be callable.")
        cmd = PluginCommand(
            plugin_id=self.plugin_id,
            name=clean_name,
            callback=callback,
            help_text=str(help_text or ""),
        )
        self.manager._register_command(self.plugin_id, cmd)
        return cmd

    # ------------------------------------------------------------------ scene convenience API
    def buildings(self) -> list:
        prj = self.project
        if prj is None:
            return []
        return list(getattr(prj, "buildings", ()) or ())

    def models(self) -> list:
        prj = self.project
        if prj is None:
            return []
        return list(getattr(prj, "models", ()) or ())

    def selected_buildings(self) -> list:
        win = self.window
        if win is None:
            return []
        all_blds = self.buildings()
        if callable(getattr(win, "_selected_building_ids", None)):
            ids = {int(i) for i in (win._selected_building_ids() or ())}
            return [b for b in all_blds if getattr(b, "id", None) in ids]
        if hasattr(win, "selected_building_ids"):
            raw_ids = win.selected_building_ids
            raw_ids = raw_ids() if callable(raw_ids) else raw_ids
            ids = {int(i) for i in (raw_ids or ())}
            return [b for b in all_blds if getattr(b, "id", None) in ids]
        if hasattr(win, "selected_buildings"):
            raw = win.selected_buildings
            raw = raw() if callable(raw) else raw
            items = list(raw or ())
            if items and all(isinstance(x, int) for x in items):
                ids = set(items)
                return [b for b in all_blds if getattr(b, "id", None) in ids]
            return items
        return []

    def selected_models(self) -> list:
        win = self.window
        if win is None:
            return []
        all_mods = self.models()
        if hasattr(win, "selected_models"):
            raw = win.selected_models
            raw = raw() if callable(raw) else raw
            items = list(raw or ())
            if items and all(isinstance(x, int) for x in items):
                ids = set(items)
                return [m for m in all_mods if getattr(m, "id", None) in ids]
            return items
        if hasattr(win, "selected_model_ids"):
            raw_ids = win.selected_model_ids
            raw_ids = raw_ids() if callable(raw_ids) else raw_ids
            ids = {int(i) for i in (raw_ids or ())}
            return [m for m in all_mods if getattr(m, "id", None) in ids]
        return []

    def add_building(self, coords_2d, height: float = 6.0, name: str | None = None):
        prj = self.project
        if prj is None:
            raise PluginError("No active project.")
        if hasattr(coords_2d, "exterior") and hasattr(coords_2d, "area"):
            poly = coords_2d
        else:
            from shapely.geometry import Polygon

            poly = Polygon([(float(p[0]), float(p[1])) for p in coords_2d])
        bld = prj.add_building(poly, float(height))
        if name is not None and bld is not None:
            try:
                bld.name = str(name)
            except Exception:
                pass
        return bld

    def add_model(self, parts, name: str | None = None):
        prj = self.project
        if prj is None:
            raise PluginError("No active project.")
        model_name = str(name or "Plugin Model")
        if callable(getattr(prj, "add_model", None)):
            return prj.add_model(parts, name=model_name)
        if callable(getattr(prj, "_add_geo_model", None)):
            if callable(getattr(prj, "checkpoint", None)):
                prj.checkpoint()
            return prj._add_geo_model(model_name, list(parts), f"plugin:{self.plugin_id}")
        raise PluginError("Active project does not support adding 3D models.")

    def add_guide(self, p0, p1):
        prj = self.project
        if prj is None:
            raise PluginError("No active project.")
        if not callable(getattr(prj, "add_guide", None)):
            raise PluginError("Active project does not support guide lines.")
        a = [float(v) for v in p0]
        b = [float(v) for v in p1]
        if len(a) < 2 or len(b) < 2:
            raise PluginError("Guide points must have at least 2 coordinates (x, y).")
        if len(a) >= 3 or len(b) >= 3:
            a3 = [a[0], a[1], a[2] if len(a) >= 3 else 0.0]
            b3 = [b[0], b[1], b[2] if len(b) >= 3 else a3[2]]
            d3 = [b3[i] - a3[i] for i in range(3)]
            n3 = math.sqrt(sum(c * c for c in d3))
            u3 = [c / n3 for c in d3] if n3 > 1e-12 else [1.0, 0.0, 0.0]
            return prj.add_guide(a3, u3)
        dx, dy = b[0] - a[0], b[1] - a[1]
        n2 = math.hypot(dx, dy)
        u2 = [dx / n2, dy / n2] if n2 > 1e-12 else [1.0, 0.0]
        z = float(prj.ground_z((a[0], a[1]))) if callable(getattr(prj, "ground_z", None)) else 0.0
        return prj.add_guide(a[:2], u2, z)

    def add_guide_point(self, pt):
        prj = self.project
        if prj is None:
            raise PluginError("No active project.")
        if not callable(getattr(prj, "add_guide_point", None)):
            raise PluginError("Active project does not support guide points.")
        coords = [float(v) for v in pt]
        if len(coords) == 2:
            z = float(prj.ground_z((coords[0], coords[1]))) if callable(getattr(prj, "ground_z", None)) else 0.0
            coords.append(z)
        elif len(coords) < 2:
            raise PluginError("Guide point must have at least 2 coordinates (x, y).")
        return prj.add_guide_point(coords[:3])

    def checkpoint(self) -> None:
        prj = self.project
        if prj is not None and callable(getattr(prj, "checkpoint", None)):
            prj.checkpoint()

    def refresh(self) -> None:
        win = self.window
        if win is None:
            return
        if callable(getattr(win, "_after_model_change", None)):
            win._after_model_change()
        elif callable(getattr(win, "refresh", None)):
            win.refresh()
        elif callable(getattr(win, "render_model", None)):
            win.render_model()

    def notify(self, message: str, ms: int = 5000) -> None:
        win = self.window
        if win is None:
            return
        text = str(message)
        if callable(getattr(win, "notify", None)):
            win.notify(text, int(ms))
            return
        if callable(getattr(win, "statusBar", None)):
            sb = win.statusBar()
            if sb is not None and callable(getattr(sb, "showMessage", None)):
                sb.showMessage(text, int(ms))


def create_sample_plugin(
    name: str = "My Custom Tool",
    plugins_dir: Path | str | None = None,
) -> Path:
    """Generate a clean, commented starter plugin folder (``manifest.json`` + ``plugin.py``)."""
    root = Path(plugins_dir) if plugins_dir is not None else default_plugins_dir()
    root.mkdir(parents=True, exist_ok=True)

    clean_name = str(name or "My Custom Tool").strip() or "My Custom Tool"
    base_id = _slugify(clean_name, fallback="my-custom-tool")
    plugin_id = base_id
    suffix = 2
    while (root / plugin_id).exists():
        plugin_id = f"{base_id}-{suffix}"
        suffix += 1

    cmd_name = _command_ident(plugin_id, fallback="CUSTOMTOOL")
    plugin_dir = root / plugin_id
    plugin_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "id": plugin_id,
        "name": clean_name,
        "version": "1.0.0",
        "author": "User",
        "description": f"Custom PostTerra SketchMapper extension: {clean_name}.",
        "category": "General",
        "entry": "plugin.py",
    }
    (plugin_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    plugin_code = f'''"""{clean_name} — starter PostTerra SketchMapper Python extension."""
from __future__ import annotations

PLUGIN_ID = {plugin_id!r}
PLUGIN_NAME = {clean_name!r}
PLUGIN_VERSION = "1.0.0"
PLUGIN_AUTHOR = "User"
PLUGIN_DESCRIPTION = {manifest["description"]!r}
PLUGIN_CATEGORY = "General"


def _run_tool(api, arg: str = "") -> str:
    """Example action: report scene counts and optionally add a guide point."""
    buildings = api.buildings()
    models = api.models()
    selected = api.selected_buildings()
    extra = f" (arg: {{arg}})" if arg else ""
    msg = (
        f"{clean_name}: {{len(buildings)}} building(s), "
        f"{{len(models)}} model(s), {{len(selected)}} selected{{extra}}."
    )
    api.notify(msg)
    return msg


def register(api) -> None:
    """Called when the extension is enabled or loaded."""
    api.add_menu_item(
        "Run {clean_name}",
        lambda: _run_tool(api),
        submenu={clean_name!r},
        tooltip="Run the {clean_name} sample action.",
    )
    api.add_command(
        {cmd_name!r},
        lambda arg="": _run_tool(api, arg),
        help_text="Run {clean_name} (sample plugin command).",
    )


def unregister(api) -> None:
    """Optional cleanup hook called when the extension is disabled or uninstalled."""
    return None
'''
    (plugin_dir / "plugin.py").write_text(plugin_code, encoding="utf-8")
    return plugin_dir


class PluginManager:
    """Discovers, installs, loads, enables/disables, and uninstalls SketchMapper extensions."""

    def __init__(
        self,
        plugins_dir: Path | str | None = None,
        host_window: Any = None,
    ) -> None:
        self.plugins_dir: Path = Path(plugins_dir) if plugins_dir is not None else default_plugins_dir()
        self.host_window: Any = host_window
        self.on_changed: _CallbackList = _CallbackList()

        self._records: dict[str, PluginRecord] = {}
        self._builtin_hooks: dict[str, tuple[Callable, Callable | None]] = {}
        self._modules: dict[str, Any] = {}
        self._apis: dict[str, PluginAPI] = {}
        self._state: dict[str, bool] = self._load_state()

    # ------------------------------------------------------------------ state persistence
    @property
    def state_path(self) -> Path:
        return self.plugins_dir / STATE_FILENAME

    def ensure_plugins_dir(self) -> Path:
        self.plugins_dir.mkdir(parents=True, exist_ok=True)
        return self.plugins_dir

    def _load_state(self) -> dict[str, bool]:
        path = self.state_path
        if not path.is_file():
            return {}
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            log.warning("Could not read plugin state %s: %s", path, exc)
            return {}
        enabled_map = raw.get("enabled", {}) if isinstance(raw, dict) else {}
        if not isinstance(enabled_map, dict):
            return {}
        return {str(k): bool(v) for k, v in enabled_map.items()}

    def _save_state(self) -> None:
        self.ensure_plugins_dir()
        payload = {"enabled": {k: bool(v) for k, v in sorted(self._state.items())}}
        tmp = self.state_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        tmp.replace(self.state_path)

    # ------------------------------------------------------------------ listeners
    def add_change_listener(self, callback: Callable) -> None:
        self.on_changed.connect(callback)

    def remove_change_listener(self, callback: Callable) -> None:
        self.on_changed.disconnect(callback)

    def _notify_changed(self) -> None:
        for cb in list(self.on_changed):
            try:
                cb()
            except Exception:
                log.exception("PluginManager on_changed listener failed")

    # ------------------------------------------------------------------ internal item registry
    def _register_menu_item(self, plugin_id: str, item: PluginMenuItem) -> None:
        rec = self._records.get(plugin_id)
        if rec is None:
            raise PluginError(f"Unknown plugin '{plugin_id}'.")
        rec.menu_items.append(item)

    def _register_command(self, plugin_id: str, cmd: PluginCommand) -> None:
        rec = self._records.get(plugin_id)
        if rec is None:
            raise PluginError(f"Unknown plugin '{plugin_id}'.")
        # Replace if same command name already registered by this plugin.
        rec.commands = [c for c in rec.commands if c.name != cmd.name]
        rec.commands.append(cmd)

    # ------------------------------------------------------------------ query API
    def records(self) -> list[PluginRecord]:
        """Return all registered extensions (built-ins first, then user plugins)."""
        builtins = [r for r in self._records.values() if r.builtin]
        users = sorted(
            (r for r in self._records.values() if not r.builtin),
            key=lambda r: (r.name.lower(), r.id),
        )
        return builtins + users

    def get(self, plugin_id: str) -> PluginRecord | None:
        return self._records.get(plugin_id)

    def all_menu_items(self) -> list[PluginMenuItem]:
        items: list[PluginMenuItem] = []
        for rec in self.records():
            if rec.enabled and rec.loaded:
                items.extend(rec.menu_items)
        return items

    def all_commands(self) -> dict[str, PluginCommand]:
        cmds: dict[str, PluginCommand] = {}
        for rec in self.records():
            if rec.enabled and rec.loaded:
                for cmd in rec.commands:
                    cmds[cmd.name] = cmd
        return cmds

    def run_command(self, name: str, arg: str = "") -> bool:
        raw = str(name or "").strip()
        if not raw:
            return False
        cmds = self.all_commands()
        key = raw.upper()
        effective_arg = str(arg or "")
        if key not in cmds and not effective_arg:
            parts = raw.split(None, 1)
            if len(parts) == 2 and parts[0].upper() in cmds:
                key = parts[0].upper()
                effective_arg = parts[1].strip()
        cmd = cmds.get(key)
        if cmd is None:
            return False
        _invoke_command_callback(cmd.callback, effective_arg)
        return True

    # ------------------------------------------------------------------ built-in registration
    def register_builtin(
        self,
        plugin_id: str,
        name: str,
        version: str,
        author: str,
        description: str,
        category: str,
        register_fn: Callable,
        unregister_fn: Callable | None = None,
    ) -> PluginRecord:
        pid = str(plugin_id).strip()
        if not pid:
            raise PluginError("Built-in plugin_id must not be empty.")
        if not callable(register_fn):
            raise PluginError(f"Built-in '{pid}' register_fn must be callable.")
        enabled = bool(self._state.get(pid, True))
        prev = self._records.get(pid)
        if prev is not None and prev.loaded:
            self._unload_record(prev)
        rec = PluginRecord(
            id=pid,
            name=str(name),
            version=str(version or "1.0.0"),
            author=str(author or ""),
            description=str(description or ""),
            category=str(category or "General"),
            builtin=True,
            source_path="",
            entry="",
            enabled=enabled,
            loaded=False,
            error="",
        )
        self._records[pid] = rec
        self._builtin_hooks[pid] = (register_fn, unregister_fn)
        return rec

    # ------------------------------------------------------------------ discovery
    def _inspect_dir_plugin(self, folder: Path) -> PluginRecord:
        manifest_path = folder / "manifest.json"
        fallback_id = _slugify(folder.name)
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError("manifest.json must contain a JSON object.")
        except Exception as exc:
            return PluginRecord(
                id=fallback_id,
                name=folder.name,
                version="0.0.0",
                author="",
                description="",
                category="General",
                builtin=False,
                source_path=str(folder),
                entry="plugin.py",
                enabled=bool(self._state.get(fallback_id, True)),
                loaded=False,
                error=f"Invalid manifest.json: {exc}",
            )

        pid = _slugify(str(data.get("id") or folder.name), fallback=fallback_id)
        name = str(data.get("name") or folder.name).strip() or folder.name
        version = str(data.get("version") or "1.0.0").strip()
        author = str(data.get("author") or "").strip()
        description = str(data.get("description") or "").strip()
        category = str(data.get("category") or "General").strip() or "General"
        raw_entry = str(data.get("entry") or "plugin.py").strip() or "plugin.py"

        error = ""
        try:
            entry = _validate_relative_entry(raw_entry)
        except PluginError as exc:
            entry = raw_entry
            error = str(exc)

        return PluginRecord(
            id=pid,
            name=name,
            version=version,
            author=author,
            description=description,
            category=category,
            builtin=False,
            source_path=str(folder),
            entry=entry,
            enabled=bool(self._state.get(pid, True)),
            loaded=False,
            error=error,
        )

    def _inspect_py_plugin(self, py_file: Path) -> PluginRecord:
        try:
            source = py_file.read_text(encoding="utf-8")
            meta, parse_err = _extract_py_metadata(source, py_file.stem)
        except Exception as exc:
            meta = {
                "id": _slugify(py_file.stem),
                "name": py_file.stem,
                "version": "1.0.0",
                "author": "",
                "description": "",
                "category": "General",
            }
            parse_err = str(exc)

        pid = meta["id"]
        return PluginRecord(
            id=pid,
            name=meta["name"],
            version=meta["version"],
            author=meta["author"],
            description=meta["description"],
            category=meta["category"],
            builtin=False,
            source_path=str(py_file),
            entry=py_file.name,
            enabled=bool(self._state.get(pid, True)),
            loaded=False,
            error=parse_err or "",
        )

    def discover_user_plugins(self) -> list[PluginRecord]:
        """Scan ``self.plugins_dir`` for manifest folders and standalone ``*.py`` plugins."""
        found: list[PluginRecord] = []
        if not self.plugins_dir.is_dir():
            # Remove any previously discovered user records if folder disappeared.
            stale = [pid for pid, r in self._records.items() if not r.builtin]
            for pid in stale:
                self._unload_record(self._records[pid])
                del self._records[pid]
            return found

        seen_ids: set[str] = set()
        entries = sorted(self.plugins_dir.iterdir(), key=lambda p: p.name.lower())

        # 1. Subdirectories with manifest.json
        for child in entries:
            if child.name.startswith(("_", ".")):
                continue
            if child.is_dir() and (child / "manifest.json").is_file():
                rec = self._inspect_dir_plugin(child)
                self._merge_discovered(rec, seen_ids, found)

        # 2. Standalone *.py files (skipping _*.py)
        for child in entries:
            if child.name.startswith(("_", ".")):
                continue
            if child.is_file() and child.suffix.lower() == ".py":
                rec = self._inspect_py_plugin(child)
                self._merge_discovered(rec, seen_ids, found)

        # Drop stale user records no longer on disk.
        stale = [pid for pid, r in self._records.items() if not r.builtin and pid not in seen_ids]
        for pid in stale:
            self._unload_record(self._records[pid])
            del self._records[pid]

        return found

    def _merge_discovered(
        self,
        rec: PluginRecord,
        seen_ids: set[str],
        found: list[PluginRecord],
    ) -> None:
        existing = self._records.get(rec.id)
        if existing is not None and existing.builtin:
            log.warning("Skipping user plugin %s: ID '%s' conflicts with a built-in extension.", rec.source_path, rec.id)
            return
        if rec.id in seen_ids:
            log.warning("Duplicate user plugin ID '%s' at %s; skipping.", rec.id, rec.source_path)
            return
        seen_ids.add(rec.id)
        if existing is not None and existing.loaded and existing.source_path == rec.source_path:
            # Keep live loaded record intact during discovery.
            existing.enabled = bool(self._state.get(existing.id, existing.enabled))
            found.append(existing)
        else:
            self._records[rec.id] = rec
            found.append(rec)

    # ------------------------------------------------------------------ loading / unloading
    def _load_record(self, rec: PluginRecord) -> None:
        if rec.loaded:
            return
        rec.menu_items.clear()
        rec.commands.clear()
        rec.error = ""

        api = PluginAPI(self, rec.id, host_window=self.host_window)
        self._apis[rec.id] = api

        if rec.builtin:
            hooks = self._builtin_hooks.get(rec.id)
            if hooks is None:
                rec.error = f"No registration hook found for built-in '{rec.id}'."
                self._apis.pop(rec.id, None)
                return
            reg_fn, _ = hooks
            try:
                reg_fn(api)
                rec.loaded = True
            except Exception as exc:
                rec.menu_items.clear()
                rec.commands.clear()
                rec.loaded = False
                rec.error = f"{type(exc).__name__}: {exc}"
                self._apis.pop(rec.id, None)
            return

        # User plugin isolated import & register(api)
        src = Path(rec.source_path)
        added_sys_path: str | None = None
        mod_name = f"_ptsm_plugin_{_safe_mod_ident(rec.id)}_{next(_LOAD_COUNTER)}"
        try:
            if src.is_file():
                entry_path = src.resolve()
            elif src.is_dir():
                rel_entry = _validate_relative_entry(rec.entry or "plugin.py")
                entry_path = (src / rel_entry).resolve()
                if not _is_within(entry_path, src):
                    raise PluginError(f"Plugin entry escapes plugin directory: {rec.entry!r}")
                plugin_dir_str = str(src.resolve())
                if plugin_dir_str not in sys.path:
                    sys.path.append(plugin_dir_str)
                    added_sys_path = plugin_dir_str
            else:
                raise PluginError(f"Plugin source path does not exist: {rec.source_path}")

            if not entry_path.is_file():
                raise PluginError(f"Plugin entry file not found: {entry_path.name}")

            spec = importlib.util.spec_from_file_location(mod_name, str(entry_path))
            if spec is None or spec.loader is None:
                raise PluginError(f"Could not create module spec for {entry_path.name}")
            mod = importlib.util.module_from_spec(spec)
            sys.modules[mod_name] = mod
            spec.loader.exec_module(mod)

            # Refresh optional metadata attributes for standalone .py plugins.
            if src.is_file():
                for attr, field_name in _META_KEYS.items():
                    if field_name == "id":
                        continue
                    val = getattr(mod, attr, None)
                    if isinstance(val, str) and val.strip():
                        setattr(rec, field_name, val.strip())

            register_fn = getattr(mod, "register", None)
            if not callable(register_fn):
                raise PluginError(f"Plugin '{rec.id}' does not define a callable register(api) function.")

            register_fn(api)
            self._modules[rec.id] = mod
            rec.loaded = True
            rec.error = ""
        except Exception as exc:
            sys.modules.pop(mod_name, None)
            self._modules.pop(rec.id, None)
            self._apis.pop(rec.id, None)
            rec.menu_items.clear()
            rec.commands.clear()
            rec.loaded = False
            rec.error = f"{type(exc).__name__}: {exc}"
        finally:
            if added_sys_path is not None:
                try:
                    sys.path.remove(added_sys_path)
                except ValueError:
                    pass

    def _unload_record(self, rec: PluginRecord) -> None:
        api = self._apis.pop(rec.id, None) or PluginAPI(self, rec.id, host_window=self.host_window)
        if rec.loaded:
            if rec.builtin:
                _, unreg_fn = self._builtin_hooks.get(rec.id, (None, None))
                if callable(unreg_fn):
                    try:
                        unreg_fn(api)
                    except Exception:
                        log.exception("Built-in plugin '%s' unregister() raised", rec.id)
            else:
                mod = self._modules.pop(rec.id, None)
                if mod is not None:
                    unreg_fn = getattr(mod, "unregister", None)
                    if callable(unreg_fn):
                        try:
                            unreg_fn(api)
                        except Exception:
                            log.exception("User plugin '%s' unregister() raised", rec.id)
                    mod_name = getattr(mod, "__name__", None)
                    if mod_name:
                        sys.modules.pop(mod_name, None)
        else:
            mod = self._modules.pop(rec.id, None)
            if mod is not None:
                mod_name = getattr(mod, "__name__", None)
                if mod_name:
                    sys.modules.pop(mod_name, None)

        rec.menu_items.clear()
        rec.commands.clear()
        rec.loaded = False

    # ------------------------------------------------------------------ lifecycle operations
    def load_all(self) -> list[PluginRecord]:
        """Discover user plugins and load all enabled built-in and user extensions."""
        self.discover_user_plugins()
        for rec in list(self._records.values()):
            if rec.enabled and not rec.loaded:
                self._load_record(rec)
            elif not rec.enabled and rec.loaded:
                self._unload_record(rec)
        self._notify_changed()
        return self.records()

    def reload_all(self) -> list[PluginRecord]:
        """Unload all extensions, re-scan disk and state, and load all enabled extensions."""
        for rec in list(self._records.values()):
            self._unload_record(rec)
        self._state = self._load_state()
        for pid in [k for k, r in self._records.items() if not r.builtin]:
            del self._records[pid]
        for pid, rec in self._records.items():
            rec.enabled = bool(self._state.get(pid, True))
            rec.error = ""
        self.discover_user_plugins()
        for rec in list(self._records.values()):
            if rec.enabled:
                self._load_record(rec)
        self._notify_changed()
        return self.records()

    def set_enabled(self, plugin_id: str, enabled: bool) -> PluginRecord:
        """Hot-enable or hot-disable an extension immediately and persist state."""
        rec = self._records.get(plugin_id)
        if rec is None:
            raise PluginError(f"Unknown extension: {plugin_id!r}")
        flag = bool(enabled)
        rec.enabled = flag
        self._state[plugin_id] = flag
        if flag:
            self._load_record(rec)
        else:
            self._unload_record(rec)
            rec.error = ""
        self._save_state()
        self._notify_changed()
        return rec

    # ------------------------------------------------------------------ install / uninstall / sample
    def install_extension(self, path: str | Path) -> PluginRecord:
        """Install a ``.ptx``, ``.zip``, or ``.py`` extension, enable it, and load immediately.

        Raises ``UnsupportedRubyExtensionError`` with helpful guidance for SketchUp ``.rbz`` files.
        """
        src = Path(path)
        if not src.is_file():
            raise PluginError(f"Extension file not found: {src}")

        ext = src.suffix.lower()
        if ext == ".rbz":
            rb_files: list[str] = []
            if zipfile.is_zipfile(src):
                try:
                    with zipfile.ZipFile(src, "r") as zf:
                        rb_files = sorted(
                            info.filename for info in zf.infolist()
                            if not info.is_dir() and info.filename.lower().endswith(".rb")
                        )
                except zipfile.BadZipFile:
                    rb_files = []
            raise _build_ruby_error(src, rb_files)

        if ext == ".py":
            return self._install_py_file(src)

        if ext in (".ptx", ".zip"):
            return self._install_archive(src)

        raise PluginError(
            f"Unsupported extension format '{ext or '(none)'}'. "
            "Supported formats are .ptx, .zip, and .py."
        )

    def _install_py_file(self, src: Path) -> PluginRecord:
        stem = src.stem.lstrip("_.")
        if not stem:
            raise PluginError(f"Invalid Python plugin filename: {src.name!r}")

        # Pre-inspect metadata to check for built-in ID collisions before writing.
        preview = self._inspect_py_plugin(src)
        existing = self._records.get(preview.id)
        if existing is not None and existing.builtin:
            raise PluginError(f"Cannot install plugin '{preview.id}': ID conflicts with a built-in extension.")

        self.ensure_plugins_dir()
        dest = self.plugins_dir / f"{stem}.py"

        if existing is not None:
            self._unload_record(existing)

        if src.resolve() != dest.resolve():
            shutil.copy2(src, dest)

        rec = self._inspect_py_plugin(dest)
        rec.enabled = True
        self._records[rec.id] = rec
        self._state[rec.id] = True
        self._save_state()
        self._load_record(rec)
        self._notify_changed()
        return rec

    def _install_archive(self, src: Path) -> PluginRecord:
        if not zipfile.is_zipfile(src):
            raise PluginError(f"'{src.name}' is not a valid ZIP/.ptx archive.")

        with zipfile.ZipFile(src, "r") as zf:
            infos = zf.infolist()
            # 1. Validate EVERY archive member before touching disk.
            validated: list[tuple[zipfile.ZipInfo, list[str]]] = []
            for info in infos:
                parts = _validate_zip_member(info)
                if not parts or parts[0] == "__MACOSX":
                    continue
                validated.append((info, parts))

            file_entries = [(info, parts) for info, parts in validated if not info.is_dir()]
            if not file_entries:
                raise PluginError(f"Extension archive '{src.name}' is empty.")

            # Friendly Ruby detection if someone renamed a SketchUp .rbz to .zip.
            rb_files = sorted(info.filename for info, _ in file_entries if info.filename.lower().endswith(".rb"))
            has_py_or_manifest = any(
                parts[-1].lower() == "manifest.json" or parts[-1].lower().endswith(".py")
                for _, parts in file_entries
            )
            if rb_files and not has_py_or_manifest:
                raise _build_ruby_error(src, rb_files)

            # 2. Detect root vs single top-level directory layout.
            strip_top = False
            top_names = {parts[0] for _, parts in file_entries}
            has_root_manifest = any(parts == ["manifest.json"] for _, parts in file_entries)
            if not has_root_manifest and len(top_names) == 1:
                only_top = next(iter(top_names))
                if any(len(parts) > 1 for _, parts in file_entries):
                    if (
                        any(parts == [only_top, "manifest.json"] for _, parts in file_entries)
                        or any(len(parts) == 2 and parts[1].lower().endswith(".py") for _, parts in file_entries)
                    ):
                        strip_top = True

            rel_entries: list[tuple[zipfile.ZipInfo, list[str]]] = []
            for info, parts in file_entries:
                rel = parts[1:] if strip_top else parts
                if rel:
                    rel_entries.append((info, rel))

            manifest_entry = next((info for info, rel in rel_entries if rel == ["manifest.json"]), None)
            synthesized_manifest: dict[str, Any] | None = None

            if manifest_entry is not None:
                try:
                    manifest_data = json.loads(zf.read(manifest_entry).decode("utf-8"))
                    if not isinstance(manifest_data, dict):
                        raise ValueError("manifest.json must be a JSON object.")
                except Exception as exc:
                    raise PluginError(f"Invalid manifest.json in '{src.name}': {exc}") from exc
                entry_rel = _validate_relative_entry(str(manifest_data.get("entry") or "plugin.py"))
                plugin_id = _slugify(
                    str(manifest_data.get("id") or manifest_data.get("name") or src.stem),
                    fallback=_slugify(src.stem),
                )
            else:
                # Synthesize manifest.json from a standalone .py inside the ZIP.
                top_py = [
                    (info, rel) for info, rel in rel_entries
                    if len(rel) == 1 and rel[0].lower().endswith(".py") and not rel[0].startswith("_")
                ]
                if not top_py:
                    top_py = [
                        (info, rel) for info, rel in rel_entries
                        if rel[-1].lower().endswith(".py") and not rel[-1].startswith("_")
                    ]
                if not top_py:
                    raise PluginError(
                        f"Archive '{src.name}' does not contain a manifest.json or Python (.py) plugin."
                    )
                chosen_info, chosen_rel = next(
                    ((i, r) for i, r in top_py if r[-1].lower() == "plugin.py"),
                    top_py[0],
                )
                entry_rel = "/".join(chosen_rel)
                py_text = zf.read(chosen_info).decode("utf-8", errors="replace")
                meta, _ = _extract_py_metadata(py_text, Path(chosen_rel[-1]).stem)
                plugin_id = _slugify(meta["id"] or src.stem, fallback=_slugify(src.stem))
                synthesized_manifest = {
                    "id": plugin_id,
                    "name": meta["name"],
                    "version": meta["version"],
                    "author": meta["author"],
                    "description": meta["description"],
                    "category": meta["category"],
                    "entry": entry_rel,
                }

            existing = self._records.get(plugin_id)
            if existing is not None and existing.builtin:
                raise PluginError(
                    f"Cannot install extension '{plugin_id}': ID conflicts with a built-in extension."
                )

            self.ensure_plugins_dir()
            stage_dir = Path(tempfile.mkdtemp(prefix="_install_", dir=str(self.plugins_dir)))
            try:
                for info, rel in rel_entries:
                    out_path = (stage_dir / Path(*rel)).resolve()
                    if not _is_within(out_path, stage_dir):
                        raise PluginError(f"Unsafe path in extension archive: {info.filename!r}")
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    with zf.open(info, "r") as src_fp, out_path.open("wb") as dst_fp:
                        shutil.copyfileobj(src_fp, dst_fp)

                if synthesized_manifest is not None:
                    (stage_dir / "manifest.json").write_text(
                        json.dumps(synthesized_manifest, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8",
                    )

                entry_full = (stage_dir / entry_rel).resolve()
                if not _is_within(entry_full, stage_dir) or not entry_full.is_file():
                    raise PluginError(f"Entry file '{entry_rel}' not found inside '{src.name}'.")

                target_dir = (self.plugins_dir / plugin_id).resolve()
                if not _is_within(target_dir, self.plugins_dir):
                    raise PluginError(f"Invalid target plugin ID: {plugin_id!r}")

                if existing is not None:
                    self._unload_record(existing)
                if target_dir.exists():
                    shutil.rmtree(target_dir)
                stage_dir.replace(target_dir)
            except Exception:
                shutil.rmtree(stage_dir, ignore_errors=True)
                raise

        rec = self._inspect_dir_plugin(target_dir)
        rec.enabled = True
        self._records[rec.id] = rec
        self._state[rec.id] = True
        self._save_state()
        self._load_record(rec)
        self._notify_changed()
        return rec

    def uninstall_extension(self, plugin_id: str) -> bool:
        """Disable, unload, and delete a user extension from disk and state."""
        rec = self._records.get(plugin_id)
        if rec is None:
            return False
        if rec.builtin:
            raise PluginError(
                f"Cannot uninstall built-in extension '{rec.name}'. Disable it instead."
            )

        self._unload_record(rec)
        if rec.source_path:
            target = Path(rec.source_path)
            if target.exists():
                if not _is_within(target, self.plugins_dir):
                    raise PluginError(f"Refusing to delete path outside plugins directory: {target}")
                if target.is_dir():
                    shutil.rmtree(target)
                else:
                    target.unlink()

        self._records.pop(plugin_id, None)
        self._state.pop(plugin_id, None)
        if self.plugins_dir.is_dir():
            self._save_state()
        self._notify_changed()
        return True

    def create_sample_plugin(
        self,
        name: str = "My Custom Tool",
        plugins_dir: Path | str | None = None,
    ) -> Path:
        """Create a starter plugin folder inside ``plugins_dir`` (default ``self.plugins_dir``)."""
        target_root = Path(plugins_dir) if plugins_dir is not None else self.plugins_dir
        return create_sample_plugin(name=name, plugins_dir=target_root)
