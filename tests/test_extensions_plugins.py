"""Comprehensive QA tests for the SketchUp-style Plugin SDK, Built-in Extensions Pack,
Extension Manager UI, Python Console, and MainWindow integration.

Covers:
1. Plugin SDK & Manager (``postterra_sketchmapper/plugins.py``):
   - Standalone ``.py`` plugin installation, auto-loading, menu & command execution
   - Packaged ``.ptx`` (ZIP with ``manifest.json`` + ``plugin.py``) and ``.zip`` installation
   - Zip-slip security rejection (``../evil.py`` and absolute paths) with ``PluginError``
   - SketchUp ``.rbz`` rejection with ``UnsupportedRubyExtensionError`` + detected ``.rb`` files
   - Isolated error handling for syntax & runtime errors without crashing ``load_all()``
   - Hot enable/disable toggling menus, commands, unregister hook, and persisting across reloads
   - ``uninstall_extension()`` for user plugins and refusal for built-in extensions
   - ``create_sample_plugin()`` scaffolding, reload, and execution
2. Built-in SketchUp-Equivalent Extension Pack (``postterra_sketchmapper/builtin_plugins.py``):
   - ``Building Parts``: ``array_grid_selection`` (+ Undo), ``divide_building_edges``,
     ``build_wall_louvres_mesh`` (vertical & horizontal), ``drop_selection_to_ground``
   - ``Tidy the Model``: ``run_cleanup3`` (tiny building removal, collinear simplification, unused tag/component purge)
   - ``Selection Helpers``: ``invert_selection`` (buildings & models, respecting hidden items)
   - ``Material Area & Volume Calculator``: ``compute_material_takeoff`` & ``format_takeoff_csv``
3. Extension Manager UI, Python Console & ``MainWindow`` integration (offscreen Qt):
   - All 8 built-ins loaded in ``win.plugin_manager`` and populated in ``win.extensions_menu``
   - Live enable/disable checkbox toggling in ``ExtensionManagerDialog`` dynamically updates ``win.extensions_menu``
   - ``PythonConsoleDialog.run_code(...)`` stdout capture, error capture, and live project mutation
   - End-to-end CAD command execution via ``win.run_command(...)`` (``CLEANUP3``, ``INVERTSEL``, and user plugin command)
"""
from __future__ import annotations

import csv
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PySide6 import QtWidgets
from shapely.geometry import Polygon

from postterra_sketchmapper.builtin_plugins import (
    array_grid_selection,
    build_wall_louvres_mesh,
    compute_material_takeoff,
    divide_building_edges,
    drop_selection_to_ground,
    format_takeoff_csv,
    invert_selection,
    register_builtin_plugins,
    run_cleanup3,
)
from postterra_sketchmapper.groups import ComponentDef
from postterra_sketchmapper.loaders import MeshPart
from postterra_sketchmapper.plugins import (
    PluginError,
    PluginManager,
    UnsupportedRubyExtensionError,
    create_sample_plugin,
)
from postterra_sketchmapper.project import Project


EXPECTED_BUILTIN_IDS = [
    "solid-inspector",
    "round-corner",
    "pipe-and-path",
    "curtain-lattice",
    "bits-1001",
    "cleanup3",
    "selection-toys",
    "material-takeoff",
    "joint-push-pull",
    "jhs-powerbar",
    "kitchen-interior",
]


# =========================================================================== helpers


def _make_unit_box_part(z0: float = 0.0, size: float = 2.0, name: str = "Box") -> MeshPart:
    s = float(size)
    z1 = float(z0) + s
    verts = np.array(
        [
            [0.0, 0.0, z0],
            [s, 0.0, z0],
            [s, s, z0],
            [0.0, s, z0],
            [0.0, 0.0, z1],
            [s, 0.0, z1],
            [s, s, z1],
            [0.0, s, z1],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 3, 2],
            [0, 2, 1],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [3, 7, 6],
            [3, 6, 2],
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
        ],
        dtype=np.int64,
    )
    return MeshPart(vertices=verts, faces=faces, color=(180, 180, 180), name=name)


def _rect_poly(x0: float, y0: float, w: float, d: float) -> Polygon:
    return Polygon([(x0, y0), (x0 + w, y0), (x0 + w, y0 + d), (x0, y0 + d)])


def _menu_action_texts(menu: QtWidgets.QMenu) -> list[str]:
    return [a.text() for a in menu.actions() if not a.isSeparator()]


def _menu_submenus(menu: QtWidgets.QMenu) -> dict[str, QtWidgets.QMenu]:
    out: dict[str, QtWidgets.QMenu] = {}
    for a in menu.actions():
        sub = a.menu()
        if sub is not None:
            out[sub.title()] = sub
    return out


# =========================================================================== 1. Plugin SDK & Manager


def test_install_standalone_py_plugin_and_execute(tmp_path: Path):
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    plugins_dir = tmp_path / "plugins"

    src_py = src_dir / "greet_tool.py"
    src_py.write_text(
        '''"""Greeting plugin for QA."""
PLUGIN_ID = "greet-tool"
PLUGIN_NAME = "Greet Tool"
PLUGIN_VERSION = "1.2.3"
PLUGIN_AUTHOR = "QA Suite"
PLUGIN_DESCRIPTION = "Adds a greeting menu action and CAD command."
PLUGIN_CATEGORY = "Utilities"


def register(api):
    def _greet(arg=""):
        msg = f"Hello {arg or 'SketchMapper'}!"
        api.notify(msg)
        if api.window is not None:
            api.window.calls.append(msg)

    api.add_menu_item("Say Hello", lambda: _greet("Menu"), submenu="Greet Tools", tooltip="Greet user")
    api.add_command("GREET", _greet, help_text="Print greeting")
''',
        encoding="utf-8",
    )

    class _MockWin:
        def __init__(self):
            self.calls: list[str] = []
            self.notified: list[str] = []

        def notify(self, msg: str, ms: int = 5000):
            self.notified.append(msg)

    win = _MockWin()
    mgr = PluginManager(plugins_dir=plugins_dir, host_window=win)
    rec = mgr.install_extension(src_py)

    assert rec.id == "greet-tool"
    assert rec.name == "Greet Tool"
    assert rec.version == "1.2.3"
    assert rec.author == "QA Suite"
    assert rec.category == "Utilities"
    assert rec.builtin is False
    assert rec.enabled is True
    assert rec.loaded is True
    assert rec.error == ""
    assert (plugins_dir / "greet_tool.py").is_file()

    # Menu item & command registered and execute cleanly
    menu_items = mgr.all_menu_items()
    assert len(menu_items) == 1
    assert menu_items[0].submenu == "Greet Tools"
    assert menu_items[0].label == "Say Hello"
    menu_items[0].callback()
    assert win.calls[-1] == "Hello Menu!"

    assert "GREET" in mgr.all_commands()
    assert mgr.run_command("GREET", "World") is True
    assert win.calls[-1] == "Hello World!"
    assert "Hello World!" in win.notified


def test_install_packaged_ptx_and_zip_plugins(tmp_path: Path):
    src_dir = tmp_path / "packages"
    src_dir.mkdir()
    plugins_dir = tmp_path / "plugins"

    # 1. Packaged .ptx archive with root manifest.json + plugin.py
    ptx_path = src_dir / "roof_helper.ptx"
    with zipfile.ZipFile(ptx_path, "w") as zf:
        zf.writestr(
            "manifest.json",
            json.dumps(
                {
                    "id": "roof-helper",
                    "name": "Roof Helper",
                    "version": "2.0.0",
                    "author": "PTX Author",
                    "description": "PTX packaged plugin",
                    "category": "Architecture",
                    "entry": "plugin.py",
                }
            ),
        )
        zf.writestr(
            "plugin.py",
            """
def register(api):
    api.add_menu_item("Run Roof Helper", lambda: api.window.events.append("ptx-menu"), submenu="Roof Helper")
    api.add_command("ROOFHELP", lambda arg="": api.window.events.append(f"ptx-cmd:{arg}"), help_text="Roof help")
""",
        )

    # 2. Packaged .zip archive with single top-level folder containing manifest.json + custom entry
    zip_path = src_dir / "site_notes.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr(
            "site_notes_pkg/manifest.json",
            json.dumps(
                {
                    "id": "site-notes",
                    "name": "Site Notes",
                    "version": "0.9.0",
                    "author": "ZIP Author",
                    "description": "ZIP packaged plugin",
                    "category": "General",
                    "entry": "main.py",
                }
            ),
        )
        zf.writestr(
            "site_notes_pkg/main.py",
            """
def register(api):
    api.add_menu_item("Add Note", lambda: api.window.events.append("zip-menu"), submenu="Site Notes")
    api.add_command("SITENOTE", lambda arg="": api.window.events.append(f"zip-cmd:{arg}"), help_text="Site note")
""",
        )

    class _MockWin:
        def __init__(self):
            self.events: list[str] = []

    win = _MockWin()
    mgr = PluginManager(plugins_dir=plugins_dir, host_window=win)

    rec_ptx = mgr.install_extension(ptx_path)
    assert rec_ptx.id == "roof-helper"
    assert rec_ptx.loaded is True and rec_ptx.error == ""
    assert (plugins_dir / "roof-helper" / "manifest.json").is_file()
    assert (plugins_dir / "roof-helper" / "plugin.py").is_file()

    rec_zip = mgr.install_extension(zip_path)
    assert rec_zip.id == "site-notes"
    assert rec_zip.loaded is True and rec_zip.error == ""
    assert (plugins_dir / "site-notes" / "manifest.json").is_file()
    assert (plugins_dir / "site-notes" / "main.py").is_file()

    # Execute menus and commands from both archives
    by_label = {m.label: m for m in mgr.all_menu_items()}
    assert "Run Roof Helper" in by_label
    assert "Add Note" in by_label
    by_label["Run Roof Helper"].callback()
    by_label["Add Note"].callback()

    assert mgr.run_command("ROOFHELP", "gable") is True
    assert mgr.run_command("SITENOTE", "north") is True
    assert win.events == ["ptx-menu", "zip-menu", "ptx-cmd:gable", "zip-cmd:north"]


def test_security_zip_slip_rejected(tmp_path: Path):
    plugins_dir = tmp_path / "plugins"
    evil_ptx = tmp_path / "evil_traversal.ptx"
    with zipfile.ZipFile(evil_ptx, "w") as zf:
        zf.writestr("../evil.py", "print('pwned')\n")
        zf.writestr("plugin.py", "def register(api): pass\n")

    abs_zip = tmp_path / "evil_abs.zip"
    with zipfile.ZipFile(abs_zip, "w") as zf:
        zf.writestr("/etc/evil.py", "print('pwned')\n")

    mgr = PluginManager(plugins_dir=plugins_dir)
    with pytest.raises(PluginError, match=r"traversal|\.\.|Unsafe"):
        mgr.install_extension(evil_ptx)
    assert not (tmp_path / "evil.py").exists()

    with pytest.raises(PluginError, match=r"absolute|Unsafe"):
        mgr.install_extension(abs_zip)


def test_sketchup_rbz_raises_unsupported_ruby_error(tmp_path: Path):
    plugins_dir = tmp_path / "plugins"
    rbz_path = tmp_path / "fredo_roundcorner.rbz"
    with zipfile.ZipFile(rbz_path, "w") as zf:
        zf.writestr("fredo6_roundcorner.rb", "module Fredo6; end\n")
        zf.writestr("fredo6_roundcorner/loader.rb", "puts 'hello'\n")

    mgr = PluginManager(plugins_dir=plugins_dir)
    with pytest.raises(UnsupportedRubyExtensionError) as exc_info:
        mgr.install_extension(rbz_path)

    err = exc_info.value
    assert "fredo6_roundcorner.rb" in err.rb_files
    assert "fredo6_roundcorner/loader.rb" in err.rb_files
    msg = str(err)
    assert "fredo6_roundcorner.rb" in msg
    assert "Ruby" in msg
    assert "Python" in msg
    assert ".ptx" in msg


def test_error_isolation_for_broken_user_plugins(tmp_path: Path):
    plugins_dir = tmp_path / "plugins"
    plugins_dir.mkdir()

    # 1. Syntax error plugin
    (plugins_dir / "bad_syntax.py").write_text(
        "def register(api):\n    if True print('oops')\n",
        encoding="utf-8",
    )
    # 2. Runtime error inside register(api)
    (plugins_dir / "bad_runtime.py").write_text(
        'PLUGIN_ID = "bad-runtime"\n'
        "def register(api):\n"
        "    raise RuntimeError('boom inside register')\n",
        encoding="utf-8",
    )
    # 3. Healthy plugin alongside broken ones
    (plugins_dir / "healthy_tool.py").write_text(
        'PLUGIN_ID = "healthy-tool"\n'
        "def register(api):\n"
        "    api.add_command('HEALTHY', lambda arg='': None, help_text='ok')\n",
        encoding="utf-8",
    )

    mgr = PluginManager(plugins_dir=plugins_dir)
    records = mgr.load_all()
    assert len(records) == 3

    bad_syn = mgr.get("bad_syntax")
    bad_run = mgr.get("bad-runtime")
    good = mgr.get("healthy-tool")
    assert bad_syn is not None and bad_syn.loaded is False and "SyntaxError" in bad_syn.error
    assert bad_run is not None and bad_run.loaded is False and "boom inside register" in bad_run.error
    assert good is not None and good.loaded is True and good.error == ""
    assert "HEALTHY" in mgr.all_commands()


def test_hot_enable_disable_toggles_live_and_persists_across_reload(tmp_path: Path):
    plugins_dir = tmp_path / "plugins"
    plugins_dir.mkdir()

    unreg_log: list[str] = []
    change_events: list[int] = []

    (plugins_dir / "toggle_me.py").write_text(
        'PLUGIN_ID = "toggle-me"\n'
        'PLUGIN_NAME = "Toggle Me"\n'
        "def register(api):\n"
        "    api.add_menu_item('Toggle Action', lambda: None, submenu='Toggle Sub')\n"
        "    api.add_command('TOGGLECMD', lambda arg='': None, help_text='toggle')\n"
        "def unregister(api):\n"
        "    if api.window is not None:\n"
        "        api.window.unreg_log.append(api.plugin_id)\n",
        encoding="utf-8",
    )

    class _Win:
        def __init__(self):
            self.unreg_log = unreg_log

    mgr = PluginManager(plugins_dir=plugins_dir, host_window=_Win())
    mgr.register_builtin(
        "builtin-demo",
        "Builtin Demo",
        "1.0.0",
        "QA",
        "Demo built-in",
        "Utilities",
        lambda api: (
            api.add_menu_item("Demo Item", lambda: None, submenu="Demo"),
            api.add_command("DEMOCMD", lambda arg="": None),
        ),
    )
    mgr.on_changed.connect(lambda: change_events.append(1))
    mgr.load_all()

    assert "TOGGLECMD" in mgr.all_commands()
    assert "DEMOCMD" in mgr.all_commands()
    assert any(m.label == "Toggle Action" for m in mgr.all_menu_items())

    # Disable user plugin live
    rec = mgr.set_enabled("toggle-me", False)
    assert rec.enabled is False and rec.loaded is False
    assert unreg_log == ["toggle-me"]
    assert "TOGGLECMD" not in mgr.all_commands()
    assert not any(m.label == "Toggle Action" for m in mgr.all_menu_items())
    assert len(change_events) >= 2

    # Disable built-in live too
    mgr.set_enabled("builtin-demo", False)
    assert "DEMOCMD" not in mgr.all_commands()

    # Fresh PluginManager against the same plugins_dir must preserve disabled state
    mgr2 = PluginManager(plugins_dir=plugins_dir, host_window=_Win())
    mgr2.register_builtin(
        "builtin-demo",
        "Builtin Demo",
        "1.0.0",
        "QA",
        "Demo built-in",
        "Utilities",
        lambda api: (
            api.add_menu_item("Demo Item", lambda: None, submenu="Demo"),
            api.add_command("DEMOCMD", lambda arg="": None),
        ),
    )
    mgr2.load_all()
    assert mgr2.get("toggle-me").enabled is False
    assert mgr2.get("toggle-me").loaded is False
    assert mgr2.get("builtin-demo").enabled is False
    assert mgr2.get("builtin-demo").loaded is False
    assert "TOGGLECMD" not in mgr2.all_commands()
    assert "DEMOCMD" not in mgr2.all_commands()

    # Re-enable user plugin live
    mgr2.set_enabled("toggle-me", True)
    assert mgr2.get("toggle-me").loaded is True
    assert "TOGGLECMD" in mgr2.all_commands()
    assert any(m.label == "Toggle Action" for m in mgr2.all_menu_items())


def test_uninstall_user_plugin_and_refuse_builtin(tmp_path: Path):
    plugins_dir = tmp_path / "plugins"
    src_py = tmp_path / "temp_plugin.py"
    src_py.write_text(
        'PLUGIN_ID = "temp-plugin"\n'
        "def register(api):\n"
        "    api.add_command('TEMPTOOL', lambda arg='': None)\n",
        encoding="utf-8",
    )

    mgr = PluginManager(plugins_dir=plugins_dir)
    register_builtin_plugins(mgr)
    mgr.load_all()

    rec = mgr.install_extension(src_py)
    installed_file = Path(rec.source_path)
    assert installed_file.is_file()
    assert "TEMPTOOL" in mgr.all_commands()

    # Refuses built-in uninstall
    with pytest.raises(PluginError, match="built-in"):
        mgr.uninstall_extension("cleanup3")
    assert mgr.get("cleanup3") is not None

    # Uninstalls user plugin cleanly
    assert mgr.uninstall_extension("temp-plugin") is True
    assert mgr.get("temp-plugin") is None
    assert "TEMPTOOL" not in mgr.all_commands()
    assert not installed_file.exists()

    # Uninstalling unknown ID returns False
    assert mgr.uninstall_extension("does-not-exist") is False


def test_create_sample_plugin_loads_and_runs_cleanly(tmp_path: Path):
    plugins_dir = tmp_path / "plugins"
    created = create_sample_plugin("Roof Inspector Sample", plugins_dir=plugins_dir)
    assert (created / "manifest.json").is_file()
    assert (created / "plugin.py").is_file()

    class _MockWin:
        def __init__(self):
            self.project = Project()
            self.messages: list[str] = []

        def notify(self, msg: str, ms: int = 5000):
            self.messages.append(msg)

    win = _MockWin()
    win.project.add_building(_rect_poly(0, 0, 5, 5), 4.0)

    mgr = PluginManager(plugins_dir=plugins_dir, host_window=win)
    mgr.load_all()

    rec = mgr.get("roof-inspector-sample")
    assert rec is not None
    assert rec.loaded is True
    assert rec.error == ""
    assert len(rec.menu_items) == 1
    assert len(rec.commands) == 1

    # Run via menu item and CAD command
    rec.menu_items[0].callback()
    assert any("1 building(s)" in m for m in win.messages)

    cmd_name = rec.commands[0].name
    assert mgr.run_command(cmd_name, "test-arg") is True
    assert any("test-arg" in m for m in win.messages)


# =========================================================================== 2. Built-in SketchUp-Equivalent Pack


def test_parts_array_grid_selection_and_undo():
    prj = Project()
    b0 = prj.add_building(_rect_poly(0, 0, 4, 3), 5.0)
    assert len(prj.buildings) == 1

    new_bids, new_mids = array_grid_selection(prj, [b0.id], [], rows=2, cols=3, dx=10.0, dy=8.0)
    assert len(new_bids) == 5
    assert new_mids == []
    assert len(prj.buildings) == 6

    # Verify exact centroids for all 6 grid positions (rows=2 in Y, cols=3 in X)
    c0 = b0.polygon.centroid
    actual_offsets = sorted(
        (round(b.polygon.centroid.x - c0.x, 4), round(b.polygon.centroid.y - c0.y, 4))
        for b in prj.buildings
    )
    expected_offsets = sorted(
        (round(col * 10.0, 4), round(row * 8.0, 4))
        for row in range(2)
        for col in range(3)
    )
    assert actual_offsets == expected_offsets

    # Single Undo restores original 1 building
    assert prj.undo() is True
    assert len(prj.buildings) == 1
    assert prj.buildings[0].id == b0.id


def test_parts_divide_building_edges():
    prj = Project()
    b0 = prj.add_building(_rect_poly(0, 0, 12, 8), 6.0, base_z=2.0)
    assert len(prj.guide_points) == 0

    added = divide_building_edges(prj, [b0.id], segments=4)
    # 4 exterior edges * (4 - 1) interior divisions * 2 elevations (base_z=2, top=8) = 24
    assert added == 24
    assert len(prj.guide_points) == 24

    pts = np.vstack(prj.guide_points)
    # Check exact division points along the bottom edge y=0 (x = 3, 6, 9 at z=2 and z=8)
    for x_exp in (3.0, 6.0, 9.0):
        for z_exp in (2.0, 8.0):
            dists = np.linalg.norm(pts - np.array([x_exp, 0.0, z_exp]), axis=1)
            assert float(dists.min()) < 1e-6

    # Undo removes all 24 guide points cleanly in one step
    assert prj.undo() is True
    assert len(prj.guide_points) == 0


def test_parts_build_wall_louvres_mesh():
    prj = Project()
    b0 = prj.add_building(_rect_poly(0, 0, 10, 8), 5.0, base_z=1.0)

    for orientation in ("vertical", "horizontal"):
        parts = build_wall_louvres_mesh(
            b0,
            wall_index=0,
            count=8,
            depth=0.30,
            thickness=0.05,
            orientation=orientation,
        )
        assert len(parts) == 1
        part = parts[0]
        assert isinstance(part, MeshPart)
        # 8 rectangular prism fins -> 8*8=64 vertices, 8*12=96 triangles
        assert part.vertices.shape == (64, 3)
        assert part.faces.shape == (96, 3)
        assert np.all(np.isfinite(part.vertices))
        assert int(part.faces.min()) == 0
        assert int(part.faces.max()) == 63

        # Elevation stays within [base_z, base_z + height]
        assert float(part.vertices[:, 2].min()) >= b0.base_z - 1e-6
        assert float(part.vertices[:, 2].max()) <= b0.base_z + b0.height + 1e-6
        # Projects outward from the wall (at least depth=0.30 thick along normal)
        bbox_span = part.vertices.max(axis=0) - part.vertices.min(axis=0)
        assert float(bbox_span[0]) > 0.2 or float(bbox_span[1]) > 0.2


def test_parts_drop_selection_to_ground():
    prj = Project()
    # Ground-level reference building at base_z=0.0 so Project.ground_z() is 0.0 (no point cloud loaded)
    _ground_ref = prj.add_building(_rect_poly(-30, -30, 5, 5), 4.0, base_z=0.0)
    b0 = prj.add_building(_rect_poly(0, 0, 6, 4), 5.0, base_z=12.5)
    m0 = prj._add_geo_model("FloatingBox", [_make_unit_box_part(z0=8.25, size=2.0)], "test:box")

    expected_b_gz = float(prj.ground_z((3.0, 2.0)))
    expected_m_gz = float(prj.ground_z((1.0, 1.0)))
    assert abs(expected_b_gz - 0.0) < 1e-6
    assert abs(expected_m_gz - 0.0) < 1e-6
    assert abs(b0.base_z - 12.5) < 1e-6
    assert abs(float(m0.bounds()[0][2]) - 8.25) < 1e-6

    moved = drop_selection_to_ground(prj, [b0.id], [m0.id])
    assert moved == 2

    b_after = prj.building(b0.id)
    m_after = prj.model(m0.id)
    assert abs(float(b_after.base_z) - expected_b_gz) < 1e-6
    assert abs(float(m_after.bounds()[0][2]) - expected_m_gz) < 1e-6

    # Single Undo restores both elevated positions
    assert prj.undo() is True
    assert abs(float(prj.building(b0.id).base_z) - 12.5) < 1e-6
    assert abs(float(prj.model(m0.id).bounds()[0][2]) - 8.25) < 1e-6


def test_cleanup3_removes_tiny_simplifies_collinear_and_purges_unused():
    prj = Project()
    # 1. Tiny degenerate building (area = 0.01 m² < 0.05 m²)
    tiny = prj.add_building(_rect_poly(0, 0, 0.1, 0.1), 3.0)
    # 2. Normal 10x8 building with redundant collinear midpoint vertices (8 exterior vertices -> 4)
    collinear_poly = Polygon(
        [
            (10.0, 0.0),
            (15.0, 0.0),
            (20.0, 0.0),
            (20.0, 4.0),
            (20.0, 8.0),
            (15.0, 8.0),
            (10.0, 8.0),
            (10.0, 4.0),
        ]
    )
    normal = prj.add_building(collinear_poly, 6.0)
    assert len(normal.polygon.exterior.coords) - 1 == 8

    # 3. Unused tag and unused component definition
    prj.add_layer("UnusedTagQA")
    prj.definitions.append(ComponentDef(name="UnusedBenchQA"))

    rep = run_cleanup3(prj, purge_unused=True, simplify_tol=0.01, remove_tiny_area=0.05)
    assert rep["removed_tiny"] == 1
    assert rep["simplified_buildings"] == 1
    assert rep["purged_tags"] >= 1
    assert rep["purged_components"] == 1

    assert prj.building(tiny.id) is None
    cleaned = prj.building(normal.id)
    assert cleaned is not None
    assert len(cleaned.polygon.exterior.coords) - 1 == 4
    assert abs(float(cleaned.polygon.area) - 80.0) < 1e-6
    assert all(lay.name != "UnusedTagQA" for lay in prj.layers)
    assert all(d.name != "UnusedBenchQA" for d in prj.definitions)

    # Single atomic undo restores tiny building, collinear vertices, tag, and component
    assert prj.undo() is True
    assert prj.building(tiny.id) is not None
    assert len(prj.building(normal.id).polygon.exterior.coords) - 1 == 8
    assert any(lay.name == "UnusedTagQA" for lay in prj.layers)
    assert any(d.name == "UnusedBenchQA" for d in prj.definitions)


def test_selection_toys_invert_selection():
    prj = Project()
    b1 = prj.add_building(_rect_poly(0, 0, 5, 5), 4.0)
    b2 = prj.add_building(_rect_poly(10, 0, 5, 5), 4.0)
    b3 = prj.add_building(_rect_poly(20, 0, 5, 5), 4.0)
    m1 = prj._add_geo_model("M1", [_make_unit_box_part(0.0, 1.0)], "test:m1")
    m2 = prj._add_geo_model("M2", [_make_unit_box_part(0.0, 1.0)], "test:m2")

    inv_b, inv_m = invert_selection(prj, cur_bids=[b1.id], cur_mids=[m2.id])
    assert inv_b == {b2.id, b3.id}
    assert inv_m == {m1.id}

    # Inverting again returns the original selection
    back_b, back_m = invert_selection(prj, cur_bids=inv_b, cur_mids=inv_m)
    assert back_b == {b1.id}
    assert back_m == {m2.id}


def test_material_takeoff_exact_areas_volume_and_csv():
    prj = Project()
    b0 = prj.add_building(_rect_poly(0, 0, 10.0, 8.0), 5.0)

    rows = compute_material_takeoff(prj, bids=[b0.id])
    assert len(rows) == 1
    row = rows[0]
    assert row["count"] == 1
    # Perimeter = 2 * (10 + 8) = 36 m; wall_area = 36 * 5 = 180 m²
    assert abs(row["wall_area"] - 180.0) < 1e-6
    assert abs(row["roof_area"] - 80.0) < 1e-6
    assert abs(row["floor_area"] - 80.0) < 1e-6
    assert abs(row["volume"] - 400.0) < 1e-6

    csv_text = format_takeoff_csv(rows)
    parsed = list(csv.reader(io.StringIO(csv_text)))
    assert parsed[0] == [
        "Material",
        "Buildings",
        "Wall Area (m2)",
        "Roof Area (m2)",
        "Floor Area (m2)",
        "Volume (m3)",
    ]
    assert parsed[1][1:] == ["1", "180.00", "80.00", "80.00", "400.00"]

    # Multiple material rows produce a valid TOTAL summary row
    csv_multi = format_takeoff_csv(
        [
            {"material": "Brick", "count": 1, "wall_area": 180.0, "roof_area": 80.0, "floor_area": 80.0, "volume": 400.0},
            {"material": "Concrete", "count": 2, "wall_area": 120.0, "roof_area": 50.0, "floor_area": 50.0, "volume": 250.0},
        ]
    )
    parsed_multi = list(csv.reader(io.StringIO(csv_multi)))
    assert parsed_multi[-1] == ["TOTAL", "3", "300.00", "130.00", "130.00", "650.00"]


# =========================================================================== 3. Extension Manager UI, Python Console & MainWindow


def test_mainwindow_extensions_manager_console_and_commands(qapp, tmp_path: Path, monkeypatch):
    # Isolate MainWindow's PluginManager plugins_dir to tmp_path so tests never touch user AppData
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))

    from postterra_sketchmapper.gui import MainWindow
    from postterra_sketchmapper.ui.extension_manager import (
        ExtensionManagerDialog,
        PythonConsoleDialog,
    )

    win = MainWindow()
    win.synchronous = True
    try:
        # 1. All 11 built-in extensions loaded in win.plugin_manager
        mgr = win.plugin_manager
        builtin_recs = [r for r in mgr.records() if r.builtin]
        assert len(builtin_recs) == 11
        assert [r.id for r in builtin_recs] == EXPECTED_BUILTIN_IDS
        assert all(r.enabled and r.loaded and not r.error for r in builtin_recs)

        # 2. win.extensions_menu contains manager, install, Developer->Python Console, and active plugin submenus
        top_texts = _menu_action_texts(win.extensions_menu)
        assert "Extension Manager…" in top_texts
        assert "Install Extension…" in top_texts

        submenus = _menu_submenus(win.extensions_menu)
        assert "Developer" in submenus
        assert "Python Console…" in _menu_action_texts(submenus["Developer"])
        for expected_sub in (
            "Building Parts",
            "Tidy the Model",
            "Selection Helpers",
            "Material Takeoff",
            "Check and Fix Solids",
            "Round Corners",
            "Pipe & Path Tools",
            "Curtain Wall & Lattice",
            "Push Faces Together",
            "Quick Changes",
            "Kitchen & Interior",
        ):
            assert expected_sub in submenus, f"Missing active plugin submenu {expected_sub!r}"

        # 3. ExtensionManagerDialog live toggle dynamically updates win.extensions_menu immediately
        dlg = win.open_extension_manager()
        qapp.processEvents()
        assert isinstance(dlg, ExtensionManagerDialog)
        assert dlg.isVisible()
        assert dlg.objectName() == "ExtensionManagerDialog"
        assert "11 enabled / 11 installed" in dlg.summary_label.text()

        chk = dlg.checkbox_for("bits-1001")
        assert chk is not None and chk.isChecked() is True

        # Toggle OFF -> Building Parts disappears immediately from win.extensions_menu & commands
        chk.setChecked(False)
        qapp.processEvents()
        assert mgr.get("bits-1001").enabled is False
        assert "Building Parts" not in _menu_submenus(win.extensions_menu)
        assert "ARRAYGRID" not in mgr.all_commands()
        assert "10 enabled / 11 installed" in dlg.summary_label.text()

        # Toggle ON -> Building Parts reappears immediately in win.extensions_menu & commands
        chk_again = dlg.checkbox_for("bits-1001")
        assert chk_again is not None and chk_again.isChecked() is False
        chk_again.setChecked(True)
        qapp.processEvents()
        assert mgr.get("bits-1001").enabled is True
        assert "Building Parts" in _menu_submenus(win.extensions_menu)
        assert "ARRAYGRID" in mgr.all_commands()
        assert "11 enabled / 11 installed" in dlg.summary_label.text()

        # Search and category filter sanity check
        dlg.search_edit.setText("cleanup")
        qapp.processEvents()
        assert dlg.checkbox_for("cleanup3") is not None
        assert dlg.checkbox_for("bits-1001") is None
        dlg.search_edit.setText("")
        qapp.processEvents()

        # 4. PythonConsoleDialog.run_code captures stdout, errors, and live project access
        b1 = win.project.add_building(_rect_poly(0, 0, 10, 8), 5.0)
        b2 = win.project.add_building(_rect_poly(15, 0, 6, 6), 4.0)
        win._after_model_change()
        qapp.processEvents()
        console = win.open_python_console()
        qapp.processEvents()
        assert isinstance(console, PythonConsoleDialog)
        assert console.isVisible()
        assert console.objectName() == "PythonConsoleDialog"

        ok, out = console.run_code("print(len(project.buildings))")
        qapp.processEvents()
        assert ok is True
        assert out.strip() == "2"
        assert "2" in console.output_view.toPlainText()

        ok_err, out_err = console.run_code("1 / 0")
        assert ok_err is False
        assert "ZeroDivisionError" in out_err

        # 5. End-to-end plugin CAD commands via win.run_command(...)
        # 5a. INVERTSEL flips selection
        win._set_selection({b1.id}, set())
        assert win.run_command("INVERTSEL") is True
        qapp.processEvents()
        sel_b, sel_m = win._selection()
        assert set(sel_b) == {b2.id}
        assert set(sel_m) == set()

        # 5b. CLEANUP3 removes tiny building and unused tag
        tiny = win.project.add_building(_rect_poly(40, 0, 0.1, 0.1), 2.0)
        win.project.add_layer("UnusedCmdTag")
        assert win.project.building(tiny.id) is not None
        assert win.run_command("CLEANUP3") is True
        qapp.processEvents()
        assert win.project.building(tiny.id) is None
        assert all(lay.name != "UnusedCmdTag" for lay in win.project.layers)

        # 5c. User plugin installed into MainWindow registers a CAD command & submenu that runs end-to-end
        user_py = tmp_path / "qa_cmd_plugin.py"
        user_py.write_text(
            'PLUGIN_ID = "qa-cmd-plugin"\n'
            'PLUGIN_NAME = "QA Command Plugin"\n'
            "def register(api):\n"
            "    def _ping(arg=''):\n"
            "        api.window._qa_ping_log.append(arg or 'default')\n"
            "        api.notify(f'QA Ping: {arg}')\n"
            "    api.add_menu_item('QA Ping', lambda: _ping('menu'), submenu='QA Plugin')\n"
            "    api.add_command('QAPING', _ping, help_text='QA ping command')\n",
            encoding="utf-8",
        )
        win._qa_ping_log = []
        rec = win.install_extension_file(user_py)
        qapp.processEvents()
        assert rec is not None and rec.loaded is True and rec.error == ""
        assert "QA Plugin" in _menu_submenus(win.extensions_menu)

        assert win.run_command("QAPING hello") is True
        qapp.processEvents()
        assert win._qa_ping_log == ["hello"]
    finally:
        for attr in ("_em_dialog", "_em_console", "_takeoff_dialog"):
            d = getattr(win, attr, None)
            if d is not None:
                d.close()
        win._may_close = lambda: True
        win.close()
        qapp.processEvents()
