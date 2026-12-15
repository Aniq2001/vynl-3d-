"""Tests for postterra_sketchmapper.qt_env and Qt startup environment safety."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from postterra_sketchmapper import qt_env


def _plugin_filename(platform: str) -> str:
    if os.name == "nt":
        return f"q{platform}.dll"
    if sys.platform == "darwin":
        return f"libq{platform}.dylib"
    return f"libq{platform}.so"


def _make_fake_plugins(base: Path, platforms: tuple[str, ...] = ("windows", "offscreen")) -> tuple[Path, Path]:
    plugins_dir = base / "plugins"
    platforms_dir = plugins_dir / "platforms"
    platforms_dir.mkdir(parents=True, exist_ok=True)
    for name in platforms:
        (platforms_dir / _plugin_filename(name)).write_bytes(b"")
    return plugins_dir, platforms_dir


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("offscreen ", "offscreen"),
        ("  offscreen\t\r\n", "offscreen"),
        ('"offscreen"', "offscreen"),
        ("'offscreen' ", "offscreen"),
        (' "offscreen" ', "offscreen"),
        ("OFFSCREEN ", "offscreen"),
        ("windows:darkmode=2 ", "windows:darkmode=2"),
        ("windows ; offscreen ", "windows;offscreen"),
        ("offscreen; offscreen ", "offscreen"),
        ("   ", None),
        ("", None),
        ('""', None),
        ("'' ", None),
        ("not_a_real_platform", None),
    ],
)
def test_sanitize_platform_value_cases(raw, expected):
    avail = {"windows", "offscreen", "minimal", "direct2d"}
    assert qt_env.sanitize_platform_value(raw, available_platforms=avail) == expected


def test_sanitize_platform_value_filters_unavailable_platforms():
    avail = {"windows", "offscreen", "minimal", "direct2d"}
    assert qt_env.sanitize_platform_value("xcb", available_platforms=avail) is None
    assert qt_env.sanitize_platform_value("wayland; offscreen ", available_platforms=avail) == "offscreen"


def test_configure_qt_env_trailing_space_and_quotes():
    env = {"QT_QPA_PLATFORM": "offscreen "}
    qt_env.configure_qt_env(env)
    assert env["QT_QPA_PLATFORM"] == "offscreen"

    env_quoted = {"QT_QPA_PLATFORM": ' "offscreen" '}
    qt_env.configure_qt_env(env_quoted)
    assert env_quoted["QT_QPA_PLATFORM"] == "offscreen"


def test_configure_qt_env_blank_and_invalid_removed_or_defaulted():
    env_blank = {"QT_QPA_PLATFORM": "   "}
    qt_env.configure_qt_env(env_blank)
    assert "QT_QPA_PLATFORM" not in env_blank

    env_quotes_only = {"QT_QPA_PLATFORM": '"" '}
    qt_env.configure_qt_env(env_quotes_only)
    assert "QT_QPA_PLATFORM" not in env_quotes_only

    env_invalid = {"QT_QPA_PLATFORM": "definitely_invalid"}
    qt_env.configure_qt_env(env_invalid)
    assert "QT_QPA_PLATFORM" not in env_invalid

    env_default = {"QT_QPA_PLATFORM": "   "}
    qt_env.configure_qt_env(env_default, default_platform="offscreen")
    assert env_default["QT_QPA_PLATFORM"] == "offscreen"

    env_unset_default: dict[str, str] = {}
    qt_env.configure_qt_env(env_unset_default, default_platform="offscreen")
    assert env_unset_default["QT_QPA_PLATFORM"] == "offscreen"


def test_find_pyside6_plugins_discovers_installed_pyside6():
    found = qt_env.find_pyside6_plugins()
    assert found is not None, "PySide6 plugins directory should be discovered"
    plugins_dir, platforms_dir = found
    assert plugins_dir.is_dir()
    assert platforms_dir.is_dir()
    assert platforms_dir.parent == plugins_dir
    discovered = qt_env.discover_platforms(platforms_dir)
    assert "offscreen" in discovered
    if os.name == "nt":
        assert "windows" in discovered


def test_configure_qt_env_sets_and_repairs_plugin_paths(tmp_path, monkeypatch):
    fake_plugins, fake_platforms = _make_fake_plugins(tmp_path / "PySide6")
    monkeypatch.setattr(qt_env, "find_pyside6_plugins", lambda: (fake_plugins, fake_platforms))

    # Missing plugin paths -> populated from PySide6
    env: dict[str, str] = {}
    qt_env.configure_qt_env(env)
    assert env["QT_QPA_PLATFORM_PLUGIN_PATH"] == str(fake_platforms)
    assert env["QT_PLUGIN_PATH"] == str(fake_plugins)

    # Stale/non-existent plugin paths -> repaired to PySide6
    env_stale = {
        "QT_QPA_PLATFORM_PLUGIN_PATH": str(tmp_path / "missing_platforms") + " ",
        "QT_PLUGIN_PATH": str(tmp_path / "missing_plugins") + " ",
    }
    qt_env.configure_qt_env(env_stale)
    assert env_stale["QT_QPA_PLATFORM_PLUGIN_PATH"] == str(fake_platforms)
    assert env_stale["QT_PLUGIN_PATH"] == str(fake_plugins)

    # Empty existing directory (no platform DLLs) -> repaired to PySide6
    empty_dir = tmp_path / "empty_platforms"
    empty_dir.mkdir()
    env_empty = {"QT_QPA_PLATFORM_PLUGIN_PATH": str(empty_dir)}
    qt_env.configure_qt_env(env_empty)
    assert env_empty["QT_QPA_PLATFORM_PLUGIN_PATH"] == str(fake_platforms)


def test_configure_qt_env_overrides_conflicting_qt_paths(tmp_path, monkeypatch):
    fake_plugins, fake_platforms = _make_fake_plugins(tmp_path / "PySide6")
    cv2_plugins, cv2_platforms = _make_fake_plugins(tmp_path / "site-packages" / "cv2" / "qt")
    pyqt5_plugins, pyqt5_platforms = _make_fake_plugins(tmp_path / "site-packages" / "PyQt5" / "Qt5")
    monkeypatch.setattr(qt_env, "find_pyside6_plugins", lambda: (fake_plugins, fake_platforms))

    env_cv2 = {
        "QT_QPA_PLATFORM_PLUGIN_PATH": str(cv2_platforms),
        "QT_PLUGIN_PATH": str(cv2_plugins),
    }
    qt_env.configure_qt_env(env_cv2)
    assert env_cv2["QT_QPA_PLATFORM_PLUGIN_PATH"] == str(fake_platforms)
    assert env_cv2["QT_PLUGIN_PATH"] == str(fake_plugins)

    env_pyqt5 = {
        "QT_QPA_PLATFORM_PLUGIN_PATH": str(pyqt5_platforms),
        "QT_PLUGIN_PATH": str(pyqt5_plugins),
    }
    qt_env.configure_qt_env(env_pyqt5)
    assert env_pyqt5["QT_QPA_PLATFORM_PLUGIN_PATH"] == str(fake_platforms)
    assert env_pyqt5["QT_PLUGIN_PATH"] == str(fake_plugins)


def test_configure_qt_env_preserves_valid_custom_plugin_path(tmp_path, monkeypatch):
    fake_plugins, fake_platforms = _make_fake_plugins(tmp_path / "PySide6")
    custom_plugins, custom_platforms = _make_fake_plugins(tmp_path / "custom_qt", ("windows", "offscreen", "myqpa"))
    monkeypatch.setattr(qt_env, "find_pyside6_plugins", lambda: (fake_plugins, fake_platforms))

    env = {
        "QT_QPA_PLATFORM_PLUGIN_PATH": f' "{custom_platforms}" ',
        "QT_PLUGIN_PATH": f' "{custom_plugins}" ',
        "QT_QPA_PLATFORM": "myqpa ",
    }
    qt_env.configure_qt_env(env)
    assert env["QT_QPA_PLATFORM_PLUGIN_PATH"] == str(custom_platforms)
    assert env["QT_PLUGIN_PATH"] == str(custom_plugins)
    assert env["QT_QPA_PLATFORM"] == "myqpa"


def test_configure_qt_env_without_pyside6_installed(monkeypatch):
    monkeypatch.setattr(qt_env, "find_pyside6_plugins", lambda: None)

    env = {
        "QT_QPA_PLATFORM": ' "offscreen" ',
        "QT_QPA_PLATFORM_PLUGIN_PATH": "   ",
        "QT_PLUGIN_PATH": "   ",
    }
    qt_env.configure_qt_env(env)
    assert env["QT_QPA_PLATFORM"] == "offscreen"
    assert "QT_QPA_PLATFORM_PLUGIN_PATH" not in env
    assert "QT_PLUGIN_PATH" not in env


@pytest.mark.parametrize("dirty_platform", ["offscreen ", '"offscreen"', ' "offscreen" '])
def test_subprocess_qapplication_starts_with_dirty_qt_qpa_platform(dirty_platform):
    """Importing qt_env and calling configure_qt_env lets QApplication start even with dirty env vars."""
    script = (
        "from postterra_sketchmapper.qt_env import configure_qt_env; "
        "configure_qt_env(); "
        "from PySide6 import QtWidgets; "
        "app = QtWidgets.QApplication([]); "
        "print('PLATFORM=' + app.platformName())"
    )
    env = dict(os.environ)
    env["QT_QPA_PLATFORM"] = dirty_platform
    env["QT_QPA_PLATFORM_PLUGIN_PATH"] = r"C:\nonexistent_qt_platforms_dir "
    env["QT_PLUGIN_PATH"] = r"C:\nonexistent_qt_plugins_dir "

    result = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, f"stdout={result.stdout!r}\nstderr={result.stderr!r}"
    assert "PLATFORM=offscreen" in result.stdout


def test_qapp_fixture_uses_clean_offscreen(qapp):
    assert qapp.platformName() == "offscreen"


def test_subprocess_conftest_sanitizes_trailing_space_qt_qpa_platform():
    """tests/conftest.py must sanitize QT_QPA_PLATFORM='offscreen ' before QApplication is created."""
    repo_root = Path(__file__).resolve().parent.parent
    env = dict(os.environ)
    env["QT_QPA_PLATFORM"] = "offscreen "
    env["QT_QPA_PLATFORM_PLUGIN_PATH"] = r"C:\nonexistent_qt_platforms_dir "

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            "tests/test_qt_env.py",
            "-k",
            "test_qapp_fixture_uses_clean_offscreen",
        ],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        timeout=45,
    )
    assert result.returncode == 0, f"stdout={result.stdout!r}\nstderr={result.stderr!r}"
    assert "1 passed" in result.stdout


def test_launcher_sanitizes_qt_env_for_started_app(tmp_path, monkeypatch):
    """launcher.Launcher._start_app must pass a sanitized Qt environment to child processes."""
    import json
    from postterra_sketchmapper import launcher as L

    out_file = tmp_path / "env.json"
    probe = (
        "import json, os, pathlib; "
        "pathlib.Path(os.environ['OUT_FILE']).write_text(json.dumps({"
        "'QT_QPA_PLATFORM': os.environ.get('QT_QPA_PLATFORM'), "
        "'QT_QPA_PLATFORM_PLUGIN_PATH': os.environ.get('QT_QPA_PLATFORM_PLUGIN_PATH')"
        "}))"
    )
    monkeypatch.setenv("OUT_FILE", str(out_file))
    monkeypatch.setenv("QT_QPA_PLATFORM", ' "offscreen" ')
    monkeypatch.setenv("QT_QPA_PLATFORM_PLUGIN_PATH", str(tmp_path / "missing_plugins"))

    helper = L.Launcher(work_dir=tmp_path / "work", app_prefix=[sys.executable, "-c", probe])
    run = helper._start_app([])
    assert run.proc.wait(timeout=20) == 0
    seen = json.loads(out_file.read_text(encoding="utf-8"))
    assert seen["QT_QPA_PLATFORM"] == "offscreen"
    assert qt_env.has_platform_plugins(seen["QT_QPA_PLATFORM_PLUGIN_PATH"])
