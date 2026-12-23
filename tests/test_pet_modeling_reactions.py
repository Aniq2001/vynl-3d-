"""Tests for Pet Modeling Reactions hooks in MainWindow and modeling/export tools."""
from __future__ import annotations

import time
from pathlib import Path

import pytest
from PySide6 import QtCore, QtWidgets
from shapely.geometry import box

from postterra_sketchmapper.ui import save_as, store


class _SpyPet:
    """Lightweight spy pet recording react(event) calls without touching real Pet/QTimer."""

    def __init__(self, on: bool = True, *, raise_on_react: bool = False):
        self._on = on
        self._raise = raise_on_react
        self.events: list[str] = []
        self.kind = "cat"
        self.size = None
        self.hat = None
        self.placement = None

    def is_on(self) -> bool:
        return self._on

    def set_on(self, on: bool) -> None:
        self._on = bool(on)

    def set_kind(self, kind: str) -> None:
        self.kind = kind

    def set_size(self, size) -> None:
        self.size = size

    def set_hat(self, hat) -> None:
        self.hat = hat

    def apply_saved_placement(self, dock: str, pos) -> None:
        self.placement = (dock, pos)

    def react(self, event: str) -> None:
        if self._raise:
            raise RuntimeError("boom")
        self.events.append(event)


class _LegacyPet:
    """Older Pet instance without react(), set_size(), or set_hat()."""

    def __init__(self, on: bool = True):
        self._on = on
        self.kind = "cat"
        self.placement = None

    def is_on(self) -> bool:
        return self._on

    def set_on(self, on: bool) -> None:
        self._on = bool(on)

    def set_kind(self, kind: str) -> None:
        self.kind = kind

    def apply_saved_placement(self, dock: str, pos) -> None:
        self.placement = (dock, pos)


def _settle(rounds: int = 8) -> None:
    for _ in range(rounds):
        QtWidgets.QApplication.processEvents()


@pytest.fixture
def win(qapp):
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    w.resize(1280, 800)
    _settle(4)
    yield w
    w._may_close = lambda: True
    w.close()
    _settle(4)


def test_pet_react_noop_when_off_none_legacy_or_raising(win):
    # pet is None -> no-op
    win.pet = None
    win._pet_react("build")

    # pet is off -> no-op
    spy_off = _SpyPet(on=False)
    win.pet = spy_off
    win._pet_react("build")
    win._pet_react("save")
    assert spy_off.events == []

    # legacy pet without react() -> no-op
    win.pet = _LegacyPet(on=True)
    win._pet_react("roof")

    # pet whose react() raises -> safely swallowed
    win.pet = _SpyPet(on=True, raise_on_react=True)
    win._pet_react("export")

    # pet is on -> records event
    spy_on = _SpyPet(on=True)
    win.pet = spy_on
    win._pet_react("build")
    assert spy_on.events == ["build"]


def test_sync_pet_safely_syncs_size_and_hat_when_supported(win, monkeypatch):
    spy = _SpyPet(on=False)
    win.pet = spy
    monkeypatch.setattr(
        store,
        "pet",
        lambda: {"on": True, "kind": "dog", "dock": "status", "pos": None, "size": "large", "hat": "crown"},
    )
    win._sync_pet()
    assert spy.kind == "dog"
    assert spy.is_on() is True
    assert spy.size == "large"
    assert spy.hat == "crown"

    # Legacy pet without set_size / set_hat still syncs cleanly without raising
    legacy = _LegacyPet(on=False)
    win.pet = legacy
    win._sync_pet()
    assert legacy.kind == "dog"
    assert legacy.is_on() is True


def test_create_building_and_outlines_fire_build(win):
    spy = _SpyPet(on=True)
    win.pet = spy

    win.new_h.setValue(4.0)
    assert win._create_building(box(0, 0, 10, 8)) is True
    assert spy.events == ["build"]

    # When pet is off, creating a building is a no-op
    spy.events.clear()
    spy.set_on(False)
    assert win._create_building(box(20, 0, 30, 8)) is True
    assert spy.events == []

    # When pet is None, creating a building is a no-op
    win.pet = None
    assert win._create_building(box(40, 0, 50, 8)) is True

    # Auto-extracted outlines: empty list -> no event, non-empty -> "build"
    spy.set_on(True)
    win.pet = spy
    spy.events.clear()
    win._outlines_done([])
    assert spy.events == []
    win._outlines_done(list(win.project.buildings[:1]))
    assert spy.events == ["build"]


def test_roof_add_and_change_fire_roof_without_drag_spam(win):
    spy = _SpyPet(on=True)
    win.pet = spy

    win.new_h.setValue(5.0)
    assert win._create_building(box(0, 0, 12, 8)) is True
    b = win.project.buildings[-1]
    spy.events.clear()

    # Adding a roof fires "roof" once
    assert win._roof_put(b, "gable") is True
    assert spy.events == ["roof"]

    # Changing a roof property fires "roof" once
    spy.events.clear()
    b = win.project.building(b.id)
    assert win._roof_change(b, pitch=35.0) is True
    assert spy.events == ["roof"]

    # Changing roof kind fires "roof" once
    spy.events.clear()
    b = win.project.building(b.id)
    assert win._roof_put(b, "hip") is True
    assert spy.events == ["roof"]

    # Simulated roof handle drag: no reaction on live preview ticks, one "roof" on release
    spy.events.clear()
    b = win.project.building(b.id)
    win._roof_drag = {
        "h": {"bid": b.id, "kind": "ridge"},
        "field": "rise",
        "value": 2.6,
        "base": b.roof,
    }
    assert win._roof_release(0, 0) is True
    assert spy.events == ["roof"]

    # Releasing a non-drag (value is None) does NOT fire "roof"
    spy.events.clear()
    win._roof_drag = {
        "h": {"bid": b.id, "kind": "ridge"},
        "field": None,
        "value": None,
        "base": b.roof,
    }
    assert win._roof_release(0, 0) is True
    assert spy.events == []

    # Pet off -> no reaction
    spy.set_on(False)
    b = win.project.building(b.id)
    assert win._roof_change(b, pitch=28.0) is True
    assert spy.events == []


def test_undo_fires_only_when_stack_non_empty(win):
    spy = _SpyPet(on=True)
    win.pet = spy

    # Empty undo stack -> must NOT fire "undo"
    assert not win.project.can_undo
    win.undo()
    assert spy.events == []

    # Create a building (pushes onto undo stack), then undo -> fires "undo"
    win.new_h.setValue(4.0)
    assert win._create_building(box(0, 0, 8, 6)) is True
    assert spy.events == ["build"]

    spy.events.clear()
    win.undo()
    assert spy.events == ["undo"]

    # Stack is empty again -> must NOT fire "undo"
    spy.events.clear()
    win.undo()
    assert spy.events == []

    # Redo must NOT fire "undo"
    win.redo()
    assert spy.events == []

    # Pet off -> undo is a no-op for pet
    spy.set_on(False)
    win.undo()
    assert spy.events == []


def test_save_project_fires_save_once_and_not_on_failure(win, tmp_path, monkeypatch):
    spy = _SpyPet(on=True)
    win.pet = spy

    win.new_h.setValue(4.0)
    assert win._create_building(box(0, 0, 10, 6)) is True
    spy.events.clear()

    # Save As .ptsm -> fires "save" (never "export")
    ptsm = tmp_path / "house.ptsm"
    save_as.save_as(win, str(ptsm), ".ptsm")
    assert ptsm.exists()
    assert spy.events == ["save"]

    # Subsequent Ctrl+S (save_project) to the same file -> fires "save"
    spy.events.clear()
    win.save_project()
    assert spy.events == ["save"]

    # Pet off -> save fires nothing
    spy.events.clear()
    spy.set_on(False)
    win.save_project()
    assert spy.events == []

    # Failed save -> does NOT fire "save"
    spy.set_on(True)
    spy.events.clear()
    errors: list[str] = []
    win.error = lambda msg, details="": errors.append(msg)

    def _fail_save(*_a, **_kw):
        raise OSError("simulated disk full")

    monkeypatch.setattr(win.project, "save", _fail_save)
    save_as.save_as(win, str(tmp_path / "nope.ptsm"), ".ptsm")
    assert errors
    assert spy.events == []


def test_exports_fire_export(win, tmp_path, monkeypatch):
    spy = _SpyPet(on=True)
    win.pet = spy

    win.new_h.setValue(4.0)
    assert win._create_building(box(0, 0, 10, 6)) is True
    spy.events.clear()

    # 1. ExportDialog batch path (export_all) -> fires "export" once
    win.export_all({
        "folder": str(tmp_path),
        "name": "batch_house",
        "kinds": [".obj"],
        "real_coords": False,
        "zip_gdb": False,
        "only_selected": False,
    })
    assert (tmp_path / "batch_house.obj").exists()
    assert spy.events == ["export"]

    # 2. Direct export_3d -> fires "export" once
    spy.events.clear()
    obj_path = tmp_path / "direct.obj"
    monkeypatch.setattr(win, "_save_path", lambda *_a, **_kw: str(obj_path))
    win.export_3d(".obj")
    assert obj_path.exists()
    assert spy.events == ["export"]

    # 3. Save As .obj (non-.ptsm model export) -> fires "export" (NOT "save")
    spy.events.clear()
    save_as_obj = tmp_path / "saved_as.obj"
    save_as.save_as(win, str(save_as_obj), ".obj")
    assert save_as_obj.exists()
    assert spy.events == ["export"]

    # 4. Outlines export -> fires "export" once
    spy.events.clear()
    geo_path = tmp_path / "footprints.geojson"
    monkeypatch.setattr(win, "_save_path", lambda *_a, **_kw: str(geo_path))
    win.export_outlines(".geojson")
    assert geo_path.exists()
    assert spy.events == ["export"]

    # 5. Screenshot export -> fires "export" once
    spy.events.clear()
    png_path = tmp_path / "shot.png"
    monkeypatch.setattr(win, "_save_path", lambda *_a, **_kw: str(png_path))
    monkeypatch.setattr(win.plotter, "screenshot", lambda p: Path(p).write_bytes(b"PNG"))
    win.save_screenshot()
    assert png_path.exists()
    assert spy.events == ["export"]

    # 6. Pet off -> export is a no-op
    spy.events.clear()
    spy.set_on(False)
    monkeypatch.setattr(win, "_save_path", lambda *_a, **_kw: str(tmp_path / "quiet.obj"))
    win.export_3d(".obj")
    assert spy.events == []


def test_busy_lifecycle_fires_paired_start_and_done(win):
    spy = _SpyPet(on=True)
    win.pet = spy

    # Balanced direct _busy(True) -> _busy(False)
    win._busy(True, "Working…")
    assert spy.events == ["busy_start"]
    win._busy(False)
    assert spy.events == ["busy_start", "busy_done"]

    # Unbalanced / repeated calls must not double-fire or emit stray busy_done
    spy.events.clear()
    win._busy(False)
    assert spy.events == []

    win._busy(True, "Step 1")
    win._busy(True, "Step 2")
    assert spy.events == ["busy_start"]
    win._busy(False)
    win._busy(False)
    assert spy.events == ["busy_start", "busy_done"]

    # Real async run_task (success) fires busy_start then busy_done
    spy.events.clear()
    win.synchronous = False
    done_vals: list[int] = []
    win.run_task("Async work…", lambda: 42, lambda v: done_vals.append(v))
    assert spy.events == ["busy_start"]

    deadline = time.monotonic() + 5.0
    while not done_vals and time.monotonic() < deadline:
        QtWidgets.QApplication.processEvents()
        QtCore.QThread.msleep(10)
    assert done_vals == [42]
    assert spy.events == ["busy_start", "busy_done"]

    # Real async run_task (failure) still fires busy_done so it never leaks
    spy.events.clear()
    errors: list[str] = []
    win.error = lambda msg, details="": errors.append(msg)

    def _boom():
        raise ValueError("simulated failure")

    win.run_task("Failing work…", _boom, lambda _v: None)
    assert spy.events == ["busy_start"]

    deadline = time.monotonic() + 5.0
    while not errors and time.monotonic() < deadline:
        QtWidgets.QApplication.processEvents()
        QtCore.QThread.msleep(10)
    assert errors
    assert spy.events == ["busy_start", "busy_done"]

    # Pet off -> no events
    spy.events.clear()
    spy.set_on(False)
    win._busy(True, "Quiet")
    win._busy(False)
    assert spy.events == []
    win.synchronous = True
