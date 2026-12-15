"""Regression tests for Bug Report 3: Sticker UI flashing / column collapse when importing images.

Covers:
- Outer QScrollArea scrollbar appear/disappear feedback loop (6 -> 7 stickers, e.g. MAP_KECIK).
- Inner QListWidget scrollbar activation (9 -> 10+ stickers, past MAX_ROWS) which previously
  collapsed the 3-column tile grid to 2 columns whenever the outer scrollbar was visible.
- Varied image aspect ratios, channel layouts, long/short filenames, and PasteBox preview toggles.
- Coalesced resize fitting and safe teardown when a fit is queued.
"""
from __future__ import annotations

import numpy as np
import pytest
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from postterra_sketchmapper.library import StickerLibrary
from postterra_sketchmapper.ui import theme as th
from postterra_sketchmapper.ui.library_panel import COLUMNS, MAX_ROWS, LibraryPanel
from postterra_sketchmapper.ui.widgets import HintCard


def _img(w: int, h: int, colour=(220, 40, 40, 255)) -> np.ndarray:
    arr = np.zeros((h, w, 4), np.uint8)
    arr[..., :] = colour
    return arr


def _row0_columns(grid: QtWidgets.QListWidget) -> int:
    if grid.count() == 0:
        return 0
    y0 = grid.visualItemRect(grid.item(0)).y()
    return sum(1 for i in range(min(COLUMNS + 1, grid.count())) if grid.visualItemRect(grid.item(i)).y() == y0)


def _settles(qapp, probe, rounds: int = 12):
    seen = []
    for _ in range(rounds):
        qapp.processEvents()
        seen.append(probe())
    return len(set(seen[4:])) <= 1, seen


@pytest.fixture
def dark_style(qapp):
    prev = qapp.styleSheet()
    qapp.setStyleSheet(th.stylesheet("dark"))
    try:
        yield
    finally:
        qapp.setStyleSheet(prev)


def _build_sticker_scroll_page(tmp_path):
    sa = QtWidgets.QScrollArea()
    sa.setWidgetResizable(True)
    sa.setFrameShape(QtWidgets.QFrame.NoFrame)

    page = QtWidgets.QWidget()
    v = QtWidgets.QVBoxLayout(page)
    heading = QtWidgets.QLabel("Add stickers")
    heading.setProperty("heading", True)
    v.addWidget(heading)
    sub = QtWidgets.QLabel("Logos, signs and pictures, placed on the walls and roofs.", wordWrap=True)
    v.addWidget(sub)

    store = StickerLibrary(tmp_path / "stickers")
    store.ensure_starters()
    grid = QtWidgets.QListWidget()
    panel = LibraryPanel(store, grid)
    v.addWidget(panel)

    done = QtWidgets.QPushButton("Done placing stickers")
    done.setMinimumHeight(34)
    v.addWidget(done)
    facade = QtWidgets.QPushButton("Facade from photos...")
    facade.setMinimumHeight(30)
    v.addWidget(facade)
    hint = HintCard("Now click a wall to place MAP_KECIK. Drag its corners to resize.")
    v.addWidget(hint)
    nxt = QtWidgets.QPushButton("Next: Export")
    nxt.setMinimumHeight(34)
    v.addWidget(nxt)

    sa.setWidget(page)
    return sa, panel, grid, hint


def test_grid_does_not_oscillate_across_outer_scrollbar_threshold(qapp, dark_style, tmp_path):
    """Importing a 7th image (2 -> 3 rows) must settle at every height across the outer scrollbar boundary."""
    sa, panel, grid, _hint = _build_sticker_scroll_page(tmp_path)
    try:
        panel.add_image("MAP_KECIK", _img(120, 90))
        assert grid.count() == 7
        bar = sa.verticalScrollBar()
        sa.show()

        min_w = sa.widget().minimumSizeHint().width()
        w = min_w + 30
        sa.resize(w, 1200)
        for _ in range(6):
            qapp.processEvents()
        page_h = sa.widget().sizeHint().height()

        probe = lambda: (bar.isVisible(), grid.gridSize().width(), grid.height(), _row0_columns(grid))  # noqa: E731
        seen_bar_states = set()
        cell_widths = set()
        grid_heights = set()

        for dh in range(-20, 25):
            sa.resize(w, max(200, page_h + dh))
            ok, states = _settles(qapp, probe)
            assert ok, f"sticker grid oscillated at dh={dh}: {states}"
            bar_vis, cell_w, grid_h, cols = states[-1]
            assert cols == COLUMNS, f"expected {COLUMNS} columns at dh={dh}, got {cols} (state={states[-1]})"
            seen_bar_states.add(bar_vis)
            cell_widths.add(cell_w)
            grid_heights.add(grid_h)

        # Verify the sweep actually crossed the scrollbar boundary, and cell/height stayed invariant.
        assert seen_bar_states == {False, True}
        assert len(cell_widths) == 1, f"tile size changed when scrollbar toggled: {cell_widths}"
        assert len(grid_heights) == 1, f"grid height changed when scrollbar toggled: {grid_heights}"
    finally:
        sa.close()


def test_grid_keeps_three_columns_and_stays_stable_past_max_rows(qapp, dark_style, tmp_path):
    """Crossing MAX_ROWS (9 -> 10+ stickers) turns on the inner scrollbar without collapsing to 2 columns or flashing."""
    sa, panel, grid, _hint = _build_sticker_scroll_page(tmp_path)
    try:
        bar = sa.verticalScrollBar()
        sa.show()
        min_w = sa.widget().minimumSizeHint().width()
        w = min_w + 25
        sa.resize(w, 1200)
        for _ in range(6):
            qapp.processEvents()

        added = []
        for idx in range(6):  # 6 starters -> up to 12 stickers
            added.append(panel.add_image(f"CUSTOM_{idx}", _img(80, 60)))
            count = grid.count()
            expected_policy = Qt.ScrollBarAlwaysOn if count > COLUMNS * MAX_ROWS else Qt.ScrollBarAlwaysOff
            assert grid.verticalScrollBarPolicy() == expected_policy

            page_h = sa.widget().sizeHint().height()
            probe = lambda: (bar.isVisible(), grid.verticalScrollBar().isVisible(), grid.gridSize().width(),
                             grid.height(), _row0_columns(grid))  # noqa: E731
            for dh in (-18, -4, 0, 4, 18):
                sa.resize(w, max(200, page_h + dh))
                ok, states = _settles(qapp, probe)
                assert ok, f"oscillated with {count} items at dh={dh}: {states}"
                assert states[-1][4] == COLUMNS, f"collapsed columns with {count} items at dh={dh}: {states[-1]}"

        # Removing stickers back down below MAX_ROWS turns the inner scrollbar cleanly off again.
        for it in added[-3:]:
            panel.remove_item(it)
        for _ in range(6):
            qapp.processEvents()
        assert grid.count() == 9
        assert grid.verticalScrollBarPolicy() == Qt.ScrollBarAlwaysOff
        assert _row0_columns(grid) == COLUMNS
    finally:
        sa.close()


def test_varied_aspect_ratios_and_filenames_never_oscillate(qapp, dark_style, tmp_path):
    """Wide, tall, transparent, grayscale pictures and short/long names + PasteBox preview never destabilize layout."""
    sa, panel, grid, hint = _build_sticker_scroll_page(tmp_path)
    try:
        bar = sa.verticalScrollBar()
        sa.show()
        min_w = sa.widget().minimumSizeHint().width()
        w = min_w + 30
        sa.resize(w, 720)
        for _ in range(5):
            qapp.processEvents()

        transparent = _img(160, 40, (30, 120, 220, 255))
        transparent[0, 0, 3] = 0  # non-solid corner path in tile_pixmap
        grey = np.full((50, 50), 180, np.uint8)
        samples = [
            ("A", _img(400, 40)),
            ("MAP_KECIK", _img(40, 400)),
            ("very_long_sticker_filename_for_regression_testing_0123456789", transparent),
            ("greyscale_square", grey),
        ]

        probe = lambda: (bar.isVisible(), grid.gridSize().width(), grid.height(), _row0_columns(grid))  # noqa: E731
        for name, picture in samples:
            it = panel.add_image(name, picture)
            hint.set_text(f"Now click a wall to place {it.name}. Drag its corners to resize.")
            panel.paste_box.show_preview(it.image, it.name)
            page_h = sa.widget().sizeHint().height()
            for dh in (-10, 0, 10):
                sa.resize(w, max(200, page_h + dh))
                ok, states = _settles(qapp, probe)
                assert ok, f"oscillated for {name} at dh={dh}: {states}"
                assert states[-1][3] == COLUMNS
            panel.paste_box.close_preview()
    finally:
        sa.close()


def test_resize_coalescing_and_safe_teardown(qapp, tmp_path):
    """Repeated viewport resize events coalesce into one fit pass, and teardown with a queued fit is safe."""
    store = StickerLibrary(tmp_path / "stickers")
    store.ensure_starters()
    grid = QtWidgets.QListWidget()
    panel = LibraryPanel(store, grid)
    panel.resize(300, 400)
    panel.show()
    qapp.processEvents()

    calls = []
    orig_fit = panel._fit_grid
    panel._fit_grid = lambda: (calls.append(1), orig_fit())
    panel._fit_timer.timeout.disconnect()
    panel._fit_timer.timeout.connect(panel._fit_grid)

    for w in (310, 320, 330, 340):
        QtWidgets.QApplication.sendEvent(
            grid.viewport(),
            QtGui.QResizeEvent(QtCore.QSize(w, 200), QtCore.QSize(w - 10, 200)),
        )
    assert panel._fit_timer.isActive()
    qapp.processEvents()
    assert len(calls) == 1, f"expected coalesced fit call, got {len(calls)}"

    # Queue another fit then immediately delete the panel: must not crash on next event-loop tick.
    QtWidgets.QApplication.sendEvent(
        grid.viewport(),
        QtGui.QResizeEvent(QtCore.QSize(350, 200), QtCore.QSize(340, 200)),
    )
    panel.close()
    panel.deleteLater()
    qapp.processEvents()
