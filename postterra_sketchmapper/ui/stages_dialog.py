"""Step-by-Step Build Stages & Construction Guide Qt dialog.

Provides an interactive controller (`BuildStagesDialog`) to step through
construction phases (Phase 1 → Phase 2 → Phase 3 → Show All), inspect live
rendered previews and itemized phase checklists, assign custom build stages
to individual items, and export publication-style PNG posters or HTML sheets.
"""
from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Callable

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from .. import build_stages as bs

PHASE_ALL = 4  # Slider/button index representing "Show All" (all 3 phases visible)
_OFFSCREEN_FONTS_LOADED = False


def _ensure_ui_font(widget: QtWidgets.QWidget) -> None:
    """Register a system TrueType font when Qt runs offscreen without platform fonts."""
    global _OFFSCREEN_FONTS_LOADED
    app = QtWidgets.QApplication.instance()
    if app is None:
        return
    platform = app.platformName().lower()
    if platform == "offscreen" and not _OFFSCREEN_FONTS_LOADED:
        _OFFSCREEN_FONTS_LOADED = True
        for fpath in (
            "C:/Windows/Fonts/segoeui.ttf",
            "C:/Windows/Fonts/segoeuib.ttf",
            "C:/Windows/Fonts/arial.ttf",
            "C:/Windows/Fonts/arialbd.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ):
            if Path(fpath).exists():
                QtGui.QFontDatabase.addApplicationFont(fpath)
        fams = QtGui.QFontDatabase.families()
        for preferred in ("Segoe UI", "Arial", "DejaVu Sans"):
            if preferred in fams:
                app.setFont(QtGui.QFont(preferred, 9))
                break
    fams = QtGui.QFontDatabase.families()
    for preferred in ("Segoe UI", "Arial", "DejaVu Sans"):
        if preferred in fams:
            widget.setFont(QtGui.QFont(preferred, 9))
            break


def _pil_to_qpixmap(im) -> QtGui.QPixmap:
    """Convert a PIL.Image to a Qt QPixmap cleanly via in-memory PNG bytes."""
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    pix = QtGui.QPixmap()
    pix.loadFromData(buf.getvalue(), "PNG")
    return pix


def _palette_colors() -> dict[str, str]:
    """Read active SketchMapper theme colours with a clean architectural light fallback."""
    try:
        from . import theme

        pal = theme.palette()
        if isinstance(pal, dict) and "bg" in pal:
            return pal
    except Exception:
        pass
    return {
        "bg": "#ffffff",
        "panel": "#f8faf9",
        "line": "#d3dcd7",
        "text": "#202b26",
        "muted": "#606e67",
        "accent": "#244235",
        "accent_hover": "#1b3328",
        "accent_soft": "#e7f1ec",
        "accent_text": "#1f3c2f",
        "field": "#ffffff",
        "on_accent": "#ffffff",
    }


def add_menu_entry(menu: QtWidgets.QMenu, win: Any) -> QtGui.QAction:
    """Add "Build Stages & Guide…" to *menu* and connect it to `open_stages_dialog(win)`."""
    act = menu.addAction("Build Stages && Guide…")
    act.triggered.connect(lambda *_: open_stages_dialog(win))
    return act


def open_stages_dialog(win: Any) -> "BuildStagesDialog":
    """Open (or raise) the Build Stages dialog wired to main window *win*."""
    existing = getattr(win, "_stages_dialog", None)
    if existing is not None:
        try:
            existing.refresh()
            existing.show()
            existing.raise_()
            existing.activateWindow()
            return existing
        except RuntimeError:
            pass

    prj = win.project
    base_hidden_b = set(getattr(win, "hidden_ids", set()))
    base_hidden_m = set(getattr(win, "hidden_models", set()))

    def _apply_phase(vis: dict[str, Any] | None) -> None:
        if win.project is not prj:
            return  # another design was opened meanwhile: its buildings have the same numbers
        if vis is None:
            # Restore baseline visibility
            if hasattr(win, "hidden_ids"):
                win.hidden_ids = set(base_hidden_b)
            if hasattr(win, "hidden_models"):
                win.hidden_models = set(base_hidden_m)
        else:
            if hasattr(win, "hidden_ids"):
                win.hidden_ids = set(base_hidden_b) | set(vis.get("hidden_building_ids", ()))
            if hasattr(win, "hidden_models"):
                win.hidden_models = set(base_hidden_m) | set(vis.get("hidden_object_ids", ()))
        if hasattr(win, "render_model"):
            win.render_model()
        if hasattr(win, "render_stickers"):
            win.render_stickers()

    def _capture_phase(phase: int):
        plotter = getattr(win, "plotter", None)
        if plotter is None or win.project is not prj:
            return None
        try:
            vis = bs.items_for_phase(prj, phase)
            _apply_phase(vis)
            QtWidgets.QApplication.processEvents()
            img = plotter.screenshot(return_img=True)
            return img
        except Exception:
            return None

    dlg = BuildStagesDialog(
        prj,
        on_apply_phase=_apply_phase,
        capture_phase_fn=_capture_phase,
        parent=win,
    )
    win._stages_dialog = dlg
    dlg.show()
    dlg.raise_()
    dlg.activateWindow()
    return dlg


class BuildStagesDialog(QtWidgets.QDialog):
    """Interactive controller for stepping through build phases and exporting build guides."""

    phaseChanged = QtCore.Signal(int)

    def __init__(
        self,
        prj: Any,
        on_apply_phase: Callable[[dict[str, Any] | None], None] | None = None,
        capture_phase_fn: Callable[[int], Any] | None = None,
        parent: QtWidgets.QWidget | None = None,
    ):
        super().__init__(parent)
        self.project = prj
        self._on_apply_phase = on_apply_phase
        self._capture_phase_fn = capture_phase_fn
        self._current_phase: int = PHASE_ALL  # 1, 2, 3, or 4 (Show All)
        self._updating_ui = False
        self._last_preview_img = None
        self._restored_on_close = False

        self.setWindowTitle("Step-by-Step Build Stages & Guide")
        self.setMinimumSize(940, 620)
        self.resize(1040, 690)

        _ensure_ui_font(self)
        self._build_ui()
        self._apply_styles()
        self.set_phase(PHASE_ALL, notify=False)

    # ------------------------------------------------------------------ UI construction
    def _build_ui(self) -> None:
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(12)

        # Top header band
        header = QtWidgets.QHBoxLayout()
        header.setSpacing(12)

        title_col = QtWidgets.QVBoxLayout()
        title_col.setSpacing(2)
        self.title_label = QtWidgets.QLabel("Step-by-Step Build Stages")
        self.title_label.setObjectName("stagesTitle")
        self.subtitle_label = QtWidgets.QLabel(
            "Step through construction phases, assign custom item stages, and export a Build Guide poster."
        )
        self.subtitle_label.setObjectName("stagesSubtitle")
        title_col.addWidget(self.title_label)
        title_col.addWidget(self.subtitle_label)
        header.addLayout(title_col, 1)

        self.overall_badge = QtWidgets.QLabel("0 items")
        self.overall_badge.setObjectName("overallBadge")
        self.overall_badge.setAlignment(Qt.AlignCenter)
        header.addWidget(self.overall_badge, 0, Qt.AlignVCenter)
        root.addLayout(header)

        # Phase stepper control strip (buttons + slider + prev/next)
        stepper_frame = QtWidgets.QFrame()
        stepper_frame.setObjectName("stepperCard")
        stepper_lay = QtWidgets.QVBoxLayout(stepper_frame)
        stepper_lay.setContentsMargins(12, 10, 12, 10)
        stepper_lay.setSpacing(8)

        btn_row = QtWidgets.QHBoxLayout()
        btn_row.setSpacing(8)

        self.prev_btn = QtWidgets.QPushButton("<")
        self.prev_btn.setFixedWidth(34)
        self.prev_btn.setToolTip("Previous phase")
        self.prev_btn.clicked.connect(self.step_prev)
        btn_row.addWidget(self.prev_btn)

        self.phase_group = QtWidgets.QButtonGroup(self)
        self.phase_group.setExclusive(True)
        self.phase_buttons: dict[int, QtWidgets.QPushButton] = {}

        specs = [
            (1, "Phase 1\nFoundation & Framing"),
            (2, "Phase 2\nShell, Roof & Openings"),
            (3, "Phase 3\nFinishes & Site"),
            (PHASE_ALL, "Show All\nComplete Model"),
        ]
        for pid, text in specs:
            btn = QtWidgets.QPushButton(text)
            btn.setCheckable(True)
            btn.setObjectName("phaseBtn")
            btn.setMinimumHeight(44)
            self.phase_group.addButton(btn, pid)
            self.phase_buttons[pid] = btn
            btn_row.addWidget(btn, 1)

        self.phase_group.idClicked.connect(self._on_phase_button_clicked)

        self.next_btn = QtWidgets.QPushButton(">")
        self.next_btn.setFixedWidth(34)
        self.next_btn.setToolTip("Next phase")
        self.next_btn.clicked.connect(self.step_next)
        btn_row.addWidget(self.next_btn)
        stepper_lay.addLayout(btn_row)

        slider_row = QtWidgets.QHBoxLayout()
        slider_row.setSpacing(10)
        slider_lbl = QtWidgets.QLabel("Timeline:")
        slider_lbl.setObjectName("mutedLabel")
        self.phase_slider = QtWidgets.QSlider(Qt.Horizontal)
        self.phase_slider.setRange(1, PHASE_ALL)
        self.phase_slider.setTickPosition(QtWidgets.QSlider.TicksBelow)
        self.phase_slider.setTickInterval(1)
        self.phase_slider.setPageStep(1)
        self.phase_slider.setValue(PHASE_ALL)
        self.phase_slider.valueChanged.connect(self._on_slider_changed)

        self.active_stage_lbl = QtWidgets.QLabel("Show All Phases")
        self.active_stage_lbl.setObjectName("activeStageLabel")
        self.active_stage_lbl.setMinimumWidth(210)
        self.active_stage_lbl.setAlignment(Qt.AlignRight | Qt.AlignVCenter)

        slider_row.addWidget(slider_lbl)
        slider_row.addWidget(self.phase_slider, 1)
        slider_row.addWidget(self.active_stage_lbl)
        stepper_lay.addLayout(slider_row)
        root.addWidget(stepper_frame)

        # Main body: Left live preview + Right itemized phase checklist & assignment
        splitter = QtWidgets.QSplitter(Qt.Horizontal)
        splitter.setChildrenCollapsible(False)

        # Left pane: Preview card
        preview_card = QtWidgets.QFrame()
        preview_card.setObjectName("contentCard")
        pv_lay = QtWidgets.QVBoxLayout(preview_card)
        pv_lay.setContentsMargins(12, 10, 12, 10)
        pv_lay.setSpacing(8)

        pv_head = QtWidgets.QHBoxLayout()
        self.preview_heading = QtWidgets.QLabel("LIVE PHASE PREVIEW")
        self.preview_heading.setObjectName("sectionLabel")
        self.preview_dims = QtWidgets.QLabel("—")
        self.preview_dims.setObjectName("dimsChip")
        pv_head.addWidget(self.preview_heading)
        pv_head.addStretch(1)
        pv_head.addWidget(self.preview_dims)
        pv_lay.addLayout(pv_head)

        self.preview_label = QtWidgets.QLabel("Rendering preview…")
        self.preview_label.setObjectName("previewCanvas")
        self.preview_label.setAlignment(Qt.AlignCenter)
        self.preview_label.setMinimumSize(420, 310)
        self.preview_label.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)
        pv_lay.addWidget(self.preview_label, 1)

        self.preview_stats = QtWidgets.QLabel("")
        self.preview_stats.setObjectName("mutedLabel")
        pv_lay.addWidget(self.preview_stats)
        splitter.addWidget(preview_card)

        # Right pane: Checklist & custom stage assignment
        list_card = QtWidgets.QFrame()
        list_card.setObjectName("contentCard")
        list_lay = QtWidgets.QVBoxLayout(list_card)
        list_lay.setContentsMargins(12, 10, 12, 10)
        list_lay.setSpacing(8)

        list_head = QtWidgets.QHBoxLayout()
        cl_title = QtWidgets.QLabel("PHASE CHECKLIST & ITEM STAGES")
        cl_title.setObjectName("sectionLabel")
        self.filter_current_chk = QtWidgets.QCheckBox("Active phase only")
        self.filter_current_chk.setToolTip("Show only items introduced in the currently selected phase")
        self.filter_current_chk.toggled.connect(lambda *_: self._populate_checklist())
        list_head.addWidget(cl_title)
        list_head.addStretch(1)
        list_head.addWidget(self.filter_current_chk)
        list_lay.addLayout(list_head)

        self.items_table = QtWidgets.QTableWidget(0, 4)
        self.items_table.setObjectName("itemsTable")
        self.items_table.setHorizontalHeaderLabels(["Item", "Type", "Phase", "Visibility"])
        self.items_table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.items_table.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        self.items_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.items_table.setAlternatingRowColors(True)
        self.items_table.verticalHeader().setVisible(False)
        hdr = self.items_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QtWidgets.QHeaderView.Stretch)
        hdr.setSectionResizeMode(1, QtWidgets.QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(2, QtWidgets.QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(3, QtWidgets.QHeaderView.ResizeToContents)
        list_lay.addWidget(self.items_table, 1)

        # Assign custom stage bar for selected items
        assign_row = QtWidgets.QHBoxLayout()
        assign_row.setSpacing(6)
        assign_lbl = QtWidgets.QLabel("Assign selected:")
        assign_lbl.setObjectName("mutedLabel")
        assign_row.addWidget(assign_lbl)

        self.assign_stage_combo = QtWidgets.QComboBox()
        self.assign_stage_combo.addItem("Phase 1: Foundation & Framing", 1)
        self.assign_stage_combo.addItem("Phase 2: Shell, Roof & Openings", 2)
        self.assign_stage_combo.addItem("Phase 3: Finishes & Site", 3)
        self.assign_stage_combo.addItem("Auto-detect stage", None)
        assign_row.addWidget(self.assign_stage_combo, 1)

        self.assign_btn = QtWidgets.QPushButton("Apply Stage")
        self.assign_btn.clicked.connect(self.assign_selected_stage)
        assign_row.addWidget(self.assign_btn)
        list_lay.addLayout(assign_row)

        splitter.addWidget(list_card)
        splitter.setSizes([520, 480])
        root.addWidget(splitter, 1)

        # Footer: Restore toggle + Guide title + Export PNG / HTML + Close
        footer_top = QtWidgets.QHBoxLayout()
        footer_top.setSpacing(10)
        title_lbl = QtWidgets.QLabel("Guide title:")
        title_lbl.setObjectName("mutedLabel")
        self.guide_title_edit = QtWidgets.QLineEdit()
        default_title = str(getattr(self.project, "title", "") or "").strip()
        self.guide_title_edit.setText(
            f"STEP-BY-STEP {default_title.upper()} BUILD GUIDE" if default_title else "STEP-BY-STEP BUILD GUIDE"
        )
        self.restore_chk = QtWidgets.QCheckBox("Restore full visibility on close")
        self.restore_chk.setChecked(True)
        footer_top.addWidget(title_lbl)
        footer_top.addWidget(self.guide_title_edit, 1)
        footer_top.addWidget(self.restore_chk)
        root.addLayout(footer_top)

        footer = QtWidgets.QHBoxLayout()
        footer.setSpacing(8)
        self.status_label = QtWidgets.QLabel("Ready")
        self.status_label.setObjectName("mutedLabel")
        footer.addWidget(self.status_label, 1)

        self.export_png_btn = QtWidgets.QPushButton("Export Build Guide (PNG)…")
        self.export_png_btn.setObjectName("primaryBtn")
        self.export_png_btn.clicked.connect(self._on_export_png_clicked)

        self.export_html_btn = QtWidgets.QPushButton("Export Build Guide (HTML)…")
        self.export_html_btn.clicked.connect(self._on_export_html_clicked)

        self.close_btn = QtWidgets.QPushButton("Close")
        self.close_btn.clicked.connect(self.close)

        footer.addWidget(self.export_png_btn)
        footer.addWidget(self.export_html_btn)
        footer.addWidget(self.close_btn)
        root.addLayout(footer)

    def _apply_styles(self) -> None:
        pal = _palette_colors()
        bg = pal.get("bg", "#ffffff")
        panel = pal.get("panel", "#f7f9f8")
        line = pal.get("line", "#d3dcd7")
        text = pal.get("text", "#202b26")
        muted = pal.get("muted", "#5d6b64")
        field = pal.get("field", "#ffffff")
        forest = "#244235"
        forest_hover = "#1b3328"
        forest_soft = "#e5f0ea" if bg.lower() in ("#ffffff", "#fafaf8") else "#21362c"
        forest_text = "#1e3a2d" if bg.lower() in ("#ffffff", "#fafaf8") else "#b9dfca"

        self.setStyleSheet(f"""
            QDialog, QWidget {{
                font-family: "Segoe UI", "Arial", "DejaVu Sans", sans-serif;
            }}
            QDialog {{
                background: {bg};
                color: {text};
            }}
            QLabel#stagesTitle {{
                font-size: 18px;
                font-weight: 700;
                color: {text};
            }}
            QLabel#stagesSubtitle, QLabel#mutedLabel {{
                font-size: 12px;
                color: {muted};
            }}
            QLabel#overallBadge {{
                background: {forest};
                color: #ffffff;
                font-weight: 700;
                font-size: 12px;
                padding: 6px 14px;
                border-radius: 14px;
            }}
            QLabel#sectionLabel {{
                font-size: 11px;
                font-weight: 700;
                letter-spacing: 0.5px;
                color: {muted};
            }}
            QLabel#activeStageLabel {{
                font-size: 12px;
                font-weight: 700;
                color: {forest_text};
            }}
            QLabel#dimsChip {{
                background: {forest_soft};
                color: {forest_text};
                border: 1px solid {line};
                border-radius: 10px;
                padding: 2px 10px;
                font-size: 11px;
                font-weight: 600;
            }}
            QFrame#stepperCard, QFrame#contentCard {{
                background: {panel};
                border: 1px solid {line};
                border-radius: 10px;
            }}
            QLabel#previewCanvas {{
                background: {field};
                border: 1px solid {line};
                border-radius: 8px;
                padding: 4px;
            }}
            QPushButton#phaseBtn {{
                background: {field};
                color: {text};
                border: 1px solid {line};
                border-radius: 8px;
                padding: 6px 10px;
                font-size: 12px;
                font-weight: 600;
            }}
            QPushButton#phaseBtn:hover {{
                border-color: {forest};
            }}
            QPushButton#phaseBtn:checked {{
                background: {forest};
                color: #ffffff;
                border: 1px solid {forest};
            }}
            QPushButton#primaryBtn {{
                background: {forest};
                color: #ffffff;
                border: none;
                border-radius: 6px;
                padding: 7px 14px;
                font-weight: 600;
            }}
            QPushButton#primaryBtn:hover {{
                background: {forest_hover};
            }}
            QTableWidget#itemsTable {{
                background: {field};
                border: 1px solid {line};
                border-radius: 6px;
                gridline-color: {line};
            }}
        """)

    # ------------------------------------------------------------------ Phase state & stepping
    @property
    def current_phase(self) -> int:
        """Current selector value: 1, 2, 3, or 4 (`PHASE_ALL`)."""
        return self._current_phase

    @property
    def effective_max_stage(self) -> int:
        """Effective max construction phase (1, 2, or 3)."""
        return 3 if self._current_phase >= PHASE_ALL else self._current_phase

    def _on_phase_button_clicked(self, pid: int) -> None:
        if not self._updating_ui:
            self.set_phase(pid, notify=True)

    def _on_slider_changed(self, value: int) -> None:
        if not self._updating_ui:
            self.set_phase(int(value), notify=True)

    def step_prev(self) -> None:
        self.set_phase(max(1, self._current_phase - 1), notify=True)

    def step_next(self) -> None:
        self.set_phase(min(PHASE_ALL, self._current_phase + 1), notify=True)

    def set_phase(self, phase: int, notify: bool = True) -> None:
        """Activate *phase* (1, 2, 3, or 4=Show All), update preview/checklist, and invoke callback."""
        phase = max(1, min(PHASE_ALL, int(phase)))
        self._current_phase = phase
        self._updating_ui = True
        try:
            btn = self.phase_buttons.get(phase)
            if btn is not None:
                btn.setChecked(True)
            self.phase_slider.setValue(phase)
            self.prev_btn.setEnabled(phase > 1)
            self.next_btn.setEnabled(phase < PHASE_ALL)
            if phase == PHASE_ALL:
                self.active_stage_lbl.setText("Showing All Phases (1 – 3)")
            else:
                self.active_stage_lbl.setText(bs.STAGES[phase])
        finally:
            self._updating_ui = False

        if notify and self._on_apply_phase is not None:
            vis = bs.items_for_phase(self.project, None if phase == PHASE_ALL else phase)
            self._on_apply_phase(vis)

        self.refresh()
        self.phaseChanged.emit(phase)

    def refresh(self) -> None:
        """Recompute stage summaries, checklist rows, and live phase preview."""
        summaries = bs.stage_plan(self.project)
        overall = summaries[-1]
        self.overall_badge.setText(
            f"{overall.dimensions_text}  •  {overall.cumulative_count} "
            f"item{'s' if overall.cumulative_count != 1 else ''}"
        )

        # Update button labels with live counts
        for s in summaries:
            short = bs.STAGE_SHORT_TITLES[s.stage].title().replace("&", "&&")
            self.phase_buttons[s.stage].setText(f"Phase {s.stage} ({s.item_count})\n{short}")
        self.phase_buttons[PHASE_ALL].setText(f"Show All ({overall.cumulative_count})\nComplete Model")

        active_summary = summaries[self.effective_max_stage - 1]
        self.preview_dims.setText(active_summary.dimensions_text)

        vis = bs.items_for_phase(self.project, self.effective_max_stage)
        n_vis = len(vis["visible_buildings"]) + len(vis["visible_objects"])
        n_hid = len(vis["hidden_buildings"]) + len(vis["hidden_objects"])
        self.preview_stats.setText(
            f"Visible at this stage: {n_vis} item{'s' if n_vis != 1 else ''}  •  "
            f"Hidden for later phases: {n_hid} item{'s' if n_hid != 1 else ''}"
        )

        self._populate_checklist()
        self._update_preview()

    def _populate_checklist(self) -> None:
        max_st = self.effective_max_stage
        only_active = self.filter_current_chk.isChecked() and self._current_phase != PHASE_ALL

        rows: list[tuple[str, int, str, str, int, bool]] = []
        for b in getattr(self.project, "buildings", ()) or ():
            st = bs.get_item_stage(self.project, "building", b)
            if only_active and st != self._current_phase:
                continue
            rows.append(("building", b.id, bs._item_label("building", b), "Building", st, st <= max_st))

        for m in getattr(self.project, "models", ()) or ():
            st = bs.get_item_stage(self.project, "model", m)
            if only_active and st != self._current_phase:
                continue
            rows.append(("model", m.id, bs._item_label("model", m), "3D Model", st, st <= max_st))

        rows.sort(key=lambda r: (r[4], r[3], r[2].lower()))

        self.items_table.setRowCount(len(rows))
        for r_idx, (kind, oid, label, type_name, st, visible) in enumerate(rows):
            name_item = QtWidgets.QTableWidgetItem(label)
            name_item.setData(Qt.UserRole, (kind, oid))
            type_item = QtWidgets.QTableWidgetItem(type_name)
            stage_item = QtWidgets.QTableWidgetItem(f"Phase {st}")
            stage_item.setTextAlignment(Qt.AlignCenter)
            vis_item = QtWidgets.QTableWidgetItem("Visible" if visible else "Hidden")
            vis_item.setTextAlignment(Qt.AlignCenter)
            if visible:
                vis_item.setForeground(QtGui.QColor("#245a3d"))
            else:
                vis_item.setForeground(QtGui.QColor("#8a9490"))

            self.items_table.setItem(r_idx, 0, name_item)
            self.items_table.setItem(r_idx, 1, type_item)
            self.items_table.setItem(r_idx, 2, stage_item)
            self.items_table.setItem(r_idx, 3, vis_item)

    def _update_preview(self) -> None:
        stage_for_preview = self.effective_max_stage
        img = None
        if self._capture_phase_fn is not None:
            try:
                raw = self._capture_phase_fn(stage_for_preview)
                img = bs._normalize_image(raw)
            except Exception:
                img = None
        if img is None:
            img = bs.render_phase_preview(
                self.project,
                max_stage=stage_for_preview,
                width=560,
                height=390,
                annotate_dims=True,
            )
        self._last_preview_img = img
        self._render_preview_pixmap()

    def _render_preview_pixmap(self) -> None:
        if self._last_preview_img is None:
            return
        pix = _pil_to_qpixmap(self._last_preview_img)
        target = self.preview_label.size()
        if target.width() > 20 and target.height() > 20:
            pix = pix.scaled(target - QtCore.QSize(10, 10), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.preview_label.setPixmap(pix)

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        super().resizeEvent(event)
        self._render_preview_pixmap()

    # ------------------------------------------------------------------ Stage assignment
    def assign_selected_stage(self) -> int:
        """Assign the selected combo stage to all currently selected rows in the checklist."""
        sel_rows = sorted({idx.row() for idx in self.items_table.selectedIndexes()})
        if not sel_rows:
            self.status_label.setText("Select one or more items in the table to assign a stage.")
            return 0
        target_stage = self.assign_stage_combo.currentData()
        changed = 0
        for row in sel_rows:
            item = self.items_table.item(row, 0)
            if item is None:
                continue
            payload = item.data(Qt.UserRole)
            if not payload:
                continue
            kind, oid = payload
            bs.set_item_stage(self.project, kind, oid, target_stage)
            changed += 1

        if changed:
            if self._on_apply_phase is not None:
                vis = bs.items_for_phase(
                    self.project,
                    None if self._current_phase == PHASE_ALL else self._current_phase,
                )
                self._on_apply_phase(vis)
            self.refresh()
            label = "Auto" if target_stage is None else f"Phase {target_stage}"
            self.status_label.setText(f"Assigned {changed} item{'s' if changed != 1 else ''} to {label}.")
        return changed

    # ------------------------------------------------------------------ Export helpers
    def _gather_phase_images(self) -> dict[int, Any] | None:
        if self._capture_phase_fn is None:
            return None
        captured: dict[int, Any] = {}
        saved_phase = self._current_phase
        try:
            for st in (1, 2, 3):
                try:
                    raw = self._capture_phase_fn(st)
                    norm = bs._normalize_image(raw)
                    if norm is not None:
                        captured[st] = norm
                except Exception:
                    continue
        finally:
            if self._on_apply_phase is not None:
                vis = bs.items_for_phase(
                    self.project,
                    None if saved_phase == PHASE_ALL else saved_phase,
                )
                self._on_apply_phase(vis)
        return captured or None

    def export_png(self, out_path: str | Path) -> Path:
        """Export the Step-by-Step Build Guide PNG poster directly to *out_path*."""
        title = self.guide_title_edit.text().strip() or "STEP-BY-STEP BUILD GUIDE"
        images = self._gather_phase_images()
        path = bs.export_build_guide_png(self.project, out_path, phase_images=images, title=title)
        self.status_label.setText(f"Saved PNG Build Guide: {path.name}")
        return path

    def export_html(self, out_path: str | Path) -> Path:
        """Export the self-contained HTML Build Guide directly to *out_path*."""
        title = self.guide_title_edit.text().strip() or "STEP-BY-STEP BUILD GUIDE"
        images = self._gather_phase_images()
        path = bs.export_build_guide_html(self.project, out_path, phase_images=images, title=title)
        self.status_label.setText(f"Saved HTML Build Guide: {path.name}")
        return path

    def _on_export_png_clicked(self) -> None:
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Export Step-by-Step Build Guide (PNG)",
            "build_guide.png",
            "PNG Image (*.png)",
        )
        if not path:
            return
        try:
            self.export_png(path)
        except Exception as exc:
            self.status_label.setText(f"Export failed: {exc}")

    def _on_export_html_clicked(self) -> None:
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Export Step-by-Step Build Guide (HTML)",
            "build_guide.html",
            "HTML Document (*.html *.htm)",
        )
        if not path:
            return
        try:
            self.export_html(path)
        except Exception as exc:
            self.status_label.setText(f"Export failed: {exc}")

    # ------------------------------------------------------------------ Clean close & restore
    def _maybe_restore_visibility(self) -> None:
        if self._restored_on_close:
            return
        if self.restore_chk.isChecked() and self._on_apply_phase is not None:
            self._restored_on_close = True
            self._on_apply_phase(None)

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        self._maybe_restore_visibility()
        super().closeEvent(event)

    def done(self, result: int) -> None:
        self._maybe_restore_visibility()
        super().done(result)
