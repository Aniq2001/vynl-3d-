"""SketchUp-style Scene-to-Scene Walkthrough Animation player & export UI mixin.

Mixed into ``MainWindow`` (``postterra_sketchmapper/gui.py``). Adds:
- ``View › Animation`` menu (Play/Pause, Stop, Loop, Settings, Export Walkthrough…)
  and ``File › Export walkthrough animation…`` entry.
- Compact frosted-glass **Walkthrough Animation** player section inside the Scenes
  tray panel (``ui/tray.py``): Play/Pause, Stop, Loop, Transition (s), Delay (s),
  Path (Spline / Direct), Easing, live Timeline Scrubber, and Export Walkthrough….
- ``ExportWalkthroughDialog`` supporting MP4 Video, Animated GIF, and PNG Image
  Sequence with selectable resolution, FPS, progress bar, Cancel support, and
  guaranteed restoration of the user's original camera.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from ..animation import (
    DELAY_MAX,
    DELAY_MIN,
    FPS_CHOICES,
    TRANSITION_MAX,
    TRANSITION_MIN,
    CameraSample,
    MediaEncoderError,
    WalkthroughTimeline,
    available_video_encoders,
    build_timeline,
    export_frames_to_media,
    format_timecode,
    frame_times,
    normalize_animation_settings,
    sample_camera_at,
    total_duration,
)
from . import theme as th

_SCRUB_MAX = 1000
_TICK_INTERVAL_MS = 33  # ~30 fps smooth real-time playback preview

_RESOLUTIONS: tuple[tuple[str, tuple[int, int] | None], ...] = (
    ("Current View", None),
    ("1280×720 (HD)", (1280, 720)),
    ("1920×1080 (Full HD)", (1920, 1080)),
)

_FORMATS: tuple[tuple[str, str], ...] = (
    ("MP4 Video (*.mp4)", "mp4"),
    ("Animated GIF (*.gif)", "gif"),
    ("PNG Image Sequence (folder)", "png"),
)


class _WalkthroughExportCancelled(Exception):
    """Internal control-flow signal when the user cancels frame rendering."""


def _qimage_to_rgb(img: QtGui.QImage) -> np.ndarray:
    """Convert a QImage to a contiguous HxWx3 uint8 RGB numpy array."""
    rgb = img.convertToFormat(QtGui.QImage.Format_RGB888)
    w, h = rgb.width(), rgb.height()
    bpl = rgb.bytesPerLine()
    raw = bytes(rgb.constBits())
    arr = np.frombuffer(raw, dtype=np.uint8, count=h * bpl).reshape((h, bpl))
    return np.ascontiguousarray(arr[:, : w * 3].reshape((h, w, 3)))


def _resize_rgb(frame: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Resize HxWx3 uint8 frame to (width, height) using high-quality Pillow resampling."""
    w, h = int(size[0]), int(size[1])
    if frame.shape[1] == w and frame.shape[0] == h:
        return frame
    from PIL import Image

    resample = getattr(Image, "Resampling", Image).LANCZOS
    im = Image.fromarray(frame, mode="RGB").resize((w, h), resample=resample)
    return np.ascontiguousarray(np.asarray(im, dtype=np.uint8))


def _card_stylesheet(theme_name: str) -> str:
    """Glass-matching stylesheet for the Walkthrough Animation card in light/dark/contrast themes."""
    pal = th.palette(theme_name)
    dark = th.qcolor(pal["backdrop"]).lightness() <= 128
    accent = pal.get("accent", "#2563eb")
    text = pal.get("text", "#f1f5f9" if dark else "#1e293b")
    muted = pal.get("muted", "#94a3b8" if dark else "#64748b")
    if theme_name == "contrast":
        bg = pal.get("panel", "#000000")
        bd = pal.get("accent", "#ffea00")
        btn_bg = "#111111"
        btn_fg = "#ffffff"
        play_fg = "#000000"
    elif dark:
        bg = "rgba(255, 255, 255, 14)"
        bd = "rgba(255, 255, 255, 34)"
        btn_bg = "rgba(255, 255, 255, 22)"
        btn_fg = text
        play_fg = "#ffffff"
    else:
        bg = "rgba(255, 255, 255, 130)"
        bd = "rgba(15, 23, 42, 28)"
        btn_bg = "rgba(15, 23, 42, 12)"
        btn_fg = text
        play_fg = "#ffffff"

    return (
        f"QFrame#WalkthroughAnimCard {{ background: {bg}; border: 1px solid {bd}; border-radius: 10px; }}"
        f"QLabel#WalkthroughTitle {{ color: {text}; font-weight: 600; font-size: 12px; }}"
        f"QLabel#WalkthroughMeta {{ color: {muted}; font-size: 11px; }}"
        f"QLabel#WalkthroughReadout {{ color: {text}; font-size: 11px; font-weight: 500; }}"
        f"QPushButton#WalkthroughPlayBtn {{ background: {accent}; color: {play_fg}; border: none; "
        f"border-radius: 6px; padding: 4px 10px; font-weight: 600; }}"
        f"QPushButton#WalkthroughPlayBtn:disabled {{ opacity: 0.5; }}"
        f"QPushButton#WalkthroughStopBtn, QPushButton#WalkthroughExportBtn {{ background: {btn_bg}; "
        f"color: {btn_fg}; border: 1px solid {bd}; border-radius: 6px; padding: 4px 10px; font-weight: 500; }}"
        f"QPushButton#WalkthroughExportBtn:hover, QPushButton#WalkthroughStopBtn:hover {{ border-color: {accent}; }}"
    )


class ExportWalkthroughDialog(QtWidgets.QDialog):
    """Dialog to configure and export the scene walkthrough as MP4, GIF, or PNG sequence."""

    def __init__(self, win: Any, parent: QtWidgets.QWidget | None = None):
        super().__init__(parent or win)
        self._win = win
        self._exporting = False
        self._cancelled = False
        self.exported_path: Path | None = None

        self.setWindowTitle("Export Walkthrough Animation")
        self.setMinimumWidth(460)
        self.setModal(True)

        settings = win.walkthrough_settings()
        base_dir = self._default_dir()

        lay = QtWidgets.QVBoxLayout(self)
        lay.setSpacing(10)

        form = QtWidgets.QFormLayout()
        form.setLabelAlignment(Qt.AlignRight | Qt.AlignVCenter)

        # Format
        self.format_combo = QtWidgets.QComboBox()
        for label, key in _FORMATS:
            self.format_combo.addItem(label, key)
        # Default to GIF if no video encoder is installed, else MP4
        encoders = available_video_encoders()
        self.format_combo.setCurrentIndex(0 if encoders else 1)
        form.addRow("Format:", self.format_combo)

        # Resolution
        self.res_combo = QtWidgets.QComboBox()
        for label, dims in _RESOLUTIONS:
            self.res_combo.addItem(label, dims)
        form.addRow("Resolution:", self.res_combo)

        # FPS
        self.fps_combo = QtWidgets.QComboBox()
        for f in FPS_CHOICES:
            self.fps_combo.addItem(f"{f} fps", f)
        idx = self.fps_combo.findData(int(settings["fps"]))
        self.fps_combo.setCurrentIndex(idx if idx >= 0 else 1)
        form.addRow("Frame rate:", self.fps_combo)

        # Output path
        path_row = QtWidgets.QHBoxLayout()
        self.path_edit = QtWidgets.QLineEdit(str(self._default_path_for(base_dir, self.selected_format())))
        self.browse_btn = QtWidgets.QPushButton("Browse…")
        self.browse_btn.clicked.connect(self._browse)
        path_row.addWidget(self.path_edit, 1)
        path_row.addWidget(self.browse_btn)
        form.addRow("Output:", path_row)

        lay.addLayout(form)

        self.summary_label = QtWidgets.QLabel()
        self.summary_label.setProperty("muted", True)
        lay.addWidget(self.summary_label)

        self.encoder_hint = QtWidgets.QLabel(
            "No MP4 encoder (ffmpeg, imageio-ffmpeg, or OpenCV) was detected on this machine. "
            "Animated GIF and PNG Image Sequence work completely offline."
        )
        self.encoder_hint.setWordWrap(True)
        self.encoder_hint.setStyleSheet("color: #d97706; font-size: 11px;")
        self.encoder_hint.hide()
        lay.addWidget(self.encoder_hint)

        self.progress_bar = QtWidgets.QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setFormat("Ready")
        lay.addWidget(self.progress_bar)

        btn_row = QtWidgets.QHBoxLayout()
        btn_row.addStretch(1)
        self.cancel_btn = QtWidgets.QPushButton("Cancel")
        self.cancel_btn.clicked.connect(self._on_cancel)
        self.export_btn = QtWidgets.QPushButton("Export")
        self.export_btn.setDefault(True)
        self.export_btn.clicked.connect(self._on_export)
        btn_row.addWidget(self.cancel_btn)
        btn_row.addWidget(self.export_btn)
        lay.addLayout(btn_row)

        self.format_combo.currentIndexChanged.connect(self._on_format_changed)
        self.fps_combo.currentIndexChanged.connect(self._update_summary)
        self._update_summary()
        self._update_encoder_hint()

    def _default_dir(self) -> Path:
        fp = getattr(self._win.project, "file_path", None)
        if fp:
            try:
                return Path(fp).parent
            except Exception:
                pass
        return Path.home()

    def _default_path_for(self, directory: Path, fmt: str) -> Path:
        stem = (getattr(self._win.project, "title", "") or "walkthrough").strip()
        safe = "".join(c if (c.isalnum() or c in " -_") else "_" for c in stem).strip() or "walkthrough"
        if fmt == "mp4":
            return directory / f"{safe}_walkthrough.mp4"
        if fmt == "gif":
            return directory / f"{safe}_walkthrough.gif"
        return directory / f"{safe}_frames"

    def selected_format(self) -> str:
        return str(self.format_combo.currentData() or "gif")

    def selected_fps(self) -> int:
        return int(self.fps_combo.currentData() or 24)

    def selected_resolution(self) -> tuple[int, int] | None:
        return self.res_combo.currentData()

    def _on_format_changed(self, *_):
        fmt = self.selected_format()
        cur = Path(self.path_edit.text().strip()) if self.path_edit.text().strip() else self._default_dir()
        parent = cur.parent if cur.suffix else (cur.parent if cur.name.endswith("_frames") else cur)
        stem = cur.stem if cur.suffix else (cur.name[:-7] if cur.name.endswith("_frames") else cur.name)
        stem = stem or "walkthrough"
        if fmt == "mp4":
            new_path = parent / f"{stem}.mp4"
        elif fmt == "gif":
            new_path = parent / f"{stem}.gif"
        else:
            new_path = parent / f"{stem}_frames"
        self.path_edit.setText(str(new_path))
        self._update_encoder_hint()

    def _update_encoder_hint(self):
        show = self.selected_format() == "mp4" and not available_video_encoders()
        self.encoder_hint.setVisible(show)

    def _update_summary(self, *_):
        tl = self._win.walkthrough_timeline()
        fps = self.selected_fps()
        times = frame_times(tl, fps=fps)
        dur = total_duration(tl)
        self.summary_label.setText(
            f"{dur:.1f} s · {len(times)} frames at {fps} fps · {tl.scene_count} scene"
            f"{'s' if tl.scene_count != 1 else ''}"
        )
        self.export_btn.setEnabled(tl.scene_count >= 1 and not self._exporting)

    def _browse(self):
        fmt = self.selected_format()
        cur = self.path_edit.text().strip() or str(self._default_dir())
        if fmt == "png":
            chosen = QtWidgets.QFileDialog.getExistingDirectory(self, "Choose folder for PNG frames", cur)
        elif fmt == "gif":
            chosen, _ = QtWidgets.QFileDialog.getSaveFileName(
                self, "Export Animated GIF", cur, "Animated GIF (*.gif)"
            )
        else:
            chosen, _ = QtWidgets.QFileDialog.getSaveFileName(
                self, "Export MP4 Video", cur, "MP4 Video (*.mp4);;AVI Video (*.avi)"
            )
        if chosen:
            self.path_edit.setText(chosen)

    def _set_controls_enabled(self, enabled: bool):
        for w in (self.format_combo, self.res_combo, self.fps_combo, self.path_edit, self.browse_btn, self.export_btn):
            w.setEnabled(enabled)

    def _on_cancel(self):
        if self._exporting:
            self._cancelled = True
            self.progress_bar.setFormat("Cancelling…")
            return
        self.reject()

    def _on_export(self):
        out_str = self.path_edit.text().strip()
        if not out_str:
            QtWidgets.QMessageBox.warning(self, "Output path required", "Choose a destination path first.")
            return
        fmt = self.selected_format()
        out_path = Path(out_str)
        if fmt == "mp4" and out_path.suffix.lower() not in (".mp4", ".avi", ".mov", ".mkv"):
            out_path = out_path.with_suffix(".mp4")
        elif fmt == "gif" and out_path.suffix.lower() != ".gif":
            out_path = out_path.with_suffix(".gif")

        self._exporting = True
        self._cancelled = False
        self._set_controls_enabled(False)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat("Rendering frame 0…")

        def _on_progress(done: int, total: int):
            self.progress_bar.setRange(0, max(1, total))
            self.progress_bar.setValue(done)
            self.progress_bar.setFormat(f"Rendering frame {done} / {total}")

        try:
            fps = self.selected_fps()
            # Keep project fps in sync with user's choice
            self._win.update_walkthrough_settings(fps=fps)
            result = self._win.export_walkthrough_frames(
                out_path,
                fps=fps,
                resolution=self.selected_resolution(),
                progress_cb=_on_progress,
                cancel_check=lambda: self._cancelled,
            )
            if result is None:
                self.progress_bar.setFormat("Cancelled")
                return
            self.exported_path = result
            self.progress_bar.setFormat("Done")
            self._win.statusBar().showMessage(f"Walkthrough exported to {result}", 8000)
            self.accept()
        except MediaEncoderError as exc:
            self.progress_bar.setFormat("Encoder unavailable")
            QtWidgets.QMessageBox.warning(self, "Video Encoder Unavailable", str(exc))
        except Exception as exc:
            self.progress_bar.setFormat("Export failed")
            QtWidgets.QMessageBox.critical(self, "Export Failed", f"Could not export walkthrough:\n{exc}")
        finally:
            self._exporting = False
            self._set_controls_enabled(True)
            self._update_summary()


class AnimationTools:
    """MainWindow mixin for SketchUp-style Scene-to-Scene Walkthrough Animation & Export."""

    # ------------------------------------------------------------------ lifecycle & wiring
    def _init_animation_tools(self):
        """Initialize walkthrough animation state, timer, and File/View menu actions."""
        if getattr(self, "_anim_initialized", False):
            return
        self._anim_initialized = True
        self._anim_playing = False
        self._anim_paused = False
        self._anim_time_s = 0.0
        self._anim_last_tick: float | None = None
        self._anim_saved_camera: dict[str, Any] | None = None
        self._anim_syncing_ui = False
        self._anim_timer = QtCore.QTimer(self)
        self._anim_timer.setInterval(_TICK_INTERVAL_MS)
        self._anim_timer.timeout.connect(self._on_walkthrough_tick)

        self._wire_animation_menus()

    def _wire_animation_menus(self):
        """Add View › Animation submenu and File › Export walkthrough animation… entry."""
        if not hasattr(self, "main_menu") or self.main_menu is None:
            return
        view = next(
            (a.menu() for a in self.main_menu.actions()
             if a.menu() is not None and a.text().replace("&", "") == "View"),
            None,
        )
        if view is not None:
            anim_menu = view.addMenu("Animation")
            self.animation_menu = anim_menu

            # Note: F9 is bound to CAD SNAP in ui/cadtools.py; use Shift+F9 so SNAP stays conflict-free.
            self.anim_play_act = QtGui.QAction("Play / Pause Walkthrough", self)
            self.anim_play_act.setShortcut(QtGui.QKeySequence("Shift+F9"))
            self.anim_play_act.setToolTip("Play or pause the scene-to-scene walkthrough animation (Shift+F9)")
            self.anim_play_act.triggered.connect(lambda *_: self.toggle_walkthrough_play())
            self.addAction(self.anim_play_act)
            anim_menu.addAction(self.anim_play_act)

            self.anim_stop_act = anim_menu.addAction("Stop Walkthrough", lambda: self.stop_walkthrough(restore_camera=True))
            self.anim_stop_act.setToolTip("Stop playback and restore the camera to where you were")

            self.anim_loop_act = anim_menu.addAction("Loop Walkthrough")
            self.anim_loop_act.setCheckable(True)
            self.anim_loop_act.setChecked(bool(self.walkthrough_settings()["loop"]))
            self.anim_loop_act.toggled.connect(self._on_loop_toggled)

            anim_menu.addSeparator()
            self.anim_settings_act = anim_menu.addAction("Settings…", self._open_walkthrough_settings_panel)
            self.anim_export_act = anim_menu.addAction("Export Walkthrough…", self.open_export_walkthrough_dialog)

        file_menu = next(
            (a.menu() for a in self.main_menu.actions()
             if a.menu() is not None and a.text().replace("&", "") == "File"),
            None,
        )
        if file_menu is not None:
            export_act = QtGui.QAction("Export walkthrough animation…", self)
            export_act.setToolTip("Export saved scenes as MP4 video, Animated GIF, or PNG image sequence")
            export_act.triggered.connect(lambda *_: self.open_export_walkthrough_dialog())
            self.file_export_walkthrough_act = export_act
            anchor = next(
                (a for a in file_menu.actions() if "Save screenshot" in a.text()),
                None,
            )
            if anchor is not None:
                file_menu.insertAction(anchor, export_act)
            else:
                file_menu.addAction(export_act)

    def _open_walkthrough_settings_panel(self):
        if hasattr(self, "open_panel"):
            self.open_panel("scenes")

    # ------------------------------------------------------------------ Scenes tray widget
    def _build_walkthrough_controls(self, lay: QtWidgets.QVBoxLayout):
        """Append the compact glass-themed Walkthrough Animation section to the Scenes tray."""
        card = QtWidgets.QFrame()
        card.setObjectName("WalkthroughAnimCard")
        card.setAttribute(Qt.WA_StyledBackground, True)
        cv = QtWidgets.QVBoxLayout(card)
        cv.setContentsMargins(10, 8, 10, 8)
        cv.setSpacing(6)

        # Header
        head = QtWidgets.QHBoxLayout()
        head.setSpacing(6)
        title = QtWidgets.QLabel("Walkthrough Animation")
        title.setObjectName("WalkthroughTitle")
        self.anim_scene_count_lbl = QtWidgets.QLabel("0 scenes")
        self.anim_scene_count_lbl.setObjectName("WalkthroughMeta")
        head.addWidget(title, 1)
        head.addWidget(self.anim_scene_count_lbl)
        cv.addLayout(head)

        # Transport row
        transport = QtWidgets.QHBoxLayout()
        transport.setSpacing(6)
        self.anim_play_btn = QtWidgets.QPushButton("▶ Play")
        self.anim_play_btn.setObjectName("WalkthroughPlayBtn")
        self.anim_play_btn.setCursor(Qt.PointingHandCursor)
        self.anim_play_btn.setToolTip("Play or pause scene walkthrough (Shift+F9)")
        self.anim_play_btn.clicked.connect(lambda *_: self.toggle_walkthrough_play())

        self.anim_stop_btn = QtWidgets.QPushButton("■ Stop")
        self.anim_stop_btn.setObjectName("WalkthroughStopBtn")
        self.anim_stop_btn.setCursor(Qt.PointingHandCursor)
        self.anim_stop_btn.setToolTip("Stop walkthrough and restore original camera")
        self.anim_stop_btn.clicked.connect(lambda *_: self.stop_walkthrough(restore_camera=True))

        self.anim_loop_chk = QtWidgets.QCheckBox("Loop")
        self.anim_loop_chk.setToolTip("Loop smoothly from the last scene back to the first")
        self.anim_loop_chk.toggled.connect(self._on_loop_toggled)

        transport.addWidget(self.anim_play_btn, 1)
        transport.addWidget(self.anim_stop_btn)
        transport.addWidget(self.anim_loop_chk)
        cv.addLayout(transport)

        # Live Timeline Scrubber + readout
        self.anim_scrubber = QtWidgets.QSlider(Qt.Horizontal)
        self.anim_scrubber.setRange(0, _SCRUB_MAX)
        self.anim_scrubber.setValue(0)
        self.anim_scrubber.setToolTip("Scrub smoothly along the walkthrough timeline")
        self.anim_scrubber.valueChanged.connect(self._on_scrubber_changed)
        cv.addWidget(self.anim_scrubber)

        self.anim_time_lbl = QtWidgets.QLabel("00:00.0 / 00:00.0")
        self.anim_time_lbl.setObjectName("WalkthroughReadout")
        cv.addWidget(self.anim_time_lbl)

        # Compact settings grid
        form = QtWidgets.QGridLayout()
        form.setHorizontalSpacing(6)
        form.setVerticalSpacing(4)

        self.anim_transition_spin = QtWidgets.QDoubleSpinBox()
        self.anim_transition_spin.setRange(TRANSITION_MIN, TRANSITION_MAX)
        self.anim_transition_spin.setSingleStep(0.5)
        self.anim_transition_spin.setDecimals(1)
        self.anim_transition_spin.setSuffix(" s")
        self.anim_transition_spin.setToolTip("Duration of camera movement between consecutive scenes")
        self.anim_transition_spin.valueChanged.connect(
            lambda val: self._on_setting_widget_changed("transition_seconds", float(val))
        )

        self.anim_delay_spin = QtWidgets.QDoubleSpinBox()
        self.anim_delay_spin.setRange(DELAY_MIN, DELAY_MAX)
        self.anim_delay_spin.setSingleStep(0.5)
        self.anim_delay_spin.setDecimals(1)
        self.anim_delay_spin.setSuffix(" s")
        self.anim_delay_spin.setToolTip("Pause time held at each scene before moving to the next")
        self.anim_delay_spin.valueChanged.connect(
            lambda val: self._on_setting_widget_changed("delay_seconds", float(val))
        )

        self.anim_path_combo = QtWidgets.QComboBox()
        self.anim_path_combo.addItem("Spline", "spline")
        self.anim_path_combo.addItem("Direct", "linear")
        self.anim_path_combo.setToolTip("Spline glides smoothly around corners across 3+ scenes; Direct moves straight")
        self.anim_path_combo.currentIndexChanged.connect(
            lambda *_: self._on_setting_widget_changed("path_mode", str(self.anim_path_combo.currentData()))
        )

        self.anim_easing_combo = QtWidgets.QComboBox()
        self.anim_easing_combo.addItem("Cubic", "cubic")
        self.anim_easing_combo.addItem("Smoothstep", "smoothstep")
        self.anim_easing_combo.addItem("Linear", "linear")
        self.anim_easing_combo.setToolTip("Acceleration curve for each scene transition")
        self.anim_easing_combo.currentIndexChanged.connect(
            lambda *_: self._on_setting_widget_changed("easing", str(self.anim_easing_combo.currentData()))
        )

        form.addWidget(QtWidgets.QLabel("Transition"), 0, 0)
        form.addWidget(self.anim_transition_spin, 0, 1)
        form.addWidget(QtWidgets.QLabel("Delay"), 1, 0)
        form.addWidget(self.anim_delay_spin, 1, 1)
        form.addWidget(QtWidgets.QLabel("Path"), 2, 0)
        form.addWidget(self.anim_path_combo, 2, 1)
        form.addWidget(QtWidgets.QLabel("Easing"), 3, 0)
        form.addWidget(self.anim_easing_combo, 3, 1)
        form.setColumnStretch(1, 1)
        cv.addLayout(form)

        self.anim_export_btn = QtWidgets.QPushButton("Export Walkthrough…")
        self.anim_export_btn.setObjectName("WalkthroughExportBtn")
        self.anim_export_btn.setCursor(Qt.PointingHandCursor)
        self.anim_export_btn.setToolTip("Export walkthrough animation as MP4 video, Animated GIF, or PNG sequence")
        self.anim_export_btn.clicked.connect(lambda *_: self.open_export_walkthrough_dialog())
        cv.addWidget(self.anim_export_btn)

        self.walkthrough_card = card
        lay.addWidget(card)
        self._walkthrough_retint(getattr(self, "theme_name", "light"))
        self._sync_walkthrough_ui()

    def _walkthrough_retint(self, theme_name: str):
        card = getattr(self, "walkthrough_card", None)
        if card is not None:
            card.setStyleSheet(_card_stylesheet(theme_name))

    # ------------------------------------------------------------------ settings & timeline
    def walkthrough_settings(self) -> dict[str, Any]:
        """Return validated walkthrough animation settings for the current project."""
        raw = getattr(self.project, "animation_settings", None)
        norm = normalize_animation_settings(raw)
        if getattr(self.project, "animation_settings", None) != norm:
            self.project.animation_settings = norm
        return dict(norm)

    def update_walkthrough_settings(self, **updates) -> dict[str, Any]:
        """Update and normalize ``project.animation_settings`` and refresh UI controls."""
        cur = self.walkthrough_settings()
        cur.update(updates)
        norm = normalize_animation_settings(cur)
        self.project.animation_settings = norm
        self._sync_walkthrough_ui()
        return dict(norm)

    def walkthrough_timeline(self) -> WalkthroughTimeline:
        """Compile the current project's included scenes into a ``WalkthroughTimeline``."""
        return build_timeline(getattr(self.project, "scenes", []), self.walkthrough_settings())

    def _on_setting_widget_changed(self, key: str, value: Any):
        if getattr(self, "_anim_syncing_ui", False):
            return
        self.update_walkthrough_settings(**{key: value})

    def _on_loop_toggled(self, checked: bool):
        if getattr(self, "_anim_syncing_ui", False):
            return
        self.update_walkthrough_settings(loop=bool(checked))

    def _sync_walkthrough_ui(self, sample: CameraSample | None = None):
        """Sync tray controls, menu checks, and timeline readout with current state."""
        cfg = self.walkthrough_settings()
        tl = self.walkthrough_timeline()
        dur = total_duration(tl)

        prev_sync = getattr(self, "_anim_syncing_ui", False)
        self._anim_syncing_ui = True
        try:
            if hasattr(self, "anim_loop_act"):
                self.anim_loop_act.setChecked(bool(cfg["loop"]))
            if hasattr(self, "anim_loop_chk"):
                self.anim_loop_chk.setChecked(bool(cfg["loop"]))
            if hasattr(self, "anim_transition_spin"):
                if abs(self.anim_transition_spin.value() - cfg["transition_seconds"]) > 1e-4:
                    self.anim_transition_spin.setValue(float(cfg["transition_seconds"]))
            if hasattr(self, "anim_delay_spin"):
                if abs(self.anim_delay_spin.value() - cfg["delay_seconds"]) > 1e-4:
                    self.anim_delay_spin.setValue(float(cfg["delay_seconds"]))
            if hasattr(self, "anim_path_combo"):
                pi = self.anim_path_combo.findData(cfg["path_mode"])
                if pi >= 0 and self.anim_path_combo.currentIndex() != pi:
                    self.anim_path_combo.setCurrentIndex(pi)
            if hasattr(self, "anim_easing_combo"):
                ei = self.anim_easing_combo.findData(cfg["easing"])
                if ei >= 0 and self.anim_easing_combo.currentIndex() != ei:
                    self.anim_easing_combo.setCurrentIndex(ei)

            playing = bool(getattr(self, "_anim_playing", False))
            if hasattr(self, "anim_play_btn"):
                self.anim_play_btn.setText("⏸ Pause" if playing else "▶ Play")
                self.anim_play_btn.setEnabled(tl.scene_count >= 2 or playing)
            if hasattr(self, "anim_play_act"):
                self.anim_play_act.setText("Pause Walkthrough" if playing else "Play / Pause Walkthrough")
            if hasattr(self, "anim_stop_btn"):
                self.anim_stop_btn.setEnabled(playing or bool(getattr(self, "_anim_paused", False)))
            if hasattr(self, "anim_export_btn"):
                self.anim_export_btn.setEnabled(tl.scene_count >= 1)
            if hasattr(self, "anim_scene_count_lbl"):
                n = tl.scene_count
                total_scenes = len(getattr(self.project, "scenes", []))
                if total_scenes > n:
                    self.anim_scene_count_lbl.setText(f"{n}/{total_scenes} active")
                else:
                    self.anim_scene_count_lbl.setText(f"{n} scene{'s' if n != 1 else ''}")

            if sample is None and tl.keyframes:
                sample = sample_camera_at(tl, getattr(self, "_anim_time_s", 0.0))

            if hasattr(self, "anim_scrubber"):
                self.anim_scrubber.setEnabled(dur > 0.0 and tl.scene_count >= 2)
                if dur > 0.0:
                    cur_t = sample.time_s if sample is not None else min(dur, max(0.0, getattr(self, "_anim_time_s", 0.0)))
                    pos = int(round((cur_t / dur) * _SCRUB_MAX))
                    self.anim_scrubber.setValue(min(_SCRUB_MAX, max(0, pos)))
                else:
                    self.anim_scrubber.setValue(0)

            if hasattr(self, "anim_time_lbl"):
                if tl.scene_count == 0:
                    self.anim_time_lbl.setText("00:00.0 / 00:00.0 · Add 2+ scenes")
                elif tl.scene_count == 1:
                    self.anim_time_lbl.setText(f"00:00.0 / {format_timecode(dur)} · {tl.keyframes[0].name} (add 1 more)")
                else:
                    cur_t = sample.time_s if sample is not None else getattr(self, "_anim_time_s", 0.0)
                    sc_name = sample.scene_name if sample is not None else tl.keyframes[0].name
                    self.anim_time_lbl.setText(f"{format_timecode(cur_t)} / {format_timecode(dur)} · {sc_name}")
        finally:
            self._anim_syncing_ui = prev_sync

    # ------------------------------------------------------------------ playback controls
    def is_walkthrough_playing(self) -> bool:
        """Return True while walkthrough playback is actively running."""
        return bool(getattr(self, "_anim_playing", False))

    def play_walkthrough(self) -> bool:
        """Start or resume smooth scene-to-scene walkthrough playback."""
        self._init_animation_tools()
        tl = self.walkthrough_timeline()
        if tl.scene_count < 2:
            self.statusBar().showMessage(
                "Add at least 2 included scenes to play a walkthrough animation.", 5000
            )
            self._sync_walkthrough_ui()
            return False

        # Stop any single-scene fly-over transition so they don't fight over the camera
        if getattr(self, "_scene_timer", None) is not None:
            self._scene_timer.stop()

        if self._anim_saved_camera is None:
            self._anim_saved_camera = self._camera_state()

        dur = total_duration(tl)
        if not self._anim_paused or (not tl.settings.loop and self._anim_time_s >= dur - 1e-6):
            self._anim_time_s = 0.0

        self._anim_playing = True
        self._anim_paused = False
        self._anim_last_tick = time.monotonic()

        sample = sample_camera_at(tl, self._anim_time_s)
        if sample is not None:
            self._apply_walkthrough_sample(sample)
        self._anim_timer.start()
        self._sync_walkthrough_ui(sample)
        self.statusBar().showMessage("Walkthrough playback started · Shift+F9 to pause", 4000)
        return True

    def pause_walkthrough(self) -> None:
        """Pause walkthrough playback at the current timestamp."""
        if not getattr(self, "_anim_playing", False):
            return
        self._anim_timer.stop()
        self._anim_playing = False
        self._anim_paused = True
        self._anim_last_tick = None
        self._sync_walkthrough_ui()
        self.statusBar().showMessage("Walkthrough paused", 3000)

    def toggle_walkthrough_play(self) -> bool:
        """Toggle between Play and Pause."""
        if self.is_walkthrough_playing():
            self.pause_walkthrough()
            return False
        return self.play_walkthrough()

    def stop_walkthrough(self, restore_camera: bool = True) -> None:
        """Stop walkthrough playback, reset playhead to 0, and optionally restore camera."""
        if getattr(self, "_anim_timer", None) is not None:
            self._anim_timer.stop()
        saved = getattr(self, "_anim_saved_camera", None)
        was_active = bool(getattr(self, "_anim_playing", False) or getattr(self, "_anim_paused", False) or saved is not None)
        self._anim_playing = False
        self._anim_paused = False
        self._anim_time_s = 0.0
        self._anim_last_tick = None
        self._anim_saved_camera = None
        if restore_camera and saved is not None:
            try:
                self._set_camera(saved)
            except Exception:
                pass
        self._sync_walkthrough_ui()
        if was_active:
            self.statusBar().showMessage("Walkthrough stopped", 3000)

    def scrub_walkthrough(self, time_s: float) -> CameraSample | None:
        """Jump directly to *time_s* seconds on the walkthrough timeline and apply the camera."""
        self._init_animation_tools()
        tl = self.walkthrough_timeline()
        if not tl.keyframes:
            return None
        if self._anim_saved_camera is None:
            self._anim_saved_camera = self._camera_state()
        if self._anim_playing:
            self._anim_timer.stop()
            self._anim_playing = False
            self._anim_paused = True
            self._anim_last_tick = None
        else:
            self._anim_paused = True

        dur = total_duration(tl)
        if dur > 0.0:
            self._anim_time_s = (float(time_s) % dur) if tl.settings.loop else min(dur, max(0.0, float(time_s)))
        else:
            self._anim_time_s = 0.0

        sample = sample_camera_at(tl, self._anim_time_s)
        if sample is not None:
            self._apply_walkthrough_sample(sample)
        self._sync_walkthrough_ui(sample)
        return sample

    def _on_scrubber_changed(self, value: int):
        if getattr(self, "_anim_syncing_ui", False):
            return
        tl = self.walkthrough_timeline()
        dur = total_duration(tl)
        if dur <= 0.0 or tl.scene_count < 2:
            return
        target_t = (float(value) / float(_SCRUB_MAX)) * dur
        self.scrub_walkthrough(target_t)

    def _on_walkthrough_tick(self):
        if not self._anim_playing:
            self._anim_timer.stop()
            return
        tl = self.walkthrough_timeline()
        dur = total_duration(tl)
        if tl.scene_count < 2 or dur <= 0.0:
            self.stop_walkthrough(restore_camera=True)
            return

        now = time.monotonic()
        dt = 0.0 if self._anim_last_tick is None else min(0.25, max(0.0, now - self._anim_last_tick))
        self._anim_last_tick = now
        self._anim_time_s += dt

        if tl.settings.loop:
            self._anim_time_s = self._anim_time_s % dur
            sample = sample_camera_at(tl, self._anim_time_s)
            if sample is not None:
                self._apply_walkthrough_sample(sample)
            self._sync_walkthrough_ui(sample)
            return

        if self._anim_time_s >= dur:
            self._anim_time_s = dur
            sample = sample_camera_at(tl, dur)
            if sample is not None:
                self._apply_walkthrough_sample(sample)
            self._anim_timer.stop()
            self._anim_playing = False
            self._anim_paused = True
            self._anim_last_tick = None
            self._sync_walkthrough_ui(sample)
            self.statusBar().showMessage("Walkthrough finished", 4000)
            return

        sample = sample_camera_at(tl, self._anim_time_s)
        if sample is not None:
            self._apply_walkthrough_sample(sample)
        self._sync_walkthrough_ui(sample)

    def _apply_walkthrough_sample(self, sample: CameraSample):
        self._set_camera(sample.to_camera_dict())
        self._current_scene = sample.scene_index
        if hasattr(self, "_refresh_scenes_bar"):
            self._refresh_scenes_bar()

    # ------------------------------------------------------------------ frame capture & export
    def _capture_walkthrough_frame(self, resolution: tuple[int, int] | None = None) -> np.ndarray:
        """Capture the current 3D plotter view as an HxWx3 uint8 RGB numpy array."""
        arr: np.ndarray | None = None
        try:
            shot = self.plotter.screenshot(return_img=True)
            if shot is not None:
                raw = np.asarray(shot)
                if raw.ndim == 3 and raw.shape[0] > 0 and raw.shape[1] > 0:
                    arr = np.ascontiguousarray(raw[..., :3], dtype=np.uint8)
        except Exception:
            arr = None

        if arr is None:
            # Fallback to Qt widget grab (works cleanly even in pure offscreen Qt tests)
            pm = self.plotter.interactor.grab()
            arr = _qimage_to_rgb(pm.toImage())

        if resolution is not None:
            arr = _resize_rgb(arr, resolution)
        return arr

    def export_walkthrough_frames(
        self,
        out_path: str | Path,
        *,
        fps: int | None = None,
        resolution: tuple[int, int] | None = None,
        progress_cb: Callable[[int, int], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> Path | None:
        """Render every frame of the walkthrough timeline and write GIF / PNG sequence / MP4.

        Always restores the user's original camera when finished, cancelled, or on error.
        """
        self._init_animation_tools()
        if self._anim_playing:
            self.stop_walkthrough(restore_camera=False)

        tl = self.walkthrough_timeline()
        if not tl.keyframes:
            raise ValueError("Cannot export walkthrough: no included scenes found.")

        rate = int(fps) if fps is not None else int(tl.settings.fps)
        times = frame_times(tl, fps=rate)
        total = len(times)
        orig_camera = self._camera_state()
        frames: list[np.ndarray] = []

        try:
            for idx, t in enumerate(times, start=1):
                if cancel_check is not None and cancel_check():
                    raise _WalkthroughExportCancelled()
                sample = sample_camera_at(tl, t)
                if sample is not None:
                    self._set_camera(sample.to_camera_dict())
                frames.append(self._capture_walkthrough_frame(resolution))
                if progress_cb is not None:
                    progress_cb(idx, total)
                app = QtWidgets.QApplication.instance()
                if app is not None:
                    app.processEvents()
        except _WalkthroughExportCancelled:
            return None
        finally:
            self._set_camera(orig_camera)

        out = export_frames_to_media(frames, out_path, fps=rate, loop=tl.settings.loop)
        if out is not None and hasattr(self, "_pet_react"):
            self._pet_react("export")
        return out

    def open_export_walkthrough_dialog(self) -> int | None:
        """Open the Export Walkthrough Animation dialog."""
        self._init_animation_tools()
        tl = self.walkthrough_timeline()
        if tl.scene_count < 1:
            QtWidgets.QMessageBox.information(
                self,
                "No Scenes to Export",
                "Add at least one scene (preferably 2 or more) before exporting a walkthrough animation.",
            )
            return None
        if self._anim_playing:
            self.pause_walkthrough()
        dlg = ExportWalkthroughDialog(self, self)
        self._export_walkthrough_dialog = dlg
        return dlg.exec()
