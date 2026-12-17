"""SketchUp-style Extension Manager Dialog, Python Console (Ruby Console equivalent),
and ``ExtensionManagerTools`` MainWindow mixin for PostTerra SketchMapper.

100% offline PySide6 UI layered cleanly onto ``☰ Extensions``, ``Find a tool…``,
and the CAD Command Bar without altering SketchMapper's default theme or layout.
"""
from __future__ import annotations

import ast
import contextlib
import io
import traceback
from pathlib import Path
from typing import Any

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from ..builtin_plugins import register_builtin_plugins
from ..plugins import (
    PLUGIN_CATEGORIES,
    PluginAPI,
    PluginError,
    PluginManager,
    PluginMenuItem,
    PluginRecord,
    UnsupportedRubyExtensionError,
)
from . import theme as th

__all__ = [
    "EXTENSION_FILE_FILTER",
    "CATEGORY_FILTERS",
    "ExtensionManagerDialog",
    "PythonConsoleDialog",
    "ExtensionManagerTools",
]

EXTENSION_FILE_FILTER = (
    "PostTerra Extensions (*.ptx *.zip *.py);;"
    "SketchUp Extensions (*.rbz);;"
    "All files (*)"
)

CATEGORY_FILTERS: tuple[str, ...] = (
    "All",
    *PLUGIN_CATEGORIES,
    "User Plugins",
)


def _detect_theme_name(win: Any = None, explicit: str | None = None) -> str:
    if explicit:
        low = str(explicit).strip().lower()
        if low in th.THEMES:
            return low
    for attr in ("theme_name", "_theme_name"):
        val = getattr(win, attr, None)
        if isinstance(val, str) and val.strip().lower() in th.THEMES:
            return val.strip().lower()
    try:
        return "contrast" if th.is_contrast(th.active()) else th.active().base
    except Exception:
        return "light"


def _theme_colors(theme_name: str) -> dict[str, str]:
    p = dict(th.palette(theme_name))
    dark = theme_name in ("dark", "contrast") or th.qcolor(p.get("panel", "#ffffff")).lightness() < 128
    contrast = theme_name == "contrast"
    if contrast:
        err_bg, err_fg, err_bd = "#450a0a", "#ff8080", "#ff6b6b"
        user_bg, user_fg = "#003a00", "#7dff7d"
    elif dark:
        err_bg, err_fg, err_bd = "#441c21", "#fda4af", "#7f1d1d"
        user_bg, user_fg = "#1d3a2d", "#86efac"
    else:
        err_bg, err_fg, err_bd = "#fee2e2", "#991b1b", "#fca5a5"
        user_bg, user_fg = "#dcfce7", "#166534"
    return {
        "bg": p.get("bg", "#ffffff"),
        "panel": p.get("panel", "#fafaf8"),
        "field": p.get("field", "#ffffff"),
        "line": p.get("line", "#d3d1c7"),
        "text": p.get("text", "#2c2c2a"),
        "muted": p.get("muted", "#6b6a65"),
        "accent": p.get("accent", "#185fa5"),
        "accent_hover": p.get("accent_hover", "#134d86"),
        "accent_soft": p.get("accent_soft", "#e6f1fb"),
        "accent_text": p.get("accent_text", "#0c447c"),
        "on_accent": p.get("on_accent", "#ffffff"),
        "chip": p.get("chip", "#f1efe8"),
        "ok": p.get("ok", "#eaf3de"),
        "ok_text": p.get("ok_text", "#27500a"),
        "err_bg": err_bg,
        "err_fg": err_fg,
        "err_bd": err_bd,
        "user_bg": user_bg,
        "user_fg": user_fg,
        "dark": "1" if dark else "0",
    }


def _make_badge(text: str, bg: str, fg: str, border: str = "transparent", tooltip: str = "") -> QtWidgets.QLabel:
    lbl = QtWidgets.QLabel(text)
    lbl.setAlignment(Qt.AlignCenter)
    lbl.setStyleSheet(
        f"QLabel {{ background: {bg}; color: {fg}; border: 1px solid {border}; "
        "border-radius: 9px; padding: 1px 8px; font-size: 11px; font-weight: 600; }}"
    )
    if tooltip:
        lbl.setToolTip(tooltip)
    return lbl


def _show_ruby_notice(parent: QtWidgets.QWidget | None, exc: UnsupportedRubyExtensionError) -> None:
    rb_note = ""
    if exc.rb_files:
        preview = ", ".join(exc.rb_files[:8])
        if len(exc.rb_files) > 8:
            preview += f", … (+{len(exc.rb_files) - 8} more)"
        rb_note = f"\n\nDetected Ruby (.rb) files:\n{preview}"
    body = (
        "SketchUp .rbz packages contain Ruby scripts, which cannot run directly in "
        "PostTerra SketchMapper.\n\n"
        "PostTerra SketchMapper uses native Python extensions (.ptx, .zip, or .py) instead.\n\n"
        "Built-in SketchUp-equivalent extensions already included in SketchMapper:\n"
        "• Solid Inspector (Check Solid & Fix Solid)\n"
        "• RoundCorner & Bevel\n"
        "• Pipe & Copy Along Path\n"
        "• Curtain Wall & Lattice\n"
        "• 1001bit Architectural Tools (Grid Array, Divide Edges, Wall Louvres, Sunshades, Jali Screens, Roof Rafters, Drop to Ground)\n"
        "• CleanUp³ (Purge Unused, Simplify Collinear Vertices, Remove Tiny)\n"
        "• Selection Toys (Invert Selection, Select Buildings/Models, Deselect Locked)\n"
        "• Material Area & Volume Calculator (m² / m³ + CSV Export)\n"
        "• Joint Push Pull (Normal Push-Pull, Vector Push-Pull, Shell / Thicken)\n"
        "• JHS Powerbar (Randomize Scale/Rotation, Mirror X/Y/Z, Drop to Terrain, Extrude Along Vector)\n"
        "• Kitchen & Interior Designer (Click-to-Change Modular Kitchen, Wardrobe, POP / Cove False Ceiling)\n\n"
        "Tip: Click 'Create Sample Plugin…' or open 'Python Console…' to write your own Python tools!"
        f"{rb_note}"
    )
    QtWidgets.QMessageBox.information(parent, "SketchUp Ruby (.rbz) Extension", body)


class _ExtensionRowWidget(QtWidgets.QFrame):
    """Single extension entry inside ``ExtensionManagerDialog.ext_list``."""

    toggled_extension = QtCore.Signal(str, bool)
    details_requested = QtCore.Signal(str)
    uninstall_requested = QtCore.Signal(str)

    def __init__(self, record: PluginRecord, colors: dict[str, str], parent=None) -> None:
        super().__init__(parent)
        self.plugin_id = record.id
        self.record = record
        self.setObjectName(f"ExtRow_{record.id}")
        self.setFrameShape(QtWidgets.QFrame.NoFrame)

        root = QtWidgets.QHBoxLayout(self)
        root.setContentsMargins(10, 8, 10, 8)
        root.setSpacing(10)

        self.enable_chk = QtWidgets.QCheckBox()
        self.enable_chk.setObjectName(f"ExtEnable_{record.id}")
        self.enable_chk.setProperty("plugin_id", record.id)
        self.enable_chk.setChecked(bool(record.enabled))
        self.enable_chk.setToolTip(f"Enable or disable {record.name}")
        self.enable_chk.setCursor(Qt.PointingHandCursor)
        self.enable_chk.toggled.connect(lambda on, pid=record.id: self.toggled_extension.emit(pid, bool(on)))
        root.addWidget(self.enable_chk, 0, Qt.AlignTop)

        body = QtWidgets.QVBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(3)

        top_line = QtWidgets.QHBoxLayout()
        top_line.setContentsMargins(0, 0, 0, 0)
        top_line.setSpacing(6)

        self.name_label = QtWidgets.QLabel(record.name)
        self.name_label.setStyleSheet(f"font-weight: 700; font-size: 13px; color: {colors['text']};")
        top_line.addWidget(self.name_label)

        ver_txt = f"v{record.version}" if record.version else "v1.0.0"
        self.version_label = QtWidgets.QLabel(ver_txt)
        self.version_label.setStyleSheet(f"font-size: 11px; color: {colors['muted']};")
        top_line.addWidget(self.version_label)

        if record.author:
            self.author_label = QtWidgets.QLabel(f"by {record.author}")
            self.author_label.setStyleSheet(f"font-size: 11px; color: {colors['muted']};")
            top_line.addWidget(self.author_label)

        self.category_badge = _make_badge(
            record.category or "General",
            colors["chip"],
            colors["text"],
            colors["line"],
        )
        top_line.addWidget(self.category_badge)

        if record.error:
            self.source_badge = _make_badge(
                "Error",
                colors["err_bg"],
                colors["err_fg"],
                colors["err_bd"],
                tooltip=record.error,
            )
        elif record.builtin:
            self.source_badge = _make_badge(
                "Built-in",
                colors["accent_soft"],
                colors["accent_text"],
                colors["line"],
                tooltip="Included with PostTerra SketchMapper",
            )
        else:
            self.source_badge = _make_badge(
                "User Plugin",
                colors["user_bg"],
                colors["user_fg"],
                colors["line"],
                tooltip=record.source_path or "Installed user plugin",
            )
        top_line.addWidget(self.source_badge)
        top_line.addStretch(1)
        body.addLayout(top_line)

        desc_text = record.description or "(No description provided.)"
        if record.error:
            first_line = record.error.splitlines()[0]
            desc_text = f"Error: {first_line}"
        self.desc_label = QtWidgets.QLabel(desc_text)
        self.desc_label.setWordWrap(True)
        self.desc_label.setStyleSheet(
            f"font-size: 12px; color: {colors['err_fg'] if record.error else colors['muted']};"
        )
        if record.error:
            self.desc_label.setToolTip(record.error)
        body.addWidget(self.desc_label)

        root.addLayout(body, 1)

        actions = QtWidgets.QHBoxLayout()
        actions.setContentsMargins(0, 0, 0, 0)
        actions.setSpacing(6)

        self.details_btn = QtWidgets.QPushButton("Details")
        self.details_btn.setObjectName(f"ExtDetails_{record.id}")
        self.details_btn.setCursor(Qt.PointingHandCursor)
        self.details_btn.setFixedHeight(26)
        self.details_btn.clicked.connect(lambda _=False, pid=record.id: self.details_requested.emit(pid))
        actions.addWidget(self.details_btn)

        self.uninstall_btn = QtWidgets.QPushButton("Uninstall")
        self.uninstall_btn.setObjectName(f"ExtUninstall_{record.id}")
        self.uninstall_btn.setFixedHeight(26)
        self.uninstall_btn.setEnabled(not record.builtin)
        if record.builtin:
            self.uninstall_btn.setToolTip("Built-in extensions cannot be uninstalled (uncheck to disable).")
        else:
            self.uninstall_btn.setCursor(Qt.PointingHandCursor)
            self.uninstall_btn.setToolTip(f"Uninstall {record.name}")
        self.uninstall_btn.clicked.connect(lambda _=False, pid=record.id: self.uninstall_requested.emit(pid))
        actions.addWidget(self.uninstall_btn)

        root.addLayout(actions, 0)

        self.setStyleSheet(
            f"QFrame#ExtRow_{record.id} {{ background: {colors['field']}; "
            f"border: 1px solid {colors['line']}; border-radius: 8px; }}"
        )


class _ExtensionDetailsDialog(QtWidgets.QDialog):
    """Read-only details sheet for a single ``PluginRecord``."""

    def __init__(self, record: PluginRecord, theme_name: str, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("ExtensionDetailsDialog")
        self.setWindowTitle(f"Extension Details — {record.name}")
        self.resize(520, 400)
        c = _theme_colors(theme_name)

        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(10)

        title = QtWidgets.QLabel(f"{record.name}  v{record.version}")
        title.setStyleSheet(f"font-size: 16px; font-weight: 700; color: {c['text']};")
        lay.addWidget(title)

        form = QtWidgets.QFormLayout()
        form.setSpacing(6)
        status_str = (
            f"Error: {record.error}"
            if record.error
            else ("Enabled & Loaded" if (record.enabled and record.loaded) else "Disabled")
        )
        source_str = "Built-in" if record.builtin else (record.source_path or "User Plugin")
        form.addRow("Plugin ID:", QtWidgets.QLabel(record.id))
        form.addRow("Author:", QtWidgets.QLabel(record.author or "—"))
        form.addRow("Category:", QtWidgets.QLabel(record.category or "General"))
        form.addRow("Source:", QtWidgets.QLabel(source_str))
        if record.entry:
            form.addRow("Entry point:", QtWidgets.QLabel(record.entry))
        form.addRow("Status:", QtWidgets.QLabel(status_str))
        lay.addLayout(form)

        info = QtWidgets.QPlainTextEdit(readOnly=True)
        lines: list[str] = []
        if record.description:
            lines.append(record.description)
            lines.append("")
        if record.menu_items:
            lines.append("Menu Items:")
            for mi in record.menu_items:
                prefix = f"{mi.submenu} › " if mi.submenu else ""
                sc = f"  [{mi.shortcut}]" if mi.shortcut else ""
                lines.append(f"  • {prefix}{mi.label}{sc}")
            lines.append("")
        if record.commands:
            lines.append("CAD Commands:")
            for cmd in record.commands:
                desc = f" — {cmd.help_text}" if cmd.help_text else ""
                lines.append(f"  • {cmd.name}{desc}")
            lines.append("")
        if record.error:
            lines.append("Last Error:")
            lines.append(record.error)
        info.setPlainText("\n".join(lines).strip() or "No extra details available.")
        lay.addWidget(info, 1)

        btns = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close)
        btns.rejected.connect(self.close)
        btns.accepted.connect(self.close)
        lay.addWidget(btns)


class ExtensionManagerDialog(QtWidgets.QDialog):
    """SketchUp-style Extension Manager for built-in and user Python extensions."""

    def __init__(
        self,
        manager: PluginManager,
        host_window: Any = None,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent or (host_window if isinstance(host_window, QtWidgets.QWidget) else None))
        self.manager = manager
        self.host_window = host_window
        self._refreshing = False
        self._row_checkboxes: dict[str, QtWidgets.QCheckBox] = {}
        self._row_widgets: dict[str, _ExtensionRowWidget] = {}
        self._theme_name = _detect_theme_name(host_window)

        self.setObjectName("ExtensionManagerDialog")
        self.setWindowTitle("Extension Manager — PostTerra SketchMapper")
        self.resize(820, 580)
        self.setMinimumSize(640, 420)

        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)

        # ---- Header: title + summary
        title_row = QtWidgets.QHBoxLayout()
        title_row.setContentsMargins(0, 0, 0, 0)
        title_col = QtWidgets.QVBoxLayout()
        title_col.setContentsMargins(0, 0, 0, 0)
        title_col.setSpacing(2)
        self._title_lbl = QtWidgets.QLabel("Extension Manager")
        self._title_lbl.setStyleSheet("font-size: 16px; font-weight: 700;")
        self._sub_lbl = QtWidgets.QLabel(
            "Enable or disable built-in SketchUp-equivalent tools and install custom Python extensions (.ptx, .zip, .py)."
        )
        self._sub_lbl.setWordWrap(True)
        title_col.addWidget(self._title_lbl)
        title_col.addWidget(self._sub_lbl)
        title_row.addLayout(title_col, 1)

        self.summary_label = QtWidgets.QLabel("0 enabled / 0 installed")
        self.summary_label.setObjectName("ExtSummaryLabel")
        self.summary_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        title_row.addWidget(self.summary_label, 0, Qt.AlignTop)
        root.addLayout(title_row)

        # ---- Filter row: search + category
        filter_row = QtWidgets.QHBoxLayout()
        filter_row.setContentsMargins(0, 0, 0, 0)
        filter_row.setSpacing(8)

        self.search_edit = QtWidgets.QLineEdit()
        self.search_edit.setObjectName("ExtSearchEdit")
        self.search_edit.setPlaceholderText("Search extensions by name, author, category, or description…")
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.textChanged.connect(lambda _t: self.refresh())
        filter_row.addWidget(self.search_edit, 1)

        self.category_combo = QtWidgets.QComboBox()
        self.category_combo.setObjectName("ExtCategoryCombo")
        self.category_combo.addItems(list(CATEGORY_FILTERS))
        self.category_combo.setMinimumWidth(150)
        self.category_combo.currentTextChanged.connect(lambda _t: self.refresh())
        filter_row.addWidget(self.category_combo, 0)
        root.addLayout(filter_row)

        # ---- Scrollable extension list
        self.ext_list = QtWidgets.QListWidget()
        self.ext_list.setObjectName("ExtList")
        self.ext_list.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.ext_list.setVerticalScrollMode(QtWidgets.QAbstractItemView.ScrollPerPixel)
        self.ext_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.ext_list.setSpacing(6)
        self.ext_list.setUniformItemSizes(False)
        self.ext_list.itemDoubleClicked.connect(self._on_item_double_clicked)
        root.addWidget(self.ext_list, 1)

        # ---- Bottom action bar
        bottom = QtWidgets.QHBoxLayout()
        bottom.setContentsMargins(0, 2, 0, 0)
        bottom.setSpacing(6)

        self.install_btn = QtWidgets.QPushButton("Install Extension…")
        self.install_btn.setObjectName("ExtInstallBtn")
        self.install_btn.setCursor(Qt.PointingHandCursor)
        self.install_btn.setToolTip("Install a .ptx, .zip, or .py Python extension")
        self.install_btn.clicked.connect(self._on_install_clicked)
        bottom.addWidget(self.install_btn)

        self.sample_btn = QtWidgets.QPushButton("Create Sample Plugin…")
        self.sample_btn.setObjectName("ExtSampleBtn")
        self.sample_btn.setCursor(Qt.PointingHandCursor)
        self.sample_btn.setToolTip("Generate a ready-to-run starter Python extension in your plugins folder")
        self.sample_btn.clicked.connect(self._on_create_sample_clicked)
        bottom.addWidget(self.sample_btn)

        self.folder_btn = QtWidgets.QPushButton("Open Plugins Folder")
        self.folder_btn.setObjectName("ExtFolderBtn")
        self.folder_btn.setCursor(Qt.PointingHandCursor)
        self.folder_btn.setToolTip("Open the user plugins directory in your file manager")
        self.folder_btn.clicked.connect(self._on_open_folder_clicked)
        bottom.addWidget(self.folder_btn)

        self.console_btn = QtWidgets.QPushButton("Python Console…")
        self.console_btn.setObjectName("ExtConsoleBtn")
        self.console_btn.setCursor(Qt.PointingHandCursor)
        self.console_btn.setToolTip("Open the interactive Python Console (Ruby Console equivalent)")
        self.console_btn.clicked.connect(self._on_console_clicked)
        bottom.addWidget(self.console_btn)

        bottom.addStretch(1)

        self.reload_btn = QtWidgets.QPushButton("Reload")
        self.reload_btn.setObjectName("ExtReloadBtn")
        self.reload_btn.setCursor(Qt.PointingHandCursor)
        self.reload_btn.setToolTip("Re-scan the plugins folder and reload all enabled extensions")
        self.reload_btn.clicked.connect(self._on_reload_clicked)
        bottom.addWidget(self.reload_btn)

        self.close_btn = QtWidgets.QPushButton("Close")
        self.close_btn.setObjectName("ExtCloseBtn")
        self.close_btn.setCursor(Qt.PointingHandCursor)
        self.close_btn.clicked.connect(self.close)
        bottom.addWidget(self.close_btn)

        root.addLayout(bottom)

        self.apply_theme(self._theme_name)
        self.refresh()

    # ------------------------------------------------------------------ theme
    def apply_theme(self, theme_name: str | None = None) -> None:
        self._theme_name = _detect_theme_name(self.host_window, theme_name)
        c = _theme_colors(self._theme_name)
        self.setStyleSheet(
            f"QDialog#ExtensionManagerDialog {{ background: {c['panel']}; color: {c['text']}; }}"
            f"QListWidget#ExtList {{ background: {c['bg']}; border: 1px solid {c['line']}; "
            "border-radius: 10px; padding: 6px; outline: 0; }}"
            f"QListWidget#ExtList::item {{ background: transparent; border: none; padding: 0px; }}"
            f"QListWidget#ExtList::item:selected {{ background: transparent; }}"
            f"QLineEdit#ExtSearchEdit, QComboBox#ExtCategoryCombo {{ "
            f"background: {c['field']}; color: {c['text']}; border: 1px solid {c['line']}; "
            "border-radius: 6px; padding: 5px 8px; }"
            f"QPushButton#ExtInstallBtn {{ background: {c['accent']}; color: {c['on_accent']}; "
            "border: none; border-radius: 6px; padding: 6px 12px; font-weight: 600; }}"
            f"QPushButton#ExtInstallBtn:hover {{ background: {c['accent_hover']}; }}"
        )
        self._sub_lbl.setStyleSheet(f"font-size: 12px; color: {c['muted']};")
        self.summary_label.setStyleSheet(
            f"font-size: 12px; font-weight: 600; color: {c['accent_text']}; "
            f"background: {c['accent_soft']}; border: 1px solid {c['line']}; "
            "border-radius: 10px; padding: 3px 10px;"
        )
        self.refresh()

    # ------------------------------------------------------------------ list / lookup helpers
    def checkbox_for(self, plugin_id: str) -> QtWidgets.QCheckBox | None:
        return self._row_checkboxes.get(plugin_id)

    def row_widget_for(self, plugin_id: str) -> _ExtensionRowWidget | None:
        return self._row_widgets.get(plugin_id)

    def _matches_filter(self, rec: PluginRecord, query: str, category: str) -> bool:
        if category == "User Plugins":
            if rec.builtin:
                return False
        elif category and category != "All":
            if (rec.category or "General").lower() != category.lower():
                return False
        if not query:
            return True
        hay = " ".join(
            [
                rec.id,
                rec.name,
                rec.version,
                rec.author,
                rec.category,
                rec.description,
                rec.error,
                "built-in" if rec.builtin else "user plugin",
            ]
        ).lower()
        return all(tok in hay for tok in query.split())

    def refresh(self) -> None:
        if self._refreshing:
            return
        self._refreshing = True
        try:
            records = self.manager.records()
            total = len(records)
            enabled_count = sum(1 for r in records if r.enabled)
            self.summary_label.setText(f"{enabled_count} enabled / {total} installed")

            query = self.search_edit.text().strip().lower()
            category = self.category_combo.currentText()
            colors = _theme_colors(self._theme_name)

            scroll_val = self.ext_list.verticalScrollBar().value()
            self.ext_list.clear()
            self._row_checkboxes.clear()
            self._row_widgets.clear()

            shown = 0
            for rec in records:
                if not self._matches_filter(rec, query, category):
                    continue
                shown += 1
                item = QtWidgets.QListWidgetItem()
                item.setData(Qt.UserRole, rec.id)
                row = _ExtensionRowWidget(rec, colors, self.ext_list)
                row.toggled_extension.connect(self._on_toggle_extension)
                row.details_requested.connect(self._on_details_requested)
                row.uninstall_requested.connect(self._on_uninstall_requested)
                hint = row.sizeHint()
                item.setSizeHint(QtCore.QSize(max(hint.width(), 420), max(hint.height(), 64)))
                self.ext_list.addItem(item)
                self.ext_list.setItemWidget(item, row)
                self._row_checkboxes[rec.id] = row.enable_chk
                self._row_widgets[rec.id] = row

            if shown == 0:
                empty = QtWidgets.QListWidgetItem("No extensions match the current filter.")
                empty.setFlags(Qt.NoItemFlags)
                empty.setTextAlignment(Qt.AlignCenter)
                empty.setSizeHint(QtCore.QSize(300, 48))
                self.ext_list.addItem(empty)

            self.ext_list.verticalScrollBar().setValue(scroll_val)
        finally:
            self._refreshing = False

    # ------------------------------------------------------------------ actions
    def _on_toggle_extension(self, plugin_id: str, enabled: bool) -> None:
        if self._refreshing:
            return
        try:
            rec = self.manager.set_enabled(plugin_id, enabled)
            if rec.error:
                QtWidgets.QMessageBox.warning(
                    self,
                    "Extension Error",
                    f"'{rec.name}' encountered an error while loading:\n\n{rec.error}",
                )
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "Extension Error", str(exc))
        self.refresh()

    def _on_item_double_clicked(self, item: QtWidgets.QListWidgetItem) -> None:
        pid = item.data(Qt.UserRole)
        if pid:
            self._on_details_requested(str(pid))

    def _on_details_requested(self, plugin_id: str) -> None:
        rec = self.manager.get(plugin_id)
        if rec is None:
            return
        dlg = _ExtensionDetailsDialog(rec, self._theme_name, self)
        dlg.exec()

    def _on_uninstall_requested(self, plugin_id: str) -> None:
        rec = self.manager.get(plugin_id)
        if rec is None or rec.builtin:
            return
        ans = QtWidgets.QMessageBox.question(
            self,
            "Uninstall Extension",
            f"Uninstall '{rec.name}' and delete its files from the plugins folder?",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
            QtWidgets.QMessageBox.No,
        )
        if ans != QtWidgets.QMessageBox.Yes:
            return
        try:
            self.manager.uninstall_extension(plugin_id)
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "Uninstall Failed", str(exc))
        self.refresh()

    def install_from_path(self, path: str | Path) -> PluginRecord | None:
        """Install an extension file and show friendly feedback for ``.rbz`` or errors."""
        try:
            rec = self.manager.install_extension(path)
        except UnsupportedRubyExtensionError as exc:
            _show_ruby_notice(self, exc)
            return None
        except PluginError as exc:
            QtWidgets.QMessageBox.warning(self, "Install Extension Failed", str(exc))
            return None
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "Install Extension Failed", f"{type(exc).__name__}: {exc}")
            return None

        self.refresh()
        if rec.error:
            QtWidgets.QMessageBox.warning(
                self,
                "Extension Installed with Errors",
                f"Installed '{rec.name}', but it failed to load:\n\n{rec.error}",
            )
        else:
            win = self.host_window
            if win is not None and callable(getattr(win, "statusBar", None)):
                win.statusBar().showMessage(f"Installed extension '{rec.name}' v{rec.version}", 6000)
        return rec

    def _on_install_clicked(self) -> None:
        start_dir = str(self.manager.plugins_dir if self.manager.plugins_dir.is_dir() else Path.home())
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Install Extension",
            start_dir,
            EXTENSION_FILE_FILTER,
        )
        if not path:
            return
        self.install_from_path(path)

    def _on_create_sample_clicked(self) -> None:
        name, ok = QtWidgets.QInputDialog.getText(
            self,
            "Create Sample Plugin",
            "Plugin display name:",
            QtWidgets.QLineEdit.Normal,
            "My Custom Tool",
        )
        if not ok or not name.strip():
            return
        try:
            created_dir = self.manager.create_sample_plugin(name.strip())
            self.manager.reload_all()
            rec = next(
                (
                    r
                    for r in self.manager.records()
                    if r.source_path and Path(r.source_path).resolve() == created_dir.resolve()
                ),
                None,
            )
            if rec is not None and not rec.enabled:
                self.manager.set_enabled(rec.id, True)
            self.refresh()
            QtWidgets.QMessageBox.information(
                self,
                "Sample Plugin Created",
                f"Created and enabled sample plugin '{name.strip()}'.\n\n"
                f"Folder:\n{created_dir}\n\n"
                "Its menu item is now available under ☰ Extensions and its CAD command is ready to run.",
            )
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "Create Sample Plugin Failed", str(exc))

    def _on_open_folder_clicked(self) -> None:
        folder = self.manager.ensure_plugins_dir()
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(folder)))

    def _on_console_clicked(self) -> None:
        win = self.host_window
        if win is not None and callable(getattr(win, "open_python_console", None)):
            win.open_python_console()
            return
        if getattr(self, "_standalone_console", None) is None:
            self._standalone_console = PythonConsoleDialog(self.host_window, self.manager, parent=self)
        self._standalone_console.show()
        self._standalone_console.raise_()
        self._standalone_console.activateWindow()

    def _on_reload_clicked(self) -> None:
        self.manager.reload_all()
        self.refresh()
        win = self.host_window
        if win is not None and callable(getattr(win, "statusBar", None)):
            win.statusBar().showMessage("Reloaded all extensions", 4000)


class _ConsoleInputFilter(QtCore.QObject):
    """Routes Ctrl+Return / Ctrl+Enter inside ``PythonConsoleDialog.code_edit`` to run code."""

    def __init__(self, dialog: "PythonConsoleDialog") -> None:
        super().__init__(dialog)
        self.dialog = dialog

    def eventFilter(self, obj: QtCore.QObject, event: QtCore.QEvent) -> bool:
        if (
            event.type() == QtCore.QEvent.KeyPress
            and isinstance(event, QtGui.QKeyEvent)
            and event.key() in (Qt.Key_Return, Qt.Key_Enter)
            and bool(event.modifiers() & Qt.ControlModifier)
        ):
            self.dialog.run_current_code()
            return True
        return False


class PythonConsoleDialog(QtWidgets.QDialog):
    """Interactive Python Console — SketchUp's Ruby Console equivalent.

    Pre-binds ``win``, ``project``, ``api``, and ``np`` in a persistent session namespace,
    captures ``stdout``/``stderr``, and automatically refreshes the 3D view when the
    project revision changes.
    """

    def __init__(
        self,
        host_window: Any = None,
        manager: PluginManager | None = None,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent or (host_window if isinstance(host_window, QtWidgets.QWidget) else None))
        self.host_window = host_window
        self.manager = manager or getattr(host_window, "plugin_manager", None)
        self._theme_name = _detect_theme_name(host_window)
        self._namespace: dict[str, Any] = {"__name__": "__sketchmapper_console__"}

        self.setObjectName("PythonConsoleDialog")
        self.setWindowTitle("Python Console — PostTerra SketchMapper")
        self.resize(760, 520)
        self.setMinimumSize(520, 360)

        mono = QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont)
        mono.setPointSizeF(max(9.5, mono.pointSizeF()))

        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(8)

        self._banner = QtWidgets.QLabel(
            "Pre-bound variables:  win (MainWindow) · project (Project) · api (PluginAPI) · np (NumPy)   "
            "Press Ctrl+Return to run."
        )
        self._banner.setWordWrap(True)
        root.addWidget(self._banner)

        splitter = QtWidgets.QSplitter(Qt.Vertical)
        splitter.setChildrenCollapsible(False)

        self.output_view = QtWidgets.QPlainTextEdit(readOnly=True)
        self.output_view.setObjectName("PythonConsoleOutput")
        self.output_view.setFont(mono)
        self.output_view.setPlainText(
            "# PostTerra SketchMapper Python Console (Ruby Console equivalent)\n"
            "# Example: print(len(project.buildings))  or  api.add_building([(0,0),(6,0),(6,4),(0,4)], height=5)\n"
        )
        splitter.addWidget(self.output_view)

        self.code_edit = QtWidgets.QPlainTextEdit()
        self.code_edit.setObjectName("PythonConsoleInput")
        self.code_edit.setFont(mono)
        self.code_edit.setPlaceholderText("Enter Python code here… (Ctrl+Return to Run)")
        self._input_filter = _ConsoleInputFilter(self)
        self.code_edit.installEventFilter(self._input_filter)
        splitter.addWidget(self.code_edit)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 1)
        root.addWidget(splitter, 1)

        btn_row = QtWidgets.QHBoxLayout()
        btn_row.setContentsMargins(0, 2, 0, 0)
        btn_row.setSpacing(8)

        self.run_btn = QtWidgets.QPushButton("Run")
        self.run_btn.setObjectName("PythonConsoleRunBtn")
        self.run_btn.setCursor(Qt.PointingHandCursor)
        self.run_btn.setToolTip("Execute Python code (Ctrl+Return)")
        self.run_btn.clicked.connect(self.run_current_code)
        btn_row.addWidget(self.run_btn)

        self.clear_btn = QtWidgets.QPushButton("Clear")
        self.clear_btn.setObjectName("PythonConsoleClearBtn")
        self.clear_btn.setCursor(Qt.PointingHandCursor)
        self.clear_btn.clicked.connect(self.output_view.clear)
        btn_row.addWidget(self.clear_btn)

        btn_row.addStretch(1)

        self.close_btn = QtWidgets.QPushButton("Close")
        self.close_btn.setObjectName("PythonConsoleCloseBtn")
        self.close_btn.setCursor(Qt.PointingHandCursor)
        self.close_btn.clicked.connect(self.close)
        btn_row.addWidget(self.close_btn)

        root.addLayout(btn_row)
        self.apply_theme(self._theme_name)

    def apply_theme(self, theme_name: str | None = None) -> None:
        self._theme_name = _detect_theme_name(self.host_window, theme_name)
        c = _theme_colors(self._theme_name)
        self.setStyleSheet(
            f"QDialog#PythonConsoleDialog {{ background: {c['panel']}; color: {c['text']}; }}"
            f"QPlainTextEdit#PythonConsoleOutput, QPlainTextEdit#PythonConsoleInput {{ "
            f"background: {c['field']}; color: {c['text']}; border: 1px solid {c['line']}; "
            "border-radius: 8px; padding: 6px; }"
            f"QPushButton#PythonConsoleRunBtn {{ background: {c['accent']}; color: {c['on_accent']}; "
            "border: none; border-radius: 6px; padding: 6px 14px; font-weight: 600; }}"
            f"QPushButton#PythonConsoleRunBtn:hover {{ background: {c['accent_hover']}; }}"
        )
        self._banner.setStyleSheet(f"font-size: 12px; color: {c['muted']};")

    def _build_api(self) -> PluginAPI:
        mgr = self.manager or getattr(self.host_window, "plugin_manager", None)
        if mgr is None:
            mgr = PluginManager(host_window=self.host_window)
        return PluginAPI(mgr, "_python_console", host_window=self.host_window)

    def run_current_code(self) -> tuple[bool, str]:
        return self.run_code(self.code_edit.toPlainText())

    def run_code(self, code: str) -> tuple[bool, str]:
        """Execute *code* with ``win``, ``project``, ``api``, ``np`` bound; returns ``(ok, output)``."""
        src = str(code or "").strip()
        if not src:
            return True, ""

        win = self.host_window
        prj = getattr(win, "project", None) if win is not None else None
        api = self._build_api()

        self._namespace.update(
            {
                "win": win,
                "project": prj,
                "api": api,
                "np": np,
            }
        )

        rev_before = getattr(prj, "_rev", None) if prj is not None else None
        counts_before = (
            (len(getattr(prj, "buildings", ()) or ()), len(getattr(prj, "models", ()) or ()))
            if prj is not None
            else None
        )

        buf = io.StringIO()
        ok = True
        try:
            tree = ast.parse(src, filename="<python-console>", mode="exec")
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                if tree.body and isinstance(tree.body[-1], ast.Expr):
                    leading = tree.body[:-1]
                    if leading:
                        mod_node = ast.Module(body=leading, type_ignores=[])
                        ast.fix_missing_locations(mod_node)
                        exec(compile(mod_node, "<python-console>", "exec"), self._namespace)
                    expr_node = ast.Expression(body=tree.body[-1].value)
                    ast.fix_missing_locations(expr_node)
                    val = eval(compile(expr_node, "<python-console>", "eval"), self._namespace)
                    if val is not None:
                        print(repr(val))
                else:
                    exec(compile(tree, "<python-console>", "exec"), self._namespace)
        except Exception:
            ok = False
            buf.write(traceback.format_exc())

        output = buf.getvalue().rstrip("\n")
        echo_lines = "\n".join(
            (f">>> {ln}" if i == 0 else f"... {ln}") for i, ln in enumerate(src.splitlines())
        )
        self.output_view.appendPlainText(echo_lines)
        if output:
            self.output_view.appendPlainText(output)
        self.output_view.verticalScrollBar().setValue(self.output_view.verticalScrollBar().maximum())

        # Refresh 3D view automatically if the project was mutated
        prj_after = getattr(win, "project", None) if win is not None else None
        if prj_after is not None:
            rev_after = getattr(prj_after, "_rev", None)
            counts_after = (
                len(getattr(prj_after, "buildings", ()) or ()),
                len(getattr(prj_after, "models", ()) or ()),
            )
            changed = (rev_before is not None and rev_after != rev_before) or (
                counts_before is not None and counts_after != counts_before
            )
            if changed:
                try:
                    if callable(getattr(win, "_after_model_change", None)):
                        win._after_model_change()
                    elif callable(getattr(win, "render_model", None)):
                        win.render_model()
                        if hasattr(win, "plotter") and callable(getattr(win.plotter, "render", None)):
                            win.plotter.render()
                except Exception:
                    pass

        return ok, output


class ExtensionManagerTools:
    """MainWindow mixin wiring ``PluginManager``, ``ExtensionManagerDialog``, and ``PythonConsoleDialog``.

    All internal helpers are prefixed ``_em_*`` so there are zero method-name collisions
    with any other ``MainWindow`` mixin (verified by ``tests/test_window_parts.py``).
    """

    def _init_extension_manager(self) -> None:
        self._em_dynamic_actions: list[QtGui.QAction] = []
        self._em_dynamic_menus: list[QtWidgets.QMenu] = []
        self._em_footer_actions: list[QtGui.QAction] = []
        self._em_dialog: ExtensionManagerDialog | None = None
        self._em_console: PythonConsoleDialog | None = None

        self.plugin_manager = PluginManager(host_window=self)
        register_builtin_plugins(self.plugin_manager)
        self.plugin_manager.load_all()
        self.plugin_manager.on_changed.connect(self._em_on_plugins_changed)

        pal = th.palette(_detect_theme_name(self))
        self.extension_manager_act = QtGui.QAction(
            th.icon("adjustments", pal["text"]),
            "Extension Manager…",
            self,
            toolTip="Manage built-in SketchUp-equivalent extensions and user Python plugins",
        )
        self.extension_manager_act.triggered.connect(lambda _=False: self.open_extension_manager())

        self.install_extension_act = QtGui.QAction(
            th.icon("download", pal["text"]),
            "Install Extension…",
            self,
            toolTip="Install a Python extension (.ptx, .zip, or .py)",
        )
        self.install_extension_act.triggered.connect(lambda _=False: self.install_extension_file())

        self.python_console_act = QtGui.QAction(
            th.icon("terminal", pal["text"]),
            "Python Console…",
            self,
            toolTip="Open the interactive Python Console (SketchUp Ruby Console equivalent)",
        )
        self.python_console_act.triggered.connect(lambda _=False: self.open_python_console())

        self._em_create_sample_act = QtGui.QAction(
            "Create Sample Plugin…",
            self,
            toolTip="Create a starter Python plugin in your plugins folder",
        )
        self._em_create_sample_act.triggered.connect(lambda _=False: self._em_create_sample_plugin())

        self._em_open_folder_act = QtGui.QAction(
            "Open Plugins Folder",
            self,
            toolTip="Open the user plugins folder in your file manager",
        )
        self._em_open_folder_act.triggered.connect(lambda _=False: self._em_open_plugins_folder())

        self._em_reload_act = QtGui.QAction(
            "Reload Plugins",
            self,
            toolTip="Re-scan the plugins folder and reload all enabled extensions",
        )
        self._em_reload_act.triggered.connect(lambda _=False: self._em_reload_plugins())

        self._em_dev_menu = QtWidgets.QMenu("Developer", self)
        self._em_dev_menu.setToolTipsVisible(True)
        self._em_dev_menu.addAction(self.python_console_act)
        self._em_dev_menu.addSeparator()
        self._em_dev_menu.addAction(self._em_create_sample_act)
        self._em_dev_menu.addAction(self._em_open_folder_act)
        self._em_dev_menu.addAction(self._em_reload_act)

        self._em_rebuild_menu()
        self._em_refresh_completer()

    def _em_on_plugins_changed(self) -> None:
        self._em_rebuild_menu()
        self._em_refresh_completer()
        dlg = getattr(self, "_em_dialog", None)
        if dlg is not None:
            try:
                if dlg.isVisible():
                    dlg.refresh()
            except RuntimeError:
                self._em_dialog = None

    def _em_invoke_menu_item(self, item: PluginMenuItem) -> None:
        try:
            item.callback()
        except Exception as exc:
            msg = f"Extension '{item.plugin_id}' failed ({item.label}): {exc}"
            if callable(getattr(self, "statusBar", None)):
                self.statusBar().showMessage(msg, 7000)
            if hasattr(self, "cmd_bar") and callable(getattr(self.cmd_bar, "log", None)):
                self.cmd_bar.log(msg)

    def _em_rebuild_menu(self) -> None:
        ext_menu = getattr(self, "extensions_menu", None)
        if ext_menu is None:
            return

        # 1. Remove previously added dynamic plugin items and footer actions cleanly
        for act in list(getattr(self, "_em_dynamic_actions", ())):
            ext_menu.removeAction(act)
        self._em_dynamic_actions = []

        for sub in list(getattr(self, "_em_dynamic_menus", ())):
            sub.deleteLater()
        self._em_dynamic_menus = []

        for act in list(getattr(self, "_em_footer_actions", ())):
            ext_menu.removeAction(act)
        self._em_footer_actions = []

        # 2. Populate active plugin menu items grouped cleanly by submenu
        items = self.plugin_manager.all_menu_items()
        if items:
            sep = ext_menu.addSeparator()
            self._em_dynamic_actions.append(sep)
            submenus: dict[str, QtWidgets.QMenu] = {}
            for item in items:
                if item.submenu:
                    sub = submenus.get(item.submenu)
                    if sub is None:
                        sub = QtWidgets.QMenu(item.submenu, ext_menu)
                        sub.setToolTipsVisible(True)
                        menu_act = ext_menu.addMenu(sub)
                        submenus[item.submenu] = sub
                        self._em_dynamic_menus.append(sub)
                        self._em_dynamic_actions.append(menu_act)
                    act = QtGui.QAction(item.label, sub)
                    if item.tooltip:
                        act.setToolTip(item.tooltip)
                    if item.shortcut:
                        act.setShortcut(QtGui.QKeySequence(item.shortcut))
                    act.triggered.connect(lambda _=False, it=item: self._em_invoke_menu_item(it))
                    sub.addAction(act)
                else:
                    act = QtGui.QAction(item.label, ext_menu)
                    if item.tooltip:
                        act.setToolTip(item.tooltip)
                    if item.shortcut:
                        act.setShortcut(QtGui.QKeySequence(item.shortcut))
                    act.triggered.connect(lambda _=False, it=item: self._em_invoke_menu_item(it))
                    ext_menu.addAction(act)
                    self._em_dynamic_actions.append(act)

        # 3. Append footer: separator + Extension Manager… + Install Extension… + Developer submenu
        footer_sep = ext_menu.addSeparator()
        ext_menu.addAction(self.extension_manager_act)
        ext_menu.addAction(self.install_extension_act)
        dev_act = ext_menu.addMenu(self._em_dev_menu)
        self._em_footer_actions = [footer_sep, self.extension_manager_act, self.install_extension_act, dev_act]

    def _em_refresh_completer(self) -> None:
        cmd_bar = getattr(self, "cmd_bar", None)
        if cmd_bar is None or not hasattr(cmd_bar, "edit"):
            return
        edit = cmd_bar.edit
        if callable(getattr(edit, "set_extra_commands", None)):
            mgr = getattr(self, "plugin_manager", None)
            extra = sorted(mgr.all_commands().keys()) if mgr is not None else []
            edit.set_extra_commands(extra)

    def _em_retint(self, theme_name: str | None = None) -> None:
        name = _detect_theme_name(self, theme_name)
        pal = th.palette(name)
        if getattr(self, "extension_manager_act", None) is not None:
            self.extension_manager_act.setIcon(th.icon("adjustments", pal["text"]))
        if getattr(self, "install_extension_act", None) is not None:
            self.install_extension_act.setIcon(th.icon("download", pal["text"]))
        if getattr(self, "python_console_act", None) is not None:
            self.python_console_act.setIcon(th.icon("terminal", pal["text"]))
        for attr in ("_em_dialog", "_em_console"):
            dlg = getattr(self, attr, None)
            if dlg is not None:
                try:
                    dlg.apply_theme(name)
                except RuntimeError:
                    setattr(self, attr, None)

    def _em_has_plugin_command(self, name: str) -> bool:
        mgr = getattr(self, "plugin_manager", None)
        if mgr is None:
            return False
        key = str(name or "").strip().upper()
        return bool(key) and key in mgr.all_commands()

    def _em_run_plugin_command(self, name: str, arg: str = "") -> bool:
        """Route a CAD command registered by an active plugin. Returns ``True`` if handled."""
        mgr = getattr(self, "plugin_manager", None)
        if mgr is None:
            return False
        key = str(name or "").strip()
        if not key:
            return False
        if not self._em_has_plugin_command(key):
            return False
        try:
            return bool(mgr.run_command(key, arg))
        except Exception as exc:
            msg = f"Plugin command '{key.upper()}' failed: {exc}"
            if hasattr(self, "cmd_bar") and callable(getattr(self.cmd_bar, "log", None)):
                self.cmd_bar.log(msg)
            if callable(getattr(self, "statusBar", None)):
                self.statusBar().showMessage(msg, 7000)
            return True

    def open_extension_manager(self) -> ExtensionManagerDialog:
        """Open (or raise) the modeless Extension Manager dialog."""
        dlg = getattr(self, "_em_dialog", None)
        if dlg is None:
            dlg = ExtensionManagerDialog(self.plugin_manager, host_window=self, parent=self)
            self._em_dialog = dlg
        else:
            try:
                dlg.apply_theme(_detect_theme_name(self))
            except RuntimeError:
                dlg = ExtensionManagerDialog(self.plugin_manager, host_window=self, parent=self)
                self._em_dialog = dlg
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()
        return dlg

    def open_python_console(self) -> PythonConsoleDialog:
        """Open (or raise) the modeless Python Console dialog."""
        dlg = getattr(self, "_em_console", None)
        if dlg is None:
            dlg = PythonConsoleDialog(host_window=self, manager=self.plugin_manager, parent=self)
            self._em_console = dlg
        else:
            try:
                dlg.apply_theme(_detect_theme_name(self))
            except RuntimeError:
                dlg = PythonConsoleDialog(host_window=self, manager=self.plugin_manager, parent=self)
                self._em_console = dlg
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()
        return dlg

    def install_extension_file(self, path: str | Path | None = None) -> PluginRecord | None:
        """Install an extension from *path* (or prompt with a file dialog when *path* is None)."""
        chosen = path
        if chosen is None:
            start_dir = str(
                self.plugin_manager.plugins_dir
                if self.plugin_manager.plugins_dir.is_dir()
                else Path.home()
            )
            picked, _ = QtWidgets.QFileDialog.getOpenFileName(
                self,
                "Install Extension",
                start_dir,
                EXTENSION_FILE_FILTER,
            )
            if not picked:
                return None
            chosen = picked
        try:
            rec = self.plugin_manager.install_extension(chosen)
        except UnsupportedRubyExtensionError as exc:
            _show_ruby_notice(self, exc)
            return None
        except PluginError as exc:
            QtWidgets.QMessageBox.warning(self, "Install Extension Failed", str(exc))
            return None
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "Install Extension Failed", f"{type(exc).__name__}: {exc}")
            return None

        if rec.error:
            QtWidgets.QMessageBox.warning(
                self,
                "Extension Installed with Errors",
                f"Installed '{rec.name}', but it failed to load:\n\n{rec.error}",
            )
        elif callable(getattr(self, "statusBar", None)):
            self.statusBar().showMessage(f"Installed extension '{rec.name}' v{rec.version}", 6000)
        return rec

    def _em_create_sample_plugin(self) -> None:
        name, ok = QtWidgets.QInputDialog.getText(
            self,
            "Create Sample Plugin",
            "Plugin display name:",
            QtWidgets.QLineEdit.Normal,
            "My Custom Tool",
        )
        if not ok or not name.strip():
            return
        try:
            created_dir = self.plugin_manager.create_sample_plugin(name.strip())
            self.plugin_manager.reload_all()
            rec = next(
                (
                    r
                    for r in self.plugin_manager.records()
                    if r.source_path and Path(r.source_path).resolve() == created_dir.resolve()
                ),
                None,
            )
            if rec is not None and not rec.enabled:
                self.plugin_manager.set_enabled(rec.id, True)
            QtWidgets.QMessageBox.information(
                self,
                "Sample Plugin Created",
                f"Created and enabled sample plugin '{name.strip()}'.\n\n"
                f"Folder:\n{created_dir}\n\n"
                "Its menu item is now available under ☰ Extensions and its CAD command is ready to run.",
            )
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "Create Sample Plugin Failed", str(exc))

    def _em_open_plugins_folder(self) -> None:
        folder = self.plugin_manager.ensure_plugins_dir()
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(folder)))

    def _em_reload_plugins(self) -> None:
        self.plugin_manager.reload_all()
        if callable(getattr(self, "statusBar", None)):
            self.statusBar().showMessage("Reloaded all extensions", 4000)
