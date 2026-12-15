"""Friendly setup dialog for AutoCAD DWG conversion (ODA File Converter / LibreDWG / QCAD)."""
from __future__ import annotations

from pathlib import Path

from PySide6 import QtCore, QtGui, QtWidgets

from .. import dwg
from . import store


def configured_converter() -> str:
    """Return the user-configured DWG converter path saved in settings, or empty string."""
    try:
        val = store.settings().value(dwg.CONVERTER_KEY, "")
        return str(val).strip() if val else ""
    except Exception:
        return ""


def save_converter(path: str | Path) -> None:
    """Persist a chosen DWG converter executable path in settings."""
    try:
        s = store.settings()
        s.setValue(dwg.CONVERTER_KEY, str(path))
        s.sync()
    except Exception:
        pass


class DwgSetupDialog(QtWidgets.QDialog):
    """Guide non-technical users to install or locate a free local DWG converter."""

    def __init__(self, parent=None, *, offer_dxf_fallback: bool = False, mode: str = "any"):
        super().__init__(parent)
        self.choice = "cancel"  # "ready", "dxf", or "cancel"
        self._mode = mode
        self.setWindowTitle("AutoCAD DWG Support")
        self.setMinimumWidth(480)

        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(18, 16, 18, 16)
        lay.setSpacing(12)

        title = QtWidgets.QLabel("Save & Open AutoCAD DWG Files")
        title.setStyleSheet("font-size: 15px; font-weight: 700;")
        lay.addWidget(title)

        intro = QtWidgets.QLabel(
            "AutoCAD's binary <b>.dwg</b> format needs the free <b>ODA File Converter</b> installed once on this PC "
            "(LibreDWG and QCAD also work). Once installed, SketchMapper finds it automatically."
        )
        intro.setWordWrap(True)
        lay.addWidget(intro)

        self.status_lbl = QtWidgets.QLabel(
            "No DWG converter was found automatically. Download the free ODA File Converter, "
            "or click Locate Converter… if it is already installed."
        )
        self.status_lbl.setWordWrap(True)
        self.status_lbl.setStyleSheet(
            "padding: 9px 12px; border-radius: 8px; background: rgba(128, 128, 128, 0.14);"
        )
        lay.addWidget(self.status_lbl)

        action_row = QtWidgets.QHBoxLayout()
        action_row.setSpacing(8)
        self.download_btn = QtWidgets.QPushButton("Download Free ODA Converter ↗")
        self.download_btn.setCursor(QtCore.Qt.PointingHandCursor)
        self.download_btn.clicked.connect(self._open_download)
        self.locate_btn = QtWidgets.QPushButton("Locate Converter…")
        self.locate_btn.setCursor(QtCore.Qt.PointingHandCursor)
        self.locate_btn.clicked.connect(self._locate_converter)
        action_row.addWidget(self.download_btn)
        action_row.addWidget(self.locate_btn)
        lay.addLayout(action_row)

        tip = QtWidgets.QLabel(
            "Tip: AutoCAD also opens <b>.dxf</b> drawings directly with the exact same walls, doors, windows, "
            "rooms, and layers — with no extra install."
        )
        tip.setWordWrap(True)
        tip.setStyleSheet("font-size: 11.5px; color: #7f8794;")
        lay.addWidget(tip)

        bottom = QtWidgets.QHBoxLayout()
        bottom.setSpacing(8)
        self.dxf_btn = QtWidgets.QPushButton("Save as DXF instead")
        self.dxf_btn.setCursor(QtCore.Qt.PointingHandCursor)
        self.dxf_btn.setVisible(bool(offer_dxf_fallback))
        self.dxf_btn.clicked.connect(self._choose_dxf)
        bottom.addWidget(self.dxf_btn)
        bottom.addStretch(1)
        close_btn = QtWidgets.QPushButton("Cancel")
        close_btn.clicked.connect(self.reject)
        bottom.addWidget(close_btn)
        lay.addLayout(bottom)

    def _open_download(self) -> None:
        QtGui.QDesktopServices.openUrl(QtCore.QUrl(dwg.ODA_URL))

    def _locate_converter(self) -> None:
        raw_start = configured_converter()
        start_dir = str(Path.home())
        if raw_start:
            p = Path(raw_start)
            if p.is_dir():
                start_dir = str(p)
            elif p.parent.is_dir():
                start_dir = str(p.parent)
        chosen, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Locate DWG converter",
            start_dir,
            "Converters (ODAFileConverter* dxf2dwg* dwg2dxf* dwg2dwg* dwgwrite* dwgread*);;All files (*)",
        )
        if not chosen:
            return
        found = dwg.identify_converter(chosen)
        if found is None or not found.supports(self._mode):
            if found is not None and self._mode == "write":
                self.status_lbl.setText(
                    f"{found.exe.name} can only open DWG files. Pick ODAFileConverter.exe, dxf2dwg.exe, or dwg2dwg to save DWG."
                )
            elif found is not None and self._mode == "read":
                self.status_lbl.setText(
                    f"{found.exe.name} can only save DWG files. Pick ODAFileConverter.exe, dwg2dxf.exe, or dwg2dwg to open DWG."
                )
            else:
                self.status_lbl.setText(
                    "That file is not a recognised DWG converter. Pick ODAFileConverter.exe, dxf2dwg.exe, or dwg2dwg."
                )
            return
        save_converter(found.exe)
        self.choice = "ready"
        self.accept()

    def _choose_dxf(self) -> None:
        self.choice = "dxf"
        self.accept()


def ensure_dwg_converter(parent=None, *, offer_dxf_fallback: bool = False, mode: str = "any") -> str:
    """Return ``"ready"`` when a DWG converter is available, ``"dxf"`` for DXF fallback, or ``"cancel"``."""
    if dwg.available(configured_converter(), mode=mode):
        return "ready"
    dlg = DwgSetupDialog(parent, offer_dxf_fallback=offer_dxf_fallback, mode=mode)
    dlg.exec()
    return dlg.choice
