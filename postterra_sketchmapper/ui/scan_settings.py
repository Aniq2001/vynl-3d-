"""File › Scan and import settings…: which way is up and the unit of an imported model, how raw scans are read, how the
points look (size, colour by height or class) and the settings for finding outlines in a scan.

These boxes were on the Workflow panel, which is gone; the window still makes them, and this dialog shows them."""
from __future__ import annotations

from PySide6 import QtWidgets

SPEC = ("scansettings", "importsettings pointsize", "Which way is up and the unit of imported models, how scan points "
        "look, and the settings for finding outlines.", "Scan and import settings")


class ScanSettings:
    _scan_settings = None

    def _install_scan_settings(self):
        menu = self._menu_named("File")
        after = next((a for a in menu.actions() if a.text().replace("&", "").startswith("Import SVG")), None)
        act = self.scan_settings_act = menu.addAction("Scan and import settings…", self.open_scan_settings)
        act.setToolTip(SPEC[2])
        if after is not None:
            later = menu.actions()
            menu.insertAction(later[later.index(after) + 1], act)
        return [SPEC], {SPEC[0]: lambda _text="": self.open_scan_settings()}

    def open_scan_settings(self):
        dlg = self._scan_settings
        if dlg is None:
            dlg = self._scan_settings = QtWidgets.QDialog(self)
            dlg.setWindowTitle("Scan and import settings")
            page = QtWidgets.QWidget()
            col = QtWidgets.QVBoxLayout(page)
            first = self.tabs.widget(0)
            titled = {g.title(): g for g in first.findChildren(QtWidgets.QGroupBox)}
            for g in (titled["Import options"], titled["Reading scans"], titled["Point display"], self.pc_group,
                      self.mesh_group):
                col.addWidget(g)
                g.show()
            col.addStretch(1)
            area = QtWidgets.QScrollArea(widgetResizable=True)
            area.setFrameShape(QtWidgets.QFrame.NoFrame)
            area.setWidget(page)
            box = QtWidgets.QVBoxLayout(dlg)
            box.addWidget(area, 1)
            row = QtWidgets.QHBoxLayout()
            find = QtWidgets.QPushButton("Find outlines", toolTip="Find the building outlines in the scan")
            find.clicked.connect(self.find_btn.click)
            dlg.find = find
            shut = QtWidgets.QPushButton("Close")
            shut.clicked.connect(dlg.close)
            row.addWidget(find)
            row.addStretch(1)
            row.addWidget(shut)
            box.addLayout(row)
            dlg.resize(max(380, page.sizeHint().width() + 60), 620)
        dlg.find.setEnabled(self.find_btn.isEnabled())
        dlg.show()
        dlg.raise_()
        return dlg
