"""SketchUp's 3D Warehouse shown inside the 3D Warehouse window (only when Qt WebEngine is installed).

It is a plain web view of Trimble's site: the user browses and signs in with their own Trimble ID (nothing is
typed, clicked or read by the app), and when they pick Download the file goes to <warehouse>/incoming and the
window brings it in (warehouse.accept_download says which files: models only). Sign-ins are kept in the app's own
web profile, apart from the user's browser. Some sign-in pages (Google) refuse embedded browsers: then the
window's "Search in my browser" is the way.

Qt WebEngine is imported only when this view is first shown, so the app starts without it."""
from __future__ import annotations

import importlib.util
import urllib.parse
from pathlib import Path

from PySide6 import QtCore, QtGui, QtWidgets

from .. import warehouse as wh


def available() -> bool:
    try:
        return importlib.util.find_spec("PySide6.QtWebEngineWidgets") is not None
    except (ImportError, ValueError):
        return False


def search_url(query: str = "") -> str:
    """3D Warehouse's search of models for *query* (its home page when empty). The address was checked on the
    real site (12-07): /search/models?q= lists models; /search/?q= shows an empty page."""
    q = " ".join(str(query).split())
    return wh.SKETCHUP_SITE + ("search/models?q=" + urllib.parse.quote(q, safe="") if q else "")


class WarehouseWeb(QtWidgets.QWidget):
    downloaded = QtCore.Signal(str)  # a model file finished downloading here
    note = QtCore.Signal(str)

    _profile = None  # one web profile for the app (parented to the application, so it outlives the pages)
    _current = None  # the view that takes the profile's downloads

    def __init__(self, folder, url: str, parent=None):
        super().__init__(parent)
        from PySide6 import QtWebEngineCore, QtWebEngineWidgets

        self.folder = Path(folder)
        self.incoming = self.folder / "incoming"
        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(0, 4, 0, 0)
        bar = QtWidgets.QHBoxLayout()
        self.view = QtWebEngineWidgets.QWebEngineView(self)
        if WarehouseWeb._profile is None:
            prof = QtWebEngineCore.QWebEngineProfile("PostTerraWarehouse", QtWidgets.QApplication.instance())
            prof.setPersistentStoragePath(str(self.folder / "web_profile"))
            prof.setCachePath(str(self.folder / "web_profile_cache"))
            prof.downloadRequested.connect(WarehouseWeb._route)
            WarehouseWeb._profile = prof
        prof = WarehouseWeb._profile
        WarehouseWeb._current = self
        self.page = QtWebEngineCore.QWebEnginePage(prof, self.view)
        self.view.setPage(self.page)
        for text, fn, tip in (("◀", self.view.back, "Back"), ("▶", self.view.forward, "Forward"),
                              ("⟳", self.view.reload, "Reload")):
            b = QtWidgets.QToolButton()
            b.setText(text)
            b.setToolTip(tip)
            b.clicked.connect(fn)
            bar.addWidget(b)
        self.address = QtWidgets.QLabel()
        self.address.setObjectName("WarehouseAddress")
        self.address.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        bar.addWidget(self.address, 1)
        out = QtWidgets.QPushButton("Open in my browser")
        out.clicked.connect(lambda: QtGui.QDesktopServices.openUrl(self.view.url()))
        bar.addWidget(out)
        v.addLayout(bar)
        v.addWidget(self.view, 1)
        self.view.urlChanged.connect(lambda u: self.address.setText(u.toDisplayString()))
        self.go(url)

    @staticmethod
    def _route(req):
        view = WarehouseWeb._current
        if view is None:
            req.cancel()
            return
        try:
            view._download(req)
        except RuntimeError:  # the window was closed
            req.cancel()

    def go(self, url: str):
        self.view.setUrl(QtCore.QUrl(url))

    def _download(self, req):
        name = req.downloadFileName()
        if not wh.accept_download(name):
            req.cancel()
            self.note.emit(f"{name} is not a 3D model, so it was not downloaded.")
            return
        self.incoming.mkdir(parents=True, exist_ok=True)
        req.setDownloadDirectory(str(self.incoming))
        req.isFinishedChanged.connect(lambda r=req: self._finished(r))
        req.accept()
        self.note.emit(f"Downloading {name}…")

    def _finished(self, req):
        from PySide6.QtWebEngineCore import QWebEngineDownloadRequest

        if req.state() == QWebEngineDownloadRequest.DownloadCompleted:
            self.downloaded.emit(str(Path(req.downloadDirectory()) / req.downloadFileName()))
        elif req.state() in (QWebEngineDownloadRequest.DownloadCancelled, QWebEngineDownloadRequest.DownloadInterrupted):
            self.note.emit(f"{req.downloadFileName()} did not download ({req.interruptReasonString()}).")
