"""Help > About: the version and the open-source parts shipped inside the app (always on, no feature switch)."""
from __future__ import annotations

from html import escape
from pathlib import Path

from PySide6 import QtCore, QtWidgets

from .. import feedback, open_source

_PACKAGE = Path(__file__).resolve().parent.parent


def _link(where: str) -> str:
    """The address of a licence: a web page (``url:``) or a file beside the package (``file:``)."""
    if where.startswith("url:"):
        return where[4:]
    return QtCore.QUrl.fromLocalFile(str(_PACKAGE / where[5:])).toString()


def _source_note() -> str:
    """Where this copy's source code is: SOURCE-CODE.zip beside the package (a build or an update), else here."""
    if (_PACKAGE / "SOURCE-CODE.zip").is_file():
        return (f'Its source code comes with it: <a href="{escape(_link("file:SOURCE-CODE.zip"), quote=True)}">'
                "SOURCE-CODE.zip</a> in its app folder.")
    return "This copy runs from its source code."


def about_html() -> str:
    rows = "".join(
        f"<tr><td>{escape(name)}</td><td>{escape(licence)}</td>"
        f'<td><a href="{escape(_link(where), quote=True)}">licence</a></td></tr>'
        for name, licence, where in open_source.PARTS)
    gpl = escape(_link("file:" + open_source.LICENSE_FILE), quote=True)
    return (f"<h2>PostTerra SketchMapper</h2><p>Version {escape(feedback.app_version())}</p><p>Made by PostTerra.</p>"
            f"<p>{escape(open_source.COPYRIGHT)}<br>PostTerra SketchMapper is free software: you can share it and "
            f"change it under the terms of the GNU General Public License, version 3 or (at your choice) any later "
            f'version (<a href="{gpl}">GPL-3.0-or-later</a>). It comes WITHOUT ANY WARRANTY. {_source_note()}</p>'
            f"<h3>Open-source parts</h3>"
            f'<table cellspacing="0" cellpadding="4"><tr><th align="left">Part</th><th align="left">Licence</th>'
            f"<th></th></tr>{rows}</table>")


def about_dialog(parent) -> QtWidgets.QDialog:
    """The About window (not shown: exec() it)."""
    dlg = QtWidgets.QDialog(parent)
    dlg.setWindowTitle("About PostTerra SketchMapper")
    dlg.resize(560, 520)
    v = QtWidgets.QVBoxLayout(dlg)
    text = QtWidgets.QTextBrowser()
    text.setObjectName("about_text")
    text.setOpenExternalLinks(True)
    text.setHtml(about_html())
    v.addWidget(text)
    buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close)
    buttons.rejected.connect(dlg.reject)
    v.addWidget(buttons)
    return dlg


def open_about(win) -> None:
    dlg = about_dialog(win)
    if not getattr(win, "synchronous", False):
        dlg.exec()
