"""Hidden developer credits script for PostTerra SketchMapper (developers/coders only).

Invisible to regular users (never shown in menus, tooltips, or HELP).
Accessible only to coders who know the codebase:
- Secret coder-only command bar tokens: ``__devs__``, ``__credits__``, ``0x032001``, ``dev::credits``
- Invisible 4-key developer chord: ``Ctrl+Alt+Shift+D``
- CLI / Python module execution: ``python -m postterra_sketchmapper._dev_credits``
"""
from __future__ import annotations

from dataclasses import dataclass

APP_TITLE = "PostTerra SketchMapper"


@dataclass(frozen=True)
class Developer:
    handle: str
    github: str
    role: str
    bio: str

    @property
    def url(self) -> str:
        return f"https://github.com/{self.github}"


DEVELOPERS: tuple[Developer, ...] = (
    Developer(
        handle="Anthony03",
        github="Anthony03s",
        role="Lead Developer & Creator",
        bio="Architect and main author of PostTerra SketchMapper.",
    ),
    Developer(
        handle="Aniq2001",
        github="Aniq2001",
        role="Co-Developer & Helper",
        bio="Core contributor, feature builder, and community warehouse co-developer.",
    ),
)

SECRET_TRIGGERS: frozenset[str] = frozenset({
    "__devs__",
    "__credits__",
    "0x032001",
    "dev::credits",
})


def is_secret_trigger(text: str) -> bool:
    """True when *text* matches one of the hidden developer credit keywords."""
    return " ".join(str(text or "").strip().lower().split()) in SECRET_TRIGGERS


def credit_summary_line() -> str:
    """Single-line credit suitable for the Command bar log or status bar."""
    names = " & ".join(f"{d.handle} (@{d.github})" for d in DEVELOPERS)
    return f"{APP_TITLE} — Developed by {names}"


def format_banner(version: str = "") -> str:
    """Plain-text framed banner for terminal output and Copy credits."""
    ver = f" v{version}" if version else ""
    lines = [
        "============================================================",
        f"   {APP_TITLE}{ver} — DEVELOPER CREDITS",
        "============================================================",
        "   Built & crafted by:",
    ]
    for d in DEVELOPERS:
        lines.append(f"   * {d.handle} (@{d.github}) — {d.role}")
        lines.append(f"     {d.url}")
    lines.append("============================================================")
    return "\n".join(lines)


def _safe_version() -> str:
    try:
        from . import feedback

        return str(feedback.app_version() or "")
    except Exception:
        return ""


def build_credits_dialog(parent=None):
    """Build the hidden glass-styled Developer Credits dialog (call ``exec()`` to show)."""
    from PySide6 import QtCore, QtGui, QtWidgets
    from PySide6.QtCore import Qt

    ver = _safe_version()
    dlg = QtWidgets.QDialog(parent)
    dlg.setObjectName("HiddenDevCreditsDialog")
    dlg.setWindowTitle(f"{APP_TITLE} — Developers")
    dlg.setMinimumWidth(460)
    dlg.setStyleSheet("""
        QDialog#HiddenDevCreditsDialog {
            background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                stop:0 #0d1322, stop:0.55 #151d33, stop:1 #1e1938);
            color: #f3f6ff;
        }
        QLabel#DevTitle {
            font-size: 18px;
            font-weight: 700;
            color: #ffffff;
        }
        QLabel#DevSub {
            font-size: 12px;
            color: #a9b7d6;
        }
        QFrame#DevCard {
            background: rgba(255, 255, 255, 0.06);
            border: 1px solid rgba(255, 255, 255, 0.14);
            border-radius: 10px;
        }
        QLabel#DevName {
            font-size: 15px;
            font-weight: 700;
            color: #ffd166;
        }
        QLabel#DevRole {
            font-size: 12px;
            font-weight: 600;
            color: #7bdff2;
        }
        QLabel#DevBio {
            font-size: 12px;
            color: #d6e0f5;
        }
        QLabel#DevLink a {
            color: #8ab4ff;
            text-decoration: none;
        }
        QPushButton {
            background: rgba(255, 255, 255, 0.10);
            border: 1px solid rgba(255, 255, 255, 0.20);
            border-radius: 6px;
            color: #f3f6ff;
            padding: 6px 14px;
            font-weight: 600;
        }
        QPushButton:hover {
            background: rgba(255, 255, 255, 0.18);
        }
    """)

    lay = QtWidgets.QVBoxLayout(dlg)
    lay.setContentsMargins(20, 18, 20, 16)
    lay.setSpacing(12)

    title = QtWidgets.QLabel(f"{APP_TITLE}")
    title.setObjectName("DevTitle")
    sub_txt = f"Version {ver} · Secret Developer Credits" if ver else "Secret Developer Credits"
    sub = QtWidgets.QLabel(sub_txt)
    sub.setObjectName("DevSub")
    lay.addWidget(title)
    lay.addWidget(sub)

    for dev in DEVELOPERS:
        card = QtWidgets.QFrame()
        card.setObjectName("DevCard")
        cv = QtWidgets.QVBoxLayout(card)
        cv.setContentsMargins(14, 10, 14, 10)
        cv.setSpacing(3)

        head = QtWidgets.QHBoxLayout()
        name_lbl = QtWidgets.QLabel(f"{dev.handle}  (@{dev.github})")
        name_lbl.setObjectName("DevName")
        role_lbl = QtWidgets.QLabel(dev.role)
        role_lbl.setObjectName("DevRole")
        role_lbl.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        head.addWidget(name_lbl)
        head.addStretch(1)
        head.addWidget(role_lbl)
        cv.addLayout(head)

        bio_lbl = QtWidgets.QLabel(dev.bio)
        bio_lbl.setObjectName("DevBio")
        bio_lbl.setWordWrap(True)
        cv.addWidget(bio_lbl)

        link_lbl = QtWidgets.QLabel(f'<a href="{dev.url}">{dev.url}</a>')
        link_lbl.setObjectName("DevLink")
        link_lbl.setOpenExternalLinks(True)
        cv.addWidget(link_lbl)
        lay.addWidget(card)

    foot = QtWidgets.QLabel("0x032001 · Handcrafted by Anthony03 & Aniq2001")
    foot.setObjectName("DevSub")
    foot.setAlignment(Qt.AlignCenter)
    lay.addWidget(foot)

    btn_row = QtWidgets.QHBoxLayout()
    copy_btn = QtWidgets.QPushButton("Copy credits")

    def _copy():
        cb = QtWidgets.QApplication.clipboard()
        if cb is not None:
            cb.setText(format_banner(ver))
        copy_btn.setText("Copied!")
        QtCore.QTimer.singleShot(1400, lambda: copy_btn.setText("Copy credits"))

    copy_btn.clicked.connect(_copy)
    close_btn = QtWidgets.QPushButton("Close")
    close_btn.clicked.connect(dlg.accept)
    btn_row.addWidget(copy_btn)
    btn_row.addStretch(1)
    btn_row.addWidget(close_btn)
    lay.addLayout(btn_row)
    return dlg


def open_developer_credits(win) -> bool:
    """Trigger the hidden developer credits dialog and log the credit line."""
    line = credit_summary_line()
    if hasattr(win, "cmd_bar") and win.cmd_bar is not None:
        win.cmd_bar.log(line)
    if hasattr(win, "statusBar"):
        win.statusBar().showMessage(line)
    dlg = build_credits_dialog(win)
    win._last_dev_credits_dialog = dlg
    if not getattr(win, "synchronous", False):
        dlg.exec()
    return True


def install_hidden_shortcut(win) -> None:
    """Attach the invisible Ctrl+Alt+Shift+D shortcut to *win* (never added to any menu)."""
    if hasattr(win, "_hidden_dev_credits_act"):
        return
    from PySide6 import QtGui
    from PySide6.QtCore import Qt

    act = QtGui.QAction(win)
    act.setShortcut(QtGui.QKeySequence("Ctrl+Alt+Shift+D"))
    act.setShortcutContext(Qt.WindowShortcut)
    act.triggered.connect(lambda: open_developer_credits(win))
    win.addAction(act)
    win._hidden_dev_credits_act = act


if __name__ == "__main__":
    print(format_banner(_safe_version()))
