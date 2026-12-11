"""The view switch [3D | Plan + 3D | 3 views] (it sits in the top bar, Scenes beside it), and its tools: Fit and a Show ▾
menu of what the views draw (they end the tool row, after the view pickers: see gui._place_view_tools)."""
from __future__ import annotations

from PySide6 import QtCore, QtWidgets
from PySide6.QtCore import Qt

from . import theme as th
from .widgets import Segmented

LAYOUTS = ("3D", "Plan + 3D", "3 views")


class ViewBar(QtWidgets.QWidget):
    layoutChanged = QtCore.Signal(int)  # 0 = 3D, 1 = Plan + 3D, 2 = 3 views
    fitClicked = QtCore.Signal()

    def __init__(self, show_actions, parent=None):
        super().__init__(parent)
        self.setObjectName("ViewSwitchBar")
        self.setAttribute(Qt.WA_StyledBackground, True)
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        self.switch = Segmented(list(LAYOUTS))
        self.switch.changed.connect(self.layoutChanged.emit)
        lay.addWidget(self.switch)
        # Fit and Show ▾ live in their own strip, which the window puts at the end of the tool row
        self.tools = QtWidgets.QWidget()
        self.tools.setObjectName("ViewTools")
        self.tools.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Preferred)
        tl = QtWidgets.QHBoxLayout(self.tools)
        tl.setContentsMargins(6, 0, 6, 0)
        tl.setSpacing(4)
        tl.addStretch(1)  # right-aligned: the strip takes the rest of the row
        self.fit_btn = QtWidgets.QToolButton(text="Fit", toolTip="Fit the model in every view (Home)")
        self.fit_btn.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.fit_btn.clicked.connect(self.fitClicked.emit)
        tl.addWidget(self.fit_btn)
        self.show_menu = QtWidgets.QMenu(self)
        for act in show_actions:
            if act is None:
                self.show_menu.addSeparator()
            else:
                self.show_menu.addAction(act)
        self.show_btn = QtWidgets.QToolButton(text="Show", toolTip="What the views draw")
        self.show_btn.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.show_btn.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        self.show_btn.setMenu(th.round_menu(self.show_menu))
        tl.addWidget(self.show_btn)

    def add_view_pickers(self, row: QtWidgets.QWidget) -> None:
        """Put the views' own pickers (*row*: what each view looks at, ◀ ▶ and Fit) before Fit and Show."""
        self.tools.layout().insertWidget(1, row)

    def index(self) -> int:
        return self.switch.index()

    def set_index(self, i: int) -> None:
        self.switch.set_index(i)

    def retint(self, theme_name: str) -> None:
        p = th.palette(theme_name)
        self.fit_btn.setIcon(th.icon("focus-2", p["muted"], 16))
        self.show_btn.setIcon(th.icon("eye", p["muted"], 16))
