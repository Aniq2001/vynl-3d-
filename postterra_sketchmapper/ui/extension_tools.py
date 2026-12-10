"""Tools re-made from SketchUp's Tools and Extensions menus (a mixin like SketchUpTools), with plain names of our own:
Lasso, Tag, Dimension, Pipe Along Path, Copy Along Path, Curtain wall, Lattice, Solid Tools, Check solid, Round
Corner and the small model clean-ups (see docs/superpowers/specs/2026-12-10-sketchup-tools-extensions-design.md).

The geometry lives in Qt-free modules (quick_ops.py, dimensions.py, pathtools.py, curtain.py, csg.py,
solid_ops.py); this mixin is the mouse, the typed values and the menus.

How it hooks in: ``ExtensionTools`` comes before ``SketchUpTools`` (and so before ``SketchTools``) in
``MainWindow``'s bases, so its ``_su_tools_mode_changed``, ``_su_tools_click``, ``_su_tools_move``, ``_su_typed`` and
``_sketch_after_render`` run first: each handles this mixin's tools and hands everything else on with ``super()``.
gui.py sends clicks here for the modes in ``EXT_CLICK_TOOLS``.
"""
from __future__ import annotations

from PySide6 import QtGui, QtWidgets

EXT_CLICK_TOOLS: tuple = ()  # modes whose clicks come to _su_tools_click
EXT_LABELS: dict = {  # mode -> the tool's name in the menus
    "lasso": "Lasso",
}
EXT_HINTS: dict = {  # mode -> the status bar hint while it is on
    "lasso": "Draw a loop round things to select them: what is wholly inside · drawn anticlockwise: what it "
             "touches · Ctrl adds, Shift adds or takes out · a click selects as Select does",
}
EXT_INSTRUCTOR: dict = {  # mode -> (what it does, steps, keys) for the Instructor panel
    "lasso": ("Select things by drawing a loop round them.",
              ["Press and draw a loop round what you want: what is wholly inside is selected.",
               "Go round anticlockwise to take whatever the loop touches (the line turns dashed).",
               "A click without drawing selects the thing under the mouse, as Select does."],
              ["Ctrl: add", "Shift: add or take out", "Ctrl+Shift: take out"]),
}
EXT_KEYS: dict = {  # mode -> its shortcut (only when the window doesn't use that key yet)
    "lasso": "Shift+Space",
}


class ExtensionTools:
    def _init_extension_tools(self):
        from .. import gui as _gui
        from . import tray as _tray

        _gui.STEP_HINTS.update(EXT_HINTS)
        _tray.INSTRUCTOR.update({k: v for k, v in EXT_INSTRUCTOR.items() if k not in _tray.INSTRUCTOR})
        self.tool_labels = dict(getattr(self, "tool_labels", {}), **EXT_LABELS)
        self._ext_state = None  # the clicks the current tool has had so far
        self._ext_tool_actions()
        self._ext_menu()

    def _key_taken(self, key: str) -> bool:
        seq = QtGui.QKeySequence(key)
        acts = list(self.actions()) + list(self.tool_actions.values())
        return any(seq in a.shortcuts() for a in acts)

    def _ext_tool_actions(self):
        group = self.tool_actions["select"].actionGroup()
        for mode, label in EXT_LABELS.items():
            act = QtGui.QAction(label, self, checkable=True, toolTip=f"{label} · {EXT_HINTS[mode]}")
            key = EXT_KEYS.get(mode)
            if key and not self._key_taken(key):
                act.setShortcut(QtGui.QKeySequence(key))
                act.setToolTip(f"{label} ({key}) · {EXT_HINTS[mode]}")
                self.addAction(act)
            act.triggered.connect(lambda _=False, m=mode: self._tool_chosen(m))
            if group is not None:
                group.addAction(act)
            self.tool_actions[mode] = act

    def _ext_menu(self):
        """The ☰ menu's Extensions menu, right after Tools."""
        self.extensions_menu = QtWidgets.QMenu("&Extensions", self)
        self.extensions_menu.setToolTipsVisible(True)
        acts = self.main_menu.actions()
        tools = next((i for i, a in enumerate(acts) if a.menu() is not None
                      and a.menu().title().replace("&", "") == "Tools"), None)
        before = acts[tools + 1] if tools is not None and tools + 1 < len(acts) else None
        if before is not None:
            self.main_menu.insertMenu(before, self.extensions_menu)
        else:
            self.main_menu.addMenu(self.extensions_menu)

    # ---- hooks (see the module notes)
    def _su_tools_mode_changed(self, mode):
        self._ext_state = None
        super()._su_tools_mode_changed(mode)

    def _su_tools_click(self, mode, x, y, ctrl=False) -> bool:
        return super()._su_tools_click(mode, x, y, ctrl)

    def _su_tools_move(self, x, y):
        super()._su_tools_move(x, y)

    def _su_typed(self, text) -> bool:
        return super()._su_typed(text)

    def _sketch_after_render(self):
        super()._sketch_after_render()
