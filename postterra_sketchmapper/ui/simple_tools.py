"""The short menu and the short tool bar (a part of the main window): the everyday tools first, the rest one step away.

On from the start; Window › Short menu and tool bar switches back to the long ones. A tool bar the user arranged stays
as it was arranged."""
from __future__ import annotations

from PySide6 import QtGui

from . import simple_menu, store

RAIL = (  # the tool bar from the top; None: a line
    "select", "eraser", "paint", None,
    "line", "freehand", "rect", "rrect", "circle", "ngon", "arc2", None,
    "pushpull", "movebld", "rotatebld", "scalebld", "flip", "followme", "offset", None,
    "tape", "protractor", "dimension", "text", "text3d", None,
    "section", "sectionbox", "roof")  # no longer than the bar was: it has to fit in one row beside the panel icons
OPTIONAL = ("place", "pie", "lasso", "tagtool", "arc3", "arc_center", "splitplane", "north", "room")
SETTING = "ui/short_menu"


def short_menu_on() -> bool:
    return str(store.settings().value(SETTING, "true")).lower() != "false"


class SimpleTools:
    def _install_simple_tools(self) -> tuple:
        self._st_long = None  # the long tool bar, to go back to
        act = self._st_act = QtGui.QAction(
            "Short menu and tool bar", self, checkable=True,
            toolTip="The everyday tools first, the rest under More; off: every command in its long menu")
        act.setChecked(short_menu_on())
        act.triggered.connect(self.set_short_menu)
        view = self._menu_named("View")
        bars = next((a.menu() for a in view.actions() if a.menu() and a.text().replace("&", "") == "Toolbars"), view)
        bars.addAction(act)
        own = next((a for m in self._menu_named("Tools").actions() if m.menu() and m.text().replace("&", "") == "Follow Me"
                    for a in m.menu().actions() if a.text().startswith("Your own")), None)
        for a, name in ((own, "su-follow-me"), (self.tool_actions.get("arc2"), "su-arc-2pt")):
            if a is not None:
                a.setProperty("tablerIcon", name)
        pins = getattr(self, "position_texture_act", None)  # it was on the long tool bar alone
        if pins is not None:
            self._menu_named("Edit").addAction(pins)
        self._st_apply(short_menu_on())

        def run(text=""):
            word = text.strip().lower()
            self.set_short_menu(word != "off" if word else not short_menu_on())
            return True

        return [("shortmenu", "simplemenu", "Short or long menus and tool bar (SHORTMENU ON or OFF).",
                 "Short menu and tool bar")], {"shortmenu": run}

    def set_short_menu(self, on) -> None:
        on = bool(on)
        store.settings().setValue(SETTING, "true" if on else "false")
        self._st_act.setChecked(on)
        self._st_apply(on)
        self.statusBar().showMessage("Short menu: everyday tools first, the rest under More" if on else
                                     "Long menu: every command in its own place")

    def _st_apply(self, on: bool) -> None:
        self.top_bar.arrange_menu = simple_menu.arrange if on else None
        self._tbc_ensure_init()
        if self._st_long is None:
            self._st_long = (list(self._tbc_stock_rail_entries), list(self._tbc_stock_rail_keys),
                             list(self._tbc_extra_rail_keys))
        long_entries, long_keys, long_extra = self._st_long
        acts = self._tbc_rail_actions
        for k in (*RAIL, *OPTIONAL):
            act = self.tool_actions.get(k)
            if k and k not in acts and act is not None:
                acts[k] = act
        for k in acts:
            if not acts[k].property("tablerIcon"):
                self._tbc_icon_for_action(k, acts[k])
        if on:
            entries = [k for k in RAIL if k is None or k in acts]
        else:
            entries = long_entries
        keys = [k for k in entries if k is not None]
        rest = [k for k in (*long_keys, *long_extra, *RAIL, *OPTIONAL) if k and k in acts and k not in keys]
        self._tbc_stock_rail_entries, self._tbc_stock_rail_keys = list(entries), keys
        self._tbc_extra_rail_keys = list(dict.fromkeys(rest))
        self._tbc_state["rail"] = self._tbc_stock_state("rail")
        own = store.toolbar_config("rail")
        if own["order"] or own["hidden"]:
            self.apply_toolbar_customization("rail", own["order"], own["hidden"], persist=False)
        else:
            self._tbc_apply_stock_bar("rail")
        self._relay_view_tools()  # beside the tools or in a row of their own: the bar's length changed


