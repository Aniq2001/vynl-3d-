"""The bar across the top of the window: ☰ menu, file name, undo/redo, Design/Present, theme, Export (the step
bar is kept but hidden)."""
from __future__ import annotations

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from . import motion
from . import theme as th
from .toolfinder import FindBox
from .widgets import Segmented, elide, repolish


def _step_icon(state: str, number: int, p: dict, size: int = 22) -> QtGui.QIcon:
    """The round marker of a step: ✓ when done, the number in accent colour when current, grey otherwise."""
    scale = 2
    pm = QtGui.QPixmap(size * scale, size * scale)
    pm.fill(QtGui.QColor(0, 0, 0, 0))
    qp = QtGui.QPainter(pm)
    qp.setRenderHint(QtGui.QPainter.Antialiasing)
    r = QtCore.QRectF(1, 1, size * scale - 2, size * scale - 2)
    if state == "done":
        qp.setPen(Qt.NoPen)
        qp.setBrush(QtGui.QColor(p["ok"]))
        qp.drawEllipse(r)
        pen = QtGui.QPen(QtGui.QColor(p["ok_text"]), 2.6 * scale / 2)
        pen.setCapStyle(Qt.RoundCap)
        pen.setJoinStyle(Qt.RoundJoin)
        qp.setPen(pen)
        s = size * scale
        qp.drawPolyline([QtCore.QPointF(s * 0.30, s * 0.52), QtCore.QPointF(s * 0.44, s * 0.66),
                         QtCore.QPointF(s * 0.70, s * 0.38)])
    else:
        if state == "current":
            qp.setPen(Qt.NoPen)
            qp.setBrush(QtGui.QColor(p["accent"]))
            colour = QtGui.QColor("#ffffff")
        else:
            qp.setPen(QtGui.QPen(QtGui.QColor(p["line"]), 2))
            qp.setBrush(Qt.NoBrush)
            colour = QtGui.QColor(p["muted"])
        qp.drawEllipse(r)
        f = QtGui.QFont("Segoe UI")
        f.setPixelSize(int(size * scale * 0.5))
        qp.setFont(f)
        qp.setPen(colour)
        qp.drawText(r, Qt.AlignCenter, str(number))
    qp.end()
    pm.setDevicePixelRatio(scale)
    return QtGui.QIcon(pm)


class StepBar(QtWidgets.QWidget):
    """✓ Open file ─ ✓ Buildings ─ ③ Stickers ─ ④ Export. Any step can be clicked at any time; a pill of glass
    slides under the current one."""

    stepClicked = QtCore.Signal(int)

    def __init__(self, names, parent=None):
        super().__init__(parent)
        self.setObjectName("StepBar")
        self._palette = th.palette("light")
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        self._buttons = []
        self._states = ["todo"] * len(names)
        for i, name in enumerate(names):
            if i:
                line = QtWidgets.QFrame()
                line.setObjectName("StepLine")
                line.setFixedSize(28, 1)
                lay.addWidget(line, 0, Qt.AlignVCenter)
            b = QtWidgets.QToolButton(text=name)
            b.setProperty("step", True)
            b.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
            b.setIconSize(QtCore.QSize(22, 22))
            b.setCursor(Qt.PointingHandCursor)
            b.clicked.connect(lambda _=False, i=i: self.stepClicked.emit(i))
            lay.addWidget(b)
            self._buttons.append(b)
        self.pill = motion.SlidingPill(self, self._buttons, current=self._current_button)
        self._refresh()

    def _current_button(self):
        return next((b for b, s in zip(self._buttons, self._states) if s == "current"), None)

    def set_palette(self, palette: dict) -> None:
        self._palette = palette
        self._refresh()

    def set_state(self, done, current) -> None:
        self._states = ["current" if i == current else ("done" if i in done else "todo")
                        for i in range(len(self._buttons))]
        self._refresh()

    def step_state(self, i: int) -> str:
        return self._states[i]

    def _refresh(self) -> None:
        for i, (b, state) in enumerate(zip(self._buttons, self._states)):
            b.setIcon(_step_icon(state, i + 1, self._palette))
            if b.property("state") != state:
                b.setProperty("state", state)
                repolish(b)
        if self.pill._current is not self._current_button():
            self.pill.slide()


# the top bar's sizes (made smaller on 17 December: it looked too full)
BAR_H, BTN, ICON = 44, 26, 17
# the menu's commands with a button of their own after the file's name: (how the menu's words start, icon)
FILE_BUTTONS = (("New model", "file-plus"), ("Open project", "folder-open"), ("Save project", "device-floppy"),
                ("Save as", "device-floppy-plus"), ("Import 3D model", "cube"),
                ("TIFF / GeoTIFF Photo Studio", "photo-studio"), ("Put an aerial photo", "photo-on-ground"))


class FestiveIcon(QtWidgets.QWidget):
    """A festive decoration (festive_art *kind*) drawn as it paints: sharp on any screen, also after the window moves
    to one with another pixel density."""

    def __init__(self, kind: str, width: int, height: int, parent=None):
        super().__init__(parent)
        self._kind = kind
        self.setFixedSize(width, height)
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)

    def paintEvent(self, e):
        from . import festive_art

        p = QtGui.QPainter(self)
        try:
            p.setRenderHint(QtGui.QPainter.Antialiasing, True)
            festive_art.paint(p, self._kind, QtCore.QRectF(self.rect()), 0.0)
        finally:
            p.end()


class TopBar(QtWidgets.QWidget):
    presentToggled = QtCore.Signal(bool)
    framingClicked = QtCore.Signal()
    automationClicked = QtCore.Signal()
    themeToggled = QtCore.Signal()
    exportClicked = QtCore.Signal()

    def __init__(self, menu: QtWidgets.QMenu, undo: QtGui.QAction, redo: QtGui.QAction, steps, parent=None):
        super().__init__(parent)
        self.setObjectName("TopBar")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setFixedHeight(BAR_H)
        self._undo, self._redo = undo, redo
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(8, 0, 8, 0)
        lay.setSpacing(5)
        self.menu = menu  # the window's menu: the ☰ panel (menupanel.py) is drawn from it each time it opens
        self.menu_panel = None
        self._theme = "light"
        self.menu_btn = QtWidgets.QToolButton(toolTip="Menu")
        self.menu_btn.setIconSize(QtCore.QSize(ICON + 1, ICON + 1))
        self.menu_btn.setFixedSize(BTN, BTN)
        self.menu_btn.setCursor(Qt.PointingHandCursor)
        self.menu_btn.clicked.connect(lambda: self.open_menu())
        if not th.icon("menu-2", "#000000").isNull():
            self.menu_btn.setText("")
        else:
            self.menu_btn.setText("☰")
        logo = QtWidgets.QLabel()
        logo_file = th.ICON_DIR / "app.png"
        if logo_file.exists():
            dpr = self.devicePixelRatioF()
            pm = QtGui.QPixmap(str(logo_file)).scaled(int(22 * dpr), int(22 * dpr), Qt.KeepAspectRatio,
                                                       Qt.SmoothTransformation)
            pm.setDevicePixelRatio(dpr)
            logo.setPixmap(pm)
        logo.setToolTip("PostTerra SketchMapper")
        self.logo = logo
        app = QtWidgets.QLabel("PostTerra SketchMapper")
        app.setObjectName("AppName")
        self.app_name = app
        self.file_label = QtWidgets.QLabel("")
        self.file_label.setProperty("muted", True)
        # a narrow window drops these first, in this order (the view switch's Scenes joins them): see _fit_width
        self._optional = [self.file_label, app]
        self._fit_queued = False
        self.step_bar = StepBar(steps)
        self.undo_btn = QtWidgets.QToolButton()
        self.undo_btn.setDefaultAction(undo)
        self.redo_btn = QtWidgets.QToolButton()
        self.redo_btn.setDefaultAction(redo)
        for b in (self.undo_btn, self.redo_btn):
            b.setToolButtonStyle(Qt.ToolButtonIconOnly)
            b.setIconSize(QtCore.QSize(ICON, ICON))
            b.setFixedSize(BTN, BTN)
            b.setCursor(Qt.PointingHandCursor)
        self.mode_seg = Segmented(["Design", "Present"])
        self.mode_seg.setToolTip("Present: show the design to a customer (F5)")
        self.mode_seg.changed.connect(lambda i: self.presentToggled.emit(i == 1))
        self.frame_btn = QtWidgets.QToolButton(
            toolTip="Manual Framing Builder: draw beams, rafters, piers, joists & arrays manually (Ctrl+Shift+F)"
        )
        self.frame_btn.setObjectName("FrameButton")
        self.frame_btn.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.frame_btn.setText("Frame")
        self.frame_btn.setIconSize(QtCore.QSize(15, 15))
        self.frame_btn.setFixedHeight(BTN)
        self.frame_btn.setCursor(Qt.PointingHandCursor)
        self.frame_btn.clicked.connect(self.framingClicked.emit)
        self.auto_btn = QtWidgets.QToolButton(toolTip="Smart Automations: 1-click offline layout, roofing, staging & showcase (Ctrl+Shift+A)")
        self.auto_btn.setObjectName("AutoButton")
        self.auto_btn.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.auto_btn.setText("Automate")
        self.auto_btn.setIconSize(QtCore.QSize(15, 15))
        self.auto_btn.setFixedHeight(BTN)
        self.auto_btn.setCursor(Qt.PointingHandCursor)
        self.auto_btn.clicked.connect(self.automationClicked.emit)
        self.theme_btn = QtWidgets.QToolButton(toolTip="Themes: pick a theme or make your own")
        self.theme_btn.setObjectName("ThemeButton")
        self.theme_btn.setIconSize(QtCore.QSize(ICON, ICON))
        self.theme_btn.setFixedSize(BTN, BTN)
        self.theme_btn.setCursor(Qt.PointingHandCursor)
        self.theme_btn.clicked.connect(self.themeToggled.emit)
        self.export_btn = QtWidgets.QPushButton("Export")
        self.export_btn.setProperty("primary", True)
        self.export_btn.setFixedHeight(BTN)
        self.export_btn.setCursor(Qt.PointingHandCursor)
        self.export_btn.clicked.connect(self.exportClicked.emit)
        lay.addWidget(self.menu_btn)
        lay.addWidget(logo)
        self.star = QtWidgets.QLabel("★")  # the Christmas theme's gold star before the app's name
        self.star.setObjectName("XmasStar")
        self.star.setVisible(False)
        lay.addWidget(self.star)
        self.moon = FestiveIcon("moon_star", 30, 22)  # the Hari Raya theme's gold moon and star before the app's name
        self.moon.setObjectName("RayaMoon")
        self.moon.setVisible(False)
        lay.addWidget(self.moon)
        lay.addWidget(app)
        lay.addWidget(self.file_label)
        lay.addWidget(self._build_file_buttons())
        lay.addStretch(1)
        lay.addWidget(self.step_bar)
        self.step_bar.hide()  # taken off the bar on request (2026-12-04): the panel's Workflow list shows the steps;
        # it still follows them, so step_bar.show() brings it back
        lay.addStretch(1)
        # "Find a tool…": every tool and command by a few words (Ctrl+K); the panel buttons go between it and Undo
        self.find_box = FindBox()
        lay.addWidget(self.find_box)
        for w in (self.undo_btn, self.redo_btn, self.mode_seg, self.frame_btn, self.auto_btn, self.theme_btn, self.export_btn):
            lay.addWidget(w)
        self.retint("light")

    def _build_file_buttons(self) -> QtWidgets.QWidget:
        """New, Open, Save, Save as, Import 3D model, the GeoTIFF Photo Studio and a photo under the design: the menu's
        own commands, one click away."""
        self.file_bar = QtWidgets.QWidget()
        self.file_bar.setObjectName("FileButtons")
        row = QtWidgets.QHBoxLayout(self.file_bar)
        row.setContentsMargins(6, 0, 6, 0)
        row.setSpacing(2)
        self.file_btns = {}
        acts = [a for top in self.menu.actions() if top.menu() is not None for a in top.menu().actions()]
        for words, icon in FILE_BUTTONS:
            act = next((a for a in acts if a.text().replace("&", "").startswith(words)), None)
            if act is None:
                continue
            b = QtWidgets.QToolButton()
            b.setObjectName("FileButton")
            name = act.text().replace("&&", "\0").replace("&", "").replace("\0", "&").replace("…", "")
            b.setAccessibleName(name)
            keys = act.shortcut().toString(QtGui.QKeySequence.NativeText)
            b.setToolTip(name + (f"  ({keys})" if keys else ""))
            b.setIconSize(QtCore.QSize(ICON, ICON))
            b.setFixedSize(BTN, BTN)
            b.setCursor(Qt.PointingHandCursor)
            b.setEnabled(act.isEnabled())
            b.clicked.connect(lambda _=False, act=act: act.trigger())
            act.enabledChanged.connect(b.setEnabled)
            b.setProperty("iconName", icon)
            row.addWidget(b)
            self.file_btns[words] = b
        self.file_bar.setVisible(bool(self.file_btns))
        return self.file_bar

    def open_menu(self, text: str = "", force: bool = False) -> None:
        """Open the ☰ panel under the ☰ button (with *text* already in its search box); a click on ☰ while it is open
        closes it. *force* (Ctrl+K) opens it even right after it closed."""
        from .menupanel import MenuPanel

        if self.menu_panel is None:
            self.menu_panel = MenuPanel(self.menu, self.window())
        panel = self.menu_panel
        if panel.isVisible():
            panel.hide()
            return
        if not (text or force) and panel.recently_closed():  # that click closed it (a popup closes on outside clicks)
            return
        panel.set_theme(self._theme)
        panel.arrange = getattr(self, "arrange_menu", None)  # the short menu (ui/simple_tools.py)
        panel.popup(self.menu_btn, text)

    def add_panel_toggles(self, left: QtGui.QAction | None, right: QtGui.QAction | None = None) -> None:
        """Panel toggle button(s) before Undo that fold the side panel away and bring it back. Their icon's side strip
        is filled while that side shows a panel. Passing left=None shows only the right-side Scene panel toggle."""
        pairs = []
        if left is not None:
            pairs.append((left, "layout-sidebar"))
        if right is not None:
            pairs.append((right, "layout-sidebar-right"))
        self._panel_acts = tuple(pairs)
        lay = self.layout()
        at = lay.indexOf(self.undo_btn)
        self.panel_btns = []
        for i, (act, _name) in enumerate(pairs):
            b = QtWidgets.QToolButton()
            b.setObjectName("PanelToggle")
            b.setDefaultAction(act)
            b.setToolButtonStyle(Qt.ToolButtonIconOnly)
            b.setIconSize(QtCore.QSize(ICON, ICON))
            b.setFixedSize(BTN, BTN)
            b.setCursor(Qt.PointingHandCursor)
            lay.insertWidget(at + i, b)
            self.panel_btns.append(b)
        if pairs:
            lay.insertSpacing(at + len(pairs), 4)
        self.retint(self._theme)

    def add_view_switch(self, switch: QtWidgets.QWidget) -> None:
        """The 3D | Plan + 3D | 3 views switch (and Scenes) just before "Find a tool…"."""
        lay = self.layout()
        lay.insertWidget(lay.indexOf(self.find_box), switch)
        lay.insertSpacing(lay.indexOf(self.find_box), 4)
        lay.setSizeConstraint(QtWidgets.QLayout.SetNoConstraint)  # a narrow window drops names (_fit_width) rather
        self._queue_fit()  # than growing the window or pushing the bar into the tool bar's » menu

    def add_optional(self, w: QtWidgets.QWidget) -> None:
        """*w* goes, after the names, when the window is too narrow for everything."""
        if w not in self._optional:
            self._optional.append(w)
            self._queue_fit()

    def minimumSizeHint(self) -> QtCore.QSize:
        return QtCore.QSize(240, BAR_H)

    def _queue_fit(self) -> None:
        if not self._fit_queued:
            self._fit_queued = True
            QtCore.QTimer.singleShot(0, self, self._fit_width)

    def _fit_width(self) -> None:
        """Show the file name, the app's name and Scenes while everything fits; drop them in that order when not."""
        self._fit_queued = False
        lay = self.layout()
        if lay is None:
            return
        extra = {w: w.minimumSizeHint().width() + lay.spacing() for w in self._optional}
        base = lay.minimumSize().width() - sum(extra[w] for w in self._optional if not w.isHidden())
        keep = list(self._optional)
        while keep and base + sum(extra[w] for w in keep) > self.width():
            keep.pop(0)
        for w in self._optional:
            if w.isHidden() == (w in keep):
                w.setVisible(w in keep)

    def event(self, e):
        if e.type() == QtCore.QEvent.LayoutRequest:  # a longer file name, another scene: check the fit again
            self._queue_fit()
        return super().event(e)

    def set_file_name(self, name: str) -> None:
        short = elide(name, 40)
        changed = short != self.file_label.text()
        self.file_label.setText(short)
        self.file_label.setToolTip(name)
        if changed and short and self.file_label.isVisible():
            motion.fade_in(self.file_label, ms=180)

    def set_present(self, on: bool) -> None:
        self.mode_seg.set_index(1 if on else 0)

    def set_star(self, on: bool) -> None:
        want = bool(on)
        was = self.star.isVisible()
        self.star.setVisible(want)
        if want and not was and self.isVisible():
            motion.fade_in(self.star, ms=200)

    def set_moon(self, on: bool) -> None:
        """Show the Hari Raya moon and star or hide it."""
        want = bool(on)
        was = self.moon.isVisible()
        self.moon.setVisible(want)
        if want and not was and self.isVisible():
            motion.fade_in(self.moon, ms=200)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        from . import festive

        festive.follow(self)  # the theme's string of lights and snow cap stay on the edges
        self._fit_width()

    def retint(self, theme_name: str) -> None:
        p = th.palette(theme_name)
        self._theme = th._name(theme_name)
        if self.menu_panel is not None:
            self.menu_panel.set_theme(self._theme)
        self.find_box.set_theme(self._theme)
        self.menu_btn.setIcon(th.icon("menu-2", p["text"]))
        for b in self.file_btns.values():
            b.setIcon(th.icon(b.property("iconName"), p["text"]))
        self._undo.setIcon(th.icon("arrow-back-up", p["text"]))
        self._redo.setIcon(th.icon("arrow-forward-up", p["text"]))
        self.theme_btn.setIcon(th.icon("palette", p["text"]))
        if self.theme_btn.icon().isNull():
            self.theme_btn.setText("Theme")
        self.frame_btn.setIcon(th.icon("ruler-measure", p["text"], 15))
        self.frame_btn.setStyleSheet(
            f"QToolButton#FrameButton {{ padding: 0 6px; border-radius: 8px; "
            f"background: {p['field']}; color: {p['text']}; border: 1px solid {p['line']}; "
            f"font-weight: 600; font-size: 11px; }}"
            f"QToolButton#FrameButton:hover {{ border-color: {p['accent']}; color: {p.get('accent_text', p['accent'])}; }}"
        )
        self.auto_btn.setIcon(th.icon("sparkles", p.get("accent_text", p["accent"]), 15))
        self.auto_btn.setStyleSheet(
            f"QToolButton#AutoButton {{ padding: 0 6px; border-radius: 8px; "
            f"background: {p.get('accent_soft', p['field'])}; color: {p.get('accent_text', p['accent'])}; "
            f"font-weight: 600; font-size: 11px; }}"
            f"QToolButton#AutoButton:hover {{ background: {p['accent']}; color: {p.get('on_accent', '#ffffff')}; }}"
        )
        self.export_btn.setIcon(th.icon("download", p.get("on_accent", "#ffffff"), 14))
        self.step_bar.set_palette(p)
        for act, name in getattr(self, "_panel_acts", ()):
            ico = QtGui.QIcon()
            for state, file in ((QtGui.QIcon.Off, name), (QtGui.QIcon.On, name + "-filled")):
                pm = th._svg_pixmap(file, p["text"], 24)
                if pm is not None:
                    ico.addPixmap(pm, QtGui.QIcon.Normal, state)
            act.setIcon(ico)
