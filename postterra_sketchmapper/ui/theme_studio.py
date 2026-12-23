"""The Theme studio: make and keep own themes for the app's UI (a theme never touches the 3D view or the buildings).

Left, every theme (the presets, then the user's own) as a swatch; right, the editor in sections Colours · Glass &
shape · Text · Layout · Extras. Every change shows on the real window at once (the app is the preview) and saves
itself a moment later. The first change to a preset makes "<name> (my copy)", so the presets stay as they are.
*Undo changes* puts back the theme and the layout that were showing when the window opened and removes the copies
made since. The Layout section edits the app's one layout, apart from the theme: themes never move bars or panels.
So are the Blocks colours in the Colours section: the plain walls and roofs of the open design and of new ones.
The Community section shows themes other users shared (community.py): a click shows one on the app, *Use this
theme* keeps it among the own themes, and closing without it puts back the theme before. *Share this theme…* sends
the own theme being edited to the community.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Callable

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from . import appearance as ap
from . import store, toolrail
from . import theme as th
from .theme_picker import same_theme, swatch_icon

SAVE_DELAY_MS = 400  # changes save themselves this long after the last one
SWATCH = QtCore.QSize(48, 30)

COLOURS = (  # field, label, what it colours
    ("accent", "Accent", "Buttons, the active tool and selections"),
    ("highlight", "Highlight", "Small touches: the focus ring, the step marker, the festive star and lights"),
    ("text", "Text", "Words on the panels and bars"),
    ("muted", "Quiet text", "Hints and second lines"),
    ("panel", "Panels", "The cards, bars, menus and dialogs"),
    ("backdrop", "Backdrop", "The colour field behind the window frame"),
)
COLOUR_FIELDS = tuple(c[0] for c in COLOURS)
STYLES = (("liquid", "Liquid"), ("frosted", "Frosted"), ("solid", "Solid"))
BASES = (("light", "Light (dark icons, light 3D view)"), ("dark", "Dark (light icons, dark 3D view)"))
SPACINGS = (("compact", "Compact"), ("normal", "Normal"), ("roomy", "Roomy"))
ICON_SIZES = (("small", "Small"), ("normal", "Normal"), ("large", "Large"))
EXTRAS = (  # field, label, tooltip
    ("snow", "Falling snow", "Snow on the bars, rails, panel cards, command bar and dialogs; never on the 3D view"),
    ("petals", "Falling petals", "Pink cherry-blossom petals drift down where the snow falls; never on the 3D view"),
    ("leaves", "Falling leaves", "Red, orange and gold maple leaves tumble down where the snow falls; never on the "
                                 "3D view"),
    ("ghosts", "Ghosts", "Little ghosts fade in and out where the snow falls, shy of the pointer; never on the 3D view"),
    ("rising_lights", "Rising lights", "Little warm lights float slowly up where the snow falls, swirling round the "
                                       "pointer; never on the 3D view"),
    ("feathers", "Falling feathers", "Black-and-white hornbill feathers drift down where the snow falls, rocking as "
                                     "they go; never on the 3D view"),
    ("lights", "Twinkling lights along the top bar", "A string of small coloured bulbs under the top bar"),
    ("snow_caps", "Snow caps", "A soft rim of snow on the top edges of the cards, the top bar and the command bar"),
    ("star", "A star before the app name", "A small star in the highlight colour"),
)
DECOR_CHOICES = (  # data, text
    ("", "None"),
    ("cny", "Chinese New Year: lanterns, oranges"),
    ("raya", "Hari Raya: moon and star, ketupat that spin, songket trim, pelita"),
    ("gawai", "Gawai: beadwork with tassels, a hornbill, rice, sape and tajau"),
    ("halloween", "Halloween: bats, jack-o'-lanterns"),
    ("christmas", "Christmas: tree and gifts"),
    ("sakura", "Sakura: blossom branches and a cherry tree"),
    ("autumn", "Autumn: maple branches and a maple tree"),
)
OUTFIT_CHOICES = (("", "His PostTerra polo"), ("cny", "Chinese New Year"), ("raya", "Hari Raya"), ("gawai", "Gawai"),
                  ("halloween", "Halloween"), ("christmas", "Christmas"))
SLIDERS = (  # field, label, slider range, slider -> value, value -> slider, unit
    ("see_through", "See-through", (0, 100), int, int, "%"),
    ("blur", "Blur", (50, 200), lambda v: v / 100.0, lambda v: round(v * 100), "%"),
    ("roundness", "Roundness", (0, 200), lambda v: v / 100.0, lambda v: round(v * 100), "%"),
)


def _chip(colour: str) -> QtGui.QIcon:
    """A small rounded square of *colour* for a colour button."""
    pm = QtGui.QPixmap(36, 36)
    pm.setDevicePixelRatio(2.0)
    pm.fill(Qt.transparent)
    p = QtGui.QPainter(pm)
    try:
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        p.setPen(QtGui.QPen(QtGui.QColor(0, 0, 0, 70), 1.0))
        p.setBrush(th.qcolor(colour))
        p.drawRoundedRect(QtCore.QRectF(1.5, 1.5, 15, 15), 4, 4)
    finally:
        p.end()
    return QtGui.QIcon(pm)


class ThemeStudio(QtWidgets.QDialog):
    """The studio window. *apply* wears a theme on the app, *get_layout* / *set_layout* read and change the app's
    layout switches (mirror, spacing, icons, tool_names), *current* is the theme showing now. *community*: the
    community.Community the shared themes come from (None: no Community section list); *share*: called with the own
    theme to share it (the window's share_theme; None: no sharing)."""

    def __init__(self, parent, apply: Callable[[ap.Theme], None], get_layout: Callable[[], dict],
                 set_layout: Callable[[dict], None], current: ap.Theme, community=None,
                 share: Callable[[ap.Theme], None] | None = None,
                 customize_toolbar: Callable[[], object] | None = None,
                 get_blocks: Callable[[], dict] | None = None, set_blocks: Callable[[dict], None] | None = None):
        super().__init__(parent)
        # the blocks' colours (gui.block_colours / set_block_colours; None: no Blocks row)
        self._get_blocks, self._set_blocks = get_blocks, set_blocks
        self._start_blocks: dict = {}
        self._block_btns: dict[str, QtWidgets.QPushButton] = {}
        self.setObjectName("ThemeStudio")
        self.setWindowTitle("Theme studio")
        self.setModal(False)
        self._apply = apply
        self._get_layout = get_layout
        self._set_layout = set_layout
        self._customize_toolbar = customize_toolbar
        self.current = current
        self._start = current
        self._start_layout: dict = {}
        self._start_names: set = set()  # the start theme's names (it may be renamed here)
        self._made: list[str] = []  # copies made since the window opened (Undo changes removes them)
        self._dirty = False
        self._save_timer = QtCore.QTimer(self)
        self._save_timer.setSingleShot(True)
        self._save_timer.setInterval(SAVE_DELAY_MS)
        self._save_timer.timeout.connect(self.flush)
        self._fields: dict[str, QtWidgets.QWidget] = {}
        self._community = community
        self._share = share
        self._preview: ap.Theme | None = None  # a shared theme showing on the app, not kept yet

        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 14)
        root.setSpacing(10)
        title = QtWidgets.QLabel("Theme studio")
        title.setProperty("role", "title")
        f = title.font()
        f.setPointSizeF(f.pointSizeF() * 1.35)
        f.setBold(True)
        title.setFont(f)
        root.addWidget(title)
        note = QtWidgets.QLabel("Every change shows on the app at once and saves itself. The presets stay as they "
                                "are: your first change to one makes your own copy.")
        note.setProperty("muted", True)
        note.setWordWrap(True)
        root.addWidget(note)

        body = QtWidgets.QHBoxLayout()
        body.setSpacing(14)
        self.list = QtWidgets.QListWidget()
        self.list.setObjectName("ThemeList")
        self.list.setIconSize(SWATCH)
        self.list.setFixedWidth(230)
        self.list.setVerticalScrollMode(QtWidgets.QAbstractItemView.ScrollPerPixel)
        self.list.currentItemChanged.connect(self._picked)
        body.addWidget(self.list)
        right = QtWidgets.QVBoxLayout()
        right.setSpacing(8)
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.setObjectName("ThemeSections")
        self.tabs.addTab(self._colours_page(), "Colours")
        self.tabs.addTab(self._glass_page(), "Glass && shape")
        self.tabs.addTab(self._text_page(), "Text")
        self._layout_tab = self._layout_page()
        self.tabs.addTab(self._layout_tab, "Layout")
        self.tabs.addTab(self._extras_page(), "Extras")
        self.community_tab = self._community_page()
        self.tabs.addTab(self.community_tab, "Community")
        self.tabs.currentChanged.connect(self._tab_changed)
        right.addWidget(self.tabs, 1)
        self.warning = QtWidgets.QLabel()
        self.warning.setObjectName("ThemeWarning")
        self.warning.setWordWrap(True)
        self.warning.hide()
        right.addWidget(self.warning)
        self.fixed_note = QtWidgets.QLabel("High contrast stays as it is, so it is always the easiest to read: pick "
                                           "another theme to change colours. The layout can still change.")
        self.fixed_note.setObjectName("ThemeFixedNote")
        self.fixed_note.setProperty("muted", True)
        self.fixed_note.setWordWrap(True)
        self.fixed_note.hide()
        right.addWidget(self.fixed_note)
        body.addLayout(right, 1)
        root.addLayout(body, 1)

        buttons = QtWidgets.QHBoxLayout()
        buttons.setSpacing(6)
        self._buttons: dict[str, QtWidgets.QPushButton] = {}
        for name, text, tip, slot in (
                ("duplicate", "Duplicate", "Make a copy of this theme among your own", self._duplicate),
                ("rename", "Rename…", "Give this theme another name", self._rename),
                ("delete", "Delete", "Remove this theme from this PC", self._delete),
                ("export", "Export…", "Save this theme as a .pttheme file to pass it to another PC", self._export),
                ("import", "Import…", "Add a theme from a .pttheme file", self._import),
                ("share", "Share this theme…", "Send this theme to the community (Anthony or Aniq looks at it "
                                               "first)", self._share_current),
                ("reset", "Reset", "Back to the preset this theme came from", self._reset)):
            buttons.addWidget(self._button(name, text, tip, slot))
        buttons.addStretch(1)
        buttons.addWidget(self._button("undo_changes", "Undo changes",
                                       "Put back the theme and layout from when this window opened, and remove the "
                                       "copies made since", self.undo_changes))
        buttons.addWidget(self._button("close", "Close", "Close the studio; the theme showing stays", self.close))
        root.addLayout(buttons)

        self.restart(current)
        self.resize(820, 560)

    def restart(self, current: ap.Theme) -> None:
        """Begin again from *current* (the window opened anew): Undo changes goes back to it and to the layout now."""
        self.flush()
        self.current = self._start = current
        # the person's own theme as saved now: what shows may be the calendar's festival (Undo changes puts it back)
        self._own_start = ap.own_state()
        self._start_layout = dict(self._get_layout())
        self._start_blocks = dict(self._get_blocks()) if self._get_blocks is not None else {}
        self.sync_blocks()
        self._start_names = {current.name} if not current.builtin else set()
        self._made = []
        self._refill()
        self._sync()
        self._sync_layout(self._start_layout)

    # ------------------------------------------------------------------ building
    def _button(self, name, text, tip, slot) -> QtWidgets.QPushButton:
        b = QtWidgets.QPushButton(text)
        b.setObjectName(name)
        b.setToolTip(tip)
        b.setAutoDefault(False)
        b.clicked.connect(slot)
        self._buttons[name] = b
        return b

    @staticmethod
    def _page() -> tuple[QtWidgets.QWidget, QtWidgets.QFormLayout]:
        page = QtWidgets.QWidget()
        form = QtWidgets.QFormLayout(page)
        form.setContentsMargins(6, 12, 6, 6)
        form.setHorizontalSpacing(14)
        form.setVerticalSpacing(9)
        form.setLabelAlignment(Qt.AlignRight | Qt.AlignVCenter)
        return page, form

    def _colour_button(self, field: str, label: str, tip: str) -> QtWidgets.QPushButton:
        b = QtWidgets.QPushButton()
        b.setObjectName(f"field_{field}")
        b.setToolTip(tip)
        b.setAutoDefault(False)
        b.setMinimumWidth(110)
        b.clicked.connect(lambda _=False, f=field, l=label: self._pick_colour(f, l))
        self._fields[field] = b
        return b

    def _colours_page(self) -> QtWidgets.QWidget:
        page, form = self._page()
        base = QtWidgets.QComboBox()
        base.setObjectName("field_base")
        base.setToolTip("Icons and the 3D view follow light or dark; changing it also takes that base's text, panel "
                        "and backdrop colours (the accent, highlight and extras stay)")
        for key, text in BASES:
            base.addItem(text, key)
        base.currentIndexChanged.connect(lambda i, w=base: self.set_value("base", w.itemData(i)))
        self._fields["base"] = base
        form.addRow("Light or dark", base)
        for field, label, tip in COLOURS:
            form.addRow(label, self._colour_button(field, label, tip))
        blobs = QtWidgets.QHBoxLayout()
        blobs.setSpacing(6)
        for i in range(1, 5):
            b = self._colour_button(f"blob{i}", f"Backdrop blob {i}", "A soft patch of colour in the backdrop")
            b.setMinimumWidth(0)
            blobs.addWidget(b)
        blobs.addStretch(1)
        form.addRow("Backdrop blobs", blobs)
        if self._set_blocks is not None:
            form.addRow("Blocks", self._blocks_row())
        return page

    def _blocks_row(self) -> QtWidgets.QHBoxLayout:
        """The colours of plain blocks in the 3D view: Walls, Roof and White (both back to white)."""
        row = QtWidgets.QHBoxLayout()
        row.setSpacing(6)
        for key, text, what in (("walls", "Walls", "walls"), ("roof", "Roof", "roofs")):
            b = QtWidgets.QPushButton(text)
            b.setObjectName(f"block_{key}")
            b.setToolTip(f"The colour of plain {what}, in this design and in new ones (painted faces keep their paint)")
            b.setAutoDefault(False)
            b.clicked.connect(lambda _=False, k=key: self._pick_block_colour(k))
            self._block_btns[key] = b
            row.addWidget(b)
        white = QtWidgets.QPushButton("All white")
        white.setObjectName("block_white")
        white.setToolTip("Walls and roofs white again, as a new block is")
        white.setAutoDefault(False)
        white.clicked.connect(lambda: self.set_block_colours(walls=(255, 255, 255), roof=(255, 255, 255)))
        row.addWidget(white)
        row.addStretch(1)
        return row

    def sync_blocks(self) -> None:
        """The Blocks buttons show the open design's colours."""
        if self._block_btns and self._get_blocks is not None:
            now = self._get_blocks()
            for key, b in self._block_btns.items():
                b.setIcon(_chip("#%02x%02x%02x" % tuple(now[key])))

    def set_block_colours(self, **colours) -> None:
        """Colour the open design's blocks (walls=, roof=) and keep the colours for new designs."""
        self._set_blocks({**colours, **{f"new_{k}": v for k, v in colours.items()}})
        self.sync_blocks()

    def _pick_block_colour(self, key: str) -> None:
        c = QtWidgets.QColorDialog.getColor(QtGui.QColor(*self._get_blocks()[key]), self,
                                            "Wall colour" if key == "walls" else "Roof colour")
        if c.isValid():
            self.set_block_colours(**{key: (c.red(), c.green(), c.blue())})

    def _glass_page(self) -> QtWidgets.QWidget:
        page, form = self._page()
        for field, label, (lo, hi), to_value, _to_slider, unit in SLIDERS:
            row = QtWidgets.QHBoxLayout()
            s = QtWidgets.QSlider(Qt.Horizontal)
            s.setObjectName(f"field_{field}")
            s.setRange(lo, hi)
            s.setTracking(False)  # the theme changes when the handle is let go (a whole-app restyle per step is slow)
            shown = QtWidgets.QLabel()
            shown.setMinimumWidth(44)
            shown.setProperty("muted", True)
            s.sliderMoved.connect(lambda v, w=shown, u=unit: w.setText(f"{v} {u}"))
            s.valueChanged.connect(lambda v, f=field, conv=to_value: self.set_value(f, conv(v)))
            s.setProperty("shown", shown)
            row.addWidget(s, 1)
            row.addWidget(shown)
            self._fields[field] = s
            form.addRow(label, row)
        style = QtWidgets.QComboBox()
        style.setObjectName("field_glass_style")
        for key, text in STYLES:
            style.addItem(text, key)
        style.setToolTip("Liquid: the side cards' glass · Frosted: flatter · Solid: no see-through, the fastest")
        style.currentIndexChanged.connect(lambda i, w=style: self.set_value("glass_style", w.itemData(i)))
        self._fields["glass_style"] = style
        form.insertRow(2, "Glass style", style)
        hint = QtWidgets.QLabel("The glass settings apply everywhere: cards, bars, rails, menus and dialogs. Solid is "
                                "plain and the fastest on slow PCs.")
        hint.setProperty("muted", True)
        hint.setWordWrap(True)
        form.addRow(hint)
        return page

    def _text_page(self) -> QtWidgets.QWidget:
        page, form = self._page()
        family = QtWidgets.QFontComboBox()
        family.setObjectName("field_font_family")
        family.currentFontChanged.connect(lambda f: self.set_value("font_family", f.family()))
        self._fields["font_family"] = family
        form.addRow("Font", family)
        size = QtWidgets.QDoubleSpinBox()
        size.setObjectName("field_font_size")
        size.setRange(8.0, 12.0)
        size.setSingleStep(0.5)
        size.setDecimals(1)
        size.setSuffix(" pt")
        size.setKeyboardTracking(False)
        size.valueChanged.connect(lambda v: self.set_value("font_size", float(v)))
        self._fields["font_size"] = size
        form.addRow("Size", size)
        return page

    def _layout_page(self) -> QtWidgets.QWidget:
        page, form = self._page()
        note = QtWidgets.QLabel("The layout belongs to the app, not to a theme: it stays when you pick another theme "
                                "and is not saved in theme files.")
        note.setProperty("muted", True)
        note.setWordWrap(True)
        form.addRow(note)
        mirror = QtWidgets.QCheckBox("Mirror left and right")
        mirror.setObjectName("layout_mirror")
        mirror.setToolTip("The tool rail goes right, the tray rail and the panels go left")
        mirror.toggled.connect(lambda on: self._set_layout({"mirror": bool(on)}))
        form.addRow(mirror)
        spacing_combo = QtWidgets.QComboBox()
        spacing_combo.setObjectName("layout_spacing")
        for key, text in SPACINGS:
            spacing_combo.addItem(text, key)
        spacing_combo.currentIndexChanged.connect(
            lambda i, w=spacing_combo: self._set_layout({"spacing": w.itemData(i)})
        )
        form.addRow("Card spacing", spacing_combo)
        icons_combo = QtWidgets.QComboBox()
        icons_combo.setObjectName("layout_icons")
        for key, text in ICON_SIZES:
            icons_combo.addItem(text, key)
        icons_combo.currentIndexChanged.connect(
            lambda i, w=icons_combo: self._on_icon_preset_changed(w.itemData(i))
        )
        form.addRow("Rail icons", icons_combo)
        px_row = QtWidgets.QHBoxLayout()
        px_row.setSpacing(8)
        px_slider = QtWidgets.QSlider(Qt.Horizontal)
        px_slider.setObjectName("layout_icon_px_slider")
        px_slider.setRange(store.ICON_PX_MIN, store.ICON_PX_MAX)
        px_slider.setSingleStep(1)
        px_slider.setPageStep(4)
        px_slider.setToolTip("Adjust toolbar and panel icon size live in pixels (12 px to 36 px)")
        px_spin = QtWidgets.QSpinBox()
        px_spin.setObjectName("layout_icon_px_spin")
        px_spin.setRange(store.ICON_PX_MIN, store.ICON_PX_MAX)
        px_spin.setSuffix(" px")
        px_spin.setFixedWidth(78)
        px_spin.setToolTip("Exact toolbar and panel icon size in pixels (12 px to 36 px)")
        px_slider.valueChanged.connect(self._on_icon_px_slider_changed)
        px_spin.valueChanged.connect(self._on_icon_px_spin_changed)
        px_row.addWidget(px_slider, 1)
        px_row.addWidget(px_spin)
        form.addRow("Icon size (px)", px_row)
        names = QtWidgets.QCheckBox("Tool names under the rail icons")
        names.setObjectName("layout_tool_names")
        names.toggled.connect(lambda on: self._set_layout({"tool_names": bool(on)}))
        form.addRow(names)
        customize_btn = QtWidgets.QPushButton("Customize toolbar icons…")
        customize_btn.setObjectName("layout_customize_toolbar")
        customize_btn.setAutoDefault(False)
        customize_btn.setToolTip("Arrange, pin, show, or hide Drawing Tools and Panel Icons and tune icon size (px)")
        customize_btn.clicked.connect(self._open_toolbar_customizer)
        form.addRow("", customize_btn)
        return page

    def _extras_page(self) -> QtWidgets.QWidget:
        page, form = self._page()
        for field, label, tip in EXTRAS:
            box = QtWidgets.QCheckBox(label)
            box.setObjectName(f"field_{field}")
            box.setToolTip(tip)
            box.toggled.connect(lambda on, f=field: self.set_value(f, bool(on)))
            self._fields[field] = box
            form.addRow(box)
        for field, label, choices, tip in (
                ("decor", "Decorations", DECOR_CHOICES,
                 "Festive decorations in the free space of the top band and the status row; never on the 3D view"),
                ("outfit", "Khubaib wears", OUTFIT_CHOICES,
                 "His costume in the 3D view (saved designs and 3D files keep his PostTerra polo)")):
            combo = QtWidgets.QComboBox()
            combo.setObjectName(f"field_{field}")
            combo.setToolTip(tip)
            for data, text in choices:
                combo.addItem(text, data)
            combo.currentIndexChanged.connect(lambda i, f=field, c=combo: self.set_value(f, c.itemData(i)))
            self._fields[field] = combo
            form.addRow(label, combo)
        drag = QtWidgets.QCheckBox("The Chinese New Year dragon")
        drag.setObjectName("field_dragon")
        drag.setToolTip("Flies along the top band when the theme is picked, then every 15 s")
        drag.toggled.connect(lambda on: self.set_value("dragon", bool(on)))
        self._fields["dragon"] = drag
        form.addRow(drag)
        hint = QtWidgets.QLabel("Any theme can have these. Decorations stand still and the dragon rests when animations "
                                "are off or the app is in the background.")
        hint.setProperty("muted", True)
        hint.setWordWrap(True)
        form.addRow(hint)
        # the pet belongs to the app, like the layout: it stays when the theme changes and is not in theme files
        from .pet import KINDS

        pet = QtWidgets.QCheckBox("A pet in the status row")
        pet.setObjectName("layout_pet")
        pet.setToolTip("A small pet idling at the bottom of the window. Click it to play or right-click to customize")
        kind = QtWidgets.QComboBox()
        kind.setObjectName("layout_pet_kind")
        kind.setMaxVisibleItems(12)
        for key, text in KINDS:
            kind.addItem(text, key)
        kind.setEnabled(False)
        pet.toggled.connect(kind.setEnabled)
        pet.toggled.connect(lambda on: self._set_layout({"pet": bool(on)}))
        kind.currentIndexChanged.connect(lambda i, w=kind: self._set_layout({"pet_kind": w.itemData(i)}))
        form.addRow(pet)
        form.addRow("Pet", kind)
        note = QtWidgets.QLabel("The pet belongs to the app, not to a theme: it stays when the theme changes.")
        note.setProperty("muted", True)
        note.setWordWrap(True)
        form.addRow(note)
        return page

    def _community_page(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(page)
        v.setContentsMargins(6, 12, 6, 6)
        v.setSpacing(8)
        self.community_status = QtWidgets.QLabel("Themes other SketchMapper users shared.")
        self.community_status.setObjectName("ThemeCommunityStatus")
        self.community_status.setWordWrap(True)
        self.community_status.setProperty("muted", True)
        v.addWidget(self.community_status)
        self.community_list = QtWidgets.QListWidget()
        self.community_list.setObjectName("ThemeCommunityList")
        self.community_list.setViewMode(QtWidgets.QListView.IconMode)
        self.community_list.setIconSize(QtCore.QSize(96, 96))
        self.community_list.setGridSize(QtCore.QSize(128, 140))
        self.community_list.setResizeMode(QtWidgets.QListView.Adjust)
        self.community_list.setMovement(QtWidgets.QListView.Static)
        self.community_list.setWordWrap(True)
        self.community_list.itemClicked.connect(self._community_clicked)
        v.addWidget(self.community_list, 1)
        row = QtWidgets.QHBoxLayout()
        refresh = QtWidgets.QPushButton("Refresh")
        refresh.setObjectName("ThemeCommunityRefresh")
        refresh.setAutoDefault(False)
        refresh.clicked.connect(lambda: self.refresh_community_themes(force=True))
        row.addWidget(refresh)
        row.addStretch(1)
        self.use_btn = QtWidgets.QPushButton("Use this theme")
        self.use_btn.setObjectName("ThemeCommunityUse")
        self.use_btn.setToolTip("Keep the theme showing among your own themes")
        self.use_btn.setAutoDefault(False)
        self.use_btn.setEnabled(False)
        self.use_btn.clicked.connect(self._use_preview)
        row.addWidget(self.use_btn)
        v.addLayout(row)
        credit = QtWidgets.QLabel("Shared under CC0: free for any use. Click one to see it on the app; closing "
                                  "without Use this theme puts yours back.")
        credit.setWordWrap(True)
        credit.setProperty("muted", True)
        v.addWidget(credit)
        return page

    # ------------------------------------------------------------------ the community's themes
    def _tab_changed(self, _index) -> None:
        if self.tabs.currentWidget() is self.community_tab:
            self.refresh_community_themes()

    def refresh_community_themes(self, force: bool = False) -> None:
        if self._community is None:
            self.community_status.setText("Open the Theme studio from the app to see the community's themes.")
            return
        self._community.refresh(self._community_themes_listed, force=force)

    def _community_themes_listed(self, entries, status) -> None:
        c = self._community
        themes = [e for e in entries if e.kind == "theme" and (status != "offline" or c.downloaded(e))]
        self.community_list.clear()
        blank = QtGui.QPixmap(96, 96)
        blank.fill(th.qcolor(self.current.panel))
        for e in themes:
            item = QtWidgets.QListWidgetItem(QtGui.QIcon(blank), f"{e.name}\nby {e.author or '?'}")
            item.setData(Qt.UserRole, e)
            item.setToolTip(e.description or e.name)
            self.community_list.addItem(item)
            c.thumb(e, lambda png, item=item: self._community_theme_thumb(item, png))
        n = len(themes)
        if status == "offline":
            self.community_status.setText("No internet: " + (f"the {n} shared theme{'s' if n != 1 else ''} you "
                                                            "looked at before." if n else "nothing to show yet."))
        else:
            self.community_status.setText(f"{n} theme{'s' if n != 1 else ''} shared by SketchMapper users."
                                          if n else "No shared themes yet: Share this theme… to be the first.")

    def _community_theme_thumb(self, item, png) -> None:
        pm = QtGui.QPixmap()
        if png is not None and pm.loadFromData(png, "PNG"):
            try:
                item.setIcon(QtGui.QIcon(pm))
            except RuntimeError:  # the list was filled again meanwhile
                pass

    def _community_clicked(self, item) -> None:
        entry = item.data(Qt.UserRole) if item is not None else None
        if entry is None or self._community is None:
            return
        self._community.download(entry, lambda preset, status: self._community_theme_got(entry, preset, status))

    def _community_theme_got(self, entry, preset, status) -> None:
        from .. import preset_use as pu
        from .. import presets as pr

        if status != "ok" or preset is None:
            self.community_status.setText({"newer": f"{entry.name}: {pr.NEWER}.",
                                           "offline": f"{entry.name}: no internet, try again when you are online."
                                           }.get(status, f"{entry.name} changed on the way, so it was not used."))
            return
        try:
            t = pu.theme_of(preset)
        except (ap.ThemeFileError, ValueError, KeyError):
            self.community_status.setText(f"{entry.name} is not a theme this SketchMapper can wear.")
            return
        self.flush()
        if self._preview is None:  # the own theme before looking: closing without Use this theme puts it back
            self._own_before_preview = ap.own_state()
        self._preview = t
        self._apply(t)
        self.use_btn.setEnabled(True)
        self.community_status.setText(f"Showing {entry.name} by {entry.author or '?'}: Use this theme keeps it; "
                                      "closing puts yours back.")

    def _use_preview(self) -> None:
        t = self._preview
        if t is None:
            return
        t = replace(t, name=ap.unique_name(t.name), builtin=False)
        ap.save_theme(t)
        self._preview = None
        self.use_btn.setEnabled(False)
        self._switch(t, apply=True)
        self.community_status.setText(f"{t.name} is among your themes now.")

    def _end_preview(self) -> None:
        """A shared theme was only looked at: wear the theme being edited again."""
        if self._preview is not None:
            self._preview = None
            self.use_btn.setEnabled(False)
            ap.restore_own_state(self._own_before_preview)
            self._apply(self.current)

    def _share_current(self) -> None:
        if self._share is None or self.current.builtin or th.is_contrast(self.current):
            return
        self.flush()
        self._share(self.current)

    # ------------------------------------------------------------------ showing the theme
    def _refill(self) -> None:
        """Rebuild the list (presets, then own themes) and select the current theme, applying nothing."""
        self.list.blockSignals(True)
        try:
            self.list.clear()
            own = ap.own_themes()
            for title, themes in (("Preset themes", ap.everyday_presets()), ("Festive themes", ap.festive_presets()),
                                  ("My themes", own)):
                head = QtWidgets.QListWidgetItem(title)
                head.setFlags(Qt.NoItemFlags)
                f = head.font()
                f.setBold(True)
                head.setFont(f)
                self.list.addItem(head)
                for t in themes:
                    item = QtWidgets.QListWidgetItem(swatch_icon(t, SWATCH), t.name)
                    item.setData(Qt.UserRole, t)
                    self.list.addItem(item)
            if not own:
                hint = QtWidgets.QListWidgetItem("Change a preset to start one")
                hint.setFlags(Qt.NoItemFlags)
                f = hint.font()
                f.setItalic(True)
                hint.setFont(f)
                self.list.addItem(hint)
            item = self._item_of(self.current)
            self.list.setCurrentItem(item)
            if item is not None:
                self.list.scrollToItem(item)
        finally:
            self.list.blockSignals(False)

    def _item_of(self, t: ap.Theme) -> QtWidgets.QListWidgetItem | None:
        for i in range(self.list.count()):
            item = self.list.item(i)
            other = item.data(Qt.UserRole)
            if other is not None and same_theme(other, t):
                return item
        return None

    def _sync(self) -> None:
        """Every editor control, the warning and the buttons as the current theme says (no change is made)."""
        t = self.current
        for field, w in self._fields.items():
            w.blockSignals(True)
            try:
                if field.startswith("blob"):
                    i = int(field[4:]) - 1
                    colour = t.blobs[i] if i < len(t.blobs) else t.backdrop  # High contrast has none
                    w.setIcon(_chip(colour))
                    w.setText("")
                    w.setToolTip(f"Backdrop blob {field[4:]}: {colour}")
                elif field in COLOUR_FIELDS:
                    colour = getattr(t, field)
                    w.setIcon(_chip(colour))
                    w.setText(colour)
                elif isinstance(w, QtWidgets.QSlider):
                    to_slider = next(s[4] for s in SLIDERS if s[0] == field)
                    unit = next(s[5] for s in SLIDERS if s[0] == field)
                    w.setValue(to_slider(getattr(t, field)))
                    w.property("shown").setText(f"{w.value()} {unit}")
                elif isinstance(w, QtWidgets.QFontComboBox):
                    w.setCurrentFont(QtGui.QFont(t.font_family))
                elif isinstance(w, QtWidgets.QComboBox):
                    w.setCurrentIndex(max(0, w.findData(getattr(t, field))))
                elif isinstance(w, QtWidgets.QDoubleSpinBox):
                    w.setValue(float(t.font_size))
                elif isinstance(w, QtWidgets.QCheckBox):
                    w.setChecked(bool(getattr(t, field)))
            finally:
                w.blockSignals(False)
        fixed = th.is_contrast(t)  # High contrast (View > Theme): shown, never edited
        for i in range(self.tabs.count()):
            if self.tabs.widget(i) is not self._layout_tab:
                self.tabs.widget(i).setEnabled(not fixed)
        self.fixed_note.setVisible(fixed)
        ok = ap.readable(t) or fixed
        if not ok:
            self.warning.setText(f"Text may be hard to read on these panels "
                                 f"(contrast {ap.contrast(t.text, t.panel):.1f} : 1).")
        self.warning.setVisible(not ok)
        own = not t.builtin
        self._buttons["duplicate"].setEnabled(not fixed)
        self._buttons["export"].setEnabled(not fixed)
        self._buttons["rename"].setEnabled(own)
        self._buttons["delete"].setEnabled(own)
        self._buttons["reset"].setEnabled(own and bool(t.preset))
        self._buttons["share"].setEnabled(own and not fixed and self._share is not None)

    def _effective_icon_px(self, layout: dict) -> int:
        raw_px = layout.get("icon_px")
        if raw_px is not None and int(raw_px) > 0:
            px = int(raw_px)
        else:
            saved_px = store.icon_px() if "icon_px" not in layout else 0
            if saved_px > 0:
                px = saved_px
            else:
                preset = layout.get("icons", "normal")
                px = toolrail.ICON_SIZES.get(preset, toolrail.ICON_SIZES["normal"])[0]
        return max(store.ICON_PX_MIN, min(store.ICON_PX_MAX, int(px)))

    def _sync_icon_px_controls(self, px: int) -> None:
        px = max(store.ICON_PX_MIN, min(store.ICON_PX_MAX, int(px)))
        for cls, obj_name in ((QtWidgets.QSlider, "layout_icon_px_slider"),
                              (QtWidgets.QSpinBox, "layout_icon_px_spin")):
            w = self.findChild(cls, obj_name)
            if w is not None:
                w.blockSignals(True)
                try:
                    w.setValue(px)
                finally:
                    w.blockSignals(False)

    def _sync_icon_px_from_layout(self, *_args) -> None:
        self._sync_icon_px_controls(self._effective_icon_px(self._get_layout()))

    def _on_icon_preset_changed(self, preset: str) -> None:
        px = toolrail.ICON_SIZES.get(preset, toolrail.ICON_SIZES["normal"])[0]
        self._sync_icon_px_controls(px)
        self._set_layout({"icons": preset})

    def _on_icon_px_slider_changed(self, value: int) -> None:
        spin = self.findChild(QtWidgets.QSpinBox, "layout_icon_px_spin")
        if spin is not None and spin.value() != value:
            spin.blockSignals(True)
            try:
                spin.setValue(value)
            finally:
                spin.blockSignals(False)
        self._set_layout({"icon_px": int(value)})

    def _on_icon_px_spin_changed(self, value: int) -> None:
        slider = self.findChild(QtWidgets.QSlider, "layout_icon_px_slider")
        if slider is not None and slider.value() != value:
            slider.blockSignals(True)
            try:
                slider.setValue(value)
            finally:
                slider.blockSignals(False)
        self._set_layout({"icon_px": int(value)})

    def _open_toolbar_customizer(self) -> None:
        dlg = None
        if self._customize_toolbar is not None:
            dlg = self._customize_toolbar()
        elif self.parent() is not None and hasattr(self.parent(), "open_toolbar_customizer"):
            dlg = self.parent().open_toolbar_customizer("rail")
        if dlg is not None and hasattr(dlg, "finished"):
            try:
                dlg.finished.connect(self._sync_icon_px_from_layout)
            except (RuntimeError, TypeError):
                pass

    def _sync_layout(self, layout: dict) -> None:
        for name, w in ((n, self.findChild(QtWidgets.QWidget, f"layout_{n}"))
                        for n in ("mirror", "spacing", "icons", "tool_names", "pet", "pet_kind")):
            w.blockSignals(True)
            try:
                if isinstance(w, QtWidgets.QCheckBox):
                    w.setChecked(bool(layout.get(name, False)))
                else:
                    w.setCurrentIndex(max(0, w.findData(layout.get(name, "cat" if name == "pet_kind" else "normal"))))
            finally:
                w.blockSignals(False)
        self.findChild(QtWidgets.QComboBox, "layout_pet_kind").setEnabled(bool(layout.get("pet", False)))
        self._sync_icon_px_controls(self._effective_icon_px(layout))

    # ------------------------------------------------------------------ changes
    def set_value(self, field: str, value) -> None:
        """Change *field* of the theme being edited to *value* (a theme value: "#rrggbb", 0.5, True ...; "blob1" ..
        "blob4" for one backdrop blob). The first change to a preset makes an own copy first."""
        if th.is_contrast(self.current):
            return
        if field.startswith("blob"):
            blobs = list(self.current.blobs)
            blobs[int(field[4:]) - 1] = value
            field, value = "blobs", tuple(blobs)
        if getattr(self.current, field) == value:
            return
        if self.current.builtin:
            self._switch(ap.editable_copy(self.current), made=True)
        changes = {field: value}
        if field == "base":  # light or dark: that base's text, panel and backdrop come too, so nothing is unreadable
            src = ap.preset(value)
            changes.update(text=src.text, muted=src.muted, panel=src.panel, backdrop=src.backdrop)
        self.current = replace(self.current, **changes)
        self._apply(self.current)
        item = self._item_of(self.current)
        if item is not None:
            item.setData(Qt.UserRole, self.current)
            item.setIcon(swatch_icon(self.current, SWATCH))
        self._sync()
        self._dirty = True
        self._save_timer.start()

    def flush(self) -> None:
        """Save the edits now (they save themselves a moment after each change)."""
        self._save_timer.stop()
        if self._dirty and not self.current.builtin:
            ap.save_theme(self.current)
        self._dirty = False

    def _switch(self, t: ap.Theme, made: bool = False, apply: bool = False) -> None:
        """Make *t* the theme being edited: save what was pending, list it and show it (wearing it if *apply*)."""
        self.flush()
        if made:
            self._made.append(t.name)
        self.current = t
        if apply:
            self._apply(t)
        self._refill()
        self._sync()

    def follow(self, t: ap.Theme) -> None:
        """Show *t*, which the app now wears (picked elsewhere, e.g. the top bar's theme picker), applying nothing."""
        if t != self.current:
            self._switch(t)

    def _picked(self, item, _previous=None) -> None:
        t = item.data(Qt.UserRole) if item is not None else None
        if t is None or (t == self.current and self._preview is None):
            return
        self._preview = None
        self.use_btn.setEnabled(False)
        self.flush()
        self.current = t
        self._apply(t)
        self._sync()

    def _pick_colour(self, field: str, label: str) -> None:
        if th.is_contrast(self.current):
            return
        now = self.current.blobs[int(field[4:]) - 1] if field.startswith("blob") else getattr(self.current, field)
        c = QtWidgets.QColorDialog.getColor(th.qcolor(now), self, f"{label} colour")
        if c.isValid():
            self.set_value(field, c.name())

    # ------------------------------------------------------------------ buttons
    def undo_changes(self) -> None:
        """Put back the theme and layout that were showing when the window opened; remove the copies made since."""
        self._save_timer.stop()
        self._dirty = False
        self._preview = None
        self.use_btn.setEnabled(False)
        for name in self._made:
            ap.delete_theme(name)
        self._made.clear()
        for name in self._start_names - {self._start.name}:  # the start theme renamed here
            ap.delete_theme(name)
        if not self._start.builtin:
            ap.save_theme(self._start)  # its file as it was (edits and a deletion undone)
            self._start_names = {self._start.name}
        self.current = self._start
        ap.restore_own_state(self._own_start)  # their own theme too, when the calendar's festival was showing
        self._apply(self._start)
        self._set_layout(dict(self._start_layout))
        self._sync_layout(self._start_layout)
        if self._start_blocks:
            self._set_blocks(dict(self._start_blocks))
            self.sync_blocks()
        self._refill()
        self._sync()

    def _reset(self) -> None:
        t = self.current
        if t.builtin or not t.preset:
            return
        src = ap.preset(t.preset)
        back = replace(src, name=t.name, builtin=False, preset=t.preset)
        if back == t:
            return
        self.current = back
        self._apply(back)
        item = self._item_of(back)
        if item is not None:
            item.setData(Qt.UserRole, back)
            item.setIcon(swatch_icon(back, SWATCH))
        self._sync()
        self._dirty = True
        self._save_timer.start()

    def _duplicate(self) -> None:
        if th.is_contrast(self.current):
            return
        self.flush()
        self._switch(ap.editable_copy(self.current), made=True, apply=True)

    def _rename(self) -> None:
        t = self.current
        if t.builtin:
            return
        text, ok = QtWidgets.QInputDialog.getText(self, "Rename theme", "New name:", text=t.name)
        if not ok or not text.strip() or text.strip() == t.name:
            return
        self.flush()
        new = ap.rename_theme(t, text)
        if t.name in self._made:
            self._made[self._made.index(t.name)] = new.name
        if t.name in self._start_names:
            self._start_names.add(new.name)
        self._switch(new, apply=True)

    def _delete(self) -> None:
        t = self.current
        if t.builtin:
            return
        sure = QtWidgets.QMessageBox.question(self, "Delete theme", f'Delete the theme "{t.name}" from this PC?')
        if sure != QtWidgets.QMessageBox.StandardButton.Yes:
            return
        self._save_timer.stop()
        self._dirty = False
        ap.delete_theme(t.name)
        if t.name in self._made:
            self._made.remove(t.name)
        self._switch(ap.preset(t.preset or t.base), apply=True)

    def _export(self) -> None:
        self.flush()
        start = Path.home() / "Documents" / (ap.safe_file_name(self.current.name) + ap.FILE_SUFFIX)
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Export theme", str(start),
                                                        f"SketchMapper theme (*{ap.FILE_SUFFIX})")
        if not path:
            return
        if not path.lower().endswith(ap.FILE_SUFFIX):
            path += ap.FILE_SUFFIX
        try:
            ap.export_theme(self.current, path)
        except OSError as e:
            QtWidgets.QMessageBox.warning(self, "Export theme", f"Could not save {Path(path).name}: {e}")

    def _import(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Import theme", "",
                                                        f"SketchMapper theme (*{ap.FILE_SUFFIX});;All files (*)")
        if not path:
            return
        try:
            t = ap.import_theme(path)
        except ap.ThemeFileError:
            QtWidgets.QMessageBox.warning(self, "Import theme", f"{Path(path).name} is not a SketchMapper theme.")
            return
        except OSError as e:
            QtWidgets.QMessageBox.warning(self, "Import theme", f"Could not add {Path(path).name}: {e}")
            return
        self._switch(t, apply=True)

    # ------------------------------------------------------------------ window
    def showEvent(self, event: QtGui.QShowEvent) -> None:
        super().showEvent(event)
        self._sync_layout(self._get_layout())  # the View menu may have changed it while the studio was closed
        if self.tabs.currentWidget() is self.community_tab:
            self.refresh_community_themes()

    def hideEvent(self, event: QtGui.QHideEvent) -> None:
        self._end_preview()  # a shared theme only looked at goes; one used stays
        self.flush()  # Close (and Esc) keep what is showing
        super().hideEvent(event)
