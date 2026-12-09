"""Help › Send feedback…: the window where a user tells the PostTerra team about a problem, an idea, praise or
criticism (feedback.py does the rest).

What it is (four buttons, none picked), an optional 1–5 rating, the message, an optional contact e-mail, and extras
that all start unticked: a picture of the window (a small JPEG), the app version, the graphics mode, the Windows
version and the last error. "What will be sent" shows the exact text. Send posts it to the PostTerra team's private
feedback page, or keeps it on this PC until it can go; Save to file… writes it as one page. The window says which
happened. It never opens by itself.

open_feedback(win) opens it; remember_error() keeps the last error box's text for it; flush_outbox_later(win) sends
waiting reports quietly a little after start."""
from __future__ import annotations

from pathlib import Path

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from .. import feedback as fb
from . import store

PLACEHOLDERS = {"": "Pick what it is above, then tell us here.",
                "Problem": "What went wrong? What were you doing when it happened?",
                "Idea": "What would you like SketchMapper to do?",
                "Praise": "What do you like?",
                "Criticism": "What don't you like, and what would be better?"}
TIPS = {"Problem": "Something is broken or hard to use", "Idea": "Something you'd like the app to do",
        "Praise": "Something you like", "Criticism": "Something you don't like"}
SHOT_MAX_WIDTH = 1600  # the window's picture is made no wider than this before it is sent or saved
THUMB = QtCore.QSize(320, 200)  # its preview in "What will be sent" (a click shows it at full size)
RETRY_MS = 15 * 60 * 1000  # waiting reports are tried again this often while the app stays open


def feedback_folder() -> Path:
    return store.app_data_dir() / "feedback"


def receiver_url() -> str | None:
    """The team's receiving address: the setting over RECEIVER_URL; None while there is none (or it isn't one)."""
    for url in (store.settings().value(fb.SETTING_KEY, ""), fb.RECEIVER_URL):  # a bad setting never hides RECEIVER_URL
        url = str(url or "").strip()
        if fb.receiver_ok(url):
            return url
    return None


def remember_error(message: str, details: str = "") -> None:
    """Keep the last error box's text for the feedback window's "last error" extra. Never raises."""
    try:
        fb.remember_error(feedback_folder(), str(message or ""), str(details or ""))
    except Exception:
        pass


def _short(text: str, n: int = 48) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= n else text[:n - 1] + "…"


def _jpeg(pixmap: QtGui.QPixmap | None) -> bytes:
    """The window's picture as a JPEG small enough for the receiving script (fb.MAX_PICTURE): at most
    SHOT_MAX_WIDTH wide at quality 80; if still too big, quality 60, then 1200 wide. b"" when there is none."""
    if pixmap is None or pixmap.isNull():
        return b""
    img = pixmap.toImage().convertToFormat(QtGui.QImage.Format_RGB32)  # no alpha: JPEG has none
    data = b""
    for width, quality in ((SHOT_MAX_WIDTH, 80), (SHOT_MAX_WIDTH, 60), (1200, 60)):
        im = img.scaledToWidth(width, Qt.SmoothTransformation) if img.width() > width else img
        buf = QtCore.QBuffer()
        buf.open(QtCore.QIODevice.WriteOnly)
        im.save(buf, "JPG", quality)
        data = bytes(buf.data())
        if len(data) <= fb.MAX_PICTURE:
            return data
    return b""  # still too big (never seen): better no picture than a report the script refuses


class FeedbackDialog(QtWidgets.QDialog):
    """*screenshot*: the window as it was when Help › Send feedback… was chosen (None: no picture). *facts*:
    "version", "graphics", "windows" (text) and "error" (feedback.last_error's dict); empty or None: that extra
    can't be ticked. *sender*: a feedback.Sender (or anything with send(report, done))."""

    def __init__(self, parent, screenshot: QtGui.QPixmap | None, facts: dict, sender=None):
        super().__init__(parent)
        self.setObjectName("FeedbackDialog")
        self.setWindowTitle("Send feedback")
        self.feedback_sender = sender  # (not "sender": that would hide QObject.sender())
        self.facts = dict(facts or {})
        self.screenshot = screenshot if screenshot is not None and not screenshot.isNull() else None
        self._shot_jpeg = None
        self._report = None  # the report once Send was pressed (Save to file… then saves the same one)

        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(14, 14, 14, 12)
        self.scroll = QtWidgets.QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.content = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(self.content)
        lay.setContentsMargins(2, 0, 6, 0)
        lay.setSpacing(8)
        self.scroll.setWidget(self.content)
        outer.addWidget(self.scroll, 1)

        intro = QtWidgets.QLabel("Tell the PostTerra team what's wrong, what you'd like, or what you think. "
                                 "We read every report.")
        intro.setWordWrap(True)
        lay.addWidget(intro)

        lay.addWidget(self._heading("What is it?"))
        kinds = QtWidgets.QHBoxLayout()
        kinds.setSpacing(6)
        self.kind_group = QtWidgets.QButtonGroup(self)
        self.kind_group.setExclusive(True)
        self.kind_buttons = {}
        for kind in fb.KINDS:
            b = QtWidgets.QPushButton(kind, checkable=True, toolTip=TIPS[kind])
            b.setObjectName(f"FeedbackKind{kind}")
            b.setAccessibleName(f"{kind}: {TIPS[kind]}")
            self.kind_group.addButton(b)
            self.kind_buttons[kind] = b
            kinds.addWidget(b)
        kinds.addStretch(1)
        lay.addLayout(kinds)

        stars_row = QtWidgets.QHBoxLayout()
        stars_row.setSpacing(0)
        stars_row.addWidget(self._heading("Your rating of the app (optional)"))
        stars_row.addSpacing(8)
        self.stars = []
        self._rating = 0
        for i in range(5):
            s = QtWidgets.QToolButton()
            s.setObjectName("FeedbackStar")
            s.setAutoRaise(True)
            s.setStyleSheet("font-size: 15pt;")  # set once: the theme's sheet would undo a font set in code
            s.setCursor(Qt.PointingHandCursor)
            s.clicked.connect(lambda _=False, n=i + 1: self._star(n))
            self.stars.append(s)
            stars_row.addWidget(s)
        stars_row.addStretch(1)
        lay.addLayout(stars_row)

        self.message_edit = QtWidgets.QPlainTextEdit()
        self.message_edit.setObjectName("FeedbackMessage")
        self.message_edit.setMinimumHeight(110)
        self.message_edit.setTabChangesFocus(True)
        self.message_edit.setAccessibleName("Your message")
        lay.addWidget(self.message_edit)
        self.count_label = QtWidgets.QLabel()
        self.count_label.setProperty("muted", True)
        self.count_label.setAlignment(Qt.AlignRight)
        lay.addWidget(self.count_label)

        self.contact_edit = QtWidgets.QLineEdit()
        self.contact_edit.setObjectName("FeedbackContact")
        self.contact_edit.setMaxLength(fb.MAX_CONTACT)
        self.contact_edit.setPlaceholderText("Your e-mail (optional: only if you'd like an answer)")
        self.contact_edit.setAccessibleName("Your e-mail, optional")
        lay.addWidget(self.contact_edit)
        self.contact_hint = QtWidgets.QLabel("That doesn't look like an e-mail address.")
        self.contact_hint.setProperty("muted", True)
        self.contact_hint.hide()
        lay.addWidget(self.contact_hint)

        lay.addWidget(self._heading("Add to the report (optional)"))
        err = self.facts.get("error") or None
        labels = {
            "screenshot": ("A picture of the window", self.screenshot is not None),
            "version": (f"App version ({self.facts.get('version') or 'none'})", bool(self.facts.get("version"))),
            "graphics": (f"Graphics mode ({_short(self.facts.get('graphics')) or 'none'})",
                         bool(self.facts.get("graphics"))),
            "windows": (f"Windows version ({self.facts.get('windows') or 'none'})", bool(self.facts.get("windows"))),
            "error": (f"The last error message ({_short(err.get('message')) if err else 'none'})", bool(err)),
        }
        self.extras = {}
        for key, (text, available) in labels.items():
            c = QtWidgets.QCheckBox(text)
            c.setObjectName(f"FeedbackExtra_{key}")
            c.setEnabled(available)
            c.toggled.connect(self._update)
            self.extras[key] = c
            lay.addWidget(c)
        self.extras["graphics"].setToolTip(str(self.facts.get("graphics") or ""))
        if err:
            self.extras["error"].setToolTip(f"{err.get('when', '')}: {err.get('message', '')}")

        self.preview_toggle = QtWidgets.QToolButton(checkable=True)
        self.preview_toggle.setObjectName("FeedbackPreviewToggle")
        self.preview_toggle.setText("What will be sent")
        self.preview_toggle.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.preview_toggle.setArrowType(Qt.RightArrow)
        self.preview_toggle.toggled.connect(self._show_preview)
        lay.addWidget(self.preview_toggle)
        self.preview = QtWidgets.QPlainTextEdit(readOnly=True)
        self.preview.setObjectName("FeedbackPreview")
        self.preview.setFixedHeight(150)
        self.preview.setAccessibleName("What will be sent")
        self.preview.hide()
        lay.addWidget(self.preview)
        self.preview_shot = QtWidgets.QToolButton()
        self.preview_shot.setObjectName("FeedbackPreviewShot")
        self.preview_shot.setToolTip("Click to see the picture at full size")
        self.preview_shot.setAccessibleName("The window's picture: click to see it at full size")
        self.preview_shot.setCursor(Qt.PointingHandCursor)
        self.preview_shot.clicked.connect(self.show_picture)
        self.picture_window = None
        self.preview_shot.hide()
        lay.addWidget(self.preview_shot)

        privacy = QtWidgets.QLabel("Nothing else leaves your PC: no projects, no files, no name. Reports go to the "
                                   "PostTerra team's private feedback page.")
        privacy.setWordWrap(True)
        privacy.setProperty("muted", True)
        lay.addWidget(privacy)
        lay.addStretch(1)

        self.state_label = QtWidgets.QLabel()
        self.state_label.setObjectName("FeedbackState")
        self.state_label.setWordWrap(True)
        self.state_label.hide()
        outer.addWidget(self.state_label)
        self.bottom = QtWidgets.QWidget()
        row = QtWidgets.QHBoxLayout(self.bottom)
        row.setContentsMargins(0, 4, 0, 0)
        self.file_btn = QtWidgets.QPushButton("Save to file…")
        self.file_btn.setToolTip("Save the report as one page (with the picture, if ticked)")
        self.cancel_btn = QtWidgets.QPushButton("Cancel")
        self.send_btn = QtWidgets.QPushButton("Send")
        self.send_btn.setProperty("primary", True)
        self.send_btn.setDefault(True)
        row.addWidget(self.file_btn)
        row.addStretch(1)
        row.addWidget(self.cancel_btn)
        row.addWidget(self.send_btn)
        outer.addWidget(self.bottom)

        self.kind_group.buttonToggled.connect(self._update)
        self.message_edit.textChanged.connect(self._message_changed)
        self.contact_edit.textChanged.connect(self._update)
        self.send_btn.clicked.connect(self._send)
        self.file_btn.clicked.connect(self._save_file)
        self.cancel_btn.clicked.connect(self.reject)
        self._fitted = False
        self._draw_stars()
        self._update()

    # ------------------------------------------------------------------ parts
    @staticmethod
    def _heading(text: str) -> QtWidgets.QLabel:
        h = QtWidgets.QLabel(text)
        h.setProperty("heading", True)
        return h

    def kind(self) -> str:
        b = self.kind_group.checkedButton()
        return b.text() if b is not None else ""

    def rating(self) -> int:
        return self._rating

    def _star(self, n: int) -> None:
        self._rating = 0 if self._rating == n else n  # the same star again: no rating
        self._draw_stars()
        self._update()

    def _draw_stars(self) -> None:
        for i, s in enumerate(self.stars):
            s.setText("★" if i < self._rating else "☆")
            s.setToolTip(f"{i + 1} of 5" + (" (click again for none)" if i + 1 == self._rating else ""))
            s.setAccessibleName(f"Rating {i + 1} of 5")

    def _message_changed(self) -> None:
        text = self.message_edit.toPlainText()
        if len(text) > fb.MAX_MESSAGE:
            cur = self.message_edit.textCursor()
            pos = min(cur.position(), fb.MAX_MESSAGE)
            self.message_edit.blockSignals(True)
            self.message_edit.setPlainText(text[:fb.MAX_MESSAGE])
            self.message_edit.blockSignals(False)
            cur = self.message_edit.textCursor()
            cur.setPosition(pos)
            self.message_edit.setTextCursor(cur)
        self._update()

    def _shot_bytes(self) -> bytes:
        if self._shot_jpeg is None:
            self._shot_jpeg = _jpeg(self.screenshot)
        return self._shot_jpeg

    # ------------------------------------------------------------------ the report
    def _details(self) -> str:
        on = {k: c.isChecked() and c.isEnabled() for k, c in self.extras.items()}
        return fb.details_text(version=self.facts.get("version", "") if on["version"] else "",
                               graphics=self.facts.get("graphics", "") if on["graphics"] else "",
                               windows=self.facts.get("windows", "") if on["windows"] else "",
                               error=self.facts.get("error") if on["error"] else None)

    def report(self) -> fb.Report:
        """The report as the window shows it now."""
        shot = self.extras["screenshot"]
        return fb.Report(kind=self.kind(), message=self.message_edit.toPlainText().strip(), rating=self._rating,
                         contact=self.contact_edit.text().strip(), details=self._details(),
                         picture_jpeg=self._shot_bytes() if shot.isChecked() and shot.isEnabled() else b"")

    def preview_text(self) -> str:
        """Exactly what Send sends (the picture as a line: it shows below)."""
        lines = [f"Kind: {self.kind() or '(not picked yet)'}",
                 f"Rating: {self._rating} of 5" if self._rating else "Rating: none given",
                 "Message:", self.message_edit.toPlainText().strip() or "(empty)"]
        contact = self.contact_edit.text().strip()
        if contact:
            lines.append(f"Contact: {contact}")
        details = self._details()
        if details:
            lines.append(details)
        shot = self.extras["screenshot"]
        if shot.isChecked() and shot.isEnabled() and self._shot_bytes():
            kb = max(1, round(len(self._shot_bytes()) / 1024))
            lines.append(f"Picture: included (JPEG, {kb} KB)")
        return "\n".join(lines)

    def _ready(self) -> bool:
        return bool(self.kind()) and bool(self.message_edit.toPlainText().strip()) and \
            fb.contact_ok(self.contact_edit.text())

    def _update(self, *_):
        n = len(self.message_edit.toPlainText())
        self.count_label.setText(f"{n} / {fb.MAX_MESSAGE}")
        self.message_edit.setPlaceholderText(PLACEHOLDERS.get(self.kind(), PLACEHOLDERS[""]))
        self.contact_hint.setVisible(not fb.contact_ok(self.contact_edit.text()))
        ready = self._ready() and self._report is None
        self.send_btn.setEnabled(ready)
        self.file_btn.setEnabled(self._ready())
        if self.preview.isVisible() or self.preview_toggle.isChecked():
            self.preview.setPlainText(self.preview_text())
            shot_on = self.extras["screenshot"].isChecked() and self.screenshot is not None
            if shot_on and self.preview_shot.icon().isNull():
                thumb = self.screenshot.scaled(THUMB, Qt.KeepAspectRatio, Qt.SmoothTransformation)
                self.preview_shot.setIcon(QtGui.QIcon(thumb))
                self.preview_shot.setIconSize(thumb.size())
            self.preview_shot.setVisible(shot_on)

    def _show_preview(self, on: bool) -> None:
        self.preview_toggle.setArrowType(Qt.DownArrow if on else Qt.RightArrow)
        self.preview.setVisible(on)
        if not on:
            self.preview_shot.hide()
        self._update()
        if self.isVisible() and self.screen() is not None:
            self.fit_to(self.screen().availableGeometry())

    # ------------------------------------------------------------------ size
    def fit_to(self, avail: QtCore.QRect) -> None:
        """As tall as it needs, never taller than the screen (*avail*) less a margin: the form scrolls, the buttons
        stay in view."""
        room_h, room_w = max(240, avail.height() - 40), max(320, avail.width() - 40)
        m = self.layout().contentsMargins()
        want_h = (self.content.sizeHint().height() + self.bottom.sizeHint().height() + m.top() + m.bottom() +
                  self.layout().spacing() * 2 + (self.state_label.sizeHint().height() if self.state_label.isVisibleTo(self) else 0))
        want_w = max(520, min(600, self.content.sizeHint().width() + m.left() + m.right() + 24))
        self.setMaximumSize(room_w, room_h)
        self.resize(min(want_w, room_w), min(want_h, room_h))
        if self.isVisible():  # still on the screen after growing
            g = self.frameGeometry()
            x = min(max(g.x(), avail.x()), avail.right() - g.width())
            y = min(max(g.y(), avail.y()), avail.bottom() - g.height())
            if (x, y) != (g.x(), g.y()):
                self.move(x, y)

    def showEvent(self, e):
        super().showEvent(e)
        if not self._fitted and self.screen() is not None:
            self._fitted = True
            self.fit_to(self.screen().availableGeometry())

    # ------------------------------------------------------------------ Send and Save
    def _say(self, text: str) -> None:
        self.state_label.setText(text)
        self.state_label.show()

    def _send(self) -> None:
        if not self._ready() or self._report is not None or self.feedback_sender is None:
            return
        self._report = self.report()
        self.content.setEnabled(False)
        self.send_btn.setEnabled(False)
        self.cancel_btn.setText("Close")  # nothing to cancel: the report goes, or waits on this PC
        self._say("Sending…")
        try:
            self.feedback_sender.send(self._report, self._answered)
        except Exception:  # a broken disk or anything else: never left on "Sending…"
            self._answered("not_kept", fb.NOT_KEPT)

    def show_picture(self) -> None:
        """The window's picture at full size, to see exactly what goes with the report."""
        if self.screenshot is None:
            return
        win = self.picture_window = QtWidgets.QDialog(self)
        win.setWindowTitle("The picture that goes with the report")
        lay = QtWidgets.QVBoxLayout(win)
        area = QtWidgets.QScrollArea()
        label = QtWidgets.QLabel()
        label.setPixmap(self.screenshot)
        area.setWidget(label)
        lay.addWidget(area)
        avail = self.screen().availableGeometry() if self.screen() is not None else QtCore.QRect(0, 0, 1280, 720)
        dpr = self.screenshot.devicePixelRatio() or 1.0
        win.resize(min(int(self.screenshot.width() / dpr) + 40, avail.width() - 60),
                   min(int(self.screenshot.height() / dpr) + 40, avail.height() - 60))
        win.setAttribute(Qt.WA_DeleteOnClose)
        win.show()

    def _answered(self, state: str, sentence: str) -> None:
        try:
            self._say(sentence)
            self.state_label.setProperty("heading", True)  # the answer stands out, not small print
            self.state_label.style().unpolish(self.state_label)
            self.state_label.style().polish(self.state_label)
            self.send_btn.hide()
            self.cancel_btn.setText("Close")
            self.cancel_btn.setDefault(True)
            if state == "sent":
                self.file_btn.hide()
        except RuntimeError:  # the window was closed meanwhile: the report is safe in the outbox
            pass

    def save_to(self, path) -> None:
        r = self._report or self.report()
        Path(path).write_text(fb.report_html(r), encoding="utf-8")

    def _save_file(self) -> None:
        if not self._ready():
            return
        r = self._report or self.report()
        docs = QtCore.QStandardPaths.writableLocation(QtCore.QStandardPaths.DocumentsLocation) or str(Path.home())
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save the report", str(Path(docs) /
                                                        fb.default_file_name(r)), "Web page (*.html)")
        if not path:
            return
        try:
            self.save_to(path)
        except OSError as e:
            self._say(f"Could not save it there ({e.strerror or e}). Try another folder.")
            return
        self._say(f"Saved as {Path(path).name} in {Path(path).parent}. It opens in any web browser.")


# ---------------------------------------------------------------------------------------------- the app's side
def _sender_for(win) -> fb.Sender:
    """One sender per window (so a report is never posted twice at once), with the current receiving address."""
    s = getattr(win, "_feedback_sender", None)
    if s is None:
        from .mappicker import NetworkFetcher

        folder = feedback_folder()
        fetcher = NetworkFetcher(win, cache_mb=0)  # a child of the window: never GC'd early; posts need no cache
        s = win._feedback_sender = fb.Sender(fetcher, folder, None)
    s.url = receiver_url()
    return s


def _grab(win) -> QtGui.QPixmap | None:
    """The window itself (its 3D view too), drawn by Qt: never other windows, a toast or the ☰ panel fading out
    on top of it, as a picture of the screen would be. The screen is only the fallback."""
    try:
        pm = win.grab()
        if pm.isNull() and win.screen() is not None:
            pm = win.screen().grabWindow(int(win.winId()))
        return None if pm.isNull() else pm
    except Exception:
        return None


def graphics_text(describe: str, gpu: str) -> str:
    """The graphics mode and the card, naming the card once (Automatic's reason often names it already)."""
    if not gpu:
        return describe
    card, _, opengl = gpu.partition(" (OpenGL ")
    if card and card in describe:
        return f"{describe} · OpenGL {opengl.rstrip(')')}" if opengl else describe
    return f"{describe} · {gpu}"


def gather_facts() -> dict:
    """What the extras would add: the app version, graphics, Windows version and the last error."""
    graphics_line = ""
    try:
        from . import graphics

        graphics_line = graphics_text(graphics.describe(graphics.current()), graphics.facts().gpu())
    except Exception:
        pass
    return {"version": fb.app_version(), "graphics": graphics_line, "windows": fb.windows_version(),
            "error": fb.last_error(feedback_folder())}


def open_feedback(win) -> FeedbackDialog:
    """Help › Send feedback…: open the window (or bring it forward if it is open)."""
    old = getattr(win, "_feedback_dialog", None)
    if old is not None:
        try:
            if old.isVisible():
                old.raise_()
                old.activateWindow()
                return old
        except RuntimeError:  # closed and deleted
            pass
    shot = _grab(win)
    dlg = FeedbackDialog(win, shot, gather_facts(), sender=_sender_for(win))
    dlg.setAttribute(Qt.WA_DeleteOnClose)
    win._feedback_dialog = dlg
    dlg.open()
    return dlg


def flush_outbox_later(win, delay_ms: int = 20000, every_ms: int = RETRY_MS) -> None:
    """A little after start, and then every *every_ms* while the app stays open, quietly send reports that waited
    (offline, or before sending was switched on)."""

    def go():
        try:
            if receiver_url() is None or not fb.Outbox(feedback_folder()).items():
                return

            def done(n):
                if n:
                    win.statusBar().showMessage(f"{n} feedback report{'s' if n != 1 else ''} sent — thank you!", 8000)

            _sender_for(win).flush(done)
        except Exception:
            pass

    QtCore.QTimer.singleShot(int(delay_ms), win, go)
    timer = QtCore.QTimer(win)  # a child of the window: it stops with it
    timer.setObjectName("FeedbackRetryTimer")
    timer.timeout.connect(go)
    timer.start(int(every_ms))
