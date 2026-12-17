"""Help › Send feedback…: the window where a user tells the PostTerra team about a problem, an idea, praise or
criticism (feedback.py does the rest).

What it is (four buttons, none picked), an optional 1–5 rating, the message, an optional contact e-mail, pictures and
a video (pasted with Ctrl+V or dropped, up to 5 pictures; one video, recorded with Record the problem or attached, at
most 25 MB), and extras that all start unticked: a picture of the window (a small JPEG), the app version, the graphics
mode, the Windows version and the last error. "What will be sent" shows the exact text. Send posts it to the PostTerra team's private
feedback page, or keeps it on this PC until it can go; Save to file… writes it as one page. The window says which
happened. It never opens by itself.

open_feedback(win) opens it; remember_error() keeps the last error box's text for it; flush_outbox_later(win) sends
waiting reports quietly a little after start."""
from __future__ import annotations

import secrets
import shutil
import time
from pathlib import Path

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import QEvent, Qt

from .. import feedback as fb
from . import paste_image, store
from .media import can_record
from .recorder import ProblemRecorder, RecordingStrip

PLACEHOLDERS = {"": "Pick what it is above, then tell us here.",
                "Problem": "What went wrong? What were you doing when it happened?",
                "Idea": "What would you like SketchMapper to do?",
                "Praise": "What do you like?",
                "Criticism": "What don't you like, and what would be better?"}
TIPS = {"Problem": "Something is broken or hard to use", "Idea": "Something you'd like the app to do",
        "Praise": "Something you like", "Criticism": "Something you don't like"}
SHOT_MAX_WIDTH = 1600  # the window's picture is made no wider than this before it is sent or saved
THUMB = QtCore.QSize(320, 200)  # its preview in "What will be sent" (a click shows it at full size)
PICTURE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp"}  # picture files that can be dropped
MEDIA_THUMB = QtCore.QSize(96, 64)  # an added picture's thumbnail
GONE = "The video can't be read any more (was it moved or deleted?). Remove it or attach it again."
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
    img = pixmap.toImage()
    if img.hasAlphaChannel():  # JPEG has no see-through: lay it on white (Qt alone would make it black)
        flat = QtGui.QImage(img.size(), QtGui.QImage.Format_RGB32)
        flat.fill(Qt.white)
        painter = QtGui.QPainter(flat)
        painter.drawImage(0, 0, img)
        painter.end()
        img = flat
    img = img.convertToFormat(QtGui.QImage.Format_RGB32)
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
        self.added = []  # JPEGs of the pictures pasted or dropped, in order
        self.video_path = None  # the video that goes with the report (attached, or recorded here)
        self._video_size, self._video_seconds = 0, None
        self._recording_file = None  # a recording made here: removed when the window closes (the outbox has a copy)
        self.strip = self.recorder = None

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

        lay.addWidget(self._heading("Pictures and video (optional)"))
        how = QtWidgets.QLabel("Paste a picture with Ctrl+V, or drop pictures or a video here. Up to 5 pictures and "
                               "one video of at most 25 MB.")
        how.setWordWrap(True)
        how.setProperty("muted", True)
        lay.addWidget(how)
        media_row = QtWidgets.QHBoxLayout()
        media_row.setSpacing(6)
        self.paste_btn = QtWidgets.QPushButton("Paste picture  Ctrl+V")
        self.paste_btn.setObjectName("FeedbackPaste")
        self.paste_btn.setToolTip("Add the picture you copied (a screenshot, or a picture copied from anywhere)")
        self.paste_btn.clicked.connect(self._paste_clicked)
        self.record_btn = QtWidgets.QPushButton("● Record the problem")
        self.record_btn.setObjectName("FeedbackRecord")
        able, why = can_record()
        if able and parent is None:
            able, why = False, "Open Send feedback from PostTerra's window to record it."
        self.record_btn.setEnabled(able)
        self.record_btn.setToolTip("Show us what happens: records PostTerra's own windows (never other programs), "
                                   "up to a minute, no sound" if able else why)
        self.record_btn.clicked.connect(self.start_recording)
        self.attach_btn = QtWidgets.QPushButton("Attach a video…")
        self.attach_btn.setObjectName("FeedbackAttachVideo")
        self.attach_btn.setToolTip("MP4, MOV, WebM, MKV, AVI or WMV, at most 25 MB")
        self.attach_btn.clicked.connect(self._attach_clicked)
        for b in (self.paste_btn, self.record_btn, self.attach_btn):
            media_row.addWidget(b)
        media_row.addStretch(1)
        lay.addLayout(media_row)
        self.thumbs = QtWidgets.QWidget()
        self.thumbs_row = QtWidgets.QHBoxLayout(self.thumbs)
        self.thumbs_row.setContentsMargins(0, 0, 0, 0)
        self.thumbs_row.setSpacing(4)
        self.thumbs_row.addStretch(1)
        self.thumbs.hide()
        lay.addWidget(self.thumbs)
        self.video_line = QtWidgets.QWidget()
        vrow = QtWidgets.QHBoxLayout(self.video_line)
        vrow.setContentsMargins(0, 0, 0, 0)
        self.video_label = QtWidgets.QLabel()
        self.video_label.setObjectName("FeedbackVideo")
        self.video_remove = QtWidgets.QToolButton()
        self.video_remove.setObjectName("FeedbackVideoRemove")
        self.video_remove.setText("×")
        self.video_remove.setToolTip("Remove the video")
        self.video_remove.clicked.connect(self.remove_video)
        vrow.addWidget(self.video_label)
        vrow.addWidget(self.video_remove)
        vrow.addStretch(1)
        self.video_line.hide()
        lay.addWidget(self.video_line)
        self.media_hint = QtWidgets.QLabel()
        self.media_hint.setObjectName("FeedbackMediaHint")
        self.media_hint.setWordWrap(True)
        self.media_hint.hide()
        lay.addWidget(self.media_hint)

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

        privacy = QtWidgets.QLabel("Nothing else leaves your PC: no projects, no other files, no name. Reports go to "
                                   "the PostTerra team's private feedback page.")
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
        self.setAcceptDrops(True)
        for w in (self.message_edit, self.contact_edit, self.message_edit.viewport()):
            w.installEventFilter(self)
        self.finished.connect(self._closed)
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

    def _pictures(self) -> list:
        """The pictures that go: the window's first (when ticked), then those added; at most MAX_PICTURES."""
        shot = self.extras["screenshot"]
        first = [self._shot_bytes()] if shot.isChecked() and shot.isEnabled() and self._shot_bytes() else []
        return (first + self.added)[:fb.MAX_PICTURES]

    def report(self) -> fb.Report:
        """The report as the window shows it now. OSError or ValueError when its video can't be read any more."""
        video = fb.Video.of_file(self.video_path) if self.video_path else None
        return fb.Report(kind=self.kind(), message=self.message_edit.toPlainText().strip(), rating=self._rating,
                         contact=self.contact_edit.text().strip(), details=self._details(),
                         pictures=self._pictures(), video=video)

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
        pictures = self._pictures()
        kb = max(1, round(sum(len(p) for p in pictures) / 1024))
        if len(pictures) == 1:
            lines.append(f"Picture: included (JPEG, {kb} KB)")
        elif pictures:
            lines.append(f"Pictures: {len(pictures)} (JPEG, {kb} KB in all)")
        if self.video_path:
            lines.append(f"Video: {Path(self.video_path).name}, {self._video_size / 1_000_000:.1f} MB")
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
        try:
            report = self.report()
        except ValueError as e:  # the video changed since it was added (it grew past 25 MB, say): say what
            self._say(str(e))
            return
        except OSError:  # the video was moved or deleted since it was added
            self._say(GONE)
            return
        self._report = report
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
        """The page at *path*; the video (if any) beside it under the same name (report.html, report.mp4)."""
        r = self._report or self.report()
        video_file = ""
        if r.video is not None:
            target = Path(path).with_suffix(Path(r.video.name).suffix.lower() or ".mp4")
            if target.resolve() != Path(r.video.path).resolve():
                shutil.copyfile(r.video.path, target)
            video_file = target.name
        Path(path).write_text(fb.report_html(r, video_file=video_file), encoding="utf-8")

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


    # ------------------------------------------------------------------ pictures
    def _hint(self, text: str) -> None:
        self.media_hint.setText(text)
        self.media_hint.setVisible(bool(text))

    def add_picture(self, image: QtGui.QImage) -> bool:
        """Add a pasted or dropped picture (made a small JPEG); False, with a sentence, when it can't be."""
        shot = self.extras["screenshot"]
        counted = len(self.added) + (1 if shot.isChecked() and shot.isEnabled() else 0)
        if counted >= fb.MAX_PICTURES:
            self._hint(f"A report takes at most {fb.MAX_PICTURES} pictures (the window's picture counts as one). "
                       "Remove one to add another.")
            return False
        data = _jpeg(QtGui.QPixmap.fromImage(image)) if image is not None and not image.isNull() else b""
        if not data:
            self._hint("That picture could not be added.")
            return False
        self.added.append(data)
        self._hint("")
        self._draw_thumbs()
        self._update()
        return True

    def remove_picture(self, i: int) -> None:
        if 0 <= i < len(self.added):
            del self.added[i]
            self._hint("")
            self._draw_thumbs()
            self._update()

    def _draw_thumbs(self) -> None:
        while self.thumbs_row.count() > 1:  # all but the stretch at the end
            w = self.thumbs_row.takeAt(0).widget()
            if w is not None:
                w.setParent(None)
                w.deleteLater()
        for i, data in enumerate(self.added):
            pm = QtGui.QPixmap()
            pm.loadFromData(data, "JPG")
            thumb = QtWidgets.QToolButton()
            thumb.setObjectName("FeedbackPicture")
            thumb.setIcon(QtGui.QIcon(pm.scaled(MEDIA_THUMB, Qt.KeepAspectRatio, Qt.SmoothTransformation)))
            thumb.setIconSize(MEDIA_THUMB)
            thumb.setToolTip("Click to see it at full size")
            thumb.setAccessibleName(f"Picture {i + 1}: click to see it at full size")
            thumb.clicked.connect(lambda _=False, p=pm: self._show_pixmap(p, "A picture that goes with the report"))
            remove = QtWidgets.QToolButton()
            remove.setObjectName("FeedbackPictureRemove")
            remove.setText("×")
            remove.setToolTip("Remove this picture")
            remove.setAccessibleName(f"Remove picture {i + 1}")
            remove.clicked.connect(lambda _=False, n=i: self.remove_picture(n))
            self.thumbs_row.insertWidget(self.thumbs_row.count() - 1, thumb)
            self.thumbs_row.insertWidget(self.thumbs_row.count() - 1, remove)
        self.thumbs.setVisible(bool(self.added))

    def _show_pixmap(self, pm: QtGui.QPixmap, title: str) -> None:
        win = self.picture_window = QtWidgets.QDialog(self)
        win.setWindowTitle(title)
        lay = QtWidgets.QVBoxLayout(win)
        area = QtWidgets.QScrollArea()
        label = QtWidgets.QLabel()
        label.setPixmap(pm)
        area.setWidget(label)
        lay.addWidget(area)
        avail = self.screen().availableGeometry() if self.screen() is not None else QtCore.QRect(0, 0, 1280, 720)
        win.resize(min(pm.width() + 40, avail.width() - 60), min(pm.height() + 40, avail.height() - 60))
        win.setAttribute(Qt.WA_DeleteOnClose)
        win.show()

    @staticmethod
    def _clipboard_picture() -> bool:
        """The clipboard holds a picture (or picture/video files): Ctrl+V adds it instead of pasting text."""
        md = QtWidgets.QApplication.clipboard().mimeData()
        if md is None:
            return False
        return bool(FeedbackDialog._media_files(md)) or isinstance(paste_image.picture_from(md),
                                                                   paste_image.PastedPicture)

    @staticmethod
    def _media_files(md) -> list:
        if md is None or not md.hasUrls():
            return []
        paths = [u.toLocalFile() for u in md.urls() if u.isLocalFile()]
        return [p for p in paths if Path(p).suffix.lower() in PICTURE_EXTS | set(fb.VIDEO_TYPES)]

    def paste(self) -> bool:
        """Add what the clipboard holds: a picture (preferred over text that came with it), or picture/video files."""
        md = QtWidgets.QApplication.clipboard().mimeData()
        if md is None:
            return False
        files = self._media_files(md)  # copied in File Explorer: every picture, and a video
        if files:
            return self.add_files(files) > 0
        found = paste_image.picture_from(md)  # PNG first (as browsers copy), then the bitmap; never downloads
        if isinstance(found, paste_image.PastedPicture):
            return self.add_picture(found.qimage())
        self._hint(found)  # a link, or nothing: how to copy the picture
        return False

    def _paste_clicked(self) -> None:
        if not self.paste():
            if not self.media_hint.text():
                self._hint("There's no picture to paste. Copy one first (for example with Windows+Shift+S).")

    def add_files(self, paths) -> int:
        """Add dropped or pasted files: pictures and a video. How many were added."""
        n = 0
        for path in paths:
            ext = Path(path).suffix.lower()
            if ext in PICTURE_EXTS:
                n += self.add_picture(QtGui.QImage(str(path)))
            elif ext in fb.VIDEO_TYPES:
                n += self.attach_video(str(path))
        return n

    def eventFilter(self, obj, e):
        if e.type() == QEvent.Close and obj is self.parentWidget() and self.recorder is not None \
                and self.recorder.is_recording():
            self.recorder.cancel()  # stops grabbing now; the half file goes (or at the next start, if PostTerra ends)
            self._record_failed("The recording stopped: PostTerra was closing.")
            return False
        if e.type() == QEvent.KeyPress and e.matches(QtGui.QKeySequence.Paste) and self._clipboard_picture():
            self.paste()  # the picture, not the text that may come with it; text alone pastes as usual
            return True
        if obj is self.message_edit.viewport() and e.type() in (QEvent.DragEnter, QEvent.DragMove, QEvent.Drop) \
                and self._media_files(e.mimeData()):
            if e.type() == QEvent.Drop:
                self.dropEvent(e)
            else:
                e.acceptProposedAction()
            return True
        return super().eventFilter(obj, e)

    def keyPressEvent(self, e):
        if e.matches(QtGui.QKeySequence.Paste) and self._clipboard_picture():
            self.paste()
            return
        super().keyPressEvent(e)

    def dragEnterEvent(self, e):
        if self._media_files(e.mimeData()):
            e.acceptProposedAction()

    def dragMoveEvent(self, e):
        if self._media_files(e.mimeData()):
            e.acceptProposedAction()

    def dropEvent(self, e):
        files = self._media_files(e.mimeData())
        if files:
            self.add_files(files)
            e.acceptProposedAction()

    # ------------------------------------------------------------------ the video
    def attach_video(self, path: str) -> bool:
        """Add the video in *path*; False, with a sentence, when it can't go (too big, not a video, or the user
        keeps the one already added)."""
        try:
            fb.Video.of_file(path)
        except ValueError as e:
            self._hint(str(e))
            return False
        except OSError:
            self._hint("That video file can't be read.")
            return False
        if self.video_path and not self._replace_ok():
            return False
        self.set_video(path)
        return True

    def _replace_ok(self) -> bool:
        return QtWidgets.QMessageBox.question(self, "Send feedback", "Replace the video you added?") == \
            QtWidgets.QMessageBox.Yes

    def set_video(self, path: str, seconds: float | None = None) -> None:
        path = str(Path(path))  # one spelling (a dropped file's comes with forward slashes)
        old = self._recording_file
        if old and old != path:
            self._forget_recording()
        self.video_path = path
        self._video_size = Path(path).stat().st_size
        self._video_seconds = seconds
        bits = [f"🎬 {Path(path).name if not self._recording_file else 'Recording of PostTerra'}"]
        if seconds is not None:
            bits.append(f"{int(seconds) // 60}:{int(seconds) % 60:02d}")
        bits.append(f"{self._video_size / 1_000_000:.1f} MB")
        self.video_label.setText("  ·  ".join(bits))
        self.video_line.show()
        self._hint("")
        self._update()

    def remove_video(self) -> None:
        self._forget_recording()
        self.video_path, self._video_size, self._video_seconds = None, 0, None
        self.video_line.hide()
        self._update()

    def _forget_recording(self) -> None:
        if self._recording_file:
            Path(self._recording_file).unlink(missing_ok=True)
            self._recording_file = None

    def _attach_clicked(self) -> None:
        start = QtCore.QStandardPaths.writableLocation(QtCore.QStandardPaths.MoviesLocation) or str(Path.home())
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Attach a video", start,
                                                        "Videos (*.mp4 *.mov *.webm *.mkv *.avi *.wmv)")
        if path:
            self.attach_video(path)

    def start_recording(self) -> None:
        """Hide this window and record PostTerra until Stop (or a minute); the video is then added here."""
        main = self.parentWidget()
        if main is None or (self.recorder is not None and self.recorder.is_recording()):
            return
        if self.video_path and not self._replace_ok():
            return
        folder = feedback_folder() / "recordings"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{secrets.token_hex(6)}.mp4"
        self.strip = RecordingStrip()
        self.recorder = ProblemRecorder(self, leave_out=self.strip)
        self.recorder.finished.connect(self._recorded)
        self.recorder.failed.connect(self._record_failed)
        self.recorder.tick.connect(self.strip.show_time)
        self.strip.stop_requested.connect(self.recorder.stop)
        self.hide()
        try:
            started = self.recorder.start(main, str(path))
        except Exception as e:  # never leave this window hidden with the user's report in it
            self.recorder = None
            self._record_failed(f"The recording could not start ({type(e).__name__}).")
            Path(path).unlink(missing_ok=True)
            return
        if not started or self.strip is None:
            return  # failed() said why, and brought this window back
        main.installEventFilter(self)  # PostTerra closing ends the recording at once
        hint = self.strip.sizeHint()
        self.strip.move(main.mapToGlobal(QtCore.QPoint(max(0, (main.width() - hint.width()) // 2), 8)))
        self.strip.show()

    def _end_strip(self) -> None:
        main = self.parentWidget()
        if main is not None:
            main.removeEventFilter(self)
        if self.strip is not None:
            self.strip.close()
            self.strip.deleteLater()
            self.strip = None
        self.show()
        self.raise_()

    def _recorded(self, path: str) -> None:
        seconds = getattr(self.recorder, "seconds", None)
        self._end_strip()
        try:
            fb.Video.of_file(path)
        except (OSError, ValueError) as e:
            Path(path).unlink(missing_ok=True)
            self._hint(str(e) if isinstance(e, ValueError) else GONE)
            return
        self._forget_recording()
        self._recording_file = str(Path(path))
        self.set_video(path, seconds)

    def _record_failed(self, why: str) -> None:
        self._end_strip()
        self._hint(why)

    def _closed(self, *_):
        """The window closed: a recording still running is thrown away; one made here goes (the outbox keeps its
        own copy of a report's video)."""
        try:
            self._forget_recording()
            if self.recorder is not None and self.recorder.is_recording():
                self.recorder.cancel()
            if self.strip is not None:
                self.strip.close()
        except RuntimeError:
            pass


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


def open_feedback(win, text: str = "") -> FeedbackDialog:
    """Help › Send feedback…: open the window (or bring it forward if it is open). *text*: what its message starts
    with (put after anything written already)."""
    old = getattr(win, "_feedback_dialog", None)
    if old is not None:
        try:
            if old.isVisible():
                _start_message(old, text)
                old.raise_()
                old.activateWindow()
                return old
        except RuntimeError:  # closed and deleted
            pass
    shot = _grab(win)
    dlg = FeedbackDialog(win, shot, gather_facts(), sender=_sender_for(win))
    dlg.setAttribute(Qt.WA_DeleteOnClose)
    _start_message(dlg, text)
    win._feedback_dialog = dlg
    dlg.open()
    return dlg


def _start_message(dlg, text: str) -> None:
    if text:
        edit = dlg.message_edit
        before = edit.toPlainText().rstrip()
        edit.setPlainText(f"{before}\n\n{text}" if before else text)
        edit.moveCursor(QtGui.QTextCursor.End)


def clear_old_recordings(older_than_s: float = 15 * 60) -> None:
    """Recordings left behind (PostTerra closed or crashed while one ran) go. A recent one may be another open
    PostTerra's, so it stays."""
    folder = feedback_folder() / "recordings"
    try:
        old = [p for p in folder.glob("*.mp4") if time.time() - p.stat().st_mtime > older_than_s]
    except OSError:
        return
    for p in old:
        try:
            p.unlink()
        except OSError:
            pass


def flush_outbox_later(win, delay_ms: int = 20000, every_ms: int = RETRY_MS) -> None:
    """A little after start, and then every *every_ms* while the app stays open, quietly send reports that waited
    (offline, or before sending was switched on), and the pieces of videos whose report already went."""
    clear_old_recordings()

    def go():
        try:
            box = fb.Outbox(feedback_folder())
            if receiver_url() is None or not (box.items() or box.waiting_videos()):
                return  # nothing waits: no report, and no video whose report went before its pieces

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
