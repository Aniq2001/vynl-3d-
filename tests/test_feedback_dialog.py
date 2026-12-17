"""The Send feedback window (ui/feedback_dialog.py), off-screen: Send waits for a kind and a message, every extra
starts unticked and the preview shows only what is ticked, the picture goes (as a small JPEG) only when ticked, a
bad e-mail blocks Send, the stars clear on a second click, a missing fact can't be ticked, the window fits a 1024×600
screen, a sent report says so, Save to file writes the page, and the Help menu has the item."""
import json
import re
import time
from pathlib import Path

import pytest
from PySide6 import QtCore, QtGui, QtWidgets

from postterra_sketchmapper import feedback as fb
from postterra_sketchmapper.ui import feedback_dialog as fd

FACTS = {"version": "0.1.0", "graphics": "Balanced", "windows": "Windows 11 (build 26300)",
         "error": {"when": "2026-12-09 14:02", "message": "Can't open x.skp", "details": "Traceback: boom"}}


class FakeSender:
    def __init__(self, state="sent", sentence=fb.SENT):
        self.state, self.sentence, self.sent = state, sentence, []

    def ready(self):
        return True

    def send(self, report, done):
        self.sent.append(report)
        done(self.state, self.sentence)


def _shot():
    pm = QtGui.QPixmap(64, 40)
    pm.fill(QtGui.QColor("#3366aa"))
    return pm


@pytest.fixture
def dlg(qapp):
    d = fd.FeedbackDialog(None, _shot(), dict(FACTS), sender=FakeSender())
    yield d
    d.close()
    d.deleteLater()


def _fill(d, kind="Idea", text="More door styles, please"):
    d.kind_buttons[kind].click()
    d.message_edit.setPlainText(text)


def test_send_needs_kind_and_message(dlg):
    assert not dlg.send_btn.isEnabled()
    dlg.message_edit.setPlainText("Something")
    assert not dlg.send_btn.isEnabled()
    dlg.kind_buttons["Idea"].click()
    assert dlg.send_btn.isEnabled() and dlg.file_btn.isEnabled()
    dlg.message_edit.setPlainText("   ")
    assert not dlg.send_btn.isEnabled()


def test_kinds_are_the_four_and_start_unpicked(dlg):
    assert list(dlg.kind_buttons) == list(fb.KINDS)
    assert not any(b.isChecked() for b in dlg.kind_buttons.values())


def test_extras_start_unticked_and_preview_holds_nothing_extra(dlg):
    assert set(dlg.extras) == {"screenshot", "version", "graphics", "windows", "error"}
    assert not any(c.isChecked() for c in dlg.extras.values())
    _fill(dlg)
    text = dlg.preview_text()
    assert "Kind: Idea" in text and "More door styles, please" in text
    for word in ("App version", "Graphics", "Windows", "Last error", "Picture", "Contact"):
        assert word not in text
    r = dlg.report()
    assert r.details == "" and r.contact == "" and r.picture_jpeg == b"" and r.rating == 0


def test_ticking_an_extra_adds_its_line(dlg):
    _fill(dlg)
    dlg.extras["version"].setChecked(True)
    assert "App version: 0.1.0" in dlg.preview_text()
    assert dlg.report().details == "App version: 0.1.0"
    dlg.extras["error"].setChecked(True)
    assert "Last error (2026-12-09 14:02): Can't open x.skp" in dlg.report().details
    assert "Traceback: boom" in dlg.preview_text()


def test_ticked_picture_is_sent(dlg):
    _fill(dlg)
    assert dlg.report().picture_jpeg == b""
    assert dlg.extras["screenshot"].text() == "A picture of the window"
    dlg.extras["screenshot"].setChecked(True)
    assert dlg.report().picture_jpeg.startswith(b"\xff\xd8\xff")
    assert re.search(r"Picture: included \(JPEG, \d+ KB\)", dlg.preview_text())


def test_picture_is_a_small_jpeg(qapp):
    img = QtGui.QImage(3000, 2000, QtGui.QImage.Format_RGB32)
    for y in range(0, 2000, 4):  # busy stripes: a picture that does not squeeze small
        for x in range(0, 3000, 4):
            img.setPixel(x, y, (x * 7919 + y * 104729) & 0xFFFFFF)
    data = fd._jpeg(QtGui.QPixmap.fromImage(img))
    assert data.startswith(b"\xff\xd8\xff") and len(data) <= fb.MAX_PICTURE
    back = QtGui.QImage.fromData(data)
    assert back.width() <= fd.SHOT_MAX_WIDTH
    assert fd._jpeg(None) == b""


def test_bad_email_blocks_send(dlg):
    _fill(dlg)
    dlg.contact_edit.setText("me@")
    assert not dlg.send_btn.isEnabled() and not dlg.contact_hint.isHidden()
    dlg.contact_edit.setText("me@example.com")
    assert dlg.send_btn.isEnabled() and dlg.contact_hint.isHidden()
    assert "Contact: me@example.com" in dlg.preview_text()
    dlg.contact_edit.setText("")
    assert dlg.send_btn.isEnabled()


def test_star_clicked_twice_clears(dlg):
    assert len(dlg.stars) == 5 and dlg.rating() == 0
    dlg.stars[2].click()
    assert dlg.rating() == 3
    _fill(dlg)
    assert "Rating: 3 of 5" in dlg.preview_text()
    dlg.stars[2].click()
    assert dlg.rating() == 0


def test_stars_keep_their_size(dlg):
    star = dlg.stars[0]
    star.ensurePolished()
    size = star.font().pointSizeF()
    for n in (3, 4, 5, 2, 2):
        dlg.stars[n - 1].click()
    star.ensurePolished()
    assert star.font().pointSizeF() == size and size >= 12


def test_message_is_cut_at_the_limit(dlg):
    dlg.message_edit.setPlainText("x" * (fb.MAX_MESSAGE + 50))
    assert len(dlg.message_edit.toPlainText()) == fb.MAX_MESSAGE
    assert f"{fb.MAX_MESSAGE} / {fb.MAX_MESSAGE}" in dlg.count_label.text()


def test_missing_fact_disables_its_box(qapp):
    facts = dict(FACTS, error=None, windows="")
    d = fd.FeedbackDialog(None, None, facts, sender=FakeSender())
    try:
        assert not d.extras["error"].isEnabled() and d.extras["error"].text().endswith("(none)")
        assert not d.extras["windows"].isEnabled() and not d.extras["screenshot"].isEnabled()
        assert d.extras["version"].isEnabled()
    finally:
        d.deleteLater()


def test_fits_1024x600(dlg, qapp):
    dlg.fit_to(QtCore.QRect(0, 0, 1024, 600))
    dlg.show()
    dlg.preview_toggle.click()  # the longest it gets
    dlg.fit_to(QtCore.QRect(0, 0, 1024, 600))
    for _ in range(5):
        qapp.processEvents()
    assert dlg.height() <= 600 - 40 and dlg.width() <= 1024
    for b in (dlg.send_btn, dlg.file_btn, dlg.cancel_btn):
        top_left = b.mapTo(dlg, QtCore.QPoint(0, 0))
        assert b.isVisible() and top_left.y() + b.height() <= dlg.height() and top_left.x() + b.width() <= dlg.width()


def test_send_shows_confirmation(dlg):
    _fill(dlg)
    dlg.send_btn.click()
    assert dlg.feedback_sender.sent and dlg.feedback_sender.sent[0].message == "More door styles, please"
    assert dlg.state_label.text().startswith("Sent") and not dlg.state_label.isHidden()
    assert dlg.send_btn.isHidden() and dlg.cancel_btn.text() == "Close"
    assert dlg.state_label.property("heading") is True  # the answer stands out, not small print


def test_waiting_report_can_still_be_saved(qapp, tmp_path):
    d = fd.FeedbackDialog(None, None, dict(FACTS), sender=FakeSender("not_set_up", fb.NOT_SET_UP))
    try:
        _fill(d, "Problem", "The roof vanished")
        d.send_btn.click()
        assert "kept on this PC" in d.state_label.text() and d.send_btn.isHidden()
        assert d.file_btn.isVisible() or not d.file_btn.isHidden()
        out = tmp_path / "r.html"
        d.save_to(out)
        assert d.feedback_sender.sent[0].id in out.read_text(encoding="utf-8")  # the same report that waits
    finally:
        d.deleteLater()


def test_save_to_writes_the_page(dlg, tmp_path):
    _fill(dlg, "Criticism", "Too many <menus> & panels")
    dlg.extras["screenshot"].setChecked(True)
    out = tmp_path / "r.html"
    dlg.save_to(out)
    page = out.read_text(encoding="utf-8")
    assert "Too many &lt;menus&gt; &amp; panels" in page and "data:image/jpeg;base64," in page


def test_save_message_does_not_mention_e_mail(dlg, tmp_path, monkeypatch):
    _fill(dlg)
    out = tmp_path / "r.html"
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", lambda *a, **k: (str(out), ""))
    dlg.file_btn.click()
    assert out.is_file()
    assert "opens in any web browser" in dlg.state_label.text() and "e-mail" not in dlg.state_label.text()


GOOD_URL = "https://script.google.com/macros/s/AKfyGOOD_1/exec"


def test_receiver_url_from_the_setting(qapp, monkeypatch):
    from postterra_sketchmapper.ui import store

    monkeypatch.setattr(fb, "RECEIVER_URL", "")
    assert fd.receiver_url() is None  # RECEIVER_URL is empty until the owner's script is set up
    store.settings().setValue(fb.SETTING_KEY, GOOD_URL)
    try:
        assert fd.receiver_url() == GOOD_URL
        store.settings().setValue(fb.SETTING_KEY, "nonsense")
        assert fd.receiver_url() is None
    finally:
        store.settings().remove(fb.SETTING_KEY)


def test_a_bad_setting_falls_back_to_the_shipped_receiver(qapp, monkeypatch):
    from postterra_sketchmapper.ui import store

    monkeypatch.setattr(fb, "RECEIVER_URL", GOOD_URL)
    store.settings().setValue(fb.SETTING_KEY, "https://docs.google.com/forms/d/e/OLD/viewform")
    try:
        assert fd.receiver_url() == GOOD_URL
    finally:
        store.settings().remove(fb.SETTING_KEY)


class SilentSender:
    def send(self, report, done):
        self.done = done  # the answer comes later


class BrokenSender:
    def send(self, report, done):
        raise OSError("disk full")


def test_cancel_becomes_close_while_sending(qapp):
    d = fd.FeedbackDialog(None, None, dict(FACTS), sender=SilentSender())
    try:
        _fill(d)
        d.send_btn.click()
        assert d.state_label.text() == "Sending…" and d.cancel_btn.text() == "Close"
    finally:
        d.deleteLater()


def test_a_send_that_breaks_never_leaves_sending_on_screen(qapp):
    d = fd.FeedbackDialog(None, None, dict(FACTS), sender=BrokenSender())
    try:
        _fill(d)
        d.send_btn.click()
        assert d.state_label.text() != "Sending…" and "Save to file" in d.state_label.text()
        assert d.send_btn.isHidden() and d.file_btn.isEnabled() and d.cancel_btn.text() == "Close"
    finally:
        d.deleteLater()


def test_window_picture_is_the_window_only(qapp, monkeypatch):
    red = QtGui.QPixmap(80, 60)
    red.fill(QtGui.QColor("#ff0000"))
    monkeypatch.setattr(QtGui.QScreen, "grabWindow", lambda self, *a, **k: red)  # what else is on the screen
    w = QtWidgets.QWidget()
    w.resize(80, 60)
    pal = w.palette()
    pal.setColor(QtGui.QPalette.Window, QtGui.QColor("#0000ff"))
    w.setPalette(pal)
    w.setAutoFillBackground(True)
    try:
        pm = fd._grab(w)
        assert pm is not None and pm.toImage().pixelColor(pm.width() // 2, pm.height() // 2).name() == "#0000ff"
    finally:
        w.deleteLater()


def test_picture_opens_full_size(dlg):
    dlg.extras["screenshot"].setChecked(True)
    dlg.preview_toggle.click()
    assert dlg.preview_shot.iconSize().width() >= 300
    dlg.preview_shot.click()
    win = dlg.picture_window
    assert win is not None and win.isVisible()
    assert win.findChild(QtWidgets.QLabel).pixmap().size() == dlg.screenshot.size()
    win.close()


def test_waiting_reports_are_retried_while_the_app_stays_open(qapp, monkeypatch):
    answers = [(None, 0, True)]  # offline at the first try, online after

    class Fetcher:
        posts = 0

        def post(self, url, body, content_type, done, follow_redirects=True):
            Fetcher.posts += 1
            ok = (json.dumps({"ok": True, "id": json.loads(body)["id"]}).encode(), 200, False)
            done(*(answers.pop(0) if answers else ok))

    box = fb.Outbox(fd.feedback_folder())
    box.add(fb.Report(kind="Idea", message="waiting"))
    sender = fb.Sender(Fetcher(), fd.feedback_folder(), GOOD_URL)
    monkeypatch.setattr(fd, "_sender_for", lambda w: sender)
    monkeypatch.setattr(fd, "receiver_url", lambda: sender.url)
    win = QtWidgets.QMainWindow()
    try:
        fd.flush_outbox_later(win, delay_ms=1, every_ms=20)
        end = time.time() + 5
        while box.items() and time.time() < end:
            qapp.processEvents()
            time.sleep(0.005)
        assert Fetcher.posts == 2 and box.items() == []
    finally:
        win.deleteLater()


def test_feedback_makes_no_cache_folder(qapp):
    win = QtWidgets.QMainWindow()
    try:
        fd._sender_for(win)
        assert not (fd.feedback_folder() / "web_cache").exists()
    finally:
        win.deleteLater()


def test_remember_error_never_raises(qapp, tmp_path, monkeypatch):
    fd.remember_error("Can't open", "details")
    assert fb.last_error(fd.feedback_folder())["message"] == "Can't open"
    monkeypatch.setattr(fb, "remember_error", lambda *a, **k: 1 / 0)
    fd.remember_error("again")  # a broken disk never turns an error box into a crash


def test_graphics_text_names_the_card_once():
    g = "Balanced: built-in graphics (Intel(R) UHD Graphics 770)"
    gpu = "Intel(R) UHD Graphics 770 (OpenGL 3.2.0 - Build 32.0.101.7082)"
    assert fd.graphics_text(g, gpu) == g + " · OpenGL 3.2.0 - Build 32.0.101.7082"
    assert fd.graphics_text("High", gpu) == "High · " + gpu
    assert fd.graphics_text("Low", "") == "Low"


def test_help_menu_has_send_feedback():
    src = (Path(fd.__file__).resolve().parent.parent / "gui.py").read_text(encoding="utf-8")
    help_block = src[src.index('m = mb.addMenu("&Help")'):]
    help_block = help_block[:help_block.index("th.round_menu(self.main_menu)")]
    assert help_block.index('"Welcome tour…"') < help_block.index('"Send feedback…"') < \
        help_block.index('"Search commands…"')
    assert "feedback_dialog.open_feedback(self)" in help_block
    error_fn = src[src.index("    def error(self, msg, details=\"\"):"):]
    error_fn = error_fn[:error_fn.index("\n    def ")]
    assert re.search(r"feedback_dialog\.remember_error\(msg, details\)", error_fn)
    assert "feedback_dialog.flush_outbox_later(win)" in src


# ------------------------------------------------------------------ pasted pictures and a video
from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402


def _image(w=120, h=80, colour="#22aa55"):
    img = QtGui.QImage(w, h, QtGui.QImage.Format_RGB32)
    img.fill(QtGui.QColor(colour))
    return img


def _video(tmp_path, size=2_000_000, name="clip.mp4"):
    p = tmp_path / name
    with open(p, "wb") as f:
        f.truncate(size)
    return p


@pytest.fixture
def clip(qapp):
    cb = QtWidgets.QApplication.clipboard()
    yield cb
    cb.clear()


def test_ctrl_v_adds_a_picture_and_shows_a_thumbnail(dlg, clip):
    clip.setImage(_image())
    QTest.keyClick(dlg.message_edit, Qt.Key_V, Qt.ControlModifier)
    assert len(dlg.added) == 1 and dlg.added[0].startswith(b"\xff\xd8\xff")
    thumbs = dlg.findChildren(QtWidgets.QToolButton, "FeedbackPicture")
    assert len(thumbs) == 1 and not thumbs[0].icon().isNull()
    dlg.findChildren(QtWidgets.QToolButton, "FeedbackPictureRemove")[0].click()
    assert dlg.added == [] and not dlg.findChildren(QtWidgets.QToolButton, "FeedbackPicture")


def test_paste_prefers_the_picture_but_text_still_pastes(dlg, clip):
    both = QtCore.QMimeData()
    both.setImageData(_image())
    both.setText("https://example.com/picture.png")
    clip.setMimeData(both)
    dlg.message_edit.setPlainText("Hello")
    QTest.keyClick(dlg.message_edit, Qt.Key_V, Qt.ControlModifier)
    assert len(dlg.added) == 1 and dlg.message_edit.toPlainText() == "Hello"
    clip.setText(" world")
    dlg.message_edit.moveCursor(QtGui.QTextCursor.End)
    QTest.keyClick(dlg.message_edit, Qt.Key_V, Qt.ControlModifier)
    assert dlg.message_edit.toPlainText() == "Hello world" and len(dlg.added) == 1


def test_a_sixth_picture_is_refused_with_a_sentence(dlg):
    for _ in range(fb.MAX_PICTURES):
        assert dlg.add_picture(_image())
    assert dlg.add_picture(_image()) is False
    assert "at most 5 pictures" in dlg.media_hint.text() and len(dlg.added) == 5
    dlg.extras["screenshot"].setChecked(True)  # the window's picture counts too: the report keeps five
    _fill(dlg)
    assert len(dlg.report().pictures) == 5


def test_a_huge_pasted_picture_is_shrunk(dlg):
    assert dlg.add_picture(_image(7680, 4320))
    data = dlg.added[0]
    assert len(data) <= fb.MAX_PICTURE and QtGui.QImage.fromData(data).width() <= fd.SHOT_MAX_WIDTH


def test_dropping_files_adds_pictures_and_a_video(dlg, tmp_path):
    pic = tmp_path / "shot.png"
    _image().save(str(pic))
    vid = _video(tmp_path)
    data = QtCore.QMimeData()
    data.setUrls([QtCore.QUrl.fromLocalFile(str(pic)), QtCore.QUrl.fromLocalFile(str(vid))])
    ev = QtGui.QDropEvent(QtCore.QPointF(10, 10), Qt.CopyAction, data, Qt.LeftButton, Qt.NoModifier)
    dlg.dropEvent(ev)
    assert len(dlg.added) == 1 and dlg.video_path == str(vid)
    assert "clip.mp4" in dlg.video_label.text() and "2.0 MB" in dlg.video_label.text()


def test_a_video_over_25_mb_is_refused_with_the_sentence(dlg, tmp_path):
    assert dlg.attach_video(str(_video(tmp_path, fb.MAX_VIDEO + 1))) is False
    assert dlg.media_hint.text() == fb.TOO_BIG and dlg.video_path is None


def test_a_second_video_asks_before_replacing(dlg, tmp_path, monkeypatch):
    first, second = _video(tmp_path, name="a.mp4"), _video(tmp_path, name="b.mov")
    assert dlg.attach_video(str(first))
    asked = []
    answer = [QtWidgets.QMessageBox.No]
    monkeypatch.setattr(QtWidgets.QMessageBox, "question",
                        lambda parent, title, text, *a, **k: (asked.append(text), answer[0])[1])
    assert dlg.attach_video(str(second)) is False and dlg.video_path == str(first)
    assert asked == ["Replace the video you added?"]
    answer[0] = QtWidgets.QMessageBox.Yes
    assert dlg.attach_video(str(second)) and dlg.video_path == str(second)


def test_report_has_the_window_picture_first_then_the_added_ones(dlg, tmp_path):
    _fill(dlg)
    dlg.add_picture(_image(colour="#ff0000"))
    dlg.add_picture(_image(colour="#0000ff"))
    dlg.extras["screenshot"].setChecked(True)
    dlg.attach_video(str(_video(tmp_path)))
    r = dlg.report()
    assert len(r.pictures) == 3 and r.pictures[0] == dlg._shot_bytes() and r.pictures[1:] == dlg.added
    assert r.video is not None and r.video.name == "clip.mp4" and r.needs_v2()
    text = dlg.preview_text()
    assert re.search(r"Pictures: 3 \(JPEG, \d+ KB in all\)", text) and "Video: clip.mp4, 2.0 MB" in text


def test_an_attached_video_gone_before_send(dlg, tmp_path):
    _fill(dlg)
    vid = _video(tmp_path)
    dlg.attach_video(str(vid))
    vid.unlink()
    dlg.send_btn.click()
    assert dlg.feedback_sender.sent == [] and dlg.content.isEnabled() and dlg.send_btn.isEnabled()
    assert "can't be read" in dlg.state_label.text()


def test_record_is_greyed_with_the_reason_when_it_cannot(qapp, monkeypatch):
    monkeypatch.setattr(fd, "can_record", lambda: (False, "No encoder on this PC."))
    d = fd.FeedbackDialog(None, None, dict(FACTS), sender=FakeSender())
    try:
        assert not d.record_btn.isEnabled() and "No encoder on this PC." in d.record_btn.toolTip()
        assert d.attach_btn.isEnabled()
    finally:
        d.deleteLater()


class FakeRecorder(QtCore.QObject):
    finished = QtCore.Signal(str)
    failed = QtCore.Signal(str)
    tick = QtCore.Signal(float)
    made = []

    def __init__(self, parent=None, leave_out=None):
        super().__init__(parent)
        self.leave_out, self.seconds = leave_out, 4.0
        FakeRecorder.made.append(self)

    def start(self, main, path):
        self.main, self.path = main, path
        return True

    def is_recording(self):
        return not Path(self.path).exists()

    def stop(self):
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        Path(self.path).write_bytes(b"\x00" * 1000)
        self.finished.emit(self.path)

    def cancel(self):
        pass


def test_recording_hides_the_dialog_and_attaches_the_video(qapp, monkeypatch):
    monkeypatch.setattr(fd, "can_record", lambda: (True, ""))
    monkeypatch.setattr(fd, "ProblemRecorder", FakeRecorder)
    main = QtWidgets.QWidget()
    main.resize(500, 400)
    main.show()
    d = fd.FeedbackDialog(main, None, dict(FACTS), sender=FakeSender())
    d.show()
    try:
        d.record_btn.click()
        rec = FakeRecorder.made[-1]
        strip = d.strip
        assert d.isHidden() and rec.main is main and rec.leave_out is strip and strip.isVisible()
        strip.stop_btn.click()
        assert d.isVisible() and not strip.isVisible() and d.video_path == rec.path
        assert "0:04" in d.video_label.text()
        recording = Path(rec.path)
        d.close()
        qapp.processEvents()
        assert not recording.exists()  # a recording not sent is not left behind
    finally:
        d.deleteLater()
        main.close()
        main.deleteLater()


def test_save_to_keeps_the_video_beside_the_page(dlg, tmp_path):
    _fill(dlg)
    dlg.attach_video(str(_video(tmp_path, 3000, name="mine.webm")))
    out = tmp_path / "saved" / "report.html"
    out.parent.mkdir()
    dlg.save_to(out)
    copy = out.with_suffix(".webm")
    assert copy.is_file() and copy.stat().st_size == 3000
    assert "saved next to this page as report.webm" in out.read_text(encoding="utf-8")


def test_privacy_sentence_is_the_new_one(dlg):
    texts = [l.text() for l in dlg.findChildren(QtWidgets.QLabel)]
    assert any("Nothing else leaves your PC: no projects, no other files, no name." in t for t in texts)


# ------------------------------------------------------------------ review fixes
def test_waiting_video_pieces_go_out_without_another_report(qapp, monkeypatch, tmp_path):
    class Fetcher:
        pieces = []

        def post(self, url, body, content_type, done, follow_redirects=True):
            d = json.loads(body)
            Fetcher.pieces.append(d.get("index"))
            done(json.dumps({"ok": True, "id": d["part_of"], "index": d["index"]}).encode(), 200, False)

    box = fb.Outbox(fd.feedback_folder())
    r = fb.Report(kind="Problem", message="sent already", video=fb.Video.of_file(_video(tmp_path, 5000)))
    box.add(r)
    box.set_video_state(r.id, {"report_sent": True, "taken": 0})
    box.drop(r.id)  # the report went before PostTerra closed; its video did not
    sender = fb.Sender(Fetcher(), fd.feedback_folder(), GOOD_URL)
    monkeypatch.setattr(fd, "_sender_for", lambda w: sender)
    monkeypatch.setattr(fd, "receiver_url", lambda: sender.url)
    win = QtWidgets.QMainWindow()
    try:
        fd.flush_outbox_later(win, delay_ms=1, every_ms=60000)
        end = time.time() + 5
        while box.video_state(r.id) is not None and time.time() < end:
            qapp.processEvents()
            time.sleep(0.005)
        assert Fetcher.pieces == [0] and box.video_state(r.id) is None
    finally:
        win.close()
        win.deleteLater()


class CancelRecorder(FakeRecorder):
    def cancel(self):
        self.cancelled = True


def test_closing_postterra_while_recording_throws_the_recording_away(qapp, monkeypatch):
    monkeypatch.setattr(fd, "can_record", lambda: (True, ""))
    monkeypatch.setattr(fd, "ProblemRecorder", CancelRecorder)
    main = QtWidgets.QWidget()
    main.show()
    d = fd.FeedbackDialog(main, None, dict(FACTS), sender=FakeSender())
    d.show()
    try:
        d.record_btn.click()
        rec = FakeRecorder.made[-1]
        main.close()  # the timer must not grab a closed window
        assert getattr(rec, "cancelled", False)
    finally:
        d.close()  # hidden now, so later tests never see it in their frames
        d.deleteLater()
        main.close()
        main.deleteLater()


def test_recordings_left_by_a_crash_are_cleared(qapp):
    folder = fd.feedback_folder() / "recordings"
    folder.mkdir(parents=True, exist_ok=True)
    old, new = folder / "aaaaaaaaaaaa.mp4", folder / "bbbbbbbbbbbb.mp4"
    old.write_bytes(b"x")
    new.write_bytes(b"x")
    past = time.time() - 3600
    import os
    os.utime(old, (past, past))
    fd.clear_old_recordings()
    assert not old.exists() and new.exists()  # a recording made just now may be another PostTerra's


class BigRecorder(FakeRecorder):
    def stop(self):
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "wb") as f:
            f.truncate(fb.MAX_VIDEO + 1)
        self.finished.emit(self.path)


def test_a_recording_over_25_mb_says_so(qapp, monkeypatch):
    monkeypatch.setattr(fd, "can_record", lambda: (True, ""))
    monkeypatch.setattr(fd, "ProblemRecorder", BigRecorder)
    main = QtWidgets.QWidget()
    main.show()
    d = fd.FeedbackDialog(main, None, dict(FACTS), sender=FakeSender())
    d.show()
    try:
        d.record_btn.click()
        rec = FakeRecorder.made[-1]
        d.strip.stop_btn.click()
        assert d.video_path is None and "larger than 25 MB" in d.media_hint.text()
        assert not Path(rec.path).exists()
    finally:
        d.close()  # hidden now, so later tests never see it in their frames
        d.deleteLater()
        main.close()
        main.deleteLater()


def test_a_video_grown_past_25_mb_before_send_says_so(dlg, tmp_path):
    _fill(dlg)
    vid = _video(tmp_path, 1000)
    dlg.attach_video(str(vid))
    with open(vid, "r+b") as f:
        f.truncate(fb.MAX_VIDEO + 1)
    dlg.send_btn.click()
    assert dlg.state_label.text() == fb.TOO_BIG and dlg.feedback_sender.sent == []


class BrokenRecorder(FakeRecorder):
    def start(self, main, path):
        raise RuntimeError("no camera session")


def test_a_recorder_that_breaks_brings_the_window_back(qapp, monkeypatch):
    monkeypatch.setattr(fd, "can_record", lambda: (True, ""))
    monkeypatch.setattr(fd, "ProblemRecorder", BrokenRecorder)
    main = QtWidgets.QWidget()
    main.show()
    d = fd.FeedbackDialog(main, None, dict(FACTS), sender=FakeSender())
    d.show()
    try:
        d.record_btn.click()
        assert d.isVisible() and d.strip is None and "could not start" in d.media_hint.text()
    finally:
        d.close()  # hidden now, so later tests never see it in their frames
        d.deleteLater()
        main.close()
        main.deleteLater()


def test_sounds_load_the_video_encoder_first(qapp, monkeypatch, tmp_path):
    from postterra_sketchmapper.ui import media, sounds
    calls = []
    monkeypatch.setattr(media, "load_ffmpeg", lambda: calls.append(1) or True)
    sounds._new_effect(tmp_path / "tick.wav")
    assert calls  # else Qt picks its "windows" backend for the sound, and recording can't work afterwards


# ------------------------------------------------------------------ the shared clipboard reader
def _png_bytes(img: QtGui.QImage) -> bytes:
    buf = QtCore.QBuffer()
    buf.open(QtCore.QIODevice.WriteOnly)
    img.save(buf, "PNG")
    return bytes(buf.data())


def test_a_picture_copied_from_a_browser_as_png_only_is_added(dlg, clip):
    md = QtCore.QMimeData()
    md.setData("image/png", _png_bytes(_image(64, 48, "#3366aa")))  # no bitmap: what clipboard.image() may miss
    clip.setMimeData(md)
    QTest.keyClick(dlg.message_edit, Qt.Key_V, Qt.ControlModifier)
    assert len(dlg.added) == 1
    assert QtGui.QImage.fromData(dlg.added[0]).pixelColor(32, 24).blue() > 150


def test_see_through_parts_of_a_pasted_picture_turn_white_not_black(dlg, clip):
    img = QtGui.QImage(64, 48, QtGui.QImage.Format_ARGB32)
    img.fill(QtGui.QColor(0, 0, 0, 0))  # all see-through
    md = QtCore.QMimeData()
    md.setData("image/png", _png_bytes(img))
    clip.setMimeData(md)
    assert dlg.paste()
    c = QtGui.QImage.fromData(dlg.added[0]).pixelColor(10, 10)
    assert min(c.red(), c.green(), c.blue()) > 240


def test_paste_with_a_copied_link_says_how_to_copy_the_picture(dlg, clip):
    from postterra_sketchmapper.ui import paste_image
    clip.setText("https://example.com/picture.png")
    dlg.paste_btn.click()
    assert dlg.added == [] and dlg.media_hint.text() == paste_image.LINK_HINT
    dlg.message_edit.setPlainText("")
    QTest.keyClick(dlg.message_edit, Qt.Key_V, Qt.ControlModifier)  # Ctrl+V in the box still pastes the text
    assert dlg.message_edit.toPlainText() == "https://example.com/picture.png"


def test_a_report_about_a_shared_preset_starts_the_message(dlg):
    """Community's Report… names the preset; what was being written already stays."""
    fd._start_message(dlg, "")
    assert dlg.message_edit.toPlainText() == ""
    fd._start_message(dlg, "Community preset: Teak door (id teak-door-1a2b3c)")
    assert dlg.message_edit.toPlainText() == "Community preset: Teak door (id teak-door-1a2b3c)"
    dlg.message_edit.setPlainText("The snow is too slow")
    fd._start_message(dlg, "Community preset: Teak door")
    assert dlg.message_edit.toPlainText() == "The snow is too slow\n\nCommunity preset: Teak door"
    assert not dlg.feedback_sender.sent  # nothing goes before Send
