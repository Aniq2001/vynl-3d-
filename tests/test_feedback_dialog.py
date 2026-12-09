"""The Send feedback window (ui/feedback_dialog.py), off-screen: Send waits for a kind and a message, every extra
starts unticked and the preview shows only what is ticked, the screenshot never reaches the form, a bad e-mail
blocks Send, the stars clear on a second click, a missing fact can't be ticked, the window fits a 1024×600 screen,
a sent report says so, Save to file writes the page, and the Help menu has the item."""
import re
from pathlib import Path

import pytest
from PySide6 import QtCore, QtGui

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
    for word in ("App version", "Graphics", "Windows", "Last error", "Screenshot", "Contact"):
        assert word not in text
    r = dlg.report()
    assert r.details == "" and r.contact == "" and r.screenshot_png == b"" and r.rating == 0


def test_ticking_an_extra_adds_its_line(dlg):
    _fill(dlg)
    dlg.extras["version"].setChecked(True)
    assert "App version: 0.1.0" in dlg.preview_text()
    assert dlg.report().details == "App version: 0.1.0"
    dlg.extras["error"].setChecked(True)
    assert "Last error (2026-12-09 14:02): Can't open x.skp" in dlg.report().details
    assert "Traceback: boom" in dlg.preview_text()


def test_screenshot_never_in_the_form_report(dlg):
    _fill(dlg)
    cfg = fb.FormConfig(action="https://docs.google.com/forms/d/e/x/formResponse",
                        fields={"kind": "entry.1", "message": "entry.2", "details": "entry.3"})
    before = dlg.report()
    dlg.extras["screenshot"].setChecked(True)
    after = dlg.report()
    assert after.screenshot_png.startswith(b"\x89PNG")
    after.id, after.created = before.id, before.created
    assert fb.form_body(after, cfg) == fb.form_body(before, cfg)
    assert "Screenshot: only in a saved file" in dlg.preview_text()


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
    assert dlg.sender.sent and dlg.sender.sent[0].message == "More door styles, please"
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
        assert d.sender.sent[0].id in out.read_text(encoding="utf-8")  # the same report that waits
    finally:
        d.deleteLater()


def test_save_to_writes_the_page(dlg, tmp_path):
    _fill(dlg, "Criticism", "Too many <menus> & panels")
    dlg.extras["screenshot"].setChecked(True)
    out = tmp_path / "r.html"
    dlg.save_to(out)
    page = out.read_text(encoding="utf-8")
    assert "Too many &lt;menus&gt; &amp; panels" in page and "data:image/png;base64," in page


def test_form_config_from_the_setting(qapp):
    from postterra_sketchmapper.ui import store

    assert fd.form_config() is None  # FORM_LINK is empty until the owner's form exists
    store.settings().setValue(fb.SETTING_KEY, "https://docs.google.com/forms/d/e/AB/viewform?entry.5=MESSAGE")
    try:
        assert fd.form_config().action == "https://docs.google.com/forms/d/e/AB/formResponse"
        store.settings().setValue(fb.SETTING_KEY, "nonsense")
        assert fd.form_config() is None
    finally:
        store.settings().remove(fb.SETTING_KEY)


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
