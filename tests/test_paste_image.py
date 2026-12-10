"""Paste a copied picture as a sticker: reading what was copied, the paste box, and Ctrl+V on the Stickers page.

Nothing here touches the real clipboard: copied data is built as QMimeData and handed in.
"""
import io

import numpy as np
import pytest
from PIL import Image
from PySide6 import QtCore, QtGui, QtWidgets

from postterra_sketchmapper.ui.paste_image import LINK_HINT, NOTHING_HINT, PastedPicture, picture_from


def _png_bytes(rgba: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgba, "RGBA").save(buf, "PNG")
    return buf.getvalue()


def _qimage(w: int, h: int, colour=(255, 0, 0)) -> QtGui.QImage:
    img = QtGui.QImage(w, h, QtGui.QImage.Format_RGB32)
    img.fill(QtGui.QColor(*colour))
    return img


def _with_image(w=5, h=2, colour=(255, 0, 0)) -> QtCore.QMimeData:
    m = QtCore.QMimeData()
    m.setImageData(_qimage(w, h, colour))
    return m


# -- reading what was copied ----------------------------------------------------------------------------------
def test_png_data_keeps_its_see_through_parts(qapp):
    rgba = np.full((3, 4, 4), (10, 200, 30, 255), np.uint8)
    rgba[0, 0, 3] = 0
    m = QtCore.QMimeData()
    m.setData("image/png", _png_bytes(rgba))
    pic = picture_from(m)
    assert isinstance(pic, PastedPicture)
    assert pic.source == "png" and pic.name == "Pasted picture"
    assert pic.image.shape == (3, 4, 4) and pic.image.dtype == np.uint8
    assert pic.image[0, 0, 3] == 0 and pic.image[1, 1].tolist() == [10, 200, 30, 255]


def test_a_bitmap_alone_becomes_a_picture(qapp):
    pic = picture_from(_with_image(5, 2))
    assert isinstance(pic, PastedPicture) and pic.source == "bitmap"
    assert pic.image.shape == (2, 5, 4)
    assert pic.image[1, 4].tolist() == [255, 0, 0, 255]


def test_the_picture_wins_over_its_link(qapp):
    m = _with_image()
    m.setUrls([QtCore.QUrl("https://example.test/a.png")])
    m.setText("https://example.test/a.png")
    assert isinstance(picture_from(m), PastedPicture)


def test_png_that_wont_read_falls_back_to_the_bitmap(qapp):
    m = _with_image(3, 3, (0, 0, 255))
    m.setData("image/png", b"not a png at all")
    pic = picture_from(m)
    assert isinstance(pic, PastedPicture) and pic.source == "bitmap"
    assert pic.image[0, 0].tolist() == [0, 0, 255, 255]


def test_a_copied_picture_file_keeps_its_name(qapp, tmp_path):
    f = tmp_path / "logo.png"
    Image.new("RGBA", (6, 4), (1, 2, 3, 128)).save(f)
    m = QtCore.QMimeData()
    m.setUrls([QtCore.QUrl.fromLocalFile(str(f))])
    pic = picture_from(m)
    assert isinstance(pic, PastedPicture)
    assert (pic.name, pic.source) == ("logo", "file")
    assert pic.image.shape == (4, 6, 4) and pic.image[0, 0].tolist() == [1, 2, 3, 128]


def test_a_copied_file_that_is_not_a_picture_says_so(qapp, tmp_path):
    f = tmp_path / "notes.pdf"
    f.write_bytes(b"%PDF-1.4")
    m = QtCore.QMimeData()
    m.setUrls([QtCore.QUrl.fromLocalFile(str(f))])
    assert picture_from(m) == "notes.pdf isn't a picture (PNG, JPG, GIF, WebP…)."


def test_a_link_says_how_to_copy_the_picture(qapp):
    text = QtCore.QMimeData()
    text.setText("  https://example.test/a.jpg ")
    assert picture_from(text) == LINK_HINT
    urls = QtCore.QMimeData()
    urls.setUrls([QtCore.QUrl("https://example.test/a.jpg")])
    assert picture_from(urls) == LINK_HINT


def test_nothing_or_plain_text_says_copy_one_first(qapp):
    assert picture_from(QtCore.QMimeData()) == NOTHING_HINT
    words = QtCore.QMimeData()
    words.setText("hello")
    assert picture_from(words) == NOTHING_HINT
    tiny = QtCore.QMimeData()
    tiny.setImageData(_qimage(1, 1))
    assert picture_from(tiny) == NOTHING_HINT


# -- the paste box ----------------------------------------------------------------------------------------------
def _link() -> QtCore.QMimeData:
    m = QtCore.QMimeData()
    m.setText("https://example.test/a.png")
    return m


@pytest.fixture
def panel(qapp, tmp_path):
    from PySide6 import QtWidgets

    from postterra_sketchmapper.library import StickerLibrary
    from postterra_sketchmapper.ui.library_panel import LibraryPanel

    p = LibraryPanel(StickerLibrary(tmp_path / "stickers"), QtWidgets.QListWidget())
    p.got = []
    p.pasted.connect(p.got.append)
    yield p
    p.deleteLater()


def test_the_box_pastes_a_picture_and_says_why_when_it_cant(panel):
    box = panel.paste_box
    assert box.paste_from(_link()) is False
    assert box.message.text() == LINK_HINT and not box.message.isHidden()
    assert box.paste_from(_with_image()) is True
    assert len(panel.got) == 1 and panel.got[0].source == "bitmap"
    assert box.message.isHidden()


def test_the_box_s_paste_button_reads_what_was_copied(panel):
    panel.paste_box.mime_source = lambda: _with_image(4, 4)
    panel.paste_box.paste_btn.click()
    assert len(panel.got) == 1 and panel.got[0].image.shape == (4, 4, 4)


def test_ctrl_v_in_the_box_pastes_there(panel):
    box = panel.paste_box
    box.mime_source = lambda: _with_image()
    override = QtGui.QKeyEvent(QtCore.QEvent.ShortcutOverride, QtCore.Qt.Key_V, QtCore.Qt.ControlModifier)
    override.ignore()
    QtWidgets.QApplication.sendEvent(box, override)
    assert override.isAccepted()  # the window's own Ctrl+V doesn't fire as well
    QtWidgets.QApplication.sendEvent(box, QtGui.QKeyEvent(QtCore.QEvent.KeyPress, QtCore.Qt.Key_V,
                                                          QtCore.Qt.ControlModifier))
    assert len(panel.got) == 1


# -- Ctrl+V on the Stickers page --------------------------------------------------------------------------------
@pytest.fixture
def win(qapp):
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w._may_close = lambda *a: True
    yield w


def test_ctrl_v_on_the_stickers_page_makes_a_sticker_ready_to_place(win):
    win._clipboard_mime = lambda: _with_image(8, 4, (0, 128, 255))
    win.go_to_step(2)
    win.paste_sticker_act.trigger()
    item = win.library_panel.current()
    assert item is not None and item.name == "Pasted picture"
    assert item.image.shape == (4, 8, 4) and item.image[0, 0].tolist() == [0, 128, 255, 255]
    assert win.click_mode == "place"
    win.paste_sticker_act.trigger()  # a second paste is a second sticker, not a replacement
    assert win.library_panel.current().name == "Pasted picture (2)"


def test_ctrl_v_does_nothing_on_other_steps(win):
    win._clipboard_mime = lambda: _with_image()
    assert not win.paste_sticker_act.isEnabled()  # the window opens on step 1
    win.go_to_step(1)
    before = len(win.library_panel.shown())
    assert win.paste_sticker() is False and len(win.library_panel.shown()) == before
    win.go_to_step(2)
    assert win.paste_sticker_act.isEnabled()


def test_ctrl_v_while_presenting_does_nothing(win):
    win._clipboard_mime = lambda: _with_image()
    win.go_to_step(2)
    win._present_state = {}
    before = len(win.library_panel.shown())
    assert win.paste_sticker() is False and len(win.library_panel.shown()) == before
    win._present_state = None


def test_a_paste_that_finds_no_picture_says_why_in_the_view(win):
    win._clipboard_mime = _link
    win.go_to_step(2)
    assert win.paste_sticker() is False
    assert win._last_hint == LINK_HINT


def test_ctrl_v_in_the_sticker_search_box_pastes_text_there(win):
    override = QtGui.QKeyEvent(QtCore.QEvent.ShortcutOverride, QtCore.Qt.Key_V, QtCore.Qt.ControlModifier)
    override.ignore()
    QtWidgets.QApplication.sendEvent(win.library_panel._search, override)
    assert override.isAccepted()  # the text box takes Ctrl+V; the window's paste doesn't fire


# -- review fixes -----------------------------------------------------------------------------------------------
def test_a_bitmap_with_no_see_through_values_pastes_solid(qapp):
    img = QtGui.QImage(4, 3, QtGui.QImage.Format_ARGB32)  # some programs leave every alpha byte at 0
    img.fill(QtGui.QColor(255, 0, 0, 0))
    m = QtCore.QMimeData()
    m.setImageData(img)
    pic = picture_from(m)
    assert isinstance(pic, PastedPicture)
    assert pic.image[0, 0].tolist() == [255, 0, 0, 255] and pic.image[..., 3].min() == 255


def test_a_bitmap_with_real_see_through_parts_keeps_them(qapp):
    img = QtGui.QImage(4, 3, QtGui.QImage.Format_ARGB32)
    img.fill(QtGui.QColor(0, 0, 255, 255))
    img.setPixelColor(0, 0, QtGui.QColor(0, 0, 255, 0))
    m = QtCore.QMimeData()
    m.setImageData(img)
    pic = picture_from(m)
    assert pic.image[0, 0, 3] == 0 and pic.image[1, 1, 3] == 255


def test_a_pasted_picture_also_comes_as_a_qimage(qapp):
    rgba = np.zeros((3, 5, 4), np.uint8)
    rgba[..., 0], rgba[..., 3] = 200, 255
    rgba[0, 0, 3] = 0
    q = PastedPicture(rgba, "x", "png").qimage()
    assert isinstance(q, QtGui.QImage) and (q.width(), q.height()) == (5, 3)
    assert q.pixelColor(1, 1).getRgb() == (200, 0, 0, 255) and q.pixelColor(0, 0).alpha() == 0
    rgba[1, 1] = 0
    assert q.pixelColor(1, 1).red() == 200  # its own copy


def test_a_ctrl_v_the_window_takes_is_not_a_ctrl_tap(win):
    taps = []
    win._ctrl_tapped = lambda: taps.append(1)  # a Ctrl tap turns copying (Move) or guides (Measure) on
    view = win.plotter.interactor

    def send(kind, key, mods=QtCore.Qt.NoModifier):
        QtWidgets.QApplication.sendEvent(view, QtGui.QKeyEvent(kind, key, mods))

    send(QtCore.QEvent.KeyPress, QtCore.Qt.Key_Control, QtCore.Qt.ControlModifier)
    send(QtCore.QEvent.ShortcutOverride, QtCore.Qt.Key_V, QtCore.Qt.ControlModifier)  # the window's Ctrl+V takes V
    send(QtCore.QEvent.KeyRelease, QtCore.Qt.Key_Control)
    assert taps == []
    send(QtCore.QEvent.KeyPress, QtCore.Qt.Key_Control, QtCore.Qt.ControlModifier)
    send(QtCore.QEvent.KeyRelease, QtCore.Qt.Key_Control)
    assert taps == [1]  # a plain tap of Ctrl still counts


# -- the preview and its size on the wall -----------------------------------------------------------------------
def _rgba(w, h, colour=(200, 30, 30)):
    img = np.zeros((h, w, 4), np.uint8)
    img[..., :3], img[..., 3] = colour, 255
    return img


def _a_wall(win):
    """A 10 m house; the middle of its south wall and the way that wall faces."""
    from shapely.geometry import box

    win.project.new_scene()
    win.project.add_building(box(0, 0, 10, 10), 6.0, base_z=0.0)
    return np.array([5.0, 0.0, 3.0]), np.array([0.0, -1.0, 0.0])


def test_the_size_slider_runs_from_ten_centimetres_to_fifty_metres():
    from postterra_sketchmapper.ui.library_panel import SLIDER_STEPS, slider_pos, slider_width

    assert slider_width(0) == pytest.approx(0.1) and slider_width(SLIDER_STEPS) == pytest.approx(50.0)
    for w in (0.25, 1.0, 4.0, 20.0):
        assert slider_width(slider_pos(w)) == pytest.approx(w, rel=0.01)
    assert slider_pos(0.05) == 0 and slider_pos(500) == SLIDER_STEPS  # the box goes further than the slider


def test_the_box_preview_shows_the_picture_and_its_size(panel):
    box = panel.paste_box
    asked = []
    box.sizeChanged.connect(asked.append)
    assert not box.in_preview()
    box.show_preview(_rgba(8, 4), "Logo")
    assert box.in_preview() and box.pic_name.full_text() == "Logo"
    assert not box.preview.pixmap().isNull()
    box.set_size(4.0, 2.0)
    assert box.size_box.value() == pytest.approx(4.0) and box.size_text.text() == "4.00 × 2.00 m"
    assert asked == []  # showing a size isn't asking for one


def test_moving_the_size_slider_or_box_asks_for_that_width(panel):
    from postterra_sketchmapper.ui.library_panel import SLIDER_STEPS

    box = panel.paste_box
    box.show_preview(_rgba(8, 4), "Logo")
    box.set_size(4.0, 2.0)
    asked = []
    box.sizeChanged.connect(asked.append)
    box.size_box.setValue(1.5)
    box.size_slider.setValue(SLIDER_STEPS)
    assert asked[0] == pytest.approx(1.5) and asked[-1] == pytest.approx(50.0)


def test_the_cross_closes_the_preview(panel):
    box = panel.paste_box
    box.show_preview(_rgba(8, 4), "Logo")
    box.close_btn.click()
    assert not box.in_preview()


def test_a_paste_shows_its_preview_at_the_size_the_next_click_uses(win):
    win._clipboard_mime = lambda: _with_image(8, 4)
    win.go_to_step(2)
    win.s_w.setValue(4.0)
    assert win.paste_sticker()
    box = win.library_panel.paste_box
    assert box.in_preview() and box.pic_name.full_text() == "Pasted picture"
    assert box.size_text.text() == "4.00 × 2.00 m"
    box.size_box.setValue(1.0)
    assert win.s_w.value() == pytest.approx(1.0) and win.s_h.value() == pytest.approx(0.5)
    assert box.size_text.text() == "1.00 × 0.50 m"


def test_the_size_set_in_the_preview_is_the_size_on_the_wall(win):
    wall = _a_wall(win)
    win._clipboard_mime = lambda: _with_image(8, 4)
    win.go_to_step(2)
    assert win.paste_sticker()
    box = win.library_panel.paste_box
    box.size_box.setValue(1.0)
    assert win._place_sticker(*wall, False)
    st = win.project.stickers[-1]
    assert st.width == pytest.approx(1.0) and st.height == pytest.approx(0.5)
    assert box.in_preview() and box.size_text.text() == "1.00 × 0.50 m"
    box.size_box.setValue(2.0)  # the sticker just placed is still selected: the slider resizes it
    win._apply_sticker_edits()
    assert st.width == pytest.approx(2.0) and st.height == pytest.approx(1.0)


def test_picking_another_tile_closes_the_preview(win):
    win._clipboard_mime = lambda: _with_image(8, 4)
    win.go_to_step(2)
    assert win.paste_sticker()
    other = next(it for it in win.library_panel.shown() if it.name != "Pasted picture")
    win.library_panel.select(other)
    assert not win.library_panel.paste_box.in_preview()


def test_selecting_a_sticker_of_another_picture_closes_the_preview(win):
    wall = _a_wall(win)
    win.go_to_step(2)
    other = next(it for it in win.library_panel.shown())
    win.library_panel.select(other)
    assert win._place_sticker(*wall, False)
    win._clipboard_mime = lambda: _with_image(8, 4)
    assert win.paste_sticker()
    box = win.library_panel.paste_box
    assert box.in_preview()
    win.placed_list.setCurrentRow(0)  # the sticker of the other picture
    assert not box.in_preview()


# -- preview review fixes ---------------------------------------------------------------------------------------
def _pasted(win, w=8, h=4):
    win._clipboard_mime = lambda: _with_image(w, h)
    win.go_to_step(2)
    assert win.paste_sticker()
    return win.library_panel.paste_box


def test_typing_a_decimal_size_keeps_it(win):
    from PySide6.QtTest import QTest

    box = _pasted(win)
    box.size_box.lineEdit().selectAll()
    for ch in "1.5":
        QTest.keyClick(box.size_box, ch)
    assert box.size_box.value() == pytest.approx(1.5) and win.s_w.value() == pytest.approx(1.5)


def test_a_long_picture_name_does_not_widen_the_panel(panel):
    box = panel.paste_box
    panel.show()  # (sizes only pass up through widgets that have been shown)
    box.show_preview(_rgba(8, 4), "Logo")
    QtWidgets.QApplication.processEvents()
    narrow = box.minimumSizeHint().width()
    name = "photo-1503023345310-bd7c1de61c7d-ixid_M3wxMjA3fDB8MXxzZWFyY2h8M3x8Y2FmZXxlbnwwfHx8fDE3MDAwMDAwMDB8MA"
    box.show_preview(_rgba(8, 4), name)  # a name that can't wrap made the Stickers page 645 px wide instead of 283
    QtWidgets.QApplication.processEvents()
    assert box.minimumSizeHint().width() <= narrow
    assert box.pic_name.full_text() == name and box.pic_name.toolTip() == name


def test_removing_the_pasted_tile_closes_the_preview(win):
    box = _pasted(win)
    win.library_panel.remove_item(win.library_panel.current())
    assert not box.in_preview()


def test_the_size_shown_follows_keep_proportions(win):
    box = _pasted(win)
    win.s_w.setValue(2.0)
    assert box.size_text.text() == "2.00 × 1.00 m"
    win.s_lock.setChecked(False)
    win.s_h.setValue(3.0)
    assert box.size_text.text() == "2.00 × 3.00 m"
    win.s_lock.setChecked(True)  # the height follows the picture's shape again
    assert box.size_text.text() == "2.00 × 1.00 m"


def test_the_size_shown_follows_a_corner_drag(win):
    wall = _a_wall(win)
    box = _pasted(win)
    box.size_box.setValue(1.0)
    assert win._place_sticker(*wall, False)
    st = win.project.stickers[-1]
    win._drag = {"kind": "handle", "st": st, "handle": 2}  # the top-right corner (the bottom-left one stays put)
    win._display_ray = lambda x, y: (np.array([6.5, -10.0, 3.5]), np.array([0.0, 1.0, 0.0]))  # pulled out past it
    win._drag_handle_to(0, 0)
    win._drag = None
    assert st.width > 1.5
    assert box.size_text.text() == f"{st.width:.2f} × {st.height:.2f} m"
