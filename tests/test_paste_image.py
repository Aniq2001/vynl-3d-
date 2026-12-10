"""Paste a copied picture as a sticker: reading what was copied, the paste box, and Ctrl+V on the Stickers page.

Nothing here touches the real clipboard: copied data is built as QMimeData and handed in.
"""
import io

import numpy as np
from PIL import Image
from PySide6 import QtCore, QtGui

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
