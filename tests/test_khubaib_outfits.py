"""Khubaib's festival outfits: pictures cut from the user's character sheet, their heights, the dragon's wave."""
import json

import numpy as np
import pytest
from PIL import Image
from scipy import signal

from postterra_sketchmapper import khubaib as kb

FIG = kb.ART.parent
OUTFITS = ("cny", "raya", "gawai", "halloween", "christmas")


def test_cut_picture_is_what_cutout_does():
    rgb, him = kb.cut_picture(np.asarray(Image.open(kb.ART).convert("RGB")))
    assert np.array_equal(rgb, kb.cutout()[0]) and np.array_equal(him, kb.cutout()[1])


@pytest.mark.parametrize("outfit", OUTFITS)
def test_outfit_picture_is_on_white_paper(outfit):
    a = np.asarray(Image.open(FIG / f"khubaib_{outfit}.png").convert("RGB"))
    assert 1000 <= a.shape[0] <= 1500
    edge = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    assert (edge.min(axis=1) >= 244).mean() > 0.98


def test_outfit_heights_table():
    h = json.loads((FIG / "khubaib_outfits.json").read_text(encoding="utf-8"))["heights"]
    assert set(h) == set(OUTFITS)
    assert h["halloween"] == pytest.approx(1.77, abs=0.03)  # no headwear: the man himself
    assert 1.80 < h["christmas"] < 1.92 and h["gawai"] > 1.95  # Santa hat; hornbill feathers
    assert all(1.70 <= v <= 2.40 for v in h.values())


def test_dragon_wave():
    pts = np.array(json.loads((FIG / "dragon_wave.json").read_text(encoding="utf-8"))["points"])
    assert len(pts) == 64 and ((pts >= 0) & (pts <= 1)).all()
    assert pts[0, 0] < 0.1 and pts[-1, 0] > 0.85 and (np.diff(pts[:, 0]) > 0).all()
    y = pts[:, 1]
    crests, _ = signal.find_peaks(-y, prominence=0.15)  # y grows downward: a crest is a low y
    troughs, _ = signal.find_peaks(y, prominence=0.15)
    assert len(crests) >= 2 and len(troughs) >= 2 and np.ptp(y) > 0.4
