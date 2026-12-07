"""Make the festive themes' pictures from the user's two drawings (run once; the results are kept in the app).

    python tools/festive_assets.py

* ``postterra_sketchmapper/figures/khubaib_<outfit>.png``: Khubaib in each festival outfit, cut from the character
  sheet (docs/superpowers/specs/2026-12-07-festive-themes/character_sheet.png), the props standing beside him painted
  out and the figure enlarged 4x with a smooth filter. What he holds stays.
* ``figures/khubaib_outfits.json``: each outfit's full height in metres (soles to the top of what he wears). All five
  figures share the sheet's scale, and the Halloween one has no headwear, so his own 1.77 m is measured on it.
* ``figures/dragon_wave.json``: the Chinese New Year dragon's path, traced from the orange wave the user drew on the
  app's window (dragon_wave.webp): x 0..1 across the band (the 3D view's left to right edge), y 0..1 from the top
  bar's top to the 3D view's top.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
SOURCES = ROOT / "docs" / "superpowers" / "specs" / "2026-12-07-festive-themes"
SHEET = SOURCES / "character_sheet.png"
WAVE_PICTURE = SOURCES / "dragon_wave.webp"
FIGURES = ROOT / "postterra_sketchmapper" / "figures"
OUTFITS = ("cny", "raya", "gawai", "halloween", "christmas")
ENLARGE = 4
SMOOTH_PX = 2.0  # the blur that smooths his outline (thin parts: the lantern's stick, rice stalks stay)
PAPER_PX = 24  # white paper kept round him

# (x0, y0, x1, y1) in sheet pixels: each figure with a little paper round him
CROPS = {
    "cny": (80, 40, 236, 336),
    "halloween": (327, 40, 448, 336),
    "raya": (586, 40, 696, 336),
    "gawai": (838, 6, 954, 336),
    "christmas": (1092, 36, 1202, 336),
}
# props standing on the ground beside him, painted white before cutting (the spec keeps only what he holds)
CLEAR = {
    "cny": [(176, 286, 226, 334), (208, 8, 248, 76)],  # mandarin oranges; a lantern hanging from the sky
    "halloween": [(279, 286, 336, 334)],  # pumpkins
    "gawai": [(783, 250, 868, 334)],  # the tajau and its rice stalks
    "christmas": [(1020, 230, 1098, 334), (1188, 296, 1240, 334)],  # the tree, the gifts
}

# the wave picture (2000 x 1267): the stroke's colour and the band, measured on the picture
STROKE = (226, 120, 90)
BAND_X0, BAND_X1 = 80, 1925  # the 3D view's left edge and the first pixel right of it
BAND_Y0, BAND_Y1 = 0, 167  # the top bar's top, the 3D view's top edge (its sky starts at y = 167)
WAVE_POINTS = 64


def outfit_picture(sheet: np.ndarray, outfit: str) -> np.ndarray:
    """The outfit's figure on clean white paper. The sheet's small figures carry compression noise round their edges,
    which enlarging turns into a ragged pale fringe: he is cut once here, his outline smoothed (a blur of the mask,
    kept where it is at least half him) and everything outside it made pure paper white."""
    from scipy import ndimage

    from postterra_sketchmapper import khubaib as kb

    a = sheet.copy()
    for x0, y0, x1, y1 in CLEAR.get(outfit, ()):
        a[y0:y1, x0:x1] = 255
    x0, y0, x1, y1 = CROPS[outfit]
    crop = Image.fromarray(a[y0:y1, x0:x1])
    big = np.asarray(crop.resize((crop.width * ENLARGE, crop.height * ENLARGE), Image.LANCZOS))
    rgb, him = kb.cut_picture(big)
    smooth = ndimage.gaussian_filter(him.astype(float), SMOOTH_PX) >= 0.5
    clean = np.where(smooth[..., None], rgb, np.uint8(255)).astype(np.uint8)
    return np.pad(clean, ((PAPER_PX, PAPER_PX), (PAPER_PX, PAPER_PX), (0, 0)), constant_values=255)


def wave_points(picture: np.ndarray) -> list[list[float]]:
    from scipy import ndimage

    a = picture.astype(int)
    near = np.abs(a - np.array(STROKE)).sum(axis=2) < 90
    stroke = near & (a[..., 0] - a[..., 2] > 80)
    lab, n = ndimage.label(stroke)
    sizes = ndimage.sum(stroke, lab, range(1, n + 1))
    stroke = lab == (int(np.argmax(sizes)) + 1)
    cols = np.nonzero(stroke.any(axis=0))[0]
    rows = np.array([np.nonzero(stroke[:, c])[0].mean() for c in cols])
    k = 15
    smooth = np.convolve(np.pad(rows, k // 2, mode="edge"), np.ones(k) / k, mode="valid")
    xs = np.linspace(cols[0], cols[-1], WAVE_POINTS)
    ys = np.interp(xs, cols, smooth)
    x = np.clip((xs - BAND_X0) / (BAND_X1 - BAND_X0), 0.0, 1.0)
    y = np.clip((ys - BAND_Y0) / (BAND_Y1 - BAND_Y0), 0.0, 1.0)
    return [[round(float(u), 4), round(float(v), 4)] for u, v in zip(x, y)]


def main() -> int:
    sys.path.insert(0, str(ROOT))
    from postterra_sketchmapper import khubaib as kb

    sheet = np.asarray(Image.open(SHEET).convert("RGB"))
    tall = {}
    for outfit in OUTFITS:
        pic = outfit_picture(sheet, outfit)
        Image.fromarray(pic).save(FIGURES / f"khubaib_{outfit}.png", optimize=True)
        _rgb, him = kb.cut_picture(pic)
        rows = np.nonzero(him.any(axis=1))[0]
        tall[outfit] = int(rows[-1] - rows[0] + 1)
    heights = {o: round(kb.HEAD_TOP * tall[o] / tall["halloween"], 3) for o in OUTFITS}
    (FIGURES / "khubaib_outfits.json").write_text(json.dumps({
        "note": "Each outfit's full height in metres, soles to the top of what he wears; measured on the character "
                "sheet, whose Halloween figure (no headwear) is his own 1.77 m. A sharper copy of the same drawing "
                "needs no change here; a different drawing needs its number measured again.",
        "heights": heights}, indent=2) + "\n", encoding="utf-8")
    for o in OUTFITS:
        print(f"{o:10s} {tall[o]:5d} px  {heights[o]:.3f} m")
    pts = wave_points(np.asarray(Image.open(WAVE_PICTURE).convert("RGB")))
    (FIGURES / "dragon_wave.json").write_text(json.dumps({
        "note": "The Chinese New Year dragon's path, traced from the wave the user drew: x 0..1 from the 3D view's "
                "left edge to its right edge, y 0..1 from the top bar's top to the 3D view's top.",
        "points": pts}) + "\n", encoding="utf-8")
    print(f"wave: {len(pts)} points, x {pts[0][0]:.3f}..{pts[-1][0]:.3f}, "
          f"y {min(p[1] for p in pts):.3f}..{max(p[1] for p in pts):.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
