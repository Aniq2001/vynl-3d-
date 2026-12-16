"""Draws the picture of each ready-made piece that ships with the app (postterra_sketchmapper/icons/design_pictures).

Run it after changing how pieces look, and commit what it writes:

    python tools/draw_design_pictures.py            draw all of them, write only those that look different
    python tools/draw_design_pictures.py --missing  only pieces with no picture, or whose own file has changed

A piece without a picture is no mistake: the app draws it on the PC, in the background (ui/tile_worker.py)."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

QUALITY = 75  # WebP: about 7 KB a picture, 4 MB for all
SAME = 3.0  # the mean difference (of 255) under which a drawing looks the same (saving it costs up to 2): left alone


def _app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6 import QtGui

    return QtGui.QGuiApplication.instance() or QtGui.QGuiApplication(["pictures"])


def _array(img):
    import numpy as np
    from PySide6 import QtGui

    img = img.convertToFormat(QtGui.QImage.Format_RGBA8888_Premultiplied)
    return np.frombuffer(img.constBits(), np.uint8).reshape(img.height(), img.width(), 4).astype(float)


def draw(key: str) -> tuple[str, bool]:
    """Draw piece *key*; (key, whether its file was written)."""
    app = _app()  # noqa: F841 - kept while drawing
    import numpy as np
    from PySide6 import QtGui

    from postterra_sketchmapper.ui import designs_panel as dp

    path = dp.READY / f"{key}.webp"
    new = dp._draw_design(key, dp.READY_PX // 2, 2.0)
    old = QtGui.QImage(str(path))
    if not old.isNull() and old.size() == new.size() and np.abs(_array(old) - _array(new)).mean() < SAME:
        return key, False
    part = path.with_suffix(".part")
    if not new.save(str(part), "WEBP", QUALITY):
        raise SystemExit(f"{path.name} could not be written")
    part.replace(path)
    return key, True


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--missing", action="store_true", help="only pieces with no picture or whose own file changed")
    args = ap.parse_args(argv)
    from postterra_sketchmapper import designs as ds
    from postterra_sketchmapper.ui import designs_panel as dp

    t = time.time()
    dp.READY.mkdir(parents=True, exist_ok=True)
    keys = [d.key for d in ds.DESIGNS]
    todo = [k for k in keys if not args.missing or dp.ready_picture(k) is None]
    with ProcessPoolExecutor(max_workers=max(1, (os.cpu_count() or 2) - 2)) as pool:
        written = [k for k, new in pool.map(draw, todo, chunksize=4) if new]
    for path in dp.READY.glob("*.webp"):
        if path.stem not in ds.BY_KEY:  # a piece that is gone
            path.unlink()
    index = {k: dp.design_stamp(k) for k in sorted(keys) if (dp.READY / f"{k}.webp").is_file()}
    (dp.READY / "index.json").write_text(json.dumps(index, indent=0) + "\n", encoding="utf-8", newline="\n")
    size = sum(p.stat().st_size for p in dp.READY.glob("*.webp"))
    print(f"{len(todo)} drawn, {len(written)} written, {len(index)} pictures, {size / 1e6:.1f} MB, "
          f"{time.time() - t:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
