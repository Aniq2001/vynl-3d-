"""PostTerra SketchMapper - a 3D modeller with drafting tools, stickers and textures."""
import os as _os

__version__ = "0.1.0"  # keep equal to pyproject.toml's (a test checks); the packaged app has no pyproject

# numpy and scipy each bring OpenBLAS, which reserves a work buffer for every CPU thread: on a 24-thread PC that was
# 1.5 GB of committed memory (and 40 idle threads) before anything was drawn, too much for an 8 GB laptop. The app's
# geometry (many small sums) is as fast with one thread as with four, which take 190 MB more. Set before numpy loads; a
# value set outside the app wins.
_os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")


def run(argv=None):
    """Open the PostTerra SketchMapper app (same as `python -m postterra_sketchmapper`)."""
    from .gui import main

    return main(argv)
