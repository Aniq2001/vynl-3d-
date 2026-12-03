"""PostTerra SketchMapper - a 3D modeller with drafting tools, stickers and textures."""


def run(argv=None):
    """Open the PostTerra SketchMapper app (same as `python -m postterra_sketchmapper`)."""
    from .gui import main

    return main(argv)
