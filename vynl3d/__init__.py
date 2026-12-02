"""Vynl 3D - building outlines and decorated 3D buildings."""


def run(argv=None):
    """Open the Vynl 3D app (same as `python -m vynl3d`)."""
    from .gui import main

    return main(argv)
