"""Floor plan from a picture (docs/superpowers/specs/2026-12-14-floor-plan-converter-design.md).

Pure Python, no Qt: a picture goes in, a :class:`~postterra_sketchmapper.planpic.model.Plan` (walls, doors, windows,
rooms and a pixel-to-metre scale) comes out, ready for the DXF writer and the 3D import.

Modules: ``model`` holds the plan and its edits; ``picture``, ``straighten``, ``walls``, ``openings`` and ``detect``
run the offline analysis; ``dxf`` writes the layered AutoCAD drawing; ``to_model`` turns it into SketchMapper 3D rooms.
"""
from .detect import Settings, convert
from .model import Plan

__all__ = ["Plan", "Settings", "convert"]
