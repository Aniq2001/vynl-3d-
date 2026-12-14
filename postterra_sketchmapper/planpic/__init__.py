"""Floor plan from a picture (docs/superpowers/specs/2026-12-14-floor-plan-converter-design.md).

Pure Python, no Qt: a picture goes in, a :class:`~postterra_sketchmapper.planpic.model.Plan` (walls, doors, windows,
rooms and a pixel-to-metre scale) comes out, ready for the DXF writer and the 3D import.

Modules: ``model`` holds the plan and its edits; the picture analysis, the DXF writer and the 3D import are added
beside it. Nothing is imported here so that loading the package stays cheap.
"""
