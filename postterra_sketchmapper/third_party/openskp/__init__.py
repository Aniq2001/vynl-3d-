"""OpenSKP's SketchUp file reader and writer, copied into the app.

Source: OpenSKP python-v1.8.0 (MIT, https://github.com/iamahsanmehmood/openskp, commit fe47a09); licence in
``../../LICENSE-openskp.txt``. Taken from ``packages/python/src/openskp``: errors, model, _core, legacy,
_blank_document, _vff_records, _packed_geometry, _face_groups and create (copied byte for byte, plus a one-line
source comment at the top of each).

Two changes, both in ``_core.py`` and marked ``# SketchMapper:``: XML is read with our standard-library
``_safe_xml`` instead of defusedxml, and ``mapbox_earcut`` is set to None (SketchMapper triangulates faces itself).

Import the submodules directly (model, create); nothing is re-exported.
"""
