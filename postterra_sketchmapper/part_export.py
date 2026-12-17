"""Export only some of a design (no Qt): a small project with just those things, for any of the exports."""
from __future__ import annotations

from pathlib import Path


def only(prj, bids, mids):
    """A new project with only these buildings and models of *prj*, and what belongs to them: their stickers, labels,
    dimensions, groups and tags. The scan, the rooms and everything else stay out; *prj* itself is not touched."""
    bids, mids = {int(i) for i in bids or ()}, {int(i) for i in mids or ()}
    out = prj.snapshot()
    out.buildings = [b for b in out.buildings if b.id in bids]
    out.models = [m for m in out.models if m.id in mids]
    if not out.buildings and not out.models:
        raise ValueError("Select a building or a model first.")
    bids, mids = {b.id for b in out.buildings}, {m.id for m in out.models}

    def mine(owner) -> bool:
        return bool(owner) and int(owner[1]) in (bids if str(owner[0]) == "b" else mids)

    out.stickers = [s for s in out.stickers if s.building_id in bids or s.model_id in mids]
    out.annotations = [a for a in out.annotations if mine(a.get("owner"))]
    out.dimensions = [d for d in out.dimensions if mine(d.get("owner"))]
    out.rooms, out.data, out.more_scans, out.scenes, out.survey_points = [], None, [], [], []
    out.contours, out.profiles = [], []
    for g in out.groups:
        g.buildings = [i for i in g.buildings if i in bids]
        g.models = [i for i in g.models if i in mids]
    out._tidy_groups()
    out.definitions = [d for d in out.definitions if d.name in out.used_definitions()]
    out.building_mesh = out._building_mesh_now() if out.buildings else None
    return out


# ---------------------------------------------------------------------- every kind of file there is
def _faces(p, path, _real):
    from .dxf_faces import export_faces

    return export_faces(p, path)


def _skp(p, path, real):
    from .skp_groups import save

    return save(p, path, real)


def _module(module: str, name: str):
    def write(p, path, _real):
        import importlib

        return getattr(importlib.import_module(f".{module}", __package__), name)(p, path)

    return write


def kinds() -> list:
    """(name in the Save window, extension, write(project, path, real-world coordinates)), the most used first."""
    from .export import EXPORT_FORMATS

    def model(p, path, real):
        return p.export_3d(path, georeferenced=real)

    def earth(p, path, _real):
        return p.export_map(path, overwrite=True)

    first = [".obj", ".glb", ".skp", ".dae"]
    order = [e for e in first if e in EXPORT_FORMATS] + [e for e in EXPORT_FORMATS if e not in first]
    rows = [(EXPORT_FORMATS[e], e, model) for e in order]
    rows[3:3] = [("SKP with groups and tags", ".skp", _skp),
                 ("IFC for BIM programs", ".ifc", _module("ifc_export", "export_ifc")),
                 ("FBX", ".fbx", _module("fbx_export", "export_fbx")),
                 ("USDZ for phones", ".usdz", _module("usd_export", "export_usdz")),
                 ("Web page", ".html", _module("web_export", "export_html")),
                 ("AutoCAD drawing, 3D with faces", ".dxf", _faces),
                 ("AutoCAD drawing, 3D outlines", ".dxf", lambda p, path, _r: p.export_outlines(path, three_d=True)),
                 ("AutoCAD drawing, flat outlines", ".dxf", lambda p, path, _r: p.export_outlines(path)),
                 ("Google Earth", ".kmz", earth), ("ArcGIS scene layer package", ".slpk", earth)]
    return rows


def write(prj, path, kind: str | None = None, real_coords: bool = False):
    """Write *prj* as the *kind* (a name of :func:`kinds`; default: the first one with *path*'s extension)."""
    ext = Path(path).suffix.lower()
    rows = kinds()
    row = next((r for r in rows if r[0] == kind and r[1] == ext), None) or next((r for r in rows if r[1] == ext), None)
    if row is None:
        raise ValueError(f"Can't export {ext or 'a file without an extension'}: use one of "
                         + ", ".join(dict.fromkeys(r[1] for r in rows)) + ".")
    return row[2](prj, path, real_coords)
