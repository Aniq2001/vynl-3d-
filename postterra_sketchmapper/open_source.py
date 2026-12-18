"""The open-source parts shipped inside the app, for Help > About > Open-source parts.

Each entry: (name, licence, where its licence text is). ``file:`` paths are relative to this package and ship with
it (``LICENSE-<name>.txt``); ``url:`` entries are libraries in the packaged runtime, whose own licence files travel in
their folders. Code copied or ported into the app adds its entry here and its ``LICENSE-<name>.txt`` beside this file
(docs/superpowers/specs/2026-12-11-five-features-design.md, "Rules for every feature").

SketchMapper itself is GPL-3.0-or-later (the owner's choice, 2026-12-18; LICENSE beside the project, LICENSE-GPL-3.0.txt
beside this file). So GPL-3.0(-or-later) code such as IngeTrazo's may be used: keep its "SPDX-License-Identifier" and
"Copyright" lines at the top of each file taken or ported, add "Changed for PostTerra SketchMapper, <date>" under them,
and list it here. Code under a licence the GPL does not allow (non-commercial, "no changes", unknown) still never goes in.
"""
from __future__ import annotations

COPYRIGHT = "Copyright (C) 2026 PostTerra"
LICENSE_FILE = "LICENSE-GPL-3.0.txt"  # the GNU GPL version 3, beside this file

PARTS: list[tuple[str, str, str]] = [
    ("Python", "PSF-2.0", "url:https://docs.python.org/3/license.html"),
    ("Qt / PySide6", "LGPL-3.0", "url:https://www.qt.io/licensing/open-source-lgpl-obligations"),
    ("VTK", "BSD-3-Clause", "url:https://vtk.org/about/#license"),
    ("PyVista, pyvistaqt", "MIT", "url:https://github.com/pyvista/pyvista/blob/main/LICENSE"),
    ("NumPy", "BSD-3-Clause", "url:https://numpy.org/doc/stable/license.html"),
    ("SciPy", "BSD-3-Clause", "url:https://github.com/scipy/scipy/blob/main/LICENSE.txt"),
    ("shapely (with GEOS)", "BSD-3-Clause (GEOS: LGPL-2.1)", "url:https://github.com/shapely/shapely/blob/main/LICENSE.txt"),
    ("contourpy", "BSD-3-Clause", "url:https://github.com/contourpy/contourpy/blob/main/LICENSE"),
    ("trimesh", "MIT", "url:https://github.com/mikedh/trimesh/blob/main/LICENSE.md"),
    ("pycollada", "BSD", "url:https://github.com/pycollada/pycollada/blob/master/COPYING"),
    ("ezdxf", "MIT", "url:https://github.com/mozman/ezdxf/blob/master/LICENSE"),
    ("laspy, lazrs", "BSD-2-Clause, MIT", "url:https://github.com/laspy/laspy/blob/master/LICENSE"),
    ("Pillow", "MIT-CMU", "url:https://github.com/python-pillow/Pillow/blob/main/LICENSE"),
    ("pyproj (with PROJ)", "MIT", "url:https://github.com/pyproj4/pyproj/blob/main/LICENSE"),
    ("pyogrio (with GDAL)", "MIT", "url:https://github.com/geopandas/pyogrio/blob/main/LICENSE"),
    ("OpenSKP (SketchUp file reader and writer)", "MIT", "file:LICENSE-openskp.txt"),
    ("Tabler icons", "MIT", "file:icons/LICENSE-tabler.txt"),
    ("SketchCraft (rooms, wall pull; drawing method: hidden lines and sections)", "MIT", "file:LICENSE-sketchcraft.txt"),
    ("IngeTrazo (Solid Tools, Split with Plane, Live booleans: how they work, their pointer)", "GPL-3.0-or-later", "file:LICENSE-GPL-3.0.txt"),
]
