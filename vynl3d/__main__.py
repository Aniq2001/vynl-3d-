"""Start Vynl 3D with:  python -m vynl3d  [file.las | file.obj | project.vynl | --open]

The launcher page: python -m vynl3d.launcher"""
from .gui import main

raise SystemExit(main())
