"""Start PostTerra SketchMapper with:  python -m postterra_sketchmapper  [file.las | file.obj | project.vynl | --open]

The launcher page: python -m postterra_sketchmapper.launcher"""
from .gui import main

raise SystemExit(main())
