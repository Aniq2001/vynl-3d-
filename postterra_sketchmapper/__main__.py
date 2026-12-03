"""Start PostTerra SketchMapper with:  python -m postterra_sketchmapper  [model.obj | project.ptsm | --open]

The launcher page: python -m postterra_sketchmapper.launcher"""
from .gui import main

raise SystemExit(main())
