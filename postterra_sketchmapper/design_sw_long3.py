"""Longhouse pieces, part 3 of the Sarawak kinds (design_sarawak.py): Kenyalang festival pole, Engkeramba guardian post, Pua motif carved / relief wall panel, Pandong bamboo festival altar, Langkau farm hut, Tree bark wall sheets, Bilik door with high threshold, Bamboo pole drying rack, Log rice mortar and pestles, Exposed longhouse roof frame."""
from __future__ import annotations

from . import design_sarawak as sw
from . import designs as ds

_P = ds.Param
KIND = "Longhouse"

DESIGNS: tuple = ()
BUILDERS: dict = {}

sw.register(DESIGNS, BUILDERS)
