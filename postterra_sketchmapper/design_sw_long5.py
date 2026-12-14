"""Longhouse pieces, part 5 of the Sarawak kinds (design_sarawak.py): Carved beam and rafter ends, Orang Ulu carved longhouse post, Salong painted end panel, Orang Ulu tall-stilt longhouse bay, Rice barn on stilts with rat guards, Salong raised burial vault, Batuh narit engraved boulder, Kelabit dolmen (batuh nangan), Kelabit standing stone (batuh sinuped)."""
from __future__ import annotations

from . import design_sarawak as sw
from . import designs as ds

_P = ds.Param
KIND = "Longhouse"

DESIGNS: tuple = ()
BUILDERS: dict = {}

sw.register(DESIGNS, BUILDERS)
