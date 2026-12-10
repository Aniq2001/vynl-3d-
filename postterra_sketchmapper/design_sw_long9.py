"""Longhouse pieces, part 9 of the Sarawak kinds (design_sarawak.py): Seraheng offering stand, Tibou giant swing, Terendak hat roof, Plaza paving medallion, Lamp post with Dayak motif, Gong rack with hanging gongs, Penan forest hut (lamin), Kelirieng with capstone slab, Sarawak longboat, Longboat shed and slipway."""
from __future__ import annotations

from . import design_sarawak as sw
from . import designs as ds

_P = ds.Param
KIND = "Longhouse"

DESIGNS: tuple = ()
BUILDERS: dict = {}

sw.register(DESIGNS, BUILDERS)
