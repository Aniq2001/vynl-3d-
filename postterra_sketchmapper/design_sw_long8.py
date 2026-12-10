"""Longhouse pieces, part 8 of the Sarawak kinds (design_sarawak.py): Crisscross nibong floor, Sago-trunk plank wall, Floating sago log raft, Riverside sago mill shed, Sago pearl roasting stove, Sago log rasping cradle, Sago trampling (menyak) platform, Tall braced stilt substructure, Melanau tall house (rumah tinggi), Tall two-rail entry ladder (odd rungs)."""
from __future__ import annotations

from . import design_sarawak as sw
from . import designs as ds

_P = ds.Param
KIND = "Longhouse"

DESIGNS: tuple = ()
BUILDERS: dict = {}

sw.register(DESIGNS, BUILDERS)
