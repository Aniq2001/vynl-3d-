"""Longhouse pieces, part 1 of the Sarawak kinds (design_sarawak.py): Lijeng burial post with jar niche, Awah covered bamboo verandah, Bamboo trestle bridge, Raised bamboo walkway, Bamboo water pipe and spout, Baruk central hearth and seat ring, Halved-bamboo tile roof, Bamboo-and-rattan hanging bridge, Bubu fish trap, Dayak longhouse-roof gateway."""
from __future__ import annotations

from . import design_sarawak as sw
from . import designs as ds

_P = ds.Param
KIND = "Longhouse"

DESIGNS: tuple = ()
BUILDERS: dict = {}

sw.register(DESIGNS, BUILDERS)
