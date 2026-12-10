"""Longhouse pieces, part 2 of the Sarawak kinds (design_sarawak.py): Dayak bamboo fence (pagar buluh), Single log footbridge (titi), Tanju open drying deck, Notched entry ladder with carved head, Floor hearth with smoking racks, Gallery seat / sleeping platform (pantar), Painted longhouse shield (terabai / kelebit), Prop-up roof hatch, Sungkup memorial hut, Gawai festive tree pole (ranyai)."""
from __future__ import annotations

from . import design_sarawak as sw
from . import designs as ds

_P = ds.Param
KIND = "Longhouse"

DESIGNS: tuple = ()
BUILDERS: dict = {}

sw.register(DESIGNS, BUILDERS)
