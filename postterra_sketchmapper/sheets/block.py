"""The title block's own fields: company, address, logo, client and who checked it (no Qt).

They are kept with every sheet (under "block" in the sheet's saved form, which older copies keep untouched) and, as the
user's own defaults for new projects, in the app's data folder. A sheet without them has the title block sheets have
always had.
"""
from __future__ import annotations

import json

from . import pictures
from .drawing import CHAR_W, Drawing, Logo, Picture

KEY = "block"
FIELDS = ("company", "address", "client", "checked_by")
FILE = "sheet_title_block.json"


def clean(d) -> dict:
    """The known fields that say something; {} for none (the product's name is shown unless "product" is False)."""
    if not isinstance(d, dict):
        return {}
    out = {k: d[k].strip() for k in FIELDS if isinstance(d.get(k), str) and d[k].strip()}
    if isinstance(d.get("logo"), str) and d["logo"]:
        out["logo"] = d["logo"]
    if d.get("product") is False:
        out["product"] = False
    return out


def of(sheet) -> dict:
    return clean(sheet.extra.get(KEY))


def put(sheet, values: dict) -> None:
    got = clean(values)
    if got:
        sheet.extra[KEY] = got
    else:
        sheet.extra.pop(KEY, None)


def for_project(sheets) -> dict | None:
    """The block the project's sheets have, None when they have none yet."""
    return next((b for b in map(of, sheets) if b), None)


def user_defaults() -> dict:
    from ..ui import store as ui_store

    try:
        return clean(json.loads((ui_store.app_data_dir() / FILE).read_text("utf-8")))
    except (OSError, ValueError):
        return {}


def set_user_defaults(values: dict) -> None:
    """Keep them for new projects; the client is left out, it belongs to one project."""
    from ..ui import store as ui_store

    got = {k: v for k, v in clean(values).items() if k != "client"}
    path = ui_store.app_data_dir() / FILE
    path.write_text(json.dumps(got), "utf-8")


def _rows(text: str, height: float, width: float, most: int) -> list:
    """At most *most* lines; the last one shortened when more would follow."""
    rows = pictures.wrap(text, height, width).split("\n")
    if len(rows) > most:
        n = max(1, int(width / (CHAR_W * height)) - 3)
        rows = rows[:most - 1] + [rows[most - 1][:n] + "..."]
    return rows


def draw_company(d: Drawing, box, block: dict) -> None:
    """The left cell of the title block: the logo, the company's name and address, then our name when wanted."""
    x0, y0, x1, y1 = box
    cx, width = (x0 + x1) / 2, x1 - x0 - 3.0
    product = block.get("product", True)
    logo = pictures.decode(block.get("logo"))
    y = y0 + 1.8
    if product:
        d.text("text", (cx, y), "PostTerra", 1.8, valign="bottom")
        y += 3.2
    address = _rows(block["address"], 1.8, width, 4) if block.get("address") else []
    for row in reversed(address):
        d.text("text", (cx, y), row, 1.8, valign="bottom")
        y += 2.9
    if address:
        y += 0.6
    if block.get("company"):
        size = next((s for s in (2.8, 2.4) if len(pictures.wrap(block["company"], s, width).split("\n")) <= 2), 2.0)
        for row in reversed(_rows(block["company"], size, width, 2 if size > 2.0 else 3)):
            d.text("text", (cx, y), row, size, valign="bottom", bold=True)
            y += 1.5 * size
    if logo is not None and y1 - 1.5 - y > 4.0:
        d.add(Picture(pictures.fitted(logo, (x0 + 2.0, y, x1 - 2.0, y1 - 1.5)), logo, "Logo"))


def draw_product(d: Drawing, tx: float, ty: float, width: float) -> None:
    d.add(Logo((tx + 12, ty + 17, tx + 28, ty + 33)))
    d.text("text", (tx + width / 2, ty + 8), "PostTerra", 4.0, bold=True)
