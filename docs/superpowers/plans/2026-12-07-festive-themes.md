# Festive Themes Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Five festive theme presets (Chinese New Year, Hari Raya, Gawai, Halloween, Christmas). Each dresses the UI
with moving decorations drawn in code and dresses Khubaib in the 3D view in the festival's outfit. With Chinese New
Year, a dragon flies along the user's wave over the top band.

**Architecture:**
- The `Theme` dataclass grows three fields: `decor`, `outfit` and `dragon`.
- Decorations:
  - flat-style painters live in `ui/festive_art.py`;
  - the dragon's path, timing and body live in `ui/dragon.py`;
  - a click-through `FestiveStage` lies over the top band, and `GroundProps` sit in the status row
    (`ui/festive_stage.py`);
  - `festive.retheme` hooks them to the one existing `FestiveClock`.
- Outfits:
  - their pictures are cut once from the user's sheet by `tools/festive_assets.py`;
  - `khubaib.py` cuts and meshes each one;
  - the window swaps the figure's *drawn* mesh in `render_model` only, through `khubaib.dressed`.

**Tech Stack:** Python 3, PySide6 6.12, PyVista/VTK, numpy 2.4, scipy.ndimage / scipy.signal, shapely, contourpy,
Pillow.

**Spec:** `docs/superpowers/specs/2026-12-07-festive-themes-design.md` (approved 12-07). The user's two pictures sit
beside it in `docs/superpowers/specs/2026-12-07-festive-themes/`: `character_sheet.png` and `dragon_wave.webp`.

## Global Constraints

**Before you start, and while editing**
- Start only after the Theme studio session (`local_d7f23898`) has finished its final-review fixes. It edits
  `ui/appearance.py`, `ui/festive.py` and `ui/theme_studio.py`.
- Re-read each file right before you edit it. Other sessions edit `gui.py`, `ui/topbar.py` and others at the same
  time. Use exact-match replacements, never whole-file rewrites of shared files.
- No manual commits. `tools/autosync.py` commits the folder every 5 minutes on `main`. A task's "commit" step is:
  wait for auto-sync, then note `git log -1 --format=%h` for the ledger.
- CRLF files keep CRLF (`khubaib.py`, `selftest_more.py` and `README.md` at least). Check with
  `python -c "import sys;print(b'\r\n' in open(sys.argv[1],'rb').read())" FILE`. Edit them with the Edit tool, or
  with a read/replace/write that keeps the line ends.
- No backslashes in Python written through Bash heredocs (they collapse). Use the Write/Edit tools or `chr(92)`.

**Code rules**
- numpy 2.4: write `np.ptp(a)`, never `a.ptp()`.
- Known Qt traps in this app (Theme studio, 12-05):
  - never put a Python `eventFilter` on child widgets (it crashed at shutdown);
  - never `deleteLater` a menu or dialog right before a theme change restyles the app. Make the stage and props once
    per window and re-use them.
- Offscreen Qt (the tests) has no fonts, so text has no width there. Size and placement tests must not depend on text
  width.

**Running tests and checks**
- Run tests from `C:\Users\User\Documents\Vynl 3D`: `python -u -X faulthandler -m pytest <files> -q`.
  `tests/conftest.py` makes Qt offscreen and points `POSTTERRA_HOME` at a temp folder.
- Real-window checks and pictures run only on a hidden desktop:
  `python -I C:\Users\User\AppData\Local\Temp\claude\s\259595635046\scratchpad\hidden_desktop.py <name> <command…>`.
  - Never put a window on the user's screen.
  - If the scratch helper is gone, rewrite it: CreateDesktopW, then CreateProcessW with `lpDesktop`, then wait and
    return the exit code.
  - Run one heavy job at a time on the 16 GB PC.

**What the decorations must and must not do**
- They dress the UI only and are never drawn over the 3D view.
- They are click-through (`WA_TransparentForMouseEvents`).
- They never cover a control. The exceptions are the dragon and the bats, which only pass by (Task 6).
- They stand still when animations are off (`motion.enabled()` is False).
- Only `festive.clock()` moves them (20 fps), repainting only their own areas.
- Nothing they do may make VTK render.

**Outfit and pictures**
- The outfit is display only. `Project` data, saved designs, 3D exports and copies keep his everyday polo.
- Pictures of the view (Save picture, Save screenshot…, Present) show what is on screen (user, 12-07).

**Fixed copy and ids**
- Preset names: "Chinese New Year", "Hari Raya", "Gawai", "Halloween", "Christmas".
- New picker section: "Festive themes".
- Greetings:

  | Outfit | Greeting |
  |---|---|
  | cny | "Gong Xi Fa Cai!" |
  | raya | "Selamat Hari Raya! Maaf zahir dan batin." |
  | gawai | "Selamat Hari Gawai! Gayu guru, gerai nyamai!" |
  | halloween | "Happy Halloween!" |
  | christmas | "Merry Christmas!" |

- Preset ids: `cny`, `raya`, `gawai`, `halloween`, `christmas`. Christmas keeps the id `christmas`.
- Decor and outfit values: `""`, `"cny"`, `"raya"`, `"gawai"`, `"halloween"`, `"christmas"`.

## Review Focus

Each item is pinned by a test in the task named.

1. **Small or crowded windows** (1024 x 700, Mirror layout, Plan + 3D, 3 views): decorations drop out rather than
   overlap anything. Pinned by Task 6 `test_no_free_space_no_lanterns` and the Mirror pass in Task 9's check.
2. **A Khubaib the user changed:**
   - painted with the Paint Bucket, or with more than one part, he keeps his own look;
   - scaled, turned or mirrored, he is dressed with the same placement and facing.

   Pinned by Task 2 `test_painted_or_changed_him_keeps_his_look` and `test_mirrored_him_is_dressed_facing_the_same_way`.
3. **Odd input:** a theme file from someone else with odd `decor` / `outfit` / `dragon` values, or an outfit picture
   missing from `figures/`, falls back to no decorations and his polo, with no error. Pinned by Task 3
   `test_odd_festive_values_fall_back` and Task 2 `test_unknown_or_missing_outfit_is_his_polo`.
4. **Fast switching:** switching themes fast, during Present, or while his bubble is open leaves one stage, one props
   widget and one clock timer, with the bubble above the costume. Pinned by Task 6
   `test_retheme_makes_one_stage_however_often` and Task 9's Present pass.
5. **Screens at 200 %:** decorations are drawn at full resolution, in logical pixels. Pinned by Task 4
   `test_sharp_on_a_200_percent_screen`.

## Files

| File | Job |
|---|---|
| `tools/festive_assets.py` (new) | One-time: cut the outfit pictures from the sheet, measure their heights, trace the wave |
| `postterra_sketchmapper/figures/khubaib_<outfit>.png`, `khubaib_outfits.json`, `dragon_wave.json` (new, made by the tool) | The outfit art, each outfit's full height, the dragon's path |
| `postterra_sketchmapper/khubaib.py` | Cut-out on any picture; outfits: pictures, heights, meshes, head point, greeting, `dressed()` |
| `postterra_sketchmapper/ui/appearance.py` | The `decor` / `outfit` / `dragon` fields, festive presets, preset orders, JSON |
| `postterra_sketchmapper/ui/festive_art.py` (new) | Flat-style painters for each decoration |
| `postterra_sketchmapper/ui/dragon.py` (new) | Wave, flight timing, body, dragon painter |
| `postterra_sketchmapper/ui/festive_stage.py` (new) | `FestiveStage` over the top band, `GroundProps` in the status row, free-space placement |
| `postterra_sketchmapper/ui/festive.py` | The clock also runs for decor and the dragon; `BeadStrip`; `retheme` wires the stage, props, moon and beads |
| `postterra_sketchmapper/ui/topbar.py` | The Hari Raya moon label |
| `postterra_sketchmapper/gui.py` | Dressing in `render_model` / `_compare_actors`; redraw on an outfit change |
| `postterra_sketchmapper/ui/khubaibtools.py` | The greeting and the bubble follow the outfit |
| `postterra_sketchmapper/ui/theme_picker.py`, `ui/theme_studio.py` | The Festive themes section; the Extras controls |
| `postterra_sketchmapper/selftest_more.py` | Window checks for the festive themes and the outfit |
| `tools/festive_shots.py` (new) | Pictures of each festive theme and the dragon, on the hidden desktop |
| `README.md` | The Themes section |

---

### Task 1: Cut the outfit pictures, measure them, trace the wave

**Files:**
- Modify: `postterra_sketchmapper/khubaib.py` (CRLF). Split the picture work of `cutout()` into
  `cut_picture(a)`.
- Create: `tools/festive_assets.py`.
- Create (by running the tool): `postterra_sketchmapper/figures/khubaib_{cny,raya,gawai,halloween,christmas}.png`,
  `figures/khubaib_outfits.json` and `figures/dragon_wave.json`.
- Test: `tests/test_khubaib_outfits.py` (new) and `tests/test_khubaib.py` (unchanged, must stay green).

**Interfaces:**
- Produces:
  - `khubaib.cut_picture(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]`: the drawing *a* (H, W, 3 uint8, on
    white paper) as `(rgb, him)`, exactly what `cutout()` returns today, worked on any array. `cutout()` becomes
    `cut_picture(<ART read as RGB>)`.
  - Each `figures/khubaib_<outfit>.png` is RGB on white paper, about 1,060 px tall (the sheet figure enlarged 4x).
  - `figures/khubaib_outfits.json` is `{"note": str, "heights": {outfit: metres}}`. Each height runs from the soles
    to the top of whatever he wears.
  - `figures/dragon_wave.json` is `{"note": str, "points": [[x, y], …]}`:
    - 64 points, x rising 0..1 across the band;
    - y 0..1 from the top bar's top to the 3D view's top.

- [ ] **Step 1: Write the failing tests** in `tests/test_khubaib_outfits.py`:

```python
"""Khubaib's festival outfits: pictures cut from the user's character sheet, their heights, the dragon's wave."""
import json

import numpy as np
import pytest
from PIL import Image
from scipy import signal

from postterra_sketchmapper import khubaib as kb

FIG = kb.ART.parent
OUTFITS = ("cny", "raya", "gawai", "halloween", "christmas")


def test_cut_picture_is_what_cutout_does():
    rgb, him = kb.cut_picture(np.asarray(Image.open(kb.ART).convert("RGB")))
    assert np.array_equal(rgb, kb.cutout()[0]) and np.array_equal(him, kb.cutout()[1])


@pytest.mark.parametrize("outfit", OUTFITS)
def test_outfit_picture_is_on_white_paper(outfit):
    a = np.asarray(Image.open(FIG / f"khubaib_{outfit}.png").convert("RGB"))
    assert 1000 <= a.shape[0] <= 1500
    edge = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    assert (edge.min(axis=1) >= 244).mean() > 0.98


def test_outfit_heights_table():
    h = json.loads((FIG / "khubaib_outfits.json").read_text(encoding="utf-8"))["heights"]
    assert set(h) == set(OUTFITS)
    assert h["halloween"] == pytest.approx(1.77, abs=0.03)  # no headwear: the man himself
    assert 1.80 < h["christmas"] < 1.92 and h["gawai"] > 1.95  # Santa hat; hornbill feathers
    assert all(1.70 <= v <= 2.40 for v in h.values())


def test_dragon_wave():
    pts = np.array(json.loads((FIG / "dragon_wave.json").read_text(encoding="utf-8"))["points"])
    assert len(pts) == 64 and ((pts >= 0) & (pts <= 1)).all()
    assert pts[0, 0] < 0.1 and pts[-1, 0] > 0.85 and (np.diff(pts[:, 0]) > 0).all()
    y = pts[:, 1]
    crests, _ = signal.find_peaks(-y, prominence=0.15)  # y grows downward: a crest is a low y
    troughs, _ = signal.find_peaks(y, prominence=0.15)
    assert len(crests) >= 2 and len(troughs) >= 2 and np.ptp(y) > 0.4
```

- [ ] **Step 2: Run them and watch them fail**

Run: `python -u -X faulthandler -m pytest tests/test_khubaib_outfits.py -q`
Expected: FAIL. `cut_picture` is missing, and so are the files.

- [ ] **Step 3: Implement `khubaib.cut_picture(a)`**

Move the body of `cutout()` into it, working on the given array. `cutout()` keeps its `lru_cache` and returns
`cut_picture(np.asarray(Image.open(ART).convert("RGB")))`, read the way it is read today.

- [ ] **Step 4: Write `tools/festive_assets.py`**

Run it as `python tools/festive_assets.py`. It writes the three outputs and prints each outfit's height.

**Sheet:** `docs/superpowers/specs/2026-12-07-festive-themes/character_sheet.png`. In sheet pixels, each figure is about
265 px tall and his soles sit at about y = 322.

**Crop boxes** `(x0, y0, x1, y1)`:

| Outfit | Box |
|---|---|
| cny | (80, 40, 236, 336) |
| halloween | (327, 40, 448, 336) |
| raya | (586, 40, 696, 336) |
| gawai | (838, 6, 954, 336) |
| christmas | (1092, 36, 1202, 336) |

**Boxes painted white before cutting** (ground props: the spec drops them):

| Outfit | Prop | Box |
|---|---|---|
| cny | oranges | (176, 286, 226, 334) |
| halloween | pumpkins | (279, 286, 336, 334) |
| gawai | tajau and its rice stalks | (783, 250, 868, 334) |
| christmas | tree | (1020, 230, 1098, 334) |
| christmas | gifts | (1188, 296, 1240, 334) |

Bats, snowflakes and other loose marks are separate pieces; the cut-out's biggest-piece rule drops them.

**For each outfit:**
1. Crop the box.
2. Paint its prop boxes white.
3. Enlarge 4x with `Image.LANCZOS`.
4. Save `figures/khubaib_<outfit>.png`.

**Heights:**
- For each saved picture, `rgb, him = kb.cut_picture(a)` and `px = rows of him from the first to the last`.
- `heights[o] = round(1.77 * px[o] / px["halloween"], 3)`: all five share the sheet's scale, and the Halloween figure
  has no headwear.

**Wave** (`docs/superpowers/specs/2026-12-07-festive-themes/dragon_wave.webp`, 2000 x 1267):
- The stroke is the pixels within 90 (sum of absolute channel differences) of (226, 120, 90), with R − B > 80. Keep
  the largest connected piece (`scipy.ndimage.label`).
- For each column with stroke pixels, take the mean row.
- Smooth with a 15-px moving average and resample at 64 evenly spaced x.
- Normalise to the band in that picture:
  - x by the 3D view's left and right edges;
  - y by the top bar's top (0) and the 3D view's top edge.
  - Measure the band on the picture and keep the numbers as constants in the tool, with a comment. The grey 3D view's
    rounded top-left corner is near (80, 168) and its right edge near x = 1925.
- Clip to 0..1.

- [ ] **Step 5: Run the tool, then the tests**

Run: `python tools/festive_assets.py` then `python -u -X faulthandler -m pytest tests/test_khubaib_outfits.py tests/test_khubaib.py -q`
Expected: the tool prints five heights. Then PASS (all of `test_khubaib.py` too).

- [ ] **Step 6: Look at every picture**

Open each `figures/khubaib_<outfit>.png` and a cut-out preview with the Read tool:
- save `rgb` with the area outside `him` filled black to the scratchpad;
- check that he is whole, that no ground prop or shadow is left, and that his held prop is kept: the lantern on a stick,
  the pumpkin bucket, the ketupat, the rice stalks, the gift;
- if a box clips him or leaves a prop, adjust it, rerun, and note the change as a ruling.

- [ ] **Step 7: Commit:** let auto-sync commit, then note the hash.

---

### Task 2: Khubaib's outfits in `khubaib.py`

**Files:**
- Modify: `postterra_sketchmapper/khubaib.py` (CRLF).
- Test: `tests/test_khubaib_outfits.py` (add).

**Interfaces:**
- Consumes: Task 1's `cut_picture`, the outfit pictures and `khubaib_outfits.json`.
- Produces:
  - `OUTFITS = ("cny", "raya", "gawai", "halloween", "christmas")`.
  - `FESTIVAL_GREETINGS: dict[str, str]`: the five greetings from the Global Constraints.
  - `FIGURES: Path = ART.parent`.
  - `outfit_or_everyday(outfit) -> str`:
    - returns *outfit* when it is in `OUTFITS` and `FIGURES / f"khubaib_{outfit}.png"` exists;
    - returns `""` for anything else, including non-strings;
    - not cached (one `is_file`).
  - `art_path(outfit="") -> Path`.
  - `full_height(outfit="") -> float`: `HEAD_TOP` for `""`, otherwise the JSON's height (read once).
  - `cutout(outfit="")`, `picture(outfit="")`, `canvas(outfit="")`, `outline(outfit="")`, `mesh_part(outfit="")`:
    - each takes an outfit, normalised with `outfit_or_everyday` before the cached work;
    - `""` gives today's results unchanged, so existing calls without an argument still work.
  - `head_point(model, outfit="") -> np.ndarray`: `model.matrix @ [0, 0, full_height(outfit) + 0.12, 1]`.
  - `greeting(hour=None, outfit="") -> tuple[str, str]`:
    - the title is always today's;
    - for an outfit, the words are `f"{FESTIVAL_GREETINGS[o]} Welcome to your new design! {rest}"`, where `rest` is
      today's words after `"welcome to your new design! "`;
    - for `""`, the words are today's.
  - `dressed(objs: list, prj, outfit: str) -> list`:
    - *objs* are SceneObjects from `prj.model_objects()`. Each object of an untouched Khubaib is replaced by his
      outfit's mesh at the same placement: `vertices = model._to_world(v)`, faces reversed when `model.mirrored`,
      `uv`, `image = picture(outfit)`, keeping `name`, `color` and `model_id`.
    - "Untouched" means `source == SOURCE`, `color is None`, exactly one part, and that part's face count equal to
      the everyday mesh's.
    - Never changes *prj*.
    - Returns the same objects (`is`) for everything else, and *objs* itself when the outfit is `""`.
  - The `_frame` and `outline` maths use `full_height(outfit)` where they use `HEAD_TOP` today. The top of the
    cut-out is the top of what he wears.

- [ ] **Step 1: Write the failing tests** (append to `tests/test_khubaib_outfits.py`):

```python
import types

from scipy import ndimage

from postterra_sketchmapper.project import Project

GREETINGS = {"cny": "Gong Xi Fa Cai!", "raya": "Selamat Hari Raya! Maaf zahir dan batin.",
             "gawai": "Selamat Hari Gawai! Gayu guru, gerai nyamai!", "halloween": "Happy Halloween!",
             "christmas": "Merry Christmas!"}


@pytest.mark.parametrize("outfit", OUTFITS)
def test_outfit_mesh_stands_on_his_spot_at_its_height(outfit):
    part = kb.mesh_part(outfit)
    v = part.vertices
    assert v[:, 2].min() == pytest.approx(0.0, abs=0.005)
    assert v[:, 2].max() == pytest.approx(kb.full_height(outfit), abs=0.01)
    assert np.allclose(v[:, 1], 0.0)
    feet = v[v[:, 2] < 0.04]
    assert abs(feet[:, 0].min() + feet[:, 0].max()) < 0.06 and np.ptp(feet[:, 0]) < 0.45
    assert ndimage.label(kb.cutout(outfit)[1])[1] == 1
    assert part.image is kb.picture(outfit)


def test_unknown_or_missing_outfit_is_his_polo(monkeypatch, tmp_path):
    assert kb.outfit_or_everyday("easter") == "" and kb.outfit_or_everyday(7) == ""
    assert kb.full_height("easter") == kb.HEAD_TOP and kb.picture("easter") is kb.picture()
    monkeypatch.setattr(kb, "FIGURES", tmp_path)  # the outfit pictures are gone
    assert kb.outfit_or_everyday("cny") == ""


def test_greeting_names_the_festival():
    title, everyday = kb.greeting(10)
    rest = everyday.split("welcome to your new design! ", 1)[1]
    for outfit, words in GREETINGS.items():
        assert kb.greeting(10, outfit) == (title, f"{words} Welcome to your new design! {rest}")
    assert kb.greeting(10, "") == (title, everyday)


def test_head_point_is_above_the_costume():
    m = types.SimpleNamespace(matrix=np.eye(4))
    assert kb.head_point(m, "gawai")[2] == pytest.approx(kb.full_height("gawai") + 0.12)
    assert kb.head_point(m)[2] == pytest.approx(kb.HEAD_TOP + 0.12)


def _design_with_him():
    prj = Project()
    _g, m = kb.add_figure(prj, (5.0, 3.0, 0.0), undo=False)
    return prj, m


def test_dressed_swaps_only_the_drawing():
    prj, m = _design_with_him()
    before = [(o.name, o.vertices.copy(), o.image) for o in prj.model_objects()]
    objs = prj.model_objects()
    assert kb.dressed(objs, prj, "") is objs
    him = [o for o in kb.dressed(objs, prj, "cny") if o.model_id == m.id]
    assert len(him) == 1 and him[0].image is kb.picture("cny")
    assert him[0].vertices[:, 2].max() == pytest.approx(kb.full_height("cny"), abs=0.01)
    feet = him[0].vertices[him[0].vertices[:, 2] < 0.04]
    assert abs(np.median(feet[:, 0]) - 5.0) < 0.1 and abs(np.median(feet[:, 1]) - 3.0) < 0.01
    after = prj.model_objects()  # the design itself still has his polo
    assert [(o.name, o.image) for o in after] == [(n, i) for n, _v, i in before]
    assert all(np.array_equal(o.vertices, v) for o, (_n, v, _i) in zip(after, before))
    assert m.parts[0].image is kb.picture()


def test_painted_or_changed_him_keeps_his_look():
    prj, m = _design_with_him()
    m.color = (200, 30, 30)  # Paint Bucket
    objs = prj.model_objects()
    assert all(a is b for a, b in zip(kb.dressed(objs, prj, "cny"), objs))
    m.color = None
    m.parts.append(kb.mesh_part())  # no longer his single drawing
    objs = prj.model_objects()
    assert all(a is b for a, b in zip(kb.dressed(objs, prj, "cny"), objs))


def test_mirrored_him_is_dressed_facing_the_same_way():
    prj, m = _design_with_him()
    m.matrix = m.matrix @ np.diag([-1.0, 1.0, 1.0, 1.0])

    def facing(o):
        a, b, c = (o.vertices[o.faces[:, k]] for k in range(3))
        return np.sign(np.cross(b - a, c - a)[:, 1].sum())

    everyday = next(o for o in prj.model_objects() if o.model_id == m.id)
    him = next(o for o in kb.dressed(prj.model_objects(), prj, "cny") if o.model_id == m.id)
    assert facing(him) == facing(everyday)
```

- [ ] **Step 2: Run them and watch them fail**

Run: `python -u -X faulthandler -m pytest tests/test_khubaib_outfits.py -q`
Expected: the Task 2 tests FAIL (`full_height` and the rest are missing). The Task 1 tests pass.

- [ ] **Step 3: Implement the interfaces above in `khubaib.py`**

Turn each `lru_cache(maxsize=1)` into an outfit-keyed cache (`maxsize=8`) behind the normalising public function.
Update the module docstring: festival outfits, `figures/khubaib_<outfit>.png`, and the heights table.

- [ ] **Step 4: Run the Khubaib tests**

Run: `python -u -X faulthandler -m pytest tests/test_khubaib_outfits.py tests/test_khubaib.py -q`
Expected: PASS.

- [ ] **Step 5: Commit:** let auto-sync commit, then note the hash.

---

### Task 3: Theme fields and festive presets (`ui/appearance.py`)

**Files:**
- Modify: `postterra_sketchmapper/ui/appearance.py`.
- Test: `tests/test_ui_appearance.py` (add).

**Interfaces:**
- Produces:
  - `Theme.decor: str = ""`, `Theme.outfit: str = ""` and `Theme.dragon: bool = False`, after `star`.
  - `DECORS = ("", "cny", "raya", "gawai", "halloween", "christmas")`. `outfit` takes the same values.
  - `EVERYDAY_ORDER = ("light", "dark", "ocean", "forest", "sunset", "lavender", "graphite")`.
  - `FESTIVE_ORDER = ("cny", "raya", "gawai", "halloween", "christmas")`.
  - `PRESET_ORDER = EVERYDAY_ORDER + FESTIVE_ORDER`.
  - `everyday_presets() -> list[Theme]` and `festive_presets() -> list[Theme]`. `presets()` still gives all of them
    in `PRESET_ORDER`, so `unique_name` sees every preset name.
  - `from_json` handles the new fields:
    - `decor` and `outfit` are kept only when they are in `DECORS`;
    - `dragon` joins `_FLAGS`;
    - a wrong value falls back to the fallback theme's value, as for every other field.
  - **The presets** (all four new ones have `builtin` / `preset` set by `preset()`):

    | id | name | base | accent | highlight | text | muted | panel | backdrop | blobs | decor / outfit | dragon |
    |---|---|---|---|---|---|---|---|---|---|---|---|
    | cny | Chinese New Year | light | #c8102e | #e0a526 | #3a1a14 | #7a4a3e | #fff6ee | #fde8dc | #f28b82, #f2c96d, #f7a76c, #f7a8c4 | cny | True |
    | raya | Hari Raya | light | #2f5fbd | #d4a017 | #14233f | #56637d | #f7f9ff | #e7eefc | #8fb3f2, #f2d27a, #a8d98a, #c9dcff | raya | False |
    | gawai | Gawai | dark | #c0392b | #e9c46a | #f4ead9 | #b9a58f | #2a1d17 | #150e0a | #6b4226, #8e2a20, #9c7a2e, #2f5a34 | gawai | False |
    | halloween | Halloween | dark | #e8731a | #8a5cc9 | #f1e9f5 | #a99bb3 | #1c1620 | #0f0b12 | #a14a10, #4b2a6e, #6e1420, #3a4a22 | halloween | False |
    | christmas | as today | | | | | | | | | christmas / christmas | False |

    Text and muted may be nudged only if `readable()` fails. Accent, highlight, panel and backdrop are the spec's.
  - Update the module docstring: themes now dress Khubaib too, as an exception.

- [ ] **Step 1: Write the failing tests** (append to `tests/test_ui_appearance.py`; it already imports `ap` and
  `replace`):

```python
FESTIVE = {  # id: name, base, accent, highlight, panel, backdrop, decor, outfit, dragon
    "cny": ("Chinese New Year", "light", "#c8102e", "#e0a526", "#fff6ee", "#fde8dc", "cny", "cny", True),
    "raya": ("Hari Raya", "light", "#2f5fbd", "#d4a017", "#f7f9ff", "#e7eefc", "raya", "raya", False),
    "gawai": ("Gawai", "dark", "#c0392b", "#e9c46a", "#2a1d17", "#150e0a", "gawai", "gawai", False),
    "halloween": ("Halloween", "dark", "#e8731a", "#8a5cc9", "#1c1620", "#0f0b12", "halloween", "halloween", False),
}


def test_festive_presets():
    assert ap.FESTIVE_ORDER == ("cny", "raya", "gawai", "halloween", "christmas")
    assert ap.PRESET_ORDER == ap.EVERYDAY_ORDER + ap.FESTIVE_ORDER and "christmas" not in ap.EVERYDAY_ORDER
    for pid, (name, base, accent, hi, panel, back, decor, outfit, dragon) in FESTIVE.items():
        t = ap.preset(pid)
        assert (t.name, t.base, t.accent, t.highlight, t.panel, t.backdrop) == (name, base, accent, hi, panel, back)
        assert (t.decor, t.outfit, t.dragon) == (decor, outfit, dragon)
        assert ap.readable(t) and t.builtin and t.preset == pid and len(t.blobs) == 4
    c = ap.preset("christmas")
    assert (c.decor, c.outfit, c.dragon, c.snow, c.lights, c.snow_caps, c.star) == (
        "christmas", "christmas", False, True, True, True, True)
    assert c.accent == "#c62f2f"
    assert all((t.decor, t.outfit, t.dragon) == ("", "", False) for t in ap.everyday_presets())
    assert [t.preset for t in ap.festive_presets()] == list(ap.FESTIVE_ORDER)
    assert ap.unique_name("Halloween") == "Halloween 2"


def test_festive_fields_round_trip_and_old_files_load():
    t = replace(ap.preset("cny"), name="Mine", builtin=False)
    assert ap.from_json(ap.to_json(t)) == t
    old = ap.to_json(ap.preset("ocean"))
    for key in ("decor", "outfit", "dragon"):
        old.pop(key)
    got = ap.from_json(old)
    assert (got.decor, got.outfit, got.dragon) == ("", "", False)


def test_odd_festive_values_fall_back():
    data = ap.to_json(ap.preset("cny")) | {"decor": "easter", "outfit": 7, "dragon": "yes"}
    got = ap.from_json(data)
    assert (got.decor, got.outfit, got.dragon) == ("", "", False)
```

- [ ] **Step 2: Run them and watch them fail**

Run: `python -u -X faulthandler -m pytest tests/test_ui_appearance.py -q`
Expected: FAIL (`FESTIVE_ORDER` is missing).

- [ ] **Step 3: Implement the interfaces above.**

- [ ] **Step 4: Run every theme test**

Run: `python -u -X faulthandler -m pytest tests/test_ui_appearance.py tests/test_ui_theme.py tests/test_ui_festive.py tests/test_ui_theme_picker.py tests/test_ui_theme_studio.py tests/test_ui_community.py -q`
Expected: PASS. The picker test keeps passing because `PRESET_ORDER` is the picker's order.

- [ ] **Step 5: Commit:** let auto-sync commit, then note the hash.

---

### Task 4: Decoration painters (`ui/festive_art.py`)

**Files:**
- Create: `postterra_sketchmapper/ui/festive_art.py`.
- Test: `tests/test_ui_festive_art.py` (new).

**Interfaces:**
- Produces:
  - `KINDS = ("lantern", "ketupat", "moon_star", "bat", "beads", "oranges", "red_packet", "pelita", "rice", "tajau", "jack", "tree", "gifts")`.
  - `MOVING = frozenset({"lantern", "ketupat", "bat", "pelita", "rice", "jack"})`: kinds whose pose changes with *t*.
  - `SIZES: dict[str, tuple[int, int]]`, the natural size in logical px:

    | Kind | Size | Kind | Size |
    |---|---|---|---|
    | lantern | (30, 52) | red_packet | (16, 22) |
    | ketupat | (24, 40) | pelita | (12, 22) |
    | moon_star | (30, 22) | rice | (16, 22) |
    | bat | (30, 14) | tajau | (22, 22) |
    | beads | (48, 6), one repeat | jack | (22, 20) |
    | oranges | (34, 20) | tree | (18, 22) |
    | | | gifts | (26, 14) |

  - `paint(p: QtGui.QPainter, kind: str, rect: QtCore.QRectF, t: float) -> None`:
    - draws *kind* fitted inside *rect*, keeping its shape and centred;
    - hanging kinds hang from the top, ground kinds stand on the bottom, and beads repeat along the width;
    - *t* is the time in seconds;
    - unknown kinds draw nothing;
    - flat colours from the sheet with soft shading and no outlines, using `p.save()` / `p.restore()`.

    Looks:
    - **lantern:** red with gold caps and tassel, swinging on its string;
    - **ketupat:** woven green diamond, swaying;
    - **moon_star:** gold crescent and star;
    - **bat:** dark purple-black, wings flapping;
    - **beads:** black / red / cream / yellow geometric repeat;
    - **oranges:** three or four mandarins with leaves;
    - **red_packet:** red with a gold mark;
    - **pelita:** bamboo with a flickering flame;
    - **rice:** golden stalks swaying;
    - **tajau:** brown jar with a gold band;
    - **jack:** orange jack-o'-lantern with a flickering glow;
    - **tree:** green tree with a gold star;
    - **gifts:** red and green boxes.
  - `picture(kind: str, size: QtCore.QSize, dpr: float, t: float = 0.0) -> QtGui.QImage`: a transparent
    ARGB32-premultiplied image of `size * dpr` pixels with `devicePixelRatio == dpr`, painted with `paint`.

- [ ] **Step 1: Write the failing tests** in `tests/test_ui_festive_art.py`:

```python
"""The festive decorations, drawn in code in the character sheet's flat style."""
import numpy as np
import pytest
from PySide6 import QtCore, QtGui

from postterra_sketchmapper.ui import festive_art as art


def _rgba(img: QtGui.QImage) -> np.ndarray:
    img = img.convertToFormat(QtGui.QImage.Format_RGBA8888)
    return np.frombuffer(img.constBits(), np.uint8).reshape(img.height(), img.bytesPerLine() // 4, 4)[:, :img.width()]


@pytest.mark.parametrize("kind", art.KINDS)
def test_each_decoration_paints_inside_its_box(qapp, kind):
    img = QtGui.QImage(300, 200, QtGui.QImage.Format_ARGB32_Premultiplied)
    img.fill(0)
    w, h = art.SIZES[kind]
    p = QtGui.QPainter(img)
    art.paint(p, kind, QtCore.QRectF(100, 60, w, h), 1.3)
    p.end()
    a = _rgba(img)[..., 3]
    inside = np.zeros_like(a, bool)
    inside[59:60 + h + 1, 99:100 + w + 1] = True  # one pixel of soft edge allowed
    assert a[~inside].max() == 0
    assert (a[inside] > 0).mean() > 0.12


@pytest.mark.parametrize("kind", sorted(art.MOVING))
def test_moving_decorations_move(qapp, kind):
    size = QtCore.QSize(*art.SIZES[kind])
    assert not np.array_equal(_rgba(art.picture(kind, size, 1.0, 0.0)), _rgba(art.picture(kind, size, 1.0, 0.7)))


def test_sharp_on_a_200_percent_screen(qapp):
    one = art.picture("lantern", QtCore.QSize(30, 52), 1.0)
    two = art.picture("lantern", QtCore.QSize(30, 52), 2.0)
    assert (two.width(), two.height(), two.devicePixelRatio()) == (60, 104, 2.0)
    f1, f2 = ((_rgba(i)[..., 3] > 0).mean() for i in (one, two))
    assert abs(f1 - f2) < 0.05  # the same lantern, drawn at twice the pixels (not a blank or tiny one)


def test_colours_follow_the_sheet(qapp):
    def mostly(kind, test):
        px = _rgba(art.picture(kind, QtCore.QSize(*art.SIZES[kind]), 2.0)).reshape(-1, 4).astype(int)
        px = px[px[:, 3] > 200]
        return np.mean([test(r, g, b) for r, g, b, _a in px]) > 0.4

    assert mostly("lantern", lambda r, g, b: r > g + 80 and r > b + 80)  # red
    assert mostly("ketupat", lambda r, g, b: g > r + 20 and g > b + 20)  # green
    assert mostly("jack", lambda r, g, b: r > 180 and 80 < g < 170 and b < 80)  # pumpkin orange
```

- [ ] **Step 2: Run them and watch them fail**

Run: `python -u -X faulthandler -m pytest tests/test_ui_festive_art.py -q`
Expected: FAIL (no module `festive_art`).

- [ ] **Step 3: Implement `festive_art.py`** to the interface above, in QPainter paths with flat fills and a soft
  linear-gradient shade.

- [ ] **Step 4: Run the tests**

Run: `python -u -X faulthandler -m pytest tests/test_ui_festive_art.py -q`
Expected: PASS.

- [ ] **Step 5: Look at them.** Save a strip of every kind at 4x (`picture(kind, size, 4.0, 0.5)`) to the scratchpad and
  open it with the Read tool. Each should read clearly as its thing, in the sheet's flat style.

- [ ] **Step 6: Commit:** let auto-sync commit, then note the hash.

---

### Task 5: The dragon (`ui/dragon.py`)

**Files:**
- Create: `postterra_sketchmapper/ui/dragon.py`.
- Test: `tests/test_ui_dragon.py` (new).

**Interfaces:**
- Consumes: `figures/dragon_wave.json` (Task 1).
- Produces:
  - `WAVE: np.ndarray`, shape (64, 2), read once at import from `khubaib.ART.parent / "dragon_wave.json"`.
  - `PASS_S = 5.0`, `EVERY_S = 15.0`, `LENGTH_PX = 300.0`, `N_SEG = 24`.
  - `progress(since: float) -> float | None`:
    - 0..1 through one pass;
    - passes start at `since` = 0, 15, 30 …;
    - None between passes and for `since < 0`.
  - `length_for(rect: QtCore.QRectF) -> float`: `LENGTH_PX * min(1.0, rect.width() / 1600.0)`.
  - `wave_point(s: float, rect: QtCore.QRectF) -> QtCore.QPointF`:
    - *s* is the fraction of the wave's length, mapped into *rect*;
    - s < 0 or s > 1 runs on along the end tangents, so the head can come in and the tail can go out.
  - `body(at: float, rect: QtCore.QRectF) -> list[tuple[float, float, float]]`:
    - `N_SEG` tuples `(x, y, angle_degrees)`, head first;
    - with `L = length_for(rect)` expressed as a fraction of the wave's length in *rect*, the head is at wave fraction
      `at * (1 + L)` and the segments are evenly spaced back along the wave over `L`;
    - at `at = 0` the dragon is just coming in at the left, and at `at = 1` its tail is leaving at the right.
  - `paint_dragon(p: QtGui.QPainter, rect: QtCore.QRectF, at: float, t: float) -> QtCore.QRectF`:
    - draws the dragon clipped to *rect* and returns the box it drew in (for the repaint region);
    - the look: an original Chinese dragon in the sheet's flat style, with a red body, a gold belly with scale marks,
      a gold mane, whiskers and horns, small claws and a flame-like tail;
    - the body is drawn as overlapping segments that taper toward the tail;
    - *t* gives a small whisker and mane ripple.

- [ ] **Step 1: Write the failing tests** in `tests/test_ui_dragon.py`:

```python
"""The Chinese New Year dragon: the user's wave, the flight's timing, a body that snakes behind its head."""
import numpy as np
import pytest
from PySide6 import QtCore, QtGui

from postterra_sketchmapper.ui import dragon


def test_flight_timing():
    assert dragon.progress(0.0) == 0.0 and dragon.progress(2.5) == pytest.approx(0.5)
    assert dragon.progress(5.5) is None and dragon.progress(14.9) is None and dragon.progress(-1.0) is None
    assert dragon.progress(15.0) == 0.0 and dragon.progress(17.5) == pytest.approx(0.5)


def test_wave_fills_the_band():
    r = QtCore.QRectF(100, 0, 1600, 160)
    pts = [dragon.wave_point(s, r) for s in np.linspace(0, 1, 50)]
    assert all(r.adjusted(-1, -1, 1, 1).contains(p) for p in pts)
    assert pts[0].x() < 100 + 0.1 * 1600 and pts[-1].x() > 100 + 0.85 * 1600


def test_body_snakes_behind_the_head():
    r = QtCore.QRectF(0, 0, 1600, 160)
    segs = dragon.body(0.5, r)
    assert len(segs) == dragon.N_SEG
    xs = [s[0] for s in segs]
    assert xs == sorted(xs, reverse=True)  # head first, the tail behind it to the left
    gaps = np.hypot(np.diff(xs), np.diff([s[1] for s in segs]))
    assert np.ptp(gaps) < 0.35 * gaps.mean()
    assert gaps.sum() == pytest.approx(dragon.length_for(r), rel=0.15)


def test_dragon_paints_red_and_gold_only_inside_the_band(qapp):
    img = QtGui.QImage(1700, 260, QtGui.QImage.Format_ARGB32_Premultiplied)
    img.fill(0)
    band = QtCore.QRectF(50, 40, 1600, 160)
    p = QtGui.QPainter(img)
    box = dragon.paint_dragon(p, band, 0.5, 1.0)
    p.end()
    px = np.frombuffer(img.convertToFormat(QtGui.QImage.Format_RGBA8888).constBits(), np.uint8)
    px = px.reshape(260, 1700, 4).astype(int)
    drawn = px[..., 3] > 0
    ys, xs = np.nonzero(drawn)
    assert band.contains(QtCore.QPointF(xs.min(), ys.min())) and band.contains(QtCore.QPointF(xs.max(), ys.max()))
    assert box.adjusted(-1, -1, 1, 1).contains(QtCore.QRectF(xs.min(), ys.min(), np.ptp(xs), np.ptp(ys)))
    r, g, b = px[..., 0], px[..., 1], px[..., 2]
    assert ((r > 170) & (g < 80) & (b < 80) & drawn).sum() > 500  # red body
    assert ((r > 190) & (g > 140) & (b < 90) & drawn).sum() > 50  # gold belly and mane
```

- [ ] **Step 2: Run them and watch them fail**

Run: `python -u -X faulthandler -m pytest tests/test_ui_dragon.py -q`
Expected: FAIL (no module `dragon`).

- [ ] **Step 3: Implement `dragon.py`** to the interface above. Sample the wave by arc length (cumulative chord
  length of `WAVE` scaled into the rect), interpolating with `np.interp`.

- [ ] **Step 4: Run the tests**

Run: `python -u -X faulthandler -m pytest tests/test_ui_dragon.py -q`
Expected: PASS.

- [ ] **Step 5: Look at it.** Save three frames (`at` = 0.25, 0.5, 0.75) over a 1600 x 160 light backdrop to the
  scratchpad and open them. It should read as a Chinese dragon snaking along the wave.

- [ ] **Step 6: Commit:** let auto-sync commit, then note the hash.

---

### Task 6: The stage, the ground props, the beads and the moon

**Files:**
- Create: `postterra_sketchmapper/ui/festive_stage.py`.
- Modify: `postterra_sketchmapper/ui/festive.py`, `postterra_sketchmapper/ui/topbar.py`.
- Modify: `postterra_sketchmapper/gui.py`: the `festive.relayout(self)` calls and `MainWindow.resizeEvent` (see
  `retheme` below). Re-read it first; other sessions edit it.
- Test: `tests/test_ui_festive_stage.py` (new) and `tests/test_ui_festive.py` (add).

**Interfaces:**
- Consumes: `festive_art.paint` / `SIZES` / `picture` (Task 4), `dragon.*` (Task 5), and `Theme.decor` / `dragon`
  (Task 3).
- Produces, in `festive_stage`:
  - `HANGING = {"cny": ("lantern", "lantern"), "raya": ("ketupat",), "halloween": ("jack_lantern", "jack_lantern")}`
    (Halloween's hanging jack-o'-lanterns: added at the user's request during Task 9, 12-07).
  - `FLYERS = {"halloween": ("bat", "bat", "bat")}`.
  - `GROUND = {"cny": ("oranges", "red_packet"), "raya": ("pelita", "pelita"), "gawai": ("rice", "tajau"), "halloween": ("jack", "jack"), "christmas": ("tree", "gifts")}`.
  - `BAT_PASS_S = 6.0`, `BAT_EVERY_S = 20.0`.
  - `free_spans(left: int, right: int, blocked: list[tuple[int, int]]) -> list[tuple[int, int]]`: the gaps between
    the merged blocked x-ranges, sorted.
  - `place(widths: list[int], spans: list[tuple[int, int]], gap: int = 24) -> list[int]`:
    - lays the items out in the widest span, each centred at `left + span_width * (i + 1) / (n + 1)`, and returns
      their rounded left edges;
    - while they don't fit (total width plus gaps wider than the span), it drops the last one.
  - `class FestiveStage(QtWidgets.QWidget)`:
    - **`__init__(host, top, rows, view)`:** *top* is the top bar, *rows* the bars under it (the view switch bar and
      the per-view bar), *view* the 3D view. It is a child of *host* with `WA_TransparentForMouseEvents`,
      `WA_NoSystemBackground` and `objectName "FestiveStage"`.
    - **`band() -> QRect`:** in host coordinates, x from the view's left to its right, y from the top bar's top down
      to just above the view (`bottom() == view top − 1`). With the rows hidden (Present), it is the top bar alone.
    - **`set_theme(t)`:** keeps the decor and the dragon switch, then calls `relayout()`.
    - **`relayout()`:** sets its geometry to `band()`, raises itself, and places the hanging items:
      - the controls are every visible leaf widget of *top* and *rows*, except festive overlays (property
        `"festive"`), mapped to the stage;
      - with rows showing, an item's column runs from 14 px above the top bar's bottom to 2 px above the band's
        bottom; without rows it runs from the band's top;
      - an item's column must clear every control;
      - its height is `min(natural, column)`, and it is dropped below 60 % of natural.
    - **`items() -> list[tuple[str, QRect]]`:** the hanging items placed, in stage coordinates.
    - **`flyer_rects(now: float) -> list[QRect]`:** the bats at clock time *now*:
      - they fly only in the widest free span of the rows' strip, never over a control;
      - they cross while `now % BAT_EVERY_S < BAT_PASS_S` (clock time, so the timing needs no start mark);
      - empty otherwise.
    - **`start_dragon(now: float)`:** the next pass starts at *now*.
    - **`dirty_region(now: float | None = None) -> QRegion`:** what moved since the last call (the old rects plus the
      new ones) for the clock's repaint. It never reaches the view.
    - **`paintEvent`:** draws the hanging items, the bats and the dragon (`dragon.paint_dragon` on the stage rect,
      with `progress(now - start)`) at `festive.clock().time()`. When `motion.enabled()` is False it draws at t = 0
      with no flyers and no dragon.
  - `class GroundProps(QtWidgets.QWidget)`:
    - `set_decor(decor: str)` shows `GROUND[decor]` side by side, 22 px tall, at their natural widths with a 4 px gap;
    - the widget is hidden for decors without props;
    - it is click-through and has `objectName "FestiveProps"`.
- Produces, in `festive`:
  - `wants_motion(t) -> bool`: `t.snow or t.lights or bool(t.decor) or t.dragon`. `FestiveClock._wanted` uses it in
    place of `(t.snow or t.lights)`.
  - The clock repaints only what moves. Panel cards and dialogs stay registered for snow only; today dialogs join on
    show, so check that path. A theme with decorations but no snow must not repaint them 20 times a second. The
    Theme studio review left this as a deferred minor; this plan's extra motion makes it matter.
  - `class BeadStrip(QtWidgets.QWidget)`: property `festive = "beads"`, `HEIGHT = 6`, paints `"beads"`. `follow()`
    puts it on the host's bottom edge, above a lights strip when both show.
  - `retheme(win)` also does the following. Every piece is made once per window and re-used, so switching any number
    of times keeps exactly one of each.
    - It makes `win._festive_stage = FestiveStage(win, win.top_bar, (win.view_bar_widget, win.view_bar), win.plotter.interactor)`.
    - It makes `win._festive_props = GroundProps()` and adds it with `win.statusBar().addPermanentWidget(...)`.
    - It shows a `BeadStrip` on the top bar when `decor == "gawai"`.
    - It calls `win.top_bar.set_moon(decor == "raya")`.
    - It shows the stage when the theme has hanging items, flyers or the dragon, and the props when `GROUND` has the
      decor.
    - It registers the stage with region `stage.dirty_region`, and the props with their whole rect when they move.
    - It calls `stage.start_dragon(clock().time())` when the dragon is on and the theme's name changed or the dragon
      was off.
    - It installs **no event filters**. A Python `eventFilter` on child widgets crashed the app at shutdown before
      (Theme studio trap, 12-05). The stage is kept in place instead by:
      - `festive.relayout(win)`, which calls `win._festive_stage.relayout()` when there is a stage. `gui.py` calls it
        at the end of `enter_present`, `leave_present`, `apply_ui_layout` and `choose_layout`, and from a new
        `MainWindow.resizeEvent` that calls `super().resizeEvent(e)` first;
      - `FestiveStage.paintEvent`, which starts a 0-ms single-shot `relayout()` when `band()` no longer equals its
        geometry (it catches bars that change size by themselves).
- Produces, in `topbar.TopBar`:
  - `self.moon`: a QLabel with `objectName "RayaMoon"`, hidden, placed right after `self.star`. Its pixmap is
    `festive_art.picture("moon_star", QSize(30, 22), dpr)`.
  - `set_moon(on: bool)`.

- [ ] **Step 1: Write the failing tests**

In `tests/test_ui_festive_stage.py`:

```python
"""The festive stage over the top band and the props in the status row: never on a control or the 3D view."""
import numpy as np
import pytest
from PySide6 import QtCore, QtWidgets

from postterra_sketchmapper.ui import appearance as ap
from postterra_sketchmapper.ui import festive_stage as fs


def _window(qapp, width, decor_theme="cny"):
    host = QtWidgets.QWidget()
    lay = QtWidgets.QVBoxLayout(host)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(0)

    def bar(height, *names):
        w = QtWidgets.QWidget()
        w.setFixedHeight(height)
        h = QtWidgets.QHBoxLayout(w)
        for n in names:
            h.addStretch(1) if n is None else h.addWidget(QtWidgets.QLabel(n[1:]) if n[0] == "~" else
                                                          QtWidgets.QPushButton(n))
        return w

    top = bar(54, "Menu", "~PostTerra SketchMapper", None, "Design", "Present", "Export")
    row = bar(40, "3D", "Plan + 3D", "3 views", "~Scenes", "+", None, "Fit", "Show")
    row2 = bar(30, "3D view", None, "Fit")
    view = QtWidgets.QWidget()
    for w in (top, row, row2):
        lay.addWidget(w)
    lay.addWidget(view, 1)
    host.resize(width, 700)
    host.show()
    qapp.processEvents()
    stage = fs.FestiveStage(host, top, (row, row2), view)
    stage.set_theme(ap.preset(decor_theme))
    return host, top, (row, row2), view, stage


def _controls(host, bars):
    return [w.geometry().translated(w.parentWidget().mapTo(host, QtCore.QPoint(0, 0)))
            for b in bars for w in b.findChildren(QtWidgets.QWidget) if w.isVisible()]


def test_free_spans_and_place():
    assert fs.free_spans(0, 100, [(10, 20), (15, 30), (60, 70)]) == [(0, 10), (30, 60), (70, 100)]
    assert fs.place([30, 30], [(0, 10), (30, 200)]) == [72, 128]
    assert fs.place([30, 30, 30], [(0, 70)]) == [20]


@pytest.mark.parametrize("width", (900, 1300, 1800))
def test_lanterns_hang_in_free_space(qapp, width):
    host, top, rows, view, stage = _window(qapp, width)
    band = stage.band()
    assert band.bottom() == view.mapTo(host, QtCore.QPoint(0, 0)).y() - 1 and stage.geometry() == band
    assert [k for k, _r in stage.items()] == ["lantern", "lantern"]
    for _k, r in stage.items():
        r = r.translated(stage.pos())
        assert band.contains(r) and not any(r.intersects(c) for c in _controls(host, (top, *rows)))


def test_no_free_space_no_lanterns(qapp):
    host, top, rows, view, stage = _window(qapp, 900)
    rows[0].layout().insertWidget(5, QtWidgets.QLineEdit(), 100)  # the row's middle is a field now
    qapp.processEvents()
    stage.relayout()
    assert stage.items() == []


def test_present_band_is_the_top_bar(qapp):
    host, top, rows, view, stage = _window(qapp, 1300)
    for r in rows:
        r.hide()
    qapp.processEvents()
    stage.relayout()
    assert stage.band().height() == 54
    assert stage.items() and all(stage.band().contains(r.translated(stage.pos())) for _k, r in stage.items())


def test_click_through_and_never_over_the_view(qapp):
    host, top, rows, view, stage = _window(qapp, 1300)
    assert stage.testAttribute(QtCore.Qt.WA_TransparentForMouseEvents)
    stage.start_dragon(0.0)
    view_in_stage = view.geometry().translated(-stage.pos())
    for now in (0.0, 0.5, 2.5, 4.5, 9.0):
        assert not stage.dirty_region(now).intersects(view_in_stage)


def test_bats_stay_in_free_space(qapp):
    host, top, rows, view, stage = _window(qapp, 1300, "halloween")
    stage.relayout()
    seen = 0
    for now in np.linspace(0.0, 20.0, 81):
        for r in stage.flyer_rects(float(now)):
            seen += 1
            r = r.translated(stage.pos())
            assert stage.band().contains(r) and not any(r.intersects(c) for c in _controls(host, (top, *rows)))
    assert seen > 0


def test_ground_props(qapp):
    g = fs.GroundProps()
    for decor in ("cny", "raya", "gawai", "halloween", "christmas"):
        g.set_decor(decor)
        assert not g.isHidden() and g.sizeHint().width() > 20 and g.sizeHint().height() == 22
    g.set_decor("")
    assert g.isHidden()
```

In `tests/test_ui_festive.py` (add):

```python
def test_clock_runs_for_decorations_and_the_dragon(qapp, monkeypatch):
    from dataclasses import replace
    c = festive.clock(); w = QtWidgets.QWidget(); w.show()
    monkeypatch.setattr(c, "_active", lambda: True)
    try:
        c.register(w)
        for pid in ap.FESTIVE_ORDER:
            theme.set_active(ap.preset(pid)); c.sync(); assert c.running(), pid
        theme.set_active(replace(ap.preset("light"), dragon=True)); c.sync(); assert c.running()
        theme.set_active(ap.preset("light")); c.sync(); assert not c.running()
    finally:
        c.unregister(w); theme.set_active(ap.preset("light")); c.sync()


def _fake_window(qapp):
    from postterra_sketchmapper.ui.topbar import TopBar
    win = QtWidgets.QMainWindow()
    win.top_bar = TopBar(QtWidgets.QMenu(), QtGui.QAction("u"), QtGui.QAction("r"), ["One", "Two"])
    holder = QtWidgets.QToolBar(); holder.addWidget(win.top_bar); win.addToolBar(holder)
    central = QtWidgets.QWidget(); lay = QtWidgets.QVBoxLayout(central)
    win.view_bar_widget, win.view_bar = QtWidgets.QWidget(), QtWidgets.QWidget()
    win.view_bar_widget.setFixedHeight(40); win.view_bar.setFixedHeight(30)
    win.plotter = type("P", (), {})(); win.plotter.interactor = QtWidgets.QWidget()
    for w in (win.view_bar_widget, win.view_bar, win.plotter.interactor):
        lay.addWidget(w)
    win.setCentralWidget(central); win.resize(1300, 800); win.show(); qapp.processEvents()
    return win


def test_retheme_makes_one_stage_however_often(qapp):
    from postterra_sketchmapper.ui.festive_stage import FestiveStage, GroundProps
    win = _fake_window(qapp)
    try:
        for pid in (*ap.FESTIVE_ORDER, "light") * 2:
            theme.set_active(ap.preset(pid)); festive.retheme(win)
            assert len(win.findChildren(FestiveStage)) == 1 and len(win.findChildren(GroundProps)) == 1
            assert len(festive.clock().findChildren(QtCore.QTimer)) == 1
            assert win.top_bar.moon.isVisibleTo(win) == (pid == "raya")
            beads = [w for w in win.top_bar.findChildren(QtWidgets.QWidget) if w.property("festive") == "beads"]
            assert any(b.isVisibleTo(win) for b in beads) == (pid == "gawai")
        assert not win._festive_stage.isVisibleTo(win) and not win._festive_props.isVisibleTo(win)
    finally:
        theme.set_active(ap.preset("light")); festive.retheme(win); win.close()
```

- [ ] **Step 2: Run them and watch them fail**

Run: `python -u -X faulthandler -m pytest tests/test_ui_festive_stage.py tests/test_ui_festive.py -q`
Expected: FAIL (no module `festive_stage`, no `set_moon`, and the clock stops for `cny`).

- [ ] **Step 3: Implement** `festive_stage.py`, the `festive.py` changes and `TopBar.moon` / `set_moon` to the
  interfaces above. Update `festive.py`'s module docstring (the five festivals, the stage, the props) and the Theme
  studio tooltip text where it names only Christmas.

- [ ] **Step 4: Run the UI tests**

Run: `python -u -X faulthandler -m pytest tests/test_ui_festive_stage.py tests/test_ui_festive.py tests/test_ui_festive_art.py tests/test_ui_dragon.py -q`
Expected: PASS.

- [ ] **Step 5: Commit:** let auto-sync commit, then note the hash.

---

### Task 7: Khubaib dressed in the window (`gui.py`, `ui/khubaibtools.py`)

**Files:**
- Modify: `postterra_sketchmapper/gui.py` (`render_model`, `_compare_actors`, `apply_ui_theme`).
- Modify: `postterra_sketchmapper/ui/khubaibtools.py` (`_greet`, `bubble_anchor`).
- Modify: `postterra_sketchmapper/selftest_more.py` (CRLF): a new check, added to `CHECKS`.

**Interfaces:**
- Consumes: `khubaib.dressed`, `outfit_or_everyday`, `head_point(model, outfit)`, `greeting(hour, outfit)` and
  `picture(outfit)` (Task 2), and `Theme.outfit` (Task 3).
- Produces:
  - `MainWindow._outfit() -> str`: `kb.outfit_or_everyday(th.active().outfit)`.
  - `render_model` passes the objects of both `prj.model_objects(...)` calls (the main list and each camera-facing
    group's list) through `kb.dressed(objs, prj, self._outfit())` before making actors. `_compare_actors` does the
    same.
  - `apply_ui_theme`, after `festive.retheme(self)`:
    - when `self._outfit()` differs from `getattr(self, "_drawn_outfit", "")`, it calls `self.render_model()` and
      `self.plotter.render()`, then `self._place_bubble()`;
    - `render_model` sets `self._drawn_outfit = self._outfit()`.
  - `KhubaibTools._greet` says `kb.greeting(outfit=self._outfit())`. `bubble_anchor` uses
    `kb.head_point(model, self._outfit())`.
  - `selftest_more.check_khubaib_wears_the_theme(win, files)`, added to `CHECKS` right after
    `check_khubaib_says_hi_in_a_new_design`.

- [ ] **Step 1: Write the failing window check** `check_khubaib_wears_the_theme(win, files)` in `selftest_more.py`:
  1. `win.new_scene()`, then `_g, m = kb.add_figure(win.project, (0.0, 0.0, 0.0), undo=False)`, then
     `win.render_model()`.
  2. Note `undo = len(win.project._undo)`.
  3. For each `pid` in `ap.FESTIVE_ORDER`:
     - `win.apply_ui_theme(ap.preset(pid))`;
     - the view's object for him is dressed:
       `next(o for o in win.model_objs if o.model_id == m.id).image is kb.picture(ap.preset(pid).outfit)`;
     - the design is not:
       `next(o for o in win.project.model_objects() if o.model_id == m.id).image is kb.picture()`;
     - `len(win.project._undo) == undo`;
     - `kb.head_point(m, win._outfit())[2]` is about `kb.full_height(pid) + 0.12`.
  4. Back on Light, the view's object image `is kb.picture()`.
  5. Put the start theme back in a `finally:`.

- [ ] **Step 2: Run it on the hidden desktop and watch it fail**

Write the runner `C:\Users\User\AppData\Local\Temp\claude\s\259595635046\scratchpad\festive_check.py`. It follows
`kbcheck.py`: a log file, a temp `POSTTERRA_HOME`, `MainWindow` shown at 1500 x 950, settled, then the named
`selftest_more` check is called, printing "OK" or the traceback.

Run: `python -I C:\Users\User\AppData\Local\Temp\claude\s\259595635046\scratchpad\hidden_desktop.py festive python C:\Users\User\AppData\Local\Temp\claude\s\259595635046\scratchpad\festive_check.py C:\Users\User\AppData\Local\Temp\claude\s\259595635046\scratchpad\festive.log check_khubaib_wears_the_theme` (in the background), then read the log.
Expected: an AssertionError: his object's image is the everyday picture.

- [ ] **Step 3: Implement the interfaces above** in `gui.py` and `khubaibtools.py`. Re-read `render_model` and
  `apply_ui_theme` right before editing; other sessions change `gui.py`.

- [ ] **Step 4: Run the check again, then the Khubaib tests**

Run: the same hidden-desktop command, then
`python -u -X faulthandler -m pytest tests/test_khubaib.py tests/test_khubaib_outfits.py -q`
Expected: the log ends with "OK"; PASS.

- [ ] **Step 5: Commit:** let auto-sync commit, then note the hash.

---

### Task 8: The picker's Festive themes section and the studio's Extras

**Files:**
- Modify: `postterra_sketchmapper/ui/theme_picker.py` (`ThemePicker.__init__`).
- Modify: `postterra_sketchmapper/ui/theme_studio.py` (`EXTRAS` area, `_extras_page`, `_refill`).
- Test: `tests/test_ui_theme_picker.py` and `tests/test_ui_theme_studio.py` (add).

**Interfaces:**
- Consumes: `ap.everyday_presets()`, `ap.festive_presets()`, `ap.DECORS` and the new Theme fields (Task 3).
- Produces:
  - **The picker's sections, in order:** "Preset themes" (`everyday_presets()`), "Festive themes"
    (`festive_presets()`), "My themes". The studio's list does the same.
  - **The studio's Extras tab**, after the four existing switches:
    - a "Decorations" combo `field_decor` with items (data, text):
      - ("", "None");
      - ("cny", "Chinese New Year: lanterns, oranges");
      - ("raya", "Hari Raya: moon and star, ketupat, pelita");
      - ("gawai", "Gawai: beadwork, rice, tajau");
      - ("halloween", "Halloween: bats, jack-o'-lanterns");
      - ("christmas", "Christmas: tree and gifts").
    - a "Khubaib wears" combo `field_outfit` with items ("", "His PostTerra polo"), ("cny", "Chinese New Year"),
      ("raya", "Hari Raya"), ("gawai", "Gawai"), ("halloween", "Halloween"), ("christmas", "Christmas").
    - a "Dragon" checkbox `field_dragon` labelled "The Chinese New Year dragon", tooltip "Flies along the top band when
      the theme is picked, then every 15 s".
    - Both combos call `set_value(field, combo.itemData(i))`. `_sync` already handles QComboBox and QCheckBox.
    - The Extras hint reads "Any theme can have these. Decorations stand still and the dragon rests when animations are
      off or the app is in the background."

- [ ] **Step 1: Write the failing tests**

In `tests/test_ui_theme_picker.py`:

```python
def test_picker_has_a_festive_section(qapp):
    m = ThemePicker(None, ap.preset("light"))
    heads = [l.text() for l in m.findChildren(QtWidgets.QLabel) if l.text().endswith("themes")]
    assert heads == ["Preset themes", "Festive themes"]
    names = [b.objectName() for b in m.findChildren(QtWidgets.QToolButton) if b.objectName().startswith("swatch:")]
    assert names[-5:] == ["swatch:Chinese New Year", "swatch:Hari Raya", "swatch:Gawai", "swatch:Halloween",
                          "swatch:Christmas"]
```

In `tests/test_ui_theme_studio.py` (it has `_studio(start)` returning `(studio, applied, layouts)`):

```python
def test_extras_choose_decorations_outfit_and_dragon(qapp):
    s, applied, _ = _studio("light")
    decor = s.findChild(QtWidgets.QComboBox, "field_decor")
    outfit = s.findChild(QtWidgets.QComboBox, "field_outfit")
    drag = s.findChild(QtWidgets.QCheckBox, "field_dragon")
    decor.setCurrentIndex(decor.findData("gawai"))
    outfit.setCurrentIndex(outfit.findData("halloween"))
    drag.setChecked(True)
    t = applied[-1]
    assert (t.decor, t.outfit, t.dragon) == ("gawai", "halloween", True) and not t.builtin
    s._switch(ap.preset("cny"))
    assert decor.currentData() == "cny" and outfit.currentData() == "cny" and drag.isChecked()


def test_studio_lists_festive_themes_in_their_own_section(qapp):
    s, _a, _l = _studio("light")
    texts = [s.list.item(i).text() for i in range(s.list.count())]
    f = texts.index("Festive themes")
    assert texts[f + 1:f + 6] == ["Chinese New Year", "Hari Raya", "Gawai", "Halloween", "Christmas"]
    assert texts.index("Preset themes") < f < texts.index("My themes")
```

- [ ] **Step 2: Run them and watch them fail**

Run: `python -u -X faulthandler -m pytest tests/test_ui_theme_picker.py tests/test_ui_theme_studio.py -q`
Expected: the new tests FAIL.

- [ ] **Step 3: Implement the sections and the Extras controls above.**

- [ ] **Step 4: Run the theme UI tests**

Run: `python -u -X faulthandler -m pytest tests/test_ui_theme_picker.py tests/test_ui_theme_studio.py tests/test_ui_appearance.py -q`
Expected: PASS.

- [ ] **Step 5: Commit:** let auto-sync commit, then note the hash.

---

### Task 9: The window check, pictures, README, full suite

**Files:**
- Modify: `postterra_sketchmapper/selftest_more.py` (CRLF): add `check_festive_themes_dress_the_window`, added to
  `CHECKS`.
- Modify: `postterra_sketchmapper/gui.py`: `_selftest_themes` prints "12 presets"; `_selftest_christmas` is unchanged
  and must still pass.
- Create: `tools/festive_shots.py`.
- Modify: `README.md` (CRLF): the Themes bullet and the file list line.

**Interfaces:**
- Consumes: everything above.
- Produces:
  - `check_festive_themes_dress_the_window(win, files)`.
  - `python tools/festive_shots.py OUT_FOLDER`.

- [ ] **Step 1: Write the window check** `check_festive_themes_dress_the_window(win, files)`.

Set-up:
- patch `festive.clock()._active` to `lambda: True` when the app is not `ApplicationActive`, as `_selftest_christmas`
  does;
- add Khubaib to a new scene.

For each `pid` in `ap.FESTIVE_ORDER`:
- `win.apply_ui_theme(ap.preset(pid))`, then settle 0.3 s;
- `festive.clock().running()`;
- the stage is visible when the decor has hanging items, flyers or the dragon. Its geometry is inside
  `[window top, 3D view top)`, and none of its `items()` (mapped to the window) intersects a visible leaf widget of
  `win.top_bar`, `win.view_bar_widget` or `win.view_bar`;
- `win._festive_props` is visible exactly when `GROUND` has the decor, and sits inside `win.statusBar()`;
- `win.top_bar.moon.isVisible() == (pid == "raya")`, and the beads strip shows only for `gawai`;
- for `cny`, `dragon.progress(festive.clock().time() - stage._dragon_t0)` is not None right after the pick;
- count `EndEvent` on `win.plotter.ren_win` over 0.6 s: it must be 0 (as in `_selftest_christmas`).

Then:
- **Mirror:** `win.apply_ui_layout({"mirror": True})` with `cny`, then the overlap assertions again; put the layout
  back.
- **Present:** `win.enter_present()` with `cny`. The stage band equals the top bar's height, and nothing intersects
  the 3D view. Then `win.leave_present()`.
- **Back on Light:** the clock is stopped, and the stage, props, moon and beads are hidden.

- [ ] **Step 2: Run both festive checks on the hidden desktop**

Run (in the background) the Task 7 runner with `check_festive_themes_dress_the_window`, then with
`check_khubaib_wears_the_theme`.
Expected: both logs end with "OK". If one fails, debug it before going on (superpowers:systematic-debugging).

- [ ] **Step 3: Write `tools/festive_shots.py OUT`**

It follows `tools/ui_screens.py`: a temp `POSTTERRA_HOME`, a 1500 x 950 window, a new scene, Khubaib added, and the
camera framed on him.

For each festive preset it saves:
- `<pid>.png`: `win.grab()` after 1 s;
- `<pid>_khubaib.png`: `plotter.screenshot` after framing him.

For `cny` it also saves `cny_dragon_1..3.png`: the stage's band region of `win.grab()` with `stage._dragon_t0` set so
that progress is 0.25, 0.5 and 0.75, repainted before each grab.

It then saves `present_cny.png` in Present.

Run: `python -I C:\Users\User\AppData\Local\Temp\claude\s\259595635046\scratchpad\hidden_desktop.py shots python tools/festive_shots.py C:\Users\User\AppData\Local\Temp\claude\s\259595635046\scratchpad\festive_shots` (in the background).
Expected: 14 PNGs (5 themes x 2, 3 dragon frames, 1 Present).

- [ ] **Step 4: Look at every picture** with the Read tool. Fix anything that looks wrong and re-shoot. Check that:
  - decorations sit in free space only;
  - no black boxes appear behind the stage;
  - text is readable on every festive panel;
  - Khubaib wears the right outfit with his feet on the ground;
  - the dragon follows the wave in front of the tab buttons and stays out of the 3D view.

- [ ] **Step 5: Update README.md** (CRLF):
  - **Themes bullet:** the **Festive themes** (Chinese New Year with the flying dragon, Hari Raya, Gawai, Halloween,
    Christmas): their decorations and Khubaib's outfits. Pictures show what is on screen; saved designs and 3D files
    keep his polo. Animations off makes the decorations still.
  - **"Khubaib says hi" section:** a line on `figures/khubaib_<outfit>.png` and `khubaib_outfits.json` (a sharper copy
    of the same drawing drops in; a different drawing needs its height changed).
  - **File list line:** add `ui/festive_art.py`, `ui/dragon.py`, `ui/festive_stage.py` and `tools/festive_assets.py`.

- [ ] **Step 6: Run the full suite and the app's self-test**

Run (in the background, one at a time):
- `python -u -X faulthandler -m pytest tests -q > C:\Users\User\AppData\Local\Temp\claude\s\259595635046\scratchpad\festive_full.txt 2>&1`;
- then on the hidden desktop: `python -m postterra_sketchmapper.gui --selftest C:\Users\User\AppData\Local\Temp\claude\s\259595635046\scratchpad\festive_selftest.png`.

Expected: the suite passes, apart from any failure that was already there before this plan (name each in the report).
The self-test prints "themes: 12 presets applied, picker OK", "christmas: … OK", and the more-checks line, with the
two new checks among them.

- [ ] **Step 7: Commit:** let auto-sync commit, then note the hash. Send the user the pictures (SendUserFile): every
  festive theme, Khubaib close-ups, and the three dragon frames.
