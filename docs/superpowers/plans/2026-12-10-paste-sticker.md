# Paste a Picture as a Sticker Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Copy a picture anywhere, paste it on PostTerra's Stickers page, and it becomes a sticker ready to place.

**Architecture:** `ui/paste_image.py` turns a `QMimeData` into a picture (or a sentence saying why not). A `PasteBox`
in `ui/library_panel.py` reads the clipboard and re-emits the picture; `gui.MainWindow` saves it with
`add_library_image` (the Upload image path) and adds a Ctrl+V action that works while the Stickers page shows.

**Tech Stack:** PySide6 (QMimeData, QClipboard, QAction), Pillow, numpy, pytest (offscreen Qt).

**Spec:** docs/superpowers/specs/2026-12-10-paste-sticker-design.md

## Global Constraints

- No downloading: a link gives `LINK_HINT`, never a fetch.
- Tests never touch the real clipboard: the window reads it through `MainWindow._clipboard_mime()`, which tests replace.
- Messages (exact): `LINK_HINT` = "That's a link, not a picture: right-click the picture and choose Copy image, then paste here."; `NOTHING_HINT` = "There's no picture to copy from: copy one first (right-click a picture › Copy image, or Win+Shift+S)."; a non-picture file: f"{name} isn't a picture (PNG, JPG, GIF, WebP…)."
- Pasted pictures are named "Pasted picture"; a copied file keeps its stem.
- Work in the worktree; the main folder auto-syncs.

## Review Focus

1. A browser copy that holds both a picture and its link (Chrome, Firefox): the picture wins, never the link hint.
2. PNG data that won't decode while a bitmap is there: falls back to the bitmap.
3. Ctrl+V typed in the sticker search box or the command line: pastes text there, not a sticker.
4. Ctrl+V on another step (Buildings, Export): does nothing.
5. A 1×1 or empty picture on the clipboard: treated as no picture.

---

### Task 1: Read a picture from copied data

**Files:**
- Create: `postterra_sketchmapper/ui/paste_image.py`
- Test: `tests/test_paste_image.py`

**Interfaces:**
- Produces: `PastedPicture` (dataclass: `image: np.ndarray` RGBA uint8, `name: str`, `source: str` in "png" | "bitmap" | "file"); `picture_from(mime: QtCore.QMimeData) -> PastedPicture | str`; `LINK_HINT`, `NOTHING_HINT`; `PICTURE_EXTS` (the same set as gui's `IMAGE_EXTS`; defined here because ui modules don't import gui).

- [ ] **Step 1: Write the failing tests**

```python
def test_png_data_keeps_its_see_through_parts(qapp)      # image/png of a 4x3 RGBA with alpha 0 in one pixel -> source "png", alpha kept, name "Pasted picture"
def test_a_bitmap_alone_becomes_a_picture(qapp)           # setImageData(QImage 5x2 red) -> source "bitmap", shape (2, 5, 4), red
def test_the_picture_wins_over_its_link(qapp)             # image + setUrls([https://…/a.png]) + text -> PastedPicture
def test_png_that_wont_read_falls_back_to_the_bitmap(qapp)  # image/png b"junk" + image -> source "bitmap"
def test_a_copied_picture_file_keeps_its_name(qapp, tmp_path)  # urls [file:///…/logo.png] -> name "logo", source "file"
def test_a_copied_file_that_is_not_a_picture_says_so(qapp, tmp_path)  # notes.pdf -> "notes.pdf isn't a picture (PNG, JPG, GIF, WebP…)."
def test_a_link_says_how_to_copy_the_picture(qapp)        # text "https://x.test/a.jpg" -> LINK_HINT; urls [https://…] -> LINK_HINT
def test_nothing_or_plain_text_says_copy_one_first(qapp)  # empty mime, text "hello", 0x0 image -> NOTHING_HINT
```

- [ ] **Step 2: Run** `python -m pytest -q -p no:cacheprovider tests/test_paste_image.py` — Expected: ERROR, no module `paste_image`.
- [ ] **Step 3: Implement `picture_from`**: order PNG data (Pillow) → bitmap (`QImage.convertToFormat(Format_RGBA8888)` to numpy) → local file URLs (`texturing.load_image`) → http(s) URL or text → `LINK_HINT` → `NOTHING_HINT`. Images under 2×2 count as none.
- [ ] **Step 4: Run** the same command — Expected: 8 passed.
- [ ] **Step 5: Commit** `git commit -m "Paste: read a copied picture (PNG, bitmap or file); a link or nothing says how to copy one"`

### Task 2: The paste box and Ctrl+V on the Stickers page

**Files:**
- Modify: `postterra_sketchmapper/ui/library_panel.py` (a `PasteBox` under Upload image / Add text)
- Modify: `postterra_sketchmapper/gui.py` (wiring at the LibraryPanel connections ~line 1731; the Ctrl+V action; `_clipboard_mime`; the Quick guide line)
- Test: `tests/test_paste_image.py`

**Interfaces:**
- Consumes: `picture_from`, `PastedPicture`.
- Produces: `PasteBox(QFrame)` with `paste_from(mime) -> bool`, signal `pasted(object)`, label `message` (a QLabel showing the hint for 6 s); `LibraryPanel.paste_box`, signal `LibraryPanel.pasted(object)`; `MainWindow.paste_sticker() -> bool`, `MainWindow._clipboard_mime() -> QMimeData`, `MainWindow.paste_sticker_act` (QAction, `QKeySequence.Paste`, enabled only while `tabs.currentIndex() == 2`).

- [ ] **Step 1: Write the failing tests**

```python
def test_the_box_pastes_a_picture_and_says_why_when_it_cant(qapp, tmp_path)  # LibraryPanel on a tmp StickerLibrary: paste_from(bitmap mime) -> pasted emitted once; paste_from(link mime) -> False, box.message text == LINK_HINT
def test_ctrl_v_on_the_stickers_page_makes_a_sticker_ready_to_place(win)    # win._clipboard_mime = lambda: bitmap mime; go_to_step(2); paste_sticker_act.trigger() -> library_panel.current().name == "Pasted picture", click_mode == "place"
def test_ctrl_v_does_nothing_on_other_steps(win)                            # go_to_step(1) -> not paste_sticker_act.isEnabled(); go_to_step(2) -> enabled
def test_ctrl_v_in_the_sticker_search_box_pastes_text_there(win)            # focus the search QLineEdit, send a ShortcutOverride Ctrl+V event -> accepted by the line edit (the action does not fire)
```

- [ ] **Step 2: Run** `python -m pytest -q -p no:cacheprovider tests/test_paste_image.py` — Expected: the 4 new tests FAIL (no `paste_box` / `paste_sticker_act`).
- [ ] **Step 3: Implement** the box (dashed like Upload image; focusable; ShortcutOverride + keyPress for `QKeySequence.Paste`; context menu "Paste"; a "Paste" button; drops nothing), the panel signal, and in gui: connect `library_panel.pasted` to `add_library_image(pic.name, pic.image)`, the action, `tabs.currentChanged` toggling it, and the Quick guide line "Upload image / Add text / paste a copied picture (Ctrl+V) add your own".
- [ ] **Step 4: Run** the same command — Expected: 12 passed. Then `python -m pytest -q -p no:cacheprovider tests/test_ui_library_panel.py tests/test_library.py` (whatever library tests exist) — Expected: pass.
- [ ] **Step 5: Commit** `git commit -m "Stickers: paste a copied picture into the paste box or press Ctrl+V; it is ready to place"`

### Task 3: Verify and push

- [ ] Full suite (two passes: `--ignore=tests/test_ui_cut.py`, then `tests/test_ui_cut.py`), and the self-test; compare any red against origin/main before blaming this change.
- [ ] `git fetch`; rebase onto origin/main; `git cherry -v origin/main` to skip what's already up; push the tested sha to `origin` and `mine` with `<sha>:refs/heads/main`.

### Task 4: Preview and size after a paste

**Files:**
- Modify: `postterra_sketchmapper/ui/library_panel.py` (PasteBox: the preview part)
- Modify: `postterra_sketchmapper/gui.py` (`_add_pasted_picture`, `_library_picked`, `_placed_changed`, the size wiring)
- Test: `tests/test_paste_image.py`

**Interfaces:**
- Produces (library_panel.py): `slider_width(pos: int) -> float`, `slider_pos(width: float) -> int` (0..`SLIDER_STEPS`=1000 ↔ 0.1..50 m, log); `PasteBox.show_preview(image: np.ndarray, name: str)`, `close_preview()`, `in_preview() -> bool`, `set_size(width: float, height: float)` (no signal), signal `sizeChanged(float)` (width, m); widgets `preview`, `pic_name`, `size_slider`, `size_box` (0.05–500 m), `size_text`, `close_btn`.
- Produces (gui.py): `MainWindow._sync_paste_preview()`; `_pasted_path`, `_pasted_name`.

- [ ] **Step 1: Write the failing tests**

```python
def test_the_size_slider_runs_from_ten_centimetres_to_fifty_metres()   # slider_width(0) == 0.1, slider_width(1000) == 50, slider_pos(4.0) round-trips within 1 %
def test_the_box_preview_shows_the_picture_and_its_size(panel)         # show_preview(8x4, "Logo") -> in_preview, pic_name "Logo", preview pixmap; set_size(4, 2) -> size_box 4.0, size_text "4.00 × 2.00 m", no sizeChanged
def test_moving_the_size_slider_or_box_asks_for_that_width(panel)     # size_box.setValue(1.5) -> sizeChanged 1.5; slider to 1000 -> 50.0
def test_the_cross_closes_the_preview(panel)                           # close_btn.click() -> not in_preview
def test_a_paste_shows_its_preview_at_the_size_the_next_click_uses(win)  # paste 8x4 -> in_preview, "Pasted picture", "4.00 × 2.00 m"; size_box 1.0 -> s_w 1.0, s_h 0.5
def test_the_size_set_in_the_preview_is_the_size_on_the_wall(win)     # paste, size 1.0, _place_sticker -> width 1.0; then size 2.0 resizes it (after _apply_sticker_edits)
def test_picking_another_tile_closes_the_preview(win)
def test_selecting_a_sticker_of_another_picture_closes_the_preview(win)
```

- [ ] **Step 2: Run** `python -m pytest -q -p no:cacheprovider tests/test_paste_image.py` — Expected: the 8 new tests FAIL/ERROR (no `show_preview`, `slider_width`).
- [ ] **Step 3: Implement** the preview part (hidden until a paste) under the prompt row; gui wiring as in the spec.
- [ ] **Step 4: Run** the same command — Expected: all pass; then the sticker/shortcut-related tests.
- [ ] **Step 5: Commit** `git commit -m "Paste box: a preview of the pasted picture with its size on the wall (slider + metres)"`
