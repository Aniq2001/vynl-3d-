# Preset Community Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Users browse, download and place community presets (designs, editable buildings/models, materials, themes) and share their own; nothing is public until Anthony or Aniq approves it; ambientCG materials come into the Paint Bucket.

**Architecture:** A Qt-free preset format with all safety checks (`presets.py`, also copied to the review jobs), app-side make/place code (`preset_use.py`) built on the project's own definition writer (pulled out of `Project.save`/`open` into `projectzip.py`), an online client (`community.py`) over the app's `NetworkFetcher`, UI pieces (Community tab, Share window, Theme studio section, ambientCG list), and the online service (a Cloudflare Worker relay + GitHub Actions jobs) kept in `community_service/` for the user to deploy.

**Tech Stack:** Python 3.13, PySide6, PyVista, NumPy, Pillow, shapely; JavaScript (Cloudflare Worker, tested with `node --test`, Node 24 is installed); GitHub Actions (Python).

**Spec:** `docs/superpowers/specs/2026-12-07-preset-community-design.md` (approved 12-07). Read it first; this plan argues from it.

## Global Constraints

- Repo: `C:\Users\User\Documents\Vynl 3D`; package `postterra_sketchmapper`. An auto-sync job commits every ~5 minutes: **do not commit by hand**; each edit must leave the app working on its own. Other sessions edit the same files: re-read a file right before editing it.
- CRLF files (`gui.py`, `project.py`, `ui/components.py`, `ui/facetools.py`, `ui/sketchtools.py`, `selftest_more.py`, `README.md`; check any other with `file <path>` first): edit with a Python read/replace/write that keeps `\r\n`. Never `sed -i`. Bash heredocs collapse `\\`: write code with backslashes through the Edit/Write tools.
- Tests: `QT_QPA_PLATFORM=offscreen python -m pytest -q <files>` from the repo root. **No network in tests** (fake fetchers). Clicks in a real window only on the hidden desktop (`scratchpad/hidden_desktop.py`, launched through `bash.exe`); never pop windows on the user's screen. One heavy job at a time.
- Limits (spec §5, §7, §8): preset ≤ **8 MB** packed, ≤ **64 MB** unpacked; pictures ≤ **2048 x 2048**; ≤ **200,000** triangles and ≤ **200** buildings per preset; thumbnail **256 x 256**; name ≤ **60**, description ≤ **1000**, author ≤ **40** characters, ≤ **10** tags; relay: **5** sends an hour and **20** a day per sender; pending files expire after **60 days**; `index.json` refreshed at most once an **hour**.
- Entries per zip: the spec's 32 is too few for an editable building (one `.npz` per distinct model geometry plus textures); use **256** (`MAX_ENTRIES`), the 64 MB unpacked limit stays the real guard. Tell the user this was changed.
- Data only: no preset content is executed, imported or unpickled; `np.load(..., allow_pickle=False)` everywhere preset data is read.
- Licence `"CC0-1.0"`; the Share window's tick box reads exactly: "This is my own work and I share it under CC0".
- No personal data: the author is a typed name; the relay keeps only a salted hash of the IP for rate limits. No token or secret in the app or in any committed file.
- Repos: intake (private) `Anthony03s/sketchmapper-community-intake`, public `Anthony03s/sketchmapper-community`; the app downloads from `https://raw.githubusercontent.com/Anthony03s/sketchmapper-community/main/`.
- Every mesh stays closed and faces outwards; a building's existing colours and textures stay.

## Review Focus

1. Placing the same downloaded preset twice, or one whose name matches a component the user already has: the second copy reuses the first preset's definition (matched by attribute `preset` = id); a different component of the same name gets a unique name, never overwritten. (Task 3 test `test_same_preset_twice_shares_one_definition`.)
2. Sharing something too big or odd (a 500k-triangle imported scan mesh, a design far from the origin in georeferenced coordinates): a plain refusal naming the limit; positions are in the component's own axes so huge coordinates don't matter. (Task 3 tests `test_too_many_triangles_is_refused_by_name`, `test_far_away_building_packs_near_origin`.)
3. The network failing mid-download or the relay refusing (rate limit, down): no half-written cache file (write to `*.part`, then rename); the relay's message is shown; trying again works. (Task 4 tests `test_failed_download_leaves_no_cache_file`, `test_relay_refusal_message_reaches_caller`.)
4. A preset from a newer app (unknown design key, newer `format`, part names that changed): the tile says "Needs a newer SketchMapper" instead of failing; a missing part name is skipped with a note. (Task 2 `test_newer_format_is_refused_with_newer_message`, Task 3 `test_unknown_part_name_is_skipped_with_note`.)
5. Shift+click painting a plain design copy must not repaint the user's own copies through a preset, and placing a design preset must not repaint the user's existing copies of the same design. (Task 3 `test_design_preset_leaves_existing_copies_alone`.)

---

### Task 1: Pull the definition writer/reader out of `Project.save` / `Project.open`

**Files:**
- Create: `postterra_sketchmapper/projectzip.py`
- Modify: `postterra_sketchmapper/project.py` (`save` ~2078-2181, `open` ~2183-2276, `_models_from` ~2278) — CRLF
- Test: `tests/test_projectzip.py`

**Interfaces:**
- Produces:
  - `class ZipWriter(z: zipfile.ZipFile, prefix: str = "")` with `texture(t: SurfaceTexture) -> dict`, `sticker(st: Sticker) -> dict`, `model(m: ModelObject) -> dict`, `definition(d: ComponentDef) -> dict`. File names exactly as today (`images/texture_N.png`, `images/sticker_N.png`, `models/model_<id>.npz`, `models/model_<id>_part<i>.png`, via `_free_name`), with *prefix* in front (presets use `"content/"`).
  - `class ZipReader(z: zipfile.ZipFile)` with `texture(row) -> SurfaceTexture`, `sticker(row) -> Sticker`, `models(rows) -> list[ModelObject]`, `definition(row) -> ComponentDef` (signature via `content_signature`). `np.load(..., allow_pickle=False)`.

- [ ] **Step 1: Record today's output** — before touching `project.py`, write `tests/projectzip_fixture.py` with `make_fixture() -> Project` (a design door component, a component holding a building with a cut opening, a sticker, a per-building texture, a painted model) and run a one-off script that saves it and writes `tests/data/projectzip_expected.json` = `{"names": sorted zip names, "project": project.json as parsed JSON}`.
- [ ] **Step 2: Write the failing tests** — `test_definition_round_trip_through_zip` (the fixture's definitions → `ZipWriter.definition` → `ZipReader.definition` give equal `signature`, equal part images (`np.array_equal`), equal building solid volumes); `test_project_file_unchanged_by_refactor` (saving the fixture now gives exactly the recorded names and `project.json`).
- [ ] **Step 3: Run** `QT_QPA_PLATFORM=offscreen python -m pytest -q tests/test_projectzip.py` → FAIL (no module).
- [ ] **Step 4: Implement** `projectzip.py` by moving the closures `tex_entry`, `sticker_row`, `model_row` and the definition rows of `save`, and `tex_from`, `sticker_from`, `_models_from` and the definition rows of `open`, into the two classes; `save`/`open` call them. No behaviour change.
- [ ] **Step 5: Run** the new tests and `tests/test_project*.py tests/test_groups*.py tests/test_design*.py` → PASS.

### Task 2: The preset format and its checks (`presets.py`, Qt-free)

**Files:**
- Create: `postterra_sketchmapper/presets.py` (imports only stdlib, numpy, PIL — it is copied as-is to the review jobs)
- Test: `tests/test_presets.py`

**Interfaces:**
- Produces:
  - Constants `SUFFIX = ".ptpreset"`, `FORMAT = 1`, `KINDS = ("design", "component", "material", "theme")`, `EXTRA_CATEGORIES = ("Models", "Materials", "Themes")`, `LICENCE = "CC0-1.0"`, and the Global Constraints limits as `MAX_PACKED`, `MAX_UNPACKED`, `MAX_ENTRIES`, `MAX_PICTURE`, `MAX_TRIANGLES`, `MAX_BUILDINGS`, `THUMB`, `MAX_NAME`, `MAX_DESCRIPTION`, `MAX_AUTHOR`, `MAX_TAGS`.
  - `class PresetError(ValueError)` with attribute `newer: bool` (True when the file needs a newer app).
  - `@dataclass Preset(meta: dict, files: dict[str, bytes])` with `kind`, `name` properties.
  - `read_preset(data: bytes, catalogue: dict, unknown_key: str = "error") -> tuple[Preset, list[str]]` → (preset, warnings); `unknown_key="warn"` turns an unknown design key into a warning (jobs), `"error"` raises `PresetError(newer=True)` (app).
  - `write_preset(meta: dict, files: dict[str, bytes], catalogue: dict) -> bytes` (zips, then `read_preset` on its own output).
  - Catalogue shape: `{"designs": {key: {"category": str, "params": {name: [lo, hi]}, "parts": [part names at default sizes]}}, "categories": [...], "theme_fields": {field: "colour"|"number:lo:hi"|"text"|"choice:a|b|c"|"bool"}}`.
- `preset.json` follows spec §5 with one change: a design preset's changed parts carry their mesh, not a tile: `"parts": {"<part name>": {"mesh": "content/parts/<n>.npz", "texture": "textures/<n>.png"} | {"colour": [r, g, b]}}` — the tile a part was painted at can't be read back from its uv, and the mesh makes it exact.

- [ ] **Step 1: Write the failing tests**, one per rule, each asserting `PresetError` and a message naming the rule: `test_rejects_path_outside` (`../x`, `/abs`, `C:x`), `test_rejects_unknown_member` (`run.py`), `test_rejects_zip_bomb` (one entry declaring > `MAX_UNPACKED`), `test_rejects_big_picture` (2049 x 10 PNG), `test_rejects_pickled_npz` (an object array saved with `allow_pickle=True`), `test_rejects_faces_out_of_range`, `test_rejects_too_many_triangles` (200,001), `test_rejects_long_name` (61 chars), `test_rejects_out_of_range_value` (door width 9 m against a catalogue range [0.6, 3.0]), `test_rejects_theme_unknown_field`, `test_newer_format_is_refused_with_newer_message` (`format: 2` → `err.newer` and "Needs a newer SketchMapper"), `test_unknown_key_warns_for_jobs_and_errors_for_app`; plus `test_round_trip_each_kind` (write → read gives equal meta and files for design, component, material, theme).
- [ ] **Step 2: Run** `QT_QPA_PLATFORM=offscreen python -m pytest -q tests/test_presets.py` → FAIL.
- [ ] **Step 3: Implement** the module: check sizes from the zip directory *before* reading members; allowed names `preset.json`, `thumb.png`, `textures/<n>.(png|jpg)`, `content/content.json`, `content/models/*.npz|png`, `content/parts/*.npz`, `content/images/*.png`, `theme.pttheme`; pictures decoded with PIL after checking the header size; `.npz` arrays checked by name/dtype/shape (`v*` float n x 3, `f*` int m x 3 within range, `uv*` float n x 2); `content.json` file references must exist and stay under `content/` or `textures/`; definitions must not refer to themselves (depth ≤ 16).
- [ ] **Step 4: Run** → PASS.

### Task 3: Making and placing presets (`preset_use.py`)

**Files:**
- Create: `postterra_sketchmapper/preset_use.py`
- Modify: `postterra_sketchmapper/groups.py` (`_pack` → shared helper + new `pack_selection`), `postterra_sketchmapper/designs.py` (`variant` through `_find_definition`, `_add_component`, `add_copy`, `place_model`, `place_in_wall`, `place_on_wall`), `postterra_sketchmapper/design_materials.py` (`copies_of` skips models whose definition has a different `preset` attribute)
- Test: `tests/test_preset_use.py`

**Interfaces:**
- Consumes: Task 1 `ZipWriter`/`ZipReader` (prefix `"content/"`), Task 2 `write_preset`/`read_preset`/`Preset`/`PresetError`.
- Produces:
  - `GroupOps.pack_selection(bids, mids) -> tuple[dict, np.ndarray]`: content in own axes (origin = `default_axes(bids, mids)`), plus those axes; never changes the project.
  - `designs.DesignVariant(preset_id: str, parts: dict[int, MeshPart])` (frozen dataclass) and a `variant: DesignVariant | None = None` keyword on the placement functions above; `_find_definition` matches attribute `"preset"` (absent = no preset); `_add_component` applies `parts` after `textured()` and stores attribute `"preset"`.
  - `catalogue() -> dict` (from `designs.DESIGNS`, part names from `designs.build(key)`, theme fields from `ui.appearance.Theme` field types — import appearance lazily).
  - `share_kind(prj, bids, mids) -> str`: `"design"` for exactly one copy of a design component whose models match a fresh `ds.build(key, values)` (same part count, names, per-part boxes within 1e-6 via `dm._part_boxes`) and which has no buildings, stickers or groups; else `"component"`.
  - `make_preset(prj, bids, mids, info: dict, thumb_png: bytes) -> bytes` (*info*: name, category, description, tags, author); `make_material_preset(name, image, tile, info, thumb_png) -> bytes`; `make_theme_preset(theme, info, thumb_png) -> bytes`.
  - `add_definitions(prj, preset: Preset) -> str`: reads `content/` definitions, reuses an existing definition with the same `preset` attribute, else adds them with `unique_definition_name` (renaming refs inside the set consistently); returns the top definition's name.
  - `changed_parts(model, fresh_parts) -> dict[int, MeshPart]`: part *i* counts as changed when its colour differs from the fresh part's, or one has a picture and the other not, or `dm.made_here()` differs for the two pictures (a copied or community picture is never "made here"). Only changed parts go into the preset.
  - `design_variant(preset: Preset) -> tuple[str, dict, bool, DesignVariant, list[str]]`: (key, values, textured, variant, notes); a part name not in the fresh build is skipped and named in *notes*.
  - `material_of(preset) -> tuple[str, np.ndarray, tuple[float, float]]`; `theme_of(preset) -> Theme` (through `appearance.import_theme` on a temp file).
  - `PresetError` messages for size limits name the limit and the count ("too big to share: 512,340 triangles (limit 200,000)").

- [ ] **Step 1: Write the failing tests:**
  - `test_design_door_round_trip`: place `door_panel` (0.9 x 2.1) in a wall, paint its timber with an image, `make_preset` → kind `"design"`; in a new project place it with `place_in_wall(..., variant=...)`: the wall has the recess (volume drops by w x h x depth), the timber part's image equals the painted one, one undo step removes both.
  - `test_design_preset_leaves_existing_copies_alone`: the target project already has a plain `door_panel` of the same size; after placing the preset its parts are unchanged, and the two copies have different definitions.
  - `test_same_preset_twice_shares_one_definition`; `test_name_clash_gets_unique_name` (user component "Kiosk" already there → preset's "Kiosk" becomes "Kiosk #2").
  - `test_ready_building_stays_editable`: place `shophouse`, push/pull one wall face 0.5 m, paint a door, share (kind `"component"`), place in a new project: `place_component` gives the building; `Solid.is_closed()`; a `push_pull` on a wall face of the placed (opened) component changes its volume; `designs.openings_on` finds the same count; the building texture names match; `explode` gives plain buildings.
  - `test_far_away_building_packs_near_origin` (a building at x = 500,000 m packs with |coords| < 100).
  - `test_too_many_triangles_is_refused_by_name`; `test_unknown_part_name_is_skipped_with_note`; `test_material_and_theme_round_trip`.
  - `test_shift_paint_plain_copy_skips_preset_copies`: a plain `door_panel` and a placed door preset of the same size; `dm.paint_part(..., every_copy=True)` on the plain one changes only plain copies.
  - `test_meta_carries_app_version` (`meta["app_version"] == osm.APP_VERSION`, `meta["licence"] == "CC0-1.0"`).
- [ ] **Step 2: Run** `QT_QPA_PLATFORM=offscreen python -m pytest -q tests/test_preset_use.py` → FAIL.
- [ ] **Step 3: Implement** the interfaces above. `make_preset` for components packs the selection with `pack_selection`, collects every definition referenced by `"ref"` records (recursively), and writes them with `ZipWriter(z, "content/")` into `content/content.json` as `{"top": name, "definitions": [...]}`; the selection's own content becomes a new definition named after `info["name"]` with glue from the selection (a single component copy: its definition's glue and cut_opening; else `"none"`).
- [ ] **Step 4: Run** the new tests plus `tests/test_designs.py tests/test_design_materials.py tests/test_groups*.py` → PASS.

### Task 4: The online client (`community.py`) and `NetworkFetcher.post`

**Files:**
- Create: `postterra_sketchmapper/community.py`
- Modify: `postterra_sketchmapper/ui/mappicker.py` (`NetworkFetcher.post`)
- Test: `tests/test_community.py`

**Interfaces:**
- Consumes: Task 2, Task 3 `catalogue()`.
- Produces:
  - `RAW_BASE = "https://raw.githubusercontent.com/Anthony03s/sketchmapper-community/main/"`; settings key `"community/relay_url"` (default `""` = sharing not set up) and `"community/author"`.
  - `NetworkFetcher.post(url: str, body: bytes, content_type: str, done: Callable[[bytes | None, int, bool], None])` → (body, HTTP status, offline).
  - `@dataclass Entry(id, kind, name, category, author, tags, description, thumb, file, size, sha256, created)`; `index.json` = `{"format": 1, "updated": iso, "presets": [Entry as dict, paths relative to RAW_BASE]}`.
  - `class Community(fetcher, folder: Path, relay_url: str = "", now=time.time)`:
    - `entries() -> list[Entry]` (cached index);
    - `refresh(done: Callable[[list[Entry], str], None], force: bool = False)`, status `"online" | "cached" | "offline"`; refetches only after an hour unless *force*; after a successful fetch deletes cached presets and thumbnails whose id is no longer listed (takedown);
    - `thumb(entry, done: Callable[[bytes | None], None])`;
    - `download(entry, done: Callable[[Preset | None, str], None])`: cached file or fetch; sha256 must match; writes `presets/<id>.ptpreset.part` then renames; status `"ok" | "newer" | "bad" | "offline"`;
    - `submit(data: bytes, meta: dict, thumb_png: bytes, done: Callable[[str | None, str], None])`: multipart POST to `relay_url + "/submit"` (fields `preset`, `meta`, `thumb`), done(id, message); remembers `{id, name, date}` in `shared.json`;
    - `my_shared() -> list[dict]` with `"approved": bool` from the index;
    - `downloaded(entry) -> bool`, `remove_download(entry) -> None` (the tile's ⋯ › Remove download).
  - `python -m postterra_sketchmapper.community --export-checks <dir>`: writes `<dir>/tools/presets.py` (a byte copy of `presets.py`) and `<dir>/catalogue/designs.json` (`catalogue()`).
- [ ] **Step 1: Write the failing tests** with a `FakeFetcher` (dict url → bytes or None; records POSTs): `test_refresh_caches_index_for_an_hour`, `test_offline_uses_cache_and_says_offline`, `test_takedown_deletes_cached_preset`, `test_download_checks_sha256` (wrong hash → `"bad"`, nothing cached), `test_failed_download_leaves_no_cache_file`, `test_newer_preset_reports_newer`, `test_submit_posts_three_fields_and_remembers`, `test_relay_refusal_message_reaches_caller` (status 429, body `{"error": "Too many shares this hour"}` → done(None, that text)), `test_sharing_not_set_up_without_relay_url`, `test_export_checks_writes_presets_and_catalogue`.
- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS.

### Task 5: The online service (relay, review jobs, setup steps)

**Files:**
- Create: `community_service/relay/src/index.js`, `community_service/relay/wrangler.toml`, `community_service/relay/test/relay.test.js`, `community_service/intake/tools/community_jobs.py`, `community_service/intake/.github/workflows/check.yml`, `publish.yml`, `takedown.yml`, `community_service/public/README.md`, `community_service/SETUP.md`
- Test: `tests/test_community_jobs.py`, `node --test community_service/relay/test/`

**Interfaces:**
- Consumes: Task 2 `read_preset` (the jobs import the exported `tools/presets.py`), Task 4 multipart field names.
- Produces:
  - Relay (`export default { fetch(request, env) }`, plus `export async function handle(request, env, gh = fetch)` for tests). Env: KV `PENDING`, vars `INTAKE_REPO`, `SALT`, secrets `GITHUB_TOKEN`, `JOBS_SECRET`. `POST /submit` → 200 `{"id"}` | 400/413/429 `{"error": "<plain sentence>"}`; checks: preset ≤ 8 MB and starts with `PK\x03\x04`, meta JSON with name/author/kind/category in limits, thumb ≤ 300 KB PNG; rate keys `rate:<sha256(SALT+ip)>:<yyyymmddhh>` (≤ 5) and `:<yyyymmdd>` (≤ 20); id = slug(name, 30) + "-" + 6 hex; `PENDING.put("pending:<id>", bytes, {expirationTtl: 60*86400})`; GitHub: branch `submit/<id>` from `main`, files `submissions/<id>.json` (meta + `"file": "<relay>/pending/<id>"`) and `submissions/<id>.png`, pull request titled `Preset: <name> by <author>`. `GET /pending/<id>` and `DELETE /pending/<id>` need header `X-Jobs-Secret` = `JOBS_SECRET` (else 403).
  - `community_jobs.py` functions (and a CLI `check | publish | takedown`): `check(submission_json: Path, fetch_file) -> tuple[bool, str]` (markdown comment), `publish(submission_json, fetch_file, public_dir: Path) -> str` (id; writes `presets/<id>/<id>.ptpreset` + `thumb.png`, rebuilds `index.json`), `takedown(public_dir, preset_id)`, `rebuild_index(public_dir)`.
- [ ] **Step 1: Write the failing tests:** JS — `submit stores and opens a pull request`, `rejects 9 MB`, `rejects non-zip`, `sixth send in an hour gets 429`, `pending needs the secret`; Python — `test_check_passes_good_and_fails_bad_submission`, `test_publish_writes_files_and_index`, `test_takedown_removes_and_reindexes`, `test_unknown_key_only_warns_in_check`.
- [ ] **Step 2: Run** `node --test community_service/relay/test/` and `QT_QPA_PLATFORM=offscreen python -m pytest -q tests/test_community_jobs.py` → FAIL.
- [ ] **Step 3: Implement**; workflows: `check.yml` on `pull_request` (checkout, `python tools/community_jobs.py check` with `RELAY_URL` and `JOBS_SECRET` secrets, `gh pr comment`, fail the job on a failed check); `publish.yml` on `pull_request: closed` with `merged == true` (checkout the public repo with secret `PUBLIC_TOKEN`, publish, commit, push, `DELETE /pending/<id>`); `takedown.yml` on `workflow_dispatch` with input `id`. `SETUP.md`: the spec §12 steps as numbered commands, with where each secret goes (`GITHUB_TOKEN`, `JOBS_SECRET` in the Worker; `RELAY_URL`, `JOBS_SECRET`, `PUBLIC_TOKEN` as intake Actions secrets), and `python -m postterra_sketchmapper.community --export-checks <intake checkout>`.
- [ ] **Step 4: Run** both test commands → PASS.

### Task 6: Community tab, preset placing, Share window, files

**Files:**
- Create: `postterra_sketchmapper/ui/community_panel.py`, `postterra_sketchmapper/ui/share_dialog.py`, `postterra_sketchmapper/ui/communitytools.py`
- Modify: `postterra_sketchmapper/ui/designs_panel.py` (a "Community" kind button; the renderer exposed as `mesh_pixmap(tris, colours, size, dpr) -> QPixmap`), `postterra_sketchmapper/gui.py` (mixin; click mode `"preset"` routed next to `"design"` at the click and mouse-move hooks and Esc; File menu Import/Export preset; ☰ Community › My shared presets; `.ptpreset` in `open_data` and drops) — CRLF, `postterra_sketchmapper/ui/sketchup_extras.py` (`view_menu_at`: "Share to the community…" when something is selected), `postterra_sketchmapper/ui/tray.py` (Materials panel: "Share…" on a custom/copied material)
- Test: `tests/test_ui_community.py`

**Interfaces:**
- Consumes: Tasks 2-4.
- Produces (on `MainWindow` via `CommunityTools`): `community` (lazy `Community(NetworkFetcher, app_data_dir()/"community", relay_url)`), `start_preset(entry: Entry) -> None`, `place_preset(preset: Preset, position=None, bid=None, point=None, normal=None, keep: bool = False) -> bool` (one undo step; design kind through `place_design(..., values=, textured=)` with the variant; component kind through `glue_matrix` + `place_component`), `share_selection() -> None`, `share_material() -> None`, `share_theme(theme) -> None`, `export_preset_file(path) -> bool`, `import_preset_file(path) -> bool`; `ShareDialog(parent, kind, categories, thumb: QPixmap, author: str)` with `values() -> dict` and Send disabled until the CC0 box is ticked (buttons: Send for review, Save as file…, Cancel); `CommunityView` signals `chosen(Entry)`, `share_clicked()`, `refresh_clicked()`, method `show_entries(entries, status)`, and a ⋯ menu per tile (About: description, author, licence; Remove download); `_share_thumb(kind, bids=(), mids=(), material=None, theme=None) -> QPixmap` (design: `design_pixmap(key)`; component: `mesh_pixmap` of the packed triangles coloured by each part's mean colour; material: the picture's centre square; theme: a swatch of its colours), all `THUMB` x `THUMB`.
- [ ] **Step 1: Write the failing tests** (offscreen, fake fetcher, fake index with a door design preset and a shophouse component preset): `test_community_kind_lists_entries_and_searches`, `test_offline_shows_downloaded_only`, `test_newer_tile_says_needs_newer`, `test_place_door_preset_pushes_into_wall` (call `place_preset(..., bid=, point=, normal=)` directly), `test_place_component_preset_on_ground`, `test_share_dialog_send_needs_cc0`, `test_share_selection_posts_to_relay` (fake relay → status "Sent. Anthony or Aniq will look at it; it shows in Community once approved."), `test_export_then_import_preset_file`, `test_right_click_menu_has_share`, `test_tile_menu_about_and_remove_download`, `test_my_shared_marks_approved`.
- [ ] **Step 2: Run** `QT_QPA_PLATFORM=offscreen python -m pytest -q tests/test_ui_community.py` → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS, plus `tests/test_ui*.py`.
- [ ] **Step 5:** Add `check_community_presets` to `selftest_more.py` (CRLF; add to `CHECKS`): fake index, click the Community kind, click the door tile, click a wall (real picks: run it on the hidden desktop with `scratchpad/designs/run_checks.py`), the recess is there, Ctrl+Z removes it.

### Task 7: Themes in the community (Theme studio)

**Files:**
- Modify: `postterra_sketchmapper/ui/theme_studio.py` (a "Community" section: tiles from `community.entries()` of kind `"theme"`, live preview on click, **Use this theme**; **Share this theme…**)
- Test: `tests/test_ui_theme_community.py`

**Interfaces:** Consumes Task 3 `make_theme_preset`/`theme_of`, Task 4 `Community`, Task 6 `ShareDialog` and `share_theme`.
- [ ] **Step 1: Failing tests:** `test_theme_tiles_show_and_preview` (preview applies, closing without "Use" restores the previous theme), `test_use_theme_imports_and_applies`, `test_share_theme_builds_theme_preset`.
- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS, plus the existing theme studio tests.

### Task 8: ambientCG materials

**Files:**
- Create: `postterra_sketchmapper/ambientcg.py`, `tests/data/ambientcg_search.json` (a trimmed copy of a real v3 answer: two assets with `title`, `tags`, `dimensions`, `thumbnails`, `downloads`)
- Modify: `postterra_sketchmapper/ui/tray.py` (Materials panel: "Free materials (ambientCG)" search box, tile list, credit "Materials from ambientCG.com (CC0)")
- Test: `tests/test_ambientcg.py`

**Interfaces:**
- Produces: `API = "https://ambientCG.com/api/v3/assets"`; `search_url(q: str, offset: int = 0, limit: int = 60) -> str` (`type=material`, `include=title,tags,dimensions,thumbnails,downloads`, `sort=popular`); `@dataclass Material(id, title, tags, size_m: tuple[float, float], thumb_url, zip_url, zip_size)` with `size_m` = dimensions cm / 100 (0 → 1.0 m), `thumb_url` = `thumbnails["128-PNG"]`, zip = the `downloads` entry with `attributes == "1K-JPG"`; `parse_assets(data: bytes) -> list[Material]`; `color_from_zip(data: bytes) -> np.ndarray` (the member ending `_Color.jpg` or `_Color.png`, ≤ 2048 px, else `ValueError`); cache `<app data>/ambientcg/<id>.jpg` (the colour map only; the ~10 MB zip is not kept). Window: `pick_ambientcg(material: Material) -> None` → download with progress in the status bar → `_set_material(title, image, size_m)`.
- [ ] **Step 1: Failing tests:** `test_parse_assets_reads_size_thumb_and_zip`, `test_zero_dimension_means_one_metre`, `test_color_from_zip_picks_color_map`, `test_zip_without_color_is_refused`, `test_materials_panel_search_and_pick` (fake fetcher; the current material becomes the title with tile (2.8, 2.8) for a 280 cm asset).
- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS.

### Task 9: README, full checks, notes

**Files:** Modify `README.md` (CRLF): a "Preset community" section (Community tab, Share, approval, Export/Import preset file, Theme studio Community, ambientCG, CC0) and a pointer to `community_service/SETUP.md`.
- [ ] **Step 1:** Full suite: `QT_QPA_PLATFORM=offscreen python -u -m pytest -q -p no:cacheprovider tests` (in the background, ~2 min) → all pass except failures that `git log` shows belong to other sessions' unfinished work (say which).
- [ ] **Step 2:** `node --test community_service/relay/test/` → pass.
- [ ] **Step 3:** Hidden desktop: `check_community_presets` and `check_designs_from_the_panel` with `run_checks.py` → both "CHECK PASSED"; take pictures of the Community tab, the Share window, the Theme studio Community section and the ambientCG list (fake data) and send them to the user.
- [ ] **Step 4:** Update the memory note `sketchmapper-app.md` and its `MEMORY.md` line.
