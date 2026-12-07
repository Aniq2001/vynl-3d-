# PostTerra SketchMapper: Preset community (online presets, approved first)

Date: 2026-12-07 · Status: draft after the builder check, waiting for the user's approval

## 1. Intent

The user asked: "can you make online plugins and i need you to find the plugins to connect with", then: "i want its
have preset community". Asked who may put presets in, they picked **"You approve first"**; asked how to build it,
**"GitHub, free"**. After the builder check they answered: a shared building must arrive **editable** ("Editable
building"), and **themes** are shared too ("Yes, themes too").

Why: the user wants it to be easy for users to create new models (their words a week earlier, when the 84 built-in
Designs were added: "SO I WILL MAKE USER EASY TO CREATE NEW MODEL"). A community grows the preset library past what
the team can draw itself: users share the doors, windows, buildings, models and materials they made, and everyone
gets them in the Designs panel.

## 2. Today (what this builds on)

- `designs.py`: 84 built-in designs (`Design(key, category, name, place, tip, params)`, `BY_KEY`), placed by
  `ds.place_model` / `place_in_wall` / `place_on_wall` / `apply_roof` / wall materials, and ready buildings by
  `design_buildings.place_building`. Same design + same sizes share one `ComponentDef` (`_find_definition`, attribute
  "look" = textured / plain, attribute "values" = sizes).
- `design_materials.py`: real textures per part; the Paint Bucket paints a clicked part (`paint_part`), Shift+click
  every copy; parts are `loaders.MeshPart(vertices, faces, uv, image, color, name)`.
- `ui/designs_panel.py`: kinds as tabs, search over every kind, tiles drawn by a small renderer, size boxes, the Real
  textures switch. `ui/designtools.py`: the "design" click mode with a cyan ghost.
- Materials: `texturing.PRESETS` + map materials + "Custom image…" in `t_source`; `_set_material(name, image, tile)`.
- Components: `groups.ComponentDef(name, description, glue, cut_opening, ..., attributes, content)`.
- Files: projects are zips (`.ptsm`, `Project.save`): JSON + PNG + `.npz`, including every component definition's
  content.
- `groups.GroupOps._pack(gid)` turns a group into a definition's content in its own axes (buildings with their solids
  and openings, models with their parts, stickers, per-building textures, nested groups, and references to other
  components); `_unpack_into` and `place_component` put it back with new ids. This is what keeps a shared building
  editable.
- Themes: `ui/appearance.py` `Theme`, `.pttheme` JSON files (marker `{"postterra_theme": 1}`), `export_theme` /
  `import_theme`, ready presets incl. Christmas; the Theme studio (`ui/theme_studio.py`).
- Online already: OSM tiles, Esri satellite, Nominatim, OpenTopoData, each with its own fetcher and a User-Agent
  `PostTerraSketchMapper/1.0`; tests use fake fetchers, never the network.
- There is no plugin or community code, and no server of our own.
- The code is on GitHub (`Anthony03s/postterra-sketchmapper`); Anthony and Aniq (Aniq2001) both push there.

## 3. Goals, non-goals, anti-goals

Goals:
- Browse, search and download community presets inside SketchMapper, and place them like built-in designs.
- Share a preset from inside the app in a few clicks, with no sign-up.
- Nothing shows to other users until Anthony or Aniq approves it.
- Free to run.
- A shared building or model arrives **editable**: walls still push/pull, doors and windows stay openings, textures,
  stickers and components inside it are kept.
- UI **themes** are shared too, from the Theme studio.
- Connect one outside library now: **ambientCG** materials (free CC0 textures) in the Paint Bucket.

Non-goals (this version):
- User accounts, profiles, likes, comments, download counts, editing a preset after it is published.
- Sketchfab models and Poly Haven (see §10).
- Presets that change the app's own tools or menus.

Anti-goals (a failure even if it works):
- **Downloaded presets run code.** A preset is data only (JSON, PNG/JPG, NumPy `.npz` arrays read with
  `allow_pickle=False`). Nothing in it is ever executed or unpickled.
- Junk, copied work or something offensive reaching users without a person approving it.
- The app becoming slow or failing to start without the internet: the community is an extra, never in the way.
- Personal data collected: no e-mail, no account; the author is a name the sharer types.
- The GitHub token (or any secret) inside the app.

## 4. Approaches considered

1. **GitHub, free (picked by the user).** Approved presets live in a public GitHub repository; the app downloads from
   it. Share goes through a small free relay on Cloudflare Workers that opens a pull request; approval = merging it.
   Trade-off: free and no sign-up, but author names are not checked and approval happens on github.com.
2. **Supabase with user accounts.** Sign-in, a database with pending/approved rows, file storage, a Review tab in the
   app. Real authors and room for likes; but users must sign up, and a live community needs Pro ($25/month) because
   free projects pause after a week with no activity.
3. **Only the team publishes** (presets in a GitHub repo, download only). Cheapest, but users cannot share, so it is
   not a community.

Chosen: 1. It is the free one, and both people who approve already work on GitHub. Accounts (2) can come later.

## 5. What a preset is

One file, `<name>.ptpreset` (a zip), at most **8 MB**:

```
preset.json            what it is (below)
thumb.png              256 x 256 picture for the tile (made by the app's tile renderer)
textures/<n>.png|jpg   pictures used by it, each at most 2048 x 2048
content/               only for kind "component": the component in SketchMapper's own form (below)
  content.json         the packed definition(s), as Project.save writes definitions
  models/<n>.npz       model geometry (vertices, faces, uv), as in a .ptsm
  buildings/<n>.npz    building solids, as in a .ptsm
theme.pttheme          only for kind "theme": the theme JSON, exactly as export_theme writes it
```

`preset.json`:

```json
{
  "format": 1,
  "id": "",                     // set by the community on approval (a short slug + 6 hex)
  "kind": "design" | "component" | "material" | "theme",
  "name": "Teak panel door",
  "category": "Doors",          // a Designs panel kind, or "Models", "Materials", "Themes"
  "description": "…",
  "author": "Ali",              // typed by the sharer; not checked
  "licence": "CC0-1.0",
  "app_version": "…",
  "created": "2026-12-07",
  "tags": ["door", "teak"],
  "design": {                   // kind "design": a built-in design with sizes and painted parts
    "key": "door_panel", "values": {"width": 0.9, "height": 2.1, "depth": 0.2},
    "textured": true,
    "parts": {"Panel door timber": {"texture": "textures/0.png", "tile": [0.5, 1.0], "fit": false},
              "Panel door frame": {"colour": [235, 235, 230]}},
    "walls": {"texture": "textures/1.png", "tile": [1.0, 1.0]},  // ready buildings / wall designs: wall + roof
    "roof":  {"texture": "textures/2.png", "tile": [1.0, 1.0]}
  },
  "component": {                // kind "component": a building, a group of buildings or a model the user made or changed
    "definition": "Kuching shophouse", // the top definition in content/content.json
    "glue": "none" | "horizontal" | "vertical" | "any", "cut_opening": false,
    "size": [6.0, 18.0, 11.2],  // metres, for the tile and the ghost
    "counts": {"buildings": 1, "models": 9, "triangles": 5400}
  },
  "material": {                 // kind "material": one texture for the Paint Bucket
    "texture": "textures/0.png", "tile": [1.0, 1.0]
  },
  "theme": {"file": "theme.pttheme", "base": "light"}  // kind "theme"
}
```

- **design**: an *unchanged* copy of a built-in design (its component's content is what the design builds for these
  sizes, compared by `signature`). Placing it runs the built-in placement for `key` with `values` (so a door is still
  pushed into the wall), then paints the listed parts (by part name, `design_materials.paint_part` on the new
  component, so later copies share it). Part names are the ones `designs.parts()` gives ("<Design> <word>"); a name
  that is not found is skipped with a note. Small files.
- **component**: everything else the user made: a drawn building, a placed ready building (with whatever was changed
  since), a design copy whose component was edited, a group of buildings, an imported model. Sharing first makes the
  selection one component if it isn't one (as Make Component does), then packs it with `_pack` and writes it like
  `Project.save` writes a definition (plus any other definitions it refers to). Placing adds the definitions (unique
  names, as `unique_definition_name`) and places a copy with `place_component` at the click, one undo step, so it
  stays **editable**: open the component and push/pull its walls, move its doors (still openings), repaint it; or
  Explode it into plain buildings. Copies of it share one definition, like any component.
- **material**: appears in the Paint Bucket's material list under "Community".
- **theme**: appears in the Theme studio's Community section; applying it is the same as importing a `.pttheme`
  (`import_theme`), then it is one of the user's own themes.

Licence: everything shared is **CC0** (anyone may use it, also in paid work, no credit needed); the author is still
shown. The Share window asks the sharer to tick "This is my own work and I share it under CC0".

## 6. In the app

### 6.1 Community tab (Designs panel)

- A **Community** kind next to Buildings … Outdoor, with the same search box and tiles (thumbnail, name, author).
  Categories inside it follow the built-in kinds (+ Models, Materials). Themes are in the Theme studio (§6.4).
- On open it reads the community's `index.json` (one small file listing every approved preset: id, kind, name,
  category, author, tags, thumb URL, file URL, size, sha256). Cached in `<app data>/community/index.json`; refreshed
  at most once an hour, or by a **Refresh** button. Thumbnails are fetched lazily as tiles show, and cached.
- Clicking a tile downloads the `.ptpreset` once (progress on the tile), checks its sha256 and validates it (§8), keeps
  it in `<app data>/community/presets/<id>.ptpreset`, then starts the normal "design" click mode (ghost, Ctrl+click
  for more, Esc). Placing is one undo step, as for built-in designs.
- Downloaded presets work offline. With no internet the tab says so and still shows what was downloaded.
- Each tile has a small ⋯ menu: About (description, author, licence), Remove download.

### 6.2 Share

- Where: right-click (or ☰) on a selected building (drawn or ready), group, component or design copy → **Share to the
  community…** (the app picks the kind: an unchanged design copy → "design", anything else → "component");
  in the Materials panel on the current custom/copied material → **Share…**; and a Share button on the Community tab
  (it shares the selection).
- The Share window: name, category, description, tags, author name (remembered), the CC0 tick box, a preview of the
  thumbnail; **Send for review**. The app builds the `.ptpreset`, validates it with the same checks as on download,
  and sends it to the relay (§7).
- After sending: "Sent. Anthony or Aniq will look at it; it shows in Community once approved." The app keeps a local
  list of what this computer sent (id, name, date) under ☰ › Community › My shared presets, and marks each one
  "approved" when it appears in `index.json`.
- Also **Export preset file…** / **Import preset file…** (the same `.ptpreset`, no internet), so presets can be
  passed by hand too. Import goes through the same validation.

### 6.3 ambientCG materials (Paint Bucket)

- In the Materials panel (and the Paint Bucket's material list): **Free materials (ambientCG)** with a search box and
  tiles from ambientCG's public API v3 (`https://ambientCG.com/api/v3/assets?type=material&q=…`).
- Picking one downloads its 1K colour map (JPG/PNG) once into `<app data>/ambientcg/`, and it becomes the current
  material with the real-world size ambientCG gives (else 1 m), `_set_material(name, image, tile)`.
- A small "Materials from ambientCG.com (CC0)" credit under the list. User-Agent `PostTerraSketchMapper/<version>`.

### 6.4 Themes (Theme studio)

- The Theme studio gets a **Community** section: tiles of shared themes (a small picture of the theme's colours and
  glass, name, author) from the same `index.json` (kind "theme"). Clicking one previews it live, as the studio's own
  presets do; **Use this theme** imports it (`import_theme`) into the user's own themes and applies it.
- **Share this theme…** in the studio sends the current own theme (same Share window, category "Themes").

## 7. Online (the community)

### 7.1 The repository

Two new GitHub repositories (my call, after the review: unreviewed pictures and text must never be public, and a closed
pull request on a public repository can't be deleted, only hidden by GitHub Support):

- **Intake, private**, proposed `Anthony03s/sketchmapper-community-intake`: where sent presets arrive as pull requests
  and are approved. Only Anthony and Aniq can see it.

  ```
  submissions/<id>.json           one per pull request: the sent preset.json + where the file waits
  tools/validate.py               the same checks as the app (§8), run by the jobs
  catalogue/designs.json          every design key with its size ranges and part names (see §8)
  .github/workflows/check.yml     on every pull request
  .github/workflows/publish.yml   when a pull request is merged
  .github/workflows/takedown.yml  run by hand with a preset id (§7.4)
  relay/                          the Cloudflare Worker's code (wrangler project)
  ```

- **Community, public**, proposed `Anthony03s/sketchmapper-community`: only approved presets; the app downloads from
  here. Written only by the publish and takedown jobs.

  ```
  index.json                      every approved preset (never edited by hand)
  presets/<id>/<id>.ptpreset
  presets/<id>/thumb.png
  README.md                       what the community is, the CC0 rule, how approval works
  ```

The app downloads `index.json`, thumbnails and files from `raw.githubusercontent.com` (or the jsDelivr GitHub CDN;
the builder picks, see §9). Private repositories get 2,000 free Actions minutes a month; the jobs need a few minutes per
preset.

### 7.2 The relay (Cloudflare Worker, free plan)

- `POST /submit`: body = the `.ptpreset` (≤ 8 MB) plus the thumbnail and `preset.json` as separate small form fields.
  It checks the size and the form fields, rate-limits (5 sends per hour and 20 per day per sender, keyed by a hash of
  the IP; nothing else about the sender is stored), stores the file in **Workers KV** under `pending:<id>` (expires
  after 60 days), and opens a pull request on the **private intake** repository that adds `submissions/<id>.json` and
  the thumbnail, so the picture shows in the pull request. Title: "Preset: <name> by <author>". Answers `{id}`.
- `GET /pending/<id>`: the stored file, only with the jobs' secret header.
- The GitHub token lives only in the Worker's secrets (`wrangler secret put`): a fine-grained token for the intake
  repository only, with Contents + Pull requests write, nothing else.
- Kept small on purpose: the free plan allows 10 ms of CPU per request, so the Worker never unpacks or re-encodes the
  big file; heavy checks run in the GitHub jobs.

### 7.3 Approval

- `check.yml` (on each pull request): downloads the file from the relay, runs `tools/validate.py`, and posts a comment
  with the thumbnail, kind, size, part list and a pass/fail check. A failing check blocks merging.
- **Approve** = merge the pull request in the intake repository (Anthony or Aniq). `publish.yml` then fetches the file,
  validates it again, sets its `id`, writes `presets/<id>/` in the **public** repository, rebuilds its `index.json`,
  commits, and asks the relay to drop `pending:<id>`. It writes with a second fine-grained token (Contents write on the
  public repository only) kept as an Actions secret of the intake repository.
- **Reject** = close the pull request (optionally with a comment); it stays private, and the KV copy expires by itself.
- Only Anthony and Aniq can see the intake repository and merge.

### 7.4 Taking a preset down (my call)

- `takedown.yml`, run by hand with an id: deletes `presets/<id>/` from the public repository and rebuilds `index.json`
  (git history keeps it, as for any repository; the file is no longer listed or offered).
- In the app: a downloaded preset that is no longer in `index.json` disappears from the Community tab and its cached
  file is deleted at the next refresh. Copies already placed in someone's project stay (they are part of that project).

## 8. Checks (same rules in the app, the relay's light pass and `validate.py`)

- A zip with only the allowed names (§5), no folders outside `textures/`, no `..`, no absolute paths, at most 32
  entries, at most 8 MB packed and 64 MB unpacked (zip bombs).
- `preset.json`: format 1, known kind and category, name ≤ 60 characters, description ≤ 1000, author ≤ 40, tags ≤ 10;
  a design `key` that exists in the app's `designs.BY_KEY`, values within each param's range; texture paths that exist.
- Design keys (my call; the app's repository is private, so the jobs can't read the app's code): the app checks keys
  and ranges against its own `designs.BY_KEY` before sending and after downloading. The jobs check against
  `catalogue/designs.json`, which the app writes (`python -m postterra_sketchmapper.community --catalogue <file>`); a
  key the catalogue doesn't know only gives a warning in the pull request ("made with a newer app: update the
  catalogue"), it doesn't block. An app that gets a preset whose key it doesn't know shows "Needs a newer SketchMapper"
  on the tile instead of placing it.
- Versions: `preset.json` carries `format` (the file layout; the app refuses a format newer than it reads) and
  `app_version` = `osm.APP_VERSION` (information only).
- Pictures decode as PNG/JPG, ≤ 2048 x 2048.
- `content/`: `.npz` files open with `allow_pickle=False`; every array is a plain number array of the expected name,
  dtype and shape (vertices n x 3 floats, faces m x 3 ints within range, uv n x 2); at most 200,000 triangles and 200
  buildings in all; `content.json` refers only to files inside `content/` and `textures/`, and its definitions don't
  refer to themselves (the app's MAX_DEPTH rule).
- `theme.pttheme`: the theme marker, the known fields only, colours as `#rrggbb`, numbers in the studio's ranges, a
  font from the studio's list (checked with `appearance`'s own reader).
- A file that fails any check is refused with a plain message saying which rule.

## 9. Left to the builder

- `raw.githubusercontent.com` vs jsDelivr for downloads (freshness of `index.json` vs speed).
- The id scheme details, the exact KV layout, the rate-limit numbers (keep them in one place).
- How the Share window gets the thumbnail (reuse the Designs tile renderer).
- How to share the definition writer/reader between `Project.save` / `Project.load` and the preset's `content/` (pull
  the definition part out into functions both use), and how a design copy is told apart from an edited one.
- How `tools/validate.py` and `catalogue/designs.json` reach the intake repository: the app writes both
  (`python -m postterra_sketchmapper.community --export-checks <dir>`), copied in, never edited by hand.
- Where exactly the Share entry points sit in menus, following the app's existing patterns.
- Tests (§11) and the README text.

## 10. Later (not now)

- Sketchfab models: possible, but each user must sign in with their own Sketchfab account, and the app must show each
  model's licence and author (Sketchfab Download API terms).
- Poly Haven: CC0 assets, but their pages disagree on whether a commercial app may use the API; ask them first.
- Accounts (Supabase or similar), likes, comments, download counts, updates to a published preset.

## 11. Tests

- Format: build / read / validate `.ptpreset` for each kind; every check in §8 refuses a bad file (zip slip, bomb, big
  picture, unknown key, out-of-range values, a pickled `.npz`, faces out of range, a theme with an unknown field).
- Round trip: share → (fake relay) → publish → `index.json` → download → place gives the same geometry, textures and
  sizes as the original; the placed design is one undo step; a design preset still pushes a door into the wall.
- Editable: a shared ready building with a changed wall and a repainted door arrives as a component whose walls still
  push/pull, whose doors are still openings (cut recesses), with the same textures and stickers; Explode gives plain
  buildings again. Every mesh stays closed and faces outwards.
- Themes: a shared theme imports to the same `Theme` and applies.
- The Community tab and ambientCG list with fake fetchers (no network in tests); offline shows downloaded presets.
- `tools/validate.py` uses the same code as the app (shared module), tested in the app's suite.
- The relay: `wrangler dev` tests for size limits, rate limits, the secret on `/pending`.
- A self-test check in `selftest_more.py` (Community tab with a fake index, place a downloaded door).

## 12. Setup that needs the user (cannot be done for them)

1. Create the two repositories: the private intake one and the public community one (or say yes to Claude creating
   them with the GitHub CLI, which is not installed on this PC yet).
2. Create two fine-grained GitHub tokens and keep them private: one for the relay (intake repository: Contents + Pull
   requests, read and write), one for the publish job (public repository: Contents, read and write), saved as an
   Actions secret of the intake repository.
3. Create a free Cloudflare account; run `wrangler login`, `wrangler kv namespace create`, `wrangler secret put
   GITHUB_TOKEN` (pasting the token themselves) and `wrangler deploy` from `relay/` (Claude writes the steps and the
   code).
4. Put the relay's address in the app's settings (a constant with a setting to override it for tests).
