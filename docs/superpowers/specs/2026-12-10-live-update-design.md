# Live update: installed SketchMapper updates itself after every auto-sync

Date: 2026-12-10. Status: design, waiting for the owner's OK.

## Why

The owner shares the installed app (setup .exe) with friends, Aniq and the boss. Today every change needs a new
198 MB setup that someone builds, sends and runs. The owner asked: "make it live update", and chose **every
auto-sync** (every 5 minutes) over "only when I say update".

## What the user sees

* The installed app checks for an update at start (after 30 s) and every 5 minutes while it is open.
* A newer update downloads in the background (a few MB). Then the status strip at the bottom left shows a chip:
  **Update ready · Restart**. Clicking it asks to save changes (the normal close question), closes, and
  starts again on the new version. Not clicking is fine: the next start uses the new version.
* If a new version fails to start, the app goes back to the previous version by itself and never downloads that
  version again.
* Help menu: **Check for updates** (checks now, says "You have the newest version" or downloads), a switch
  **Get updates automatically** (on by default), and the version line in Help › About / Send feedback shows the
  build, e.g. `0.1.0 (build 2026-12-10 15:05, a1b2c3d)`.
* An update that needs a newer Python runtime or new libraries can't be a code update. Then the chip says
  **New setup needed · Download** and opens the newest setup (see "Setups").
* The dev copy (run from the source folder) never updates itself.

## Approaches considered (owner picked 1)

1. **This PC publishes a small code update after each auto-sync** (picked). Only `app\` changes (13 MB on disk,
   about 5 MB zipped); `runtime\` (781 MB) stays. A check on this PC stops broken builds going out. Trade-off: it
   publishes only while this PC is on; Aniq's pushes go out with this PC's next sync (auto-sync pulls first).
2. GitHub Actions builds on every push: works with this PC off, but ~288 Windows builds a day would use up the
   free monthly minutes in about 2 days. Rejected.
3. A new full setup every time: 198 MB and ~15 minutes to build, each 5 minutes. Rejected.

## Goals

* Every auto-sync on this PC that changed the app's code produces an update within a few minutes, if it passes
  the check.
* Installed apps pick it up without anyone sending files.
* A bad update never leaves anyone with an app that won't start.

## Non-goals

* Swapping code while the app is open (hot reload). A restart is always needed.
* Updating `runtime\` (Python, libraries) by itself: that stays a full setup.
* Small binary diffs between versions: the whole `app\` zip is downloaded each time (a few MB).
* Mac / Linux.

## Anti-goals (would be a failure even if it works)

* A half-edited file from a session reaching people and the app not starting for them.
* Source code, tokens or passwords in the public updates repository or inside the app.
* Windows popping up on this PC during the checks, or the auto-sync getting slow or stuck because of publishing.
* A 16 GB PC slowed to a crawl: the check must not run at the same time as another heavy job.

## Constraints and facts

* The code repository `Anthony03s/postterra-sketchmapper` is **private** (GitHub answers 404 without sign-in), so
  installed apps can't download from it, and no token may ship in the app.
* The packaged app (tools/build_package.py): `PostTerra SketchMapper.exe` (C launcher, tools/package/launcher.c)
  + `runtime\` (Python 3.13 + libraries, `python313._pth` fixes the path) + `app\postterra_sketchmapper\`
  (compiled ahead with `compileall --invalidation-mode unchecked-hash`, design pictures drawn ahead into it).
* The setup (tools/package/setup.iss, Inno Setup) installs per user, no admin (`PrivilegesRequired=lowest`,
  `{autopf}` = `%LOCALAPPDATA%\Programs`), so the app can write its own folder.
* tools/autosync.py runs every 5 minutes on this PC and on Aniq's PC (scheduled task): commit, fetch, rebase on
  GitHub, push. Other sessions edit the folder live, so a commit may hold a half-finished edit.
* `__version__` is "0.1.0" and never changes; `feedback.app_version()` reports it.
* gh (GitHub CLI) is not installed on this PC; git signs in through Git Credential Manager.

## The design

### Where updates live

* A new **public** GitHub repository **`Anthony03s/postterra-sketchmapper-updates`** (owner said yes). It holds
  only a README and one release, tag **`live`**, whose files are:
  * `manifest.json`: the newest update (format below);
  * `app-<build>.zip`: the newest few code updates (the last 3 kept, older ones deleted);
  * `PostTerra-SketchMapper-Setup-<build>.exe`: the newest setup, uploaded when a setup is built (below).
* Apps read `https://github.com/Anthony03s/postterra-sketchmapper-updates/releases/download/live/manifest.json`
  (a redirect to GitHub's file host; no sign-in, no API rate limit).
* **The code stays hidden (owner's choice):** updates and, from now on, setups carry compiled code only. Each
  module is compiled with the runtime's Python 3.13 as a legacy `.pyc` beside where its `.py` was
  (`compileall -b`), and the `.py` is left out (Python ignores `__pycache__` files when the source is missing).
  Data files (pictures, JSON, shaders) are kept; tests, docs and tools are left out. People can run the app but not
  simply open its code; a determined expert could still partly decode `.pyc` files.
  * Costs: error tracebacks (also the "last error" in Send feedback) show file and line numbers but not the code
    lines. `ui/designs_panel.py drawing_stamp()` and `khubaib.cut_files()` hash the `.py` bytes: they must hash the
    file the module was actually loaded from (`.py` or `.pyc`), so the stamps still change when the code does.
  * The next setup (the one that brings the updater) is already code-free, and each update replaces the whole
    `app\` folder, so no `.py` stays behind. Setups shared before today still hold readable code; that can't be
    taken back.

### manifest.json

```json
{"format": 1, "build": "2026-12-10T15:05Z-a1b2c3d", "version": "0.1.0", "commit": "<full sha>",
 "built_at": "2026-12-10T15:05:12Z", "runtime_id": "<sha256 of the runtime's library list>",
 "zip": "app-2026-12-10T1505Z-a1b2c3d.zip", "size": 5242880, "sha256": "<hex>",
 "setup": {"file": "PostTerra-SketchMapper-Setup-....exe", "runtime_id": "...", "size": 0, "sha256": "..."}}
```

`build` sorts in time order and is what apps compare (newer = later `built_at`). `runtime_id` is written by
build_package.py into `runtime\runtime-id.txt` (sha256 of sorted "name==version" of every library copied, plus the
Python version), so an app knows whether a code update fits its runtime.

### Publishing (this PC only)

* `tools/publish_update.py`, started by autosync.py as a separate background process after a successful push,
  only where `git config autosync.publishUpdates` is `true` (set on this PC only; Aniq's PC never publishes).
  The auto-sync never waits for it. Its own lock file stops two runs at once; a run left over for 15 minutes is
  stale.
* It does nothing when: the app's files (`postterra_sketchmapper/**`, not tests/docs/tools) are unchanged since the
  last published commit (`.git/live-update.json`); another heavy job runs (a `pytest` or `build_package` Python
  process) — it tries again after the next sync; or there is no packaged runtime in `dist\PostTerra
  SketchMapper\runtime` (no setup built yet).
* Steps, at below-normal priority, no windows:
  1. `git archive <pushed commit>` into a temp folder (never the live working folder).
  2. Build `app\` from it as build_package.build_app does, compile it with the packaged runtime's Python.
  3. **The check**, with the packaged runtime and the new `app\`, `QT_QPA_PLATFORM=offscreen`, a clean environment
     (build_package.clean_env), time limit 180 s: import the app, open the main window, draw a 12 x 8 m building
     with Rectangle, render one frame, save and open a project in a temp folder, close. Any failure, an import that
     the runtime can't satisfy, or the time limit → nothing is published; the reason goes into
     `.git/live-update.log`. A missing library marks the update "needs a new setup" (below).
  4. Zip `app\` (fixed file order and dates, so the same code gives the same zip), sha256, write `BUILD.txt`
     (build, commit, built_at) into the zip's `postterra_sketchmapper\`.
  5. Upload the zip to the `live` release, then upload the new `manifest.json` (the manifest last, so an app never
     sees a manifest pointing at a missing zip), then delete zips beyond the newest 3.
* Signing in: the GitHub sign-in this PC already has (Git Credential Manager, `git credential fill` for
  github.com), held in memory only, never logged or written anywhere. If it is missing or refused, publishing
  stops and the log says so; the auto-sync carries on.
* The public repository and its `live` release are made once by `tools/publish_update.py --create` (owner said
  yes), with a README saying what the repository is.

### Setups

* tools/build_package.py writes `runtime\runtime-id.txt` and `app\...\BUILD.txt`.
* When a setup is built (still only when the owner says "update"), `tools/publish_update.py --setup <exe>`
  uploads it to the `live` release and records it in the manifest's `setup` part.
* An app whose runtime_id differs from the manifest's never applies that code update. Instead the chip says
  "New setup needed · Download" and opens the manifest's setup download link in the browser.
* A code update that needs a library the packaged runtime doesn't have is not published; the log says a new
  setup is needed, and apps keep the last update that fits their runtime until the owner says "update".
* **Apps installed today (setup of 12-10 08:15) have no updater.** They need one more setup by hand, built when the
  owner says "update"; from then on they update themselves.

### In the app

* `postterra_sketchmapper/liveupdate.py` (no Qt): read and check a manifest, compare builds, is this a packaged app
  (`app\` beside `runtime\` beside the exe), unpack a zip safely (no absolute paths, no `..`, at most 64 MB unpacked,
  file count limit), stage it.
* `postterra_sketchmapper/ui/updatechip.py`: the checks on a timer (QNetworkAccessManager in the main thread, as
  ui/mappicker.py does; follow redirects; 30 s time-out; offline = quiet), download into `<install>\updates\`,
  verify size + sha256, unpack into `<install>\app.next\` in a worker, then write `app.next\READY` (the build)
  last. The chip lives in the status strip next to the memory display (ui/memorymeter.py's strip).
* Settings (ui/store.py settings): `updates/auto` (bool, default on), `updates/bad` (builds never to take again),
  `updates/last_check`.
* Help menu: Check for updates, Get updates automatically. `feedback.app_version()` adds the build from BUILD.txt.

### Swapping and going back (the launcher, C)

At every start, before Python starts, `PostTerra SketchMapper.exe`:
1. If `app.next\READY` exists: delete `app.prev`, rename `app` → `app.prev`, `app.next` → `app`, write
   `app\PENDING` holding `0`. If a rename fails (a file in use), leave everything as it was and start the old app.
2. If `app\PENDING` exists: read the count; if it is 2 or more, the new version failed to start twice: rename
   `app` → `app.bad`, `app.prev` → `app`, add its build to `updates\bad.txt`, delete `app.bad`. Otherwise add 1 to the
   count and start.
3. The app deletes `app\PENDING` once its main window has been open for 10 seconds (it started fine).
Design pictures drawn ahead are copied from `app.prev` into the new `app\` at the swap when their stamp still
matches (the app redraws any that don't, as it does today).

## Tests

* liveupdate.py: manifest checks (bad format, wrong sha, older build, other runtime), safe unpacking (`..`, absolute
  paths, too big), staging writes READY last, bad builds skipped.
* publish_update.py: does nothing when unchanged / busy / no runtime; the check fails → nothing uploaded; upload
  order (zip before manifest); old zips pruned; token never in logs (a fake uploader, no network).
* Launcher: swap, failed rename keeps the old app, two failed starts go back, PENDING removed by a good start —
  with the built exe in a temp folder holding a fake `app\` / `app.next\`.
* End to end on a hidden desktop: install a setup into scratch, serve a manifest + zip from a local web server
  (`POSTTERRA_UPDATE_URL` points the app there; tests only), see the chip, restart, new build running; a broken
  update goes back by itself.

## Calls made after the builder check (designer's calls, the owner can overrule)

* **Rust engine `_core.pyd`** (not in git: `.gitignore`'s `*.py[cod]` matches it). tools/build_rust.py writes
  `_core.pyd.stamp` beside it: the git tree hash of `rust/` it was built from. The publisher takes the working
  folder's `_core.pyd` only when that stamp equals the pushed commit's `rust/` tree hash; otherwise it builds one
  from the archived commit's `rust/` (cargo, below-normal priority) before the check. An update never ships without
  `_core.pyd`.
* **"For all users" installs** (`C:\Program Files`) can't update: the next setup drops that choice
  (`PrivilegesRequiredOverridesAllowed` removed, per user only). An all-users install found at start says once, in
  Help › Check for updates: "Updates need the per-user install: install the newest setup again."
* **Signed updates.** The manifest is signed with an Ed25519 key made once on this PC and kept outside the repo
  (`%APPDATA%\PostTerra SketchMapper\update-signing.key`, never synced); the public key is built into the app.
  Apps refuse a manifest whose signature doesn't check. No new library: Ed25519 verification is a short pure-Python
  routine (RFC 8032) in liveupdate.py, and the publisher signs with the same code. The key must be kept: losing it
  means one more hand-delivered setup.
* **What the signature does and doesn't protect (corrected 2026-12-11).** The signature only stops someone from
  changing the files in the public updates release: a zip or manifest put there by anyone but this PC's publisher is
  refused. It does not stop code pushed to the private code repository. Anyone who can push there (with either
  GitHub account: the owner's or Aniq's) can ship code to every install, because the auto-sync on this PC pulls that
  code and the publisher then builds, checks, signs and uploads it like any other change. So a stolen GitHub sign-in
  can reach installs this way. To keep that risk small: keep two-factor sign-in on both GitHub accounts, and keep an
  offline copy of the signing key (for example on a USB stick kept somewhere safe).
* **Reference runtime**: the runtime of the last setup published with `--setup` (its runtime_id and a copy of its
  `runtime\` kept in `%USERPROFILE%\.postterra-live-update\reference\`), not whatever `dist\` holds. That folder is outside AppData on purpose: a Store Python hides its AppData from the programs it starts, and its package folder path is too long for the runtime's deepest files.
* Publishing runs from the main branch only (`main` in the code repository; `master` is accepted too), also after a sync that only pulled Aniq's commits.
* The launcher swaps only on a real app start (not when started with Python's own `-m` / `-c` flags, as the app's
  background jobs and the setup's warm-up do), and not while another copy of the app is open (a named mutex the
  app holds).
* The setup and the uninstaller clear `app.next`, `app.prev`, `app.bad` and `updates\`.
* The check runs the packaged exe in one kept check folder (`%USERPROFILE%\.postterra-live-update\check\`: the exe and
  `runtime\` copied once per reference runtime, only `app\` replaced each run), so `python313._pth`'s fixed
  `..\app` path holds and nothing big is copied every 5 minutes.

## Left to the builder

* Exact chip look and wording beyond the lines above (match the memory display's style and the theme).
* Zip compression level, the temp folder names, the log format.
* How the check script is shared with build_package.py's `--check`.
