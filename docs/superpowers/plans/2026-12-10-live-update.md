# Live update Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or
> superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The installed SketchMapper downloads a signed, code-only update after every auto-sync on this PC and
switches to it on the next start, going back by itself if the new version fails to start.

**Architecture:** This PC's auto-sync starts `tools/publish_update.py` after each push: it builds a source-free
`app\` from the pushed commit, checks it with the shipped runtime (offscreen), signs a manifest and uploads both to
the `live` release of the public repo `Anthony03s/postterra-sketchmapper-updates`. The app (`liveupdate.py` +
`ui/updatechip.py`) checks every 5 minutes, verifies the signature and sha256, stages `app.next\`; the C launcher
swaps folders at the next start and rolls back after two failed starts.

**Tech Stack:** Python 3.13 (the `python` on PATH; PySide6 is in the user site, so never `-I`), PySide6
(QNetworkAccessManager), pure-Python Ed25519 (RFC 8032), C (MSVC, tools/package/launcher.c), Inno Setup, GitHub REST
API (urllib), git (Git Credential Manager sign-in).

**Spec:** `docs/superpowers/specs/2026-12-10-live-update-design.md` (read it with this plan; its "Calls made after
the builder check" section is binding).

## Global Constraints

- Public repo `Anthony03s/postterra-sketchmapper-updates`, release tag `live`; apps read
  `https://github.com/Anthony03s/postterra-sketchmapper-updates/releases/download/live/manifest.json` and
  `.../live/manifest.json.sig`. Tests point elsewhere with `POSTTERRA_UPDATE_URL` (a base URL ending in `/`).
- Signing key: `%APPDATA%\PostTerra SketchMapper\update-signing.key` (32-byte seed, hex), never in the repo, never
  logged. GitHub token: from `git credential fill` (host github.com), in memory only, never logged or written.
- Check at start after 30 s, then every 5 minutes; network time-out 30 s; offline is silent.
- Unpack limits: 64 MB unpacked, 5,000 files, no absolute paths, no `..`. Keep the newest 3 zips on the release.
- Launcher: roll back when `app\PENDING` holds 2 or more; the app deletes `app\PENDING` after its window has been
  open 10 s. No swap on Python-flag starts (`-m`, `-c` ...) or while the mutex `Local\PostTerraSketchMapper.App`
  exists.
- Publisher check: packaged exe, `QT_QPA_PLATFORM=offscreen`, `build_package.clean_env`, 180 s limit, prints
  `UPDATE CHECK OK` last. Below-normal priority. Skips while a `pytest` or `build_package` Python process runs.
- Only on this PC: `git config autosync.publishUpdates true`; branch `master` only.
- Code stays hidden: legacy `.pyc` beside where the `.py` was (`compileall -b`, unchecked-hash), no `.py` in updates
  or setups.
- No windows on the user's screen: GUI checks offscreen (tests/conftest.py) or on a hidden desktop
  (`python <scratch>/hidden_desktop.py`). One heavy job at a time: before a run of more than one test file, check no
  other `python -m pytest` runs.
- Don't commit or push by hand: the 5-minute auto-sync commits, so every task must leave the app working on its own.
  Other sessions edit the same folder: re-read a shared file right before editing it; anchored edits only.
- User text is plain short English, like the existing status lines.

## Review Focus

1. **A download cut off half-way** (Wi-Fi drops): nothing is staged, no chip, the next check tries again — test
   `test_cut_off_download_stages_nothing` (Task 7).
2. **The app started a second time, or still open, at swap time**: no swap while the app's mutex is held; the open
   app keeps running its files — test `test_no_swap_while_the_app_is_open` (Task 4).
3. **A manifest older than or equal to what is installed** (a rollback, a stale cache): never downgrade, never
   re-download — test `test_never_takes_an_older_or_same_build` (Task 2).
4. **An install folder the app can't write** (Program Files): one quiet "Updates need the per-user install" line,
   no error box, no retry storm — test `test_read_only_install_says_so_once` (Task 7).
5. **A commit holding a half-finished edit**: the check fails, nothing is uploaded and the last-published record
   doesn't move, so the next sync tries again — test `test_failed_check_uploads_nothing` (Task 5).

---

### Task 1: Ed25519 signing and checking

**Files:**
- Create: `postterra_sketchmapper/ed25519.py`
- Test: `tests/test_ed25519.py`

**Interfaces:**
- Produces: `public_key(seed: bytes) -> bytes` (32), `sign(seed: bytes, message: bytes) -> bytes` (64),
  `verify(public: bytes, message: bytes, signature: bytes) -> bool` (never raises; False on any malformed input).

- [ ] **Step 1: Write the failing tests** — RFC 8032 section 7.1 TEST 1, TEST 2 and TEST 3 (seed, public key,
  message, signature hex copied from the RFC): `public_key(seed) == pk`, `sign(seed, msg) == sig`,
  `verify(pk, msg, sig) is True`; `test_verify_rejects_changed_message` (one byte flipped → False),
  `test_verify_rejects_bad_lengths` (31-byte key, 63-byte signature, empty → False),
  `test_verify_rejects_s_not_below_L` (S ≥ group order → False).
- [ ] **Step 2: Run** `python -m pytest tests/test_ed25519.py -q` — expected: FAIL (no module).
- [ ] **Step 3: Implement** RFC 8032 section 5.1 (edwards25519, SHA-512 from hashlib, extended coordinates, point
  decoding with the square-root check). Module docstring credits RFC 8032. Verification must take < 0.2 s.
- [ ] **Step 4: Run** the same command — expected: all pass.

### Task 2: liveupdate core (no Qt)

**Files:**
- Create: `postterra_sketchmapper/liveupdate.py`
- Test: `tests/test_liveupdate.py`

**Interfaces:**
- Consumes: `ed25519.verify` (Task 1).
- Produces:
  - `BASE_URL = "https://github.com/Anthony03s/postterra-sketchmapper-updates/releases/download/live/"`,
    `base_url() -> str` (env `POSTTERRA_UPDATE_URL` wins), `PUBLIC_KEY: bytes` (placeholder all-zero until Task 9).
  - `class UpdateError(Exception)`.
  - `@dataclass(frozen=True) Manifest(format: int, build: str, version: str, commit: str, built_at: str,
    runtime_id: str, zip: str, size: int, sha256: str, setup: dict | None)`.
  - `parse_manifest(data: bytes, signature: bytes, public: bytes = None) -> Manifest` (raises UpdateError: bad
    signature, not JSON, format != 1, missing field, zip name not `app-<build>.zip` with only `[A-Za-z0-9._-]`).
  - `newer(m: Manifest, current_build: str | None) -> bool` — compares `built_at` (ISO UTC); None = always newer.
  - `install_dir() -> Path | None` — the folder holding `runtime\` and `app\` when this Python runs from
    `<install>\runtime` and the package from `<install>\app`; None for the dev copy.
  - `current_build(install: Path) -> dict | None` — reads `app\postterra_sketchmapper\BUILD.txt`
    (`build=`, `commit=`, `built_at=` lines).
  - `runtime_id(install: Path) -> str` — `runtime\runtime-id.txt` stripped, "" if missing.
  - `bad_builds(install) -> set[str]`, `mark_bad(install, build)` — `updates\bad.txt`, one build a line (the
    spec's `updates/bad` setting lives in this file instead, because the launcher writes it too).
  - `safe_unpack(zip_path: Path, dest: Path, max_bytes=64 * 2**20, max_files=5000) -> int` (files written).
  - `stage(install: Path, zip_path: Path, m: Manifest) -> Path` — checks size + sha256, unpacks into
    `app.next.tmp\`, renames it to `app.next\`, writes `app.next\READY` (the build) last; removes a stale
    `app.next\`/`app.next.tmp\` first.
  - `staged_build(install) -> str | None`, `clear_pending(install)`, `pending(install) -> bool`.
  - `carry_over(install)` — when `app.prev\` exists: copies `postterra_sketchmapper\icons\design_tiles\` and the
    Khubaib `cut\` folder (`khubaib.FIGURES / "cut"`, relative to the package) from `app.prev` into `app` where
    missing.
  - `hold_running_mutex() -> object | None` — `CreateMutexW(None, False, "Local\\PostTerraSketchMapper.App")`
    via ctypes; keep the handle for the process lifetime; None off Windows.

- [ ] **Step 1: Write the failing tests** (a test key from `ed25519.public_key(b"\x01" * 32)`):
  `test_good_manifest_parses`, `test_bad_signature_refused`, `test_wrong_format_refused`,
  `test_zip_name_with_slash_refused`, `test_never_takes_an_older_or_same_build` (same `built_at` → False, earlier →
  False, later → True), `test_dev_copy_is_not_an_install` (`install_dir()` is None in the test run),
  `test_unpack_refuses_dotdot_and_absolute`, `test_unpack_refuses_too_big` (65 MB of zeros → UpdateError, nothing
  left in dest), `test_stage_checks_sha` (wrong sha → UpdateError, no `app.next`), `test_stage_writes_ready_last`
  (READY holds the build; no `app.next.tmp` left), `test_bad_builds_round_trip`,
  `test_carry_over_copies_tiles_once`.
- [ ] **Step 2: Run** `python -m pytest tests/test_liveupdate.py -q` — expected: FAIL.
- [ ] **Step 3: Implement** in `postterra_sketchmapper/liveupdate.py` (stdlib only: json, hashlib, zipfile,
  shutil, ctypes).
- [ ] **Step 4: Run** the same command — expected: all pass.

### Task 3: Source-free package, build info, runtime id, Rust stamp

**Files:**
- Modify: `tools/build_package.py` (`build_app`, `build`, new helpers), `tools/build_rust.py`,
  `postterra_sketchmapper/ui/designs_panel.py:182-191` (`drawing_stamp`), `postterra_sketchmapper/feedback.py:212`
  (`app_version`), `.gitignore` (add `postterra_sketchmapper/_core.pyd.stamp`)
- Test: `tests/test_build_package.py` (add to it if it exists, else create), `tests/test_build_rust_stamp.py`

**Interfaces:**
- Produces (build_package.py): `build_app(out: Path, src: Path = APP)`;
  `make_sourceless(app_dir: Path, python: Path) -> int` (runs `python -m compileall -b -q -j 0
  --invalidation-mode unchecked-hash <app_dir>`, then deletes every `.py` that now has a `.pyc` beside it and every
  `__pycache__`; returns modules compiled; raises SystemExit naming the file if one fails to compile);
  `runtime_id(runtime: Path) -> str` (sha256 hex of `python <major.minor.micro>` plus sorted `name==version` of
  every `*.dist-info` in `runtime\Lib\site-packages`); `write_build_info(pkg: Path, build: str, commit: str,
  built_at: str)` (writes `BUILD.txt` as `key=value` lines); `build_stamp(commit: str, when: datetime) -> str` →
  `2026-12-10T1505Z-a1b2c3d`. `build()` writes `runtime\runtime-id.txt` and BUILD.txt (commit from
  `git rev-parse HEAD`, `-dirty` when the tree has changes) and calls `make_sourceless` after `compile_ahead`.
- Produces (build_rust.py): `rust_source_hash(crate: Path) -> str` (sha256 over sorted relative paths + bytes of
  `Cargo.toml`, `Cargo.lock` and every file under `src/`); `main()` writes `postterra_sketchmapper/_core.pyd.stamp`
  holding it after a successful copy.
- `drawing_stamp()`: for each name hash `root/name`, else `root/(name + "c")` (the legacy .pyc), else the name.
- `feedback.app_version()`: `"0.1.0"` in the dev copy; `"0.1.0 (build 2026-12-10 15:05, a1b2c3d)"` when BUILD.txt
  is beside the package.

- [ ] **Step 1: Write the failing tests:** `test_make_sourceless_leaves_no_py` (a temp package with two modules and
  a data file: after the call no `.py`, the `.pyc` beside, data file kept, `python -c "import pkg.mod"` with
  `cwd` at the temp root prints the module's value), `test_make_sourceless_names_a_broken_file`,
  `test_runtime_id_changes_with_a_library_version` (two fake `site-packages` trees),
  `test_build_stamp_format`, `test_rust_hash_changes_with_a_source_byte`,
  `test_drawing_stamp_follows_the_pyc_when_the_py_is_gone` (monkeypatched root),
  `test_app_version_shows_the_build` (BUILD.txt in a temp package dir; `feedback.app_version()` reads beside
  `Path(feedback.__file__)` — patch that).
- [ ] **Step 2: Run** `python -m pytest tests/test_build_package.py tests/test_build_rust_stamp.py -q` — FAIL.
- [ ] **Step 3: Implement** the interfaces above.
- [ ] **Step 4: Run** the same command plus `python -m pytest tests/test_designs_panel*.py tests/test_feedback*.py -q`
  — expected: all pass.

### Task 4: Launcher swap, roll-back, setup clean-up

**Files:**
- Modify: `tools/package/launcher.c`, `tools/package/setup.iss`, `tools/build_package.py` (only if
  `build_launchers` needs a new flag)
- Test: `tests/test_launcher_swap.py` (skips when MSVC can't be found the way `build_launchers` finds it)

**Interfaces:**
- Launcher, before loading Python, only when the start is an app start (`!(argc > 1 && python_flag(argv[1]))`):
  1. If `OpenMutexW(SYNCHRONIZE, FALSE, L"Local\\PostTerraSketchMapper.App")` succeeds: close it, skip steps 2-3.
  2. If `app.next\READY` exists: remove `app.prev` (recursive), `MoveFileExW(app, app.prev)`,
     `MoveFileExW(app.next, app)`; if the second move fails, move `app.prev` back to `app`. On success write
     `app\PENDING` = `0`.
  3. If `app\PENDING` exists: count ≥ 2 → move `app` → `app.bad`, `app.prev` → `app`, append the build from
     `app.bad\postterra_sketchmapper\BUILD.txt` (`build=` line) to `updates\bad.txt`, remove `app.bad`; else write
     count + 1.
  - Env `POSTTERRA_LAUNCHER_SWAP_ONLY=1`: do steps 1-3 and exit 0 without loading Python (tests only).
- setup.iss: delete `PrivilegesRequiredOverridesAllowed=dialog`; fix the header comment (per user only);
  `[InstallDelete]` and `[UninstallDelete]` add `{app}\app.next`, `{app}\app.next.tmp`, `{app}\app.prev`,
  `{app}\app.bad`, `{app}\updates`.

- [ ] **Step 1: Write the failing tests** (build the launcher into a temp folder with the build_package helper;
  fake `app\…\BUILD.txt` trees; run with `POSTTERRA_LAUNCHER_SWAP_ONLY=1`):
  `test_staged_update_is_swapped_in`, `test_failed_second_move_keeps_the_old_app` (a file in `app.next` held open
  with an exclusive handle), `test_two_failed_starts_go_back` (PENDING=2 → old app back, build in bad.txt),
  `test_good_start_count_rises_until_cleared`, `test_no_swap_while_the_app_is_open` (the test process holds the
  mutex via `liveupdate.hold_running_mutex()`), `test_python_flag_start_never_swaps` (`-c pass`),
  `test_setup_script_is_per_user_only` (text checks on setup.iss).
- [ ] **Step 2: Run** `python -m pytest tests/test_launcher_swap.py -q` — FAIL.
- [ ] **Step 3: Implement** in launcher.c (wide-char Win32 only, static CRT as now; a small recursive delete with
  `FindFirstFileW` / `RemoveDirectoryW`).
- [ ] **Step 4: Run** the same command — expected: all pass (or all skipped with the reason "no MSVC").

### Task 5: The publisher

**Files:**
- Create: `tools/publish_update.py`
- Test: `tests/test_publish_update.py`

**Interfaces:**
- Consumes: `build_package.build_app/make_sourceless/write_build_info/build_stamp/clean_env/runtime_id`,
  `build_rust.rust_source_hash`, `ed25519.sign/public_key`, `liveupdate.Manifest` field names.
- Produces:
  - `KEY_PATH = Path(os.environ["APPDATA"]) / "PostTerra SketchMapper" / "update-signing.key"`;
    `make_key() -> str` (refuses if the file exists; writes a random 32-byte seed hex; returns the public key hex).
  - `class Target` protocol: `assets() -> dict[str, int]` (name → id), `upload(name: str, data: bytes)`,
    `delete(asset_id: int)`. `GitHubTarget(token: str, repo="Anthony03s/postterra-sketchmapper-updates",
    tag="live")` (urllib, `uploads.github.com`), `FolderTarget(path)` (tests and the hidden-desktop check).
  - `token_from_git() -> str` (`git credential fill` with `protocol=https\nhost=github.com\n\n`; raises
    `PublishError("no GitHub sign-in")`).
  - `app_changed(repo, since: str | None, commit: str) -> bool` (`git diff --name-only since commit --
    postterra_sketchmapper`, excluding `*.md`; True when `since` is None).
  - `busy() -> str | None` (a `python` process whose command line has `pytest` or `build_package`; via
    `Get-CimInstance Win32_Process` once).
  - `prepare(repo, commit, work: Path) -> Path` — `git archive commit` into `work\src`, `build_app(work\app,
    src)`, `write_build_info` (build = `build_stamp(commit, now)`), `_core.pyd`: the working folder's when `_core.pyd.stamp == rust_source_hash(work\src\rust)`, else
    `cargo build --release` on `work\src\rust` (below-normal) — and returns `work\app`.
  - `check(app: Path, check_dir: Path, timeout=180) -> tuple[bool, str]` — `check_dir` holds the reference exe +
    `runtime\` (copied once per runtime id, see `reference_runtime()`); replaces `check_dir\app`; compiles with
    `make_sourceless(check_dir\app, check_dir\runtime\python.exe)`; runs `CHECK_CODE` through the exe with
    `clean_env` + `QT_QPA_PLATFORM=offscreen`. CHECK_CODE: QApplication + `gui.MainWindow()`,
    `win.project.add_building(shapely.box(0, 0, 12, 8), 6.0)`, one render, `Project.save(tmp)` then
    `Project.open(tmp)` has 1 building, close, print `UPDATE CHECK OK`. Returns (ok, last 20 lines). A
    `ModuleNotFoundError` in the output → (False, "needs a new setup: <module>").
  - `reference_runtime() -> Path` — `<app data>\live-update\reference\` (exe + runtime of the last `--setup`);
    before the first `--setup`, `dist\PostTerra SketchMapper`.
  - `pack(app: Path, out: Path) -> tuple[int, str]` — files in sorted order, fixed date 1980-01-01, deflate;
    returns (size, sha256).
  - `publish(repo: Path, target: Target, seed: bytes, check_fn=check) -> str` — the run: skip reasons
    ("unchanged", "busy: …", "not on master", "no reference runtime"), lock `.git/live-update.lock` (stale after
    15 min), `prepare`, `check_fn`, pack `check_dir\app` (the exact folder that passed the check), upload zip,
    then `manifest.json.sig`, then `manifest.json`, delete zips beyond the newest 3, write
    `.git/live-update.json` (`{"commit", "build"}`) only after the manifest upload. Every outcome one line in
    `.git/live-update.log`. Never logs the token or the seed.
  - CLI: `publish_update.py [repo]` (one run, GitHub target), `--make-key`, `--create` (makes the public repo with
    a README and the `live` release, idempotent), `--setup <exe>` (uploads the setup, copies its runtime as the new
    reference, adds `setup` to the manifest and re-signs), `--folder <path>` (FolderTarget, for checks).

- [ ] **Step 1: Write the failing tests** (FolderTarget, a fake `check_fn`, a temp git repo with a tiny package):
  `test_unchanged_commit_is_skipped`, `test_busy_pc_is_skipped`, `test_failed_check_uploads_nothing` (record
  unchanged, no assets), `test_upload_order_zip_sig_manifest` (FolderTarget records the order),
  `test_only_three_zips_kept`, `test_manifest_is_signed_and_parses` (`liveupdate.parse_manifest` with the test
  key), `test_pack_is_repeatable` (two packs of the same tree → same sha), `test_secrets_never_logged` (log has
  neither the token nor the seed hex), `test_make_key_refuses_to_overwrite`, `test_stale_lock_is_taken_over`.
- [ ] **Step 2: Run** `python -m pytest tests/test_publish_update.py -q` — FAIL.
- [ ] **Step 3: Implement** `tools/publish_update.py`.
- [ ] **Step 4: Run** the same command — expected: all pass.

### Task 6: Auto-sync starts the publisher

**Files:**
- Modify: `tools/autosync.py` (`run()`, new `_start_publisher`)
- Test: `tests/test_autosync.py` (add)

**Interfaces:**
- `_start_publisher(repo: Path) -> bool` — when `git config --bool autosync.publishUpdates` is `true` and the sync
  ended without an error or a conflict (the publisher itself skips an unchanged commit cheaply): `subprocess.Popen([pythonw_path(), str(repo / "tools" / "publish_update.py"),
  str(repo)], creationflags=NO_WINDOW | DETACHED_PROCESS | BELOW_NORMAL_PRIORITY_CLASS, close_fds=True)`; never
  waits; any error is logged, never raised. `run()` calls it after a successful sync.

- [ ] **Step 1: Write the failing tests:** `test_publisher_started_when_switched_on` (monkeypatched Popen records the
  call and flags), `test_publisher_not_started_by_default`, `test_publisher_error_never_breaks_the_sync`.
- [ ] **Step 2: Run** `python -m pytest tests/test_autosync.py -q` — FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the same command — expected: all pass.

### Task 7: The updater in the app

**Files:**
- Create: `postterra_sketchmapper/ui/updatechip.py`
- Modify: `postterra_sketchmapper/gui.py` (one line after `memorymeter.install(self)`:
  `updatechip.install(self)`; one line after `self.feedback_act = …` in the Help menu:
  `updatechip.add_help_items(self, m)`; the import beside `from .ui import memorymeter`)
- Test: `tests/test_ui_updatechip.py`

**Interfaces:**
- Consumes: `liveupdate.*` (Task 2), the status strip from `memorymeter.install` (`win.memory_meter.parent()`).
- Produces:
  - `class Updater(QObject)` — `__init__(win, install: Path, nam: QNetworkAccessManager | None = None)`;
    signals `ready(str)` (build), `setup_needed(str)` (url), `message(str)`; `check_now(manual=False)`;
    timer 5 min, first check 30 s after start; manual checks say "You have the newest version" /
    "Downloading the update…"; downloads to `<install>\updates\<zip>`, verifies and stages in a QThreadPool worker
    parented to the QApplication (never to the window); skips builds in `bad_builds`; a different `runtime_id` →
    `setup_needed(<base_url> + manifest.setup["file"])` when the manifest has a setup.
  - `class UpdateChip(QToolButton)` objectName `updateChip`, hidden until `ready` ("Update ready · Restart") or
    `setup_needed` ("New setup needed · Download"); click → restart (the window's normal close with the save
    question; on accepted close start `<install>\PostTerra SketchMapper.exe` detached) or open the URL.
  - `install(win) -> Updater | None` — only when `liveupdate.install_dir()` is not None; holds the mutex
    (`win._app_mutex`), runs `carry_over`, clears PENDING 10 s after the window shows; settings `updates/auto`
    (default true), `updates/last_check`; a folder it can't write → `message` "Updates need the per-user install:
    install the newest setup again." once per run, no more checks. Sets `win.updater`, `win.update_chip`.
  - `add_help_items(win, menu)` — "Check for updates" and a checkable "Get updates automatically"; in the dev copy
    the first says "The development copy doesn't update itself".

- [ ] **Step 1: Write the failing tests** (offscreen; a `http.server` thread on 127.0.0.1 serving a signed test
  manifest + zip; `install_dir` monkeypatched to a temp install; `liveupdate.PUBLIC_KEY` patched to the test key):
  `test_new_build_is_staged_and_the_chip_shows`, `test_same_build_does_nothing`,
  `test_cut_off_download_stages_nothing` (server sends half the bytes then closes),
  `test_bad_signature_is_ignored`, `test_other_runtime_offers_the_setup`,
  `test_read_only_install_says_so_once`, `test_auto_off_means_no_timer_checks`,
  `test_dev_copy_installs_nothing`, `test_pending_cleared_after_ten_seconds` (timer shortened by a module constant
  `CLEAR_PENDING_MS`). Real-app waits with QEventLoop + QTimer.singleShot, not QTest.qWait.
- [ ] **Step 2: Run** `python -m pytest tests/test_ui_updatechip.py -q` — FAIL.
- [ ] **Step 3: Implement** `ui/updatechip.py` and the three gui.py lines (re-read gui.py right before editing).
- [ ] **Step 4: Run** the same command plus `python -m pytest tests/test_ui_memorymeter.py -q` — all pass.

### Task 8: End to end on a hidden desktop

**Files:**
- Create: scratch only — `<scratch>\liveupdate_e2e.py` (not in the repo)

- [ ] **Step 1: Build a packaged folder from a copy** (no setup): copy the app folder to scratch without
  dist/build/.git/caches, `python tools/build_package.py --no-setup --no-zip` there (heavy job: check no other
  pytest/build runs first).
- [ ] **Step 2: Publish twice to a FolderTarget** served by `http.server` on 127.0.0.1, with a throw-away test key
  (the folder's `liveupdate.PUBLIC_KEY` patched in the scratch copy only): build A, then build B (a visible change:
  `BUILD.txt` differs).
- [ ] **Step 3: On a hidden desktop** (`hidden_desktop.py`), with `POSTTERRA_UPDATE_URL` at the server: start A,
  wait for the chip, click Restart, confirm the running build is B (`feedback.app_version()` printed by a probe) and
  `app.prev` holds A.
- [ ] **Step 4: Publish a broken build C** (its `__main__` raises at import), start twice: the launcher goes back to
  B, C is in `updates\bad.txt`, and the app never downloads C again.
- [ ] **Step 5:** Kill any leftover processes (check `Win32_Process` for the scratch exe), delete the scratch copy.

### Task 9: Go live

- [ ] **Step 1:** `python tools/publish_update.py --make-key`; put the printed public key into
  `liveupdate.PUBLIC_KEY`; run `python -m pytest tests/test_liveupdate.py tests/test_ui_updatechip.py -q`.
- [ ] **Step 2:** `python tools/publish_update.py --create` (the public repo + `live` release; the owner approved it
  on 12-10). Confirm with an unsigned `curl -sI` that the release page answers 200.
- [ ] **Step 3:** `git config autosync.publishUpdates true` in this PC's repo only; wait for the next auto-sync and
  read `.git/live-update.log`: "no reference runtime" until the first `--setup` is expected.
- [ ] **Step 4:** Update `README.md` (one short section: how updates work, where the key lives and that it must be
  kept, how to turn publishing off) and the memory file `sketchmapper-app.md`.
- [ ] **Step 5:** Tell the owner: installs from before this need one setup by hand; ask whether to build it now
  ("update"). When they say "update": the usual setup recipe, then `publish_update.py --setup <exe>`.
