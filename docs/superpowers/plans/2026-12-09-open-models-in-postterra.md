# Opening downloaded models in PostTerra Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A model file dropped on the PostTerra icon or window lands on the mouse in the open design; a second start hands its files to the open window instead of starting another copy.

**Architecture:** One no-Qt rule in `warehouse.py` decides "on the mouse or not" (`goes_on_mouse`). A light module `handoff.py` (QtCore + QtNetwork only, never QtWidgets) holds the per-user local-socket name, the sender used by `__main__.py` before the start card, and the `Listener` the main window runs. `MainWindow.open_dropped` is the one route used by start-up files, the hand-off and window drops.

**Tech Stack:** Python 3.13, PySide6 (`QLocalServer`/`QLocalSocket`), pytest (offscreen Qt).

**Spec:** `docs/superpowers/specs/2026-12-09-open-models-in-postterra-design.md`

## Global Constraints

- Nothing is written to the Windows registry; `tools/package/setup.iss` is unchanged.
- Files over 100 MB never go on the mouse (`PLACE_MAX = 100 * 1024 * 1024`); they open as today.
- Project files (`.ptsm`, `.vynl`) open exactly as today (they ask to save first).
- `handoff.py` must never import `PySide6.QtWidgets`, `pyvista`, `vtk` or `postterra_sketchmapper.gui`.
- The socket name never holds the Windows user name in plain text, and differs per `POSTTERRA_HOME`, so tests and
  the self-test never talk to a real running PostTerra.
- Tests: no network, never the real profile (conftest sets `POSTTERRA_HOME`), offscreen Qt (`qapp` fixture).
- Don't touch `ui/appearance.py` or `ui/theme_studio.py`.
- Commit each task with the trailer `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`; push after the last.

## Review Focus

1. A path with spaces and non-ASCII letters (`Kerusi ruang tamu (1) — café.skp`) must arrive intact → Task 2 test.
2. Several files dropped on the icon at once must all arrive, in order → Task 2 and Task 3 tests.
3. PostTerra minimised in the taskbar must come back up when a file is handed to it → Task 3 test.
4. Two copies starting at the same moment must not both listen on the name → Task 2 test.
5. Junk or an endless line from another program on the PC must be ignored, and the app keeps listening → Task 2 test.

---

### Task 1: The "on the mouse" rule

**Files:**
- Modify: `postterra_sketchmapper/warehouse.py` (constants near `MAX_FILE`; the function after `_kmz_model`)
- Test: `tests/test_open_dropped.py` (new)

**Interfaces:**
- Produces: `warehouse.PLACE_MAX: int`, `warehouse.goes_on_mouse(path) -> bool`

- [ ] **Step 1: Write the failing tests** in `tests/test_open_dropped.py` (no Qt), each making files in `tmp_path`:

```python
from postterra_sketchmapper import warehouse as wh

def test_a_small_model_goes_on_the_mouse(tmp_path):          # chair.skp, chair.glb, chair.obj (a few bytes each)
    assert all(wh.goes_on_mouse(p) for p in (skp, glb, obj))

def test_a_model_over_100_mb_does_not(tmp_path):              # city.obj truncated to PLACE_MAX + 1 bytes
    assert wh.PLACE_MAX == 100 * 1024 * 1024 and not wh.goes_on_mouse(big)

def test_a_gltf_does_not_it_needs_the_files_beside_it(tmp_path):
    assert not wh.goes_on_mouse(gltf)

def test_a_zip_goes_only_with_a_model_inside(tmp_path):       # zip with "chair/chair.obj"; zip with "readme.txt"
    assert wh.goes_on_mouse(with_model) and not wh.goes_on_mouse(without)

def test_a_kmz_goes_only_with_a_dae_model_inside(tmp_path):   # kmz with doc.kml + models/house.dae; kmz with doc.kml only
    assert wh.goes_on_mouse(with_dae) is (".dae" in wh._model_exts()) and not wh.goes_on_mouse(places_only)

def test_scans_drawings_projects_folders_and_broken_files_do_not(tmp_path):
    # scan.las, plan.dxf, site.ptsm, a folder "site.gdb", a missing path, "broken.zip" holding b"not a zip"
    assert not any(wh.goes_on_mouse(p) for p in (las, dxf, ptsm, gdb_folder, missing, broken_zip))
```

- [ ] **Step 2: Run them to verify they fail**

Run: `python -m pytest tests/test_open_dropped.py -q`
Expected: FAIL with `AttributeError: module 'postterra_sketchmapper.warehouse' has no attribute 'goes_on_mouse'`

- [ ] **Step 3: Implement `goes_on_mouse(path) -> bool` and `PLACE_MAX` in `warehouse.py`**

True only for an existing regular file of at most `PLACE_MAX` bytes that is: a suffix in `_model_exts()` other than
`.gltf`; a `.zip` whose member names include one with a suffix in `INSIDE_ZIP`; or a `.kmz` holding a `.dae` member
while `.dae` is in `_model_exts()`. Read zip member names only (`ZipFile.namelist()`), never extract;
`zipfile.BadZipFile` / `OSError` → False.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `python -m pytest tests/test_open_dropped.py tests/test_warehouse.py -q`
Expected: all pass

- [ ] **Step 5: Commit** — `git commit -m "Dropped files: one rule for which models go on the mouse"`

### Task 2: The hand-off module

**Files:**
- Create: `postterra_sketchmapper/handoff.py`
- Test: `tests/test_handoff.py` (new)

**Interfaces:**
- Produces:
  - `MAX_MESSAGE = 64 * 1024`, `MAX_PATHS = 32`
  - `server_name(home: str | None = None) -> str`: `"postterra-" + sha256(f"{user}\n{home}")[:16]`, with *home*
    defaulting to `os.environ.get("POSTTERRA_HOME", "")` and *user* from `getpass.getuser()` ("" if it fails)
  - `file_args(argv: list[str], cwd: str | None = None) -> list[str]`: `[]` when `"--selftest"` is in *argv*; else
    every `argv[1:]` item not starting with `"-"`, made absolute against *cwd* (default `os.getcwd()`), kept when it
    exists (files and folders such as a `.gdb`)
  - `allow_foreground() -> None`: Windows only, `ctypes.windll.user32.AllowSetForegroundWindow(-1)`; never raises
  - `send(paths: list[str], name: str, wait_ms: int = 2000) -> bool`: connect (500 ms), `allow_foreground()`, write
    `json.dumps(paths) + "\n"` as UTF-8, True only when the reply line is `ok`
  - `hand_over(argv: list[str]) -> bool`: `paths = file_args(argv)`; `bool(paths) and send(paths, server_name())`
  - `class Listener(QtCore.QObject)`: `__init__(self, name: str, on_paths, parent=None)`; `start() -> bool`;
    `close() -> None`. `on_paths(list[str])` is called once per accepted message, in a `QTimer.singleShot(0, …)`
    after the reply is written.

Listener rules: `start()` returns False without listening when something already answers on *name* (a 200 ms
connect probe); otherwise `UserAccessOption`, `listen(name)`, and on failure `QLocalServer.removeServer(name)` and
one more `listen`. Per connection: more than `MAX_MESSAGE` bytes without a newline, or a line that is not a JSON list
of at most `MAX_PATHS` strings → disconnect, no reply, `on_paths` not called. Keep the strings that exist
(`os.path.exists`); none left → reply `no`; else reply `ok` and call `on_paths(kept)`.

- [ ] **Step 1: Write the failing tests.** The sender runs in a subprocess (`python -c` calling `handoff.send`) while
  the test pumps `qapp.processEvents()` until it exits (30 s cap), because a blocking client in the server's own
  thread would never get its reply.

```python
def test_files_handed_over_arrive_in_order_with_any_name(qapp, tmp_path):     # Review Focus 1 and 2
    # a.skp and "Kerusi ruang tamu (1) — café.skp" in tmp_path; Listener on server_name(str(tmp_path)) collects
    assert child.returncode == 0 and child_printed == "True"
    assert got == [[str(a), str(cafe)]]

def test_nobody_listening_gives_up_quickly(tmp_path):
    t = time.perf_counter()
    assert handoff.send([str(f)], handoff.server_name(str(tmp_path))) is False
    assert time.perf_counter() - t < 1.5

def test_files_that_no_longer_exist_are_refused(qapp, tmp_path):              # sender gets False, on_paths not called
def test_junk_and_an_endless_line_are_ignored_and_it_keeps_listening(qapp, tmp_path):   # Review Focus 5
    # raw b"not json\n", then MAX_MESSAGE + 1 bytes with no newline, then a valid send: only the valid one arrives
def test_a_second_listener_on_the_same_name_does_not_start(qapp, tmp_path):   # Review Focus 4
    assert first.start() is True and second.start() is False

def test_the_name_is_per_profile_and_hides_the_user_name(tmp_path):
    assert handoff.server_name("a") != handoff.server_name("b")
    assert getpass.getuser().lower() not in handoff.server_name("a").lower()

def test_start_up_files_are_absolute_and_existing_and_never_for_the_self_test(tmp_path):
    assert handoff.file_args(["x", "chair.skp", "--graphics=low", "gone.skp"], cwd=str(tmp_path)) == [str(chair)]
    assert handoff.file_args(["x", "--selftest", str(chair)]) == []
```

- [ ] **Step 2: Run them to verify they fail**

Run: `python -m pytest tests/test_handoff.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'postterra_sketchmapper.handoff'`

- [ ] **Step 3: Implement `postterra_sketchmapper/handoff.py`** as the Interfaces block says; imports: standard
  library, `PySide6.QtCore`, `PySide6.QtNetwork` only.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `python -m pytest tests/test_handoff.py -q`
Expected: all pass

- [ ] **Step 5: Commit** — `git commit -m "Hand-off: a second start passes its files to the open PostTerra"`

### Task 3: The main window takes dropped and handed-over files

**Files:**
- Modify: `postterra_sketchmapper/gui.py` (`MainWindow` beside `open_data`; `dropEvent`; `main()`)
- Test: `tests/test_open_dropped.py` (window tests; fixture as `tests/test_face_style_speed.py::win`)

**Interfaces:**
- Consumes: `warehouse.goes_on_mouse` (Task 1); `handoff.Listener`, `handoff.server_name` (Task 2);
  `bring_in_warehouse_file(path, origin="a file", quiet=False)` (ui/warehousetools.py)
- Produces: `MainWindow.open_dropped(path) -> None`, `MainWindow.come_forward() -> None`,
  `MainWindow.take_handed_over(paths: list[str]) -> None`, `MainWindow.listen_for_handoff() -> bool`

- [ ] **Step 1: Write the failing tests** (record calls by monkeypatching `win.bring_in_warehouse_file` and
  `win.open_data` on the instance):

```python
def test_a_dropped_small_model_goes_on_the_mouse_and_the_rest_opens_as_before(win, tmp_path):
    win.open_dropped(str(chair_skp)); win.open_dropped(str(scan_las)); win.open_dropped(str(site_ptsm))
    assert placed == [str(chair_skp)] and opened == [str(scan_las), str(site_ptsm)]

def test_a_model_dropped_on_the_window_goes_on_the_mouse(win, tmp_path):
    win.dropEvent(QtGui.QDropEvent(QtCore.QPointF(5, 5), Qt.CopyAction, mime_with_url(chair_skp),
                                   Qt.LeftButton, Qt.NoModifier))
    assert placed == [str(chair_skp)]

def test_handed_over_files_bring_a_minimised_window_up_and_arrive_in_order(win, tmp_path):   # Review Focus 2, 3
    win.show(); win.showMinimized(); qapp.processEvents()
    win.take_handed_over([str(chair_skp), str(car_glb)])
    assert not win.isMinimized() and placed == [str(chair_skp), str(car_glb)]

def test_the_window_listens_under_this_profiles_name(win):
    assert win.listen_for_handoff() is True and win._handoff is not None
```

- [ ] **Step 2: Run them to verify they fail**

Run: `python -m pytest tests/test_open_dropped.py -q`
Expected: the four window tests FAIL with `AttributeError: 'MainWindow' object has no attribute 'open_dropped'`

- [ ] **Step 3: Implement in `gui.py`**
  - `open_dropped(path)`: `wh.goes_on_mouse(path)` → `self.bring_in_warehouse_file(path)`, else
    `self.open_data(str(path))` (import `from . import warehouse as wh`).
  - `come_forward()`: clear `WindowMinimized` from `windowState()` keeping maximised, `raise_()`, `activateWindow()`.
  - `take_handed_over(paths)`: `come_forward()`, then `open_dropped` for each path in order, each through `_guard`.
  - `listen_for_handoff()`: `self._handoff = handoff.Listener(handoff.server_name(), self.take_handed_over, self)`;
    return `self._handoff.start()`.
  - `dropEvent`: the non-picture `self.open_data(str(p))` becomes `self.open_dropped(str(p))`.
  - `main()`: `win.listen_for_handoff()` right after `win.showMaximized()`; the start-up file loop calls
    `win.open_dropped(arg)` instead of `win.open_data(arg)`.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `python -m pytest tests/test_open_dropped.py tests/test_warehouse.py tests/test_ui_warehouse.py -q`
Expected: all pass

- [ ] **Step 5: Commit** — `git commit -m "Models dropped on PostTerra or its window land on the mouse in the open design"`

### Task 4: A second start hands over before anything heavy loads

**Files:**
- Modify: `postterra_sketchmapper/__main__.py` (before the start card), `README.md` (line 20)
- Test: `tests/test_handoff.py`

**Interfaces:**
- Consumes: `handoff.hand_over(argv) -> bool`, `handoff.Listener`, `handoff.server_name` (Task 2)

- [ ] **Step 1: Write the failing test.** A subprocess runs the package's `__main__` through `runpy` with
  `POSTTERRA_HOME` set to the test's profile and `sys.argv = ["postterra_sketchmapper", str(chair)]`, catches
  `SystemExit`, and prints `json.dumps({"code": …, "widgets": "PySide6.QtWidgets" in sys.modules,
  "pyvista": "pyvista" in sys.modules})`; the test's `Listener` listens on `server_name(that profile)`:

```python
def test_a_second_start_hands_its_file_over_without_loading_the_app(qapp, tmp_path):
    assert result == {"code": 0, "widgets": False, "pyvista": False}
    assert got == [[str(chair)]]
```

- [ ] **Step 2: Run it to verify it fails**

Run: `python -m pytest tests/test_handoff.py::test_a_second_start_hands_its_file_over_without_loading_the_app -q`
Expected: FAIL (`widgets` is True: today `__main__` loads the start card, and `got` stays empty)

- [ ] **Step 3: Implement** — first lines of `__main__.py` after `import sys`:
  `from .handoff import hand_over` / `if hand_over(sys.argv): raise SystemExit(0)` with a comment saying the open
  PostTerra took the files. README line 20: dropping a model on the `.bat` (or the window) puts it on the mouse in
  the open design, and an open PostTerra takes it instead of a second copy starting.

- [ ] **Step 4: Run the hand-off and window tests, then both suite passes**

Run: `python -m pytest tests/test_handoff.py tests/test_open_dropped.py -q`, then
`python -m pytest -q --ignore=tests/test_ui_cut.py` and `python -m pytest -q tests/test_ui_cut.py`
Expected: all pass

- [ ] **Step 5: Commit, then fetch, rebase, re-run the two suite passes and push** —
  `git commit -m "A second start hands its files to the open PostTerra before the 3D engine loads"`;
  `git fetch`; `git rebase --autostash -X ignore-cr-at-eol origin/main`; tests;
  `git push origin main`; `git push mine origin/main:refs/heads/main`
