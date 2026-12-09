# Opening downloaded models in PostTerra — design (short)

## Intent

People find a model on SketchUp's 3D Warehouse (or anywhere else), download it, and want it in the design they
have open in PostTerra, without first opening the 3D Warehouse window. Aniq: "when the user install the model its
can be open the model using this application also", and the model should go "into that design".

## Goals

- **Drop a model file on the PostTerra icon** (`PostTerra SketchMapper.bat`, the packaged `.exe`, or a shortcut to
  either): the model lands **on the mouse in the open design**, ready to place, exactly like a 3D Warehouse download
  today (`bring_in_warehouse_file`), and it is kept under *Downloaded* in the 3D Warehouse window.
- **PostTerra already open:** the file goes to that window. No second copy starts. The window comes to the front.
- **PostTerra not open:** it starts as usual, and the model is on the mouse in the new design.
- **Dropping a model on the open window** follows the same rule (my call: one rule everywhere, so the icon and the
  window never behave differently).

## Non-goals

- No Windows file-type sign-up: no "Open with" entry, no double-click default, nothing written to the registry, and
  the setup (`tools/package/setup.iss`) is unchanged. Aniq picked this ("Way 3").
- No Downloads-folder watching beyond what the 3D Warehouse window already does.
- No new file formats.

## Anti-goals

- A second PostTerra window starting while one is open.
- Losing work: a project file (`.ptsm`, `.vynl`) still asks to save first, exactly as today.
- A city scan or another huge model stuck on the mouse.

## Approaches

1. The setup and the app both sign PostTerra up for "Open with", plus hand-off to the open window. Covers everyone,
   most work.
2. The setup only, plus hand-off. Copies run from the `.bat` (Aniq's, Anthony's) never get it.
3. **Hand-off only, no Windows sign-up (picked).** Smallest; works by dropping on the icon or window. Right-click ›
   Open with and double-click don't offer PostTerra.

## Where a file goes (one function used by start-up arguments, the hand-off and window drops)

| File | Goes |
|------|------|
| `.ptsm`, `.vynl` | open the project, as today |
| a model file the app reads (`MODEL_EXTS`: `.skp .glb .gltf .obj .stl .ply .off .3mf .dae`) up to 100 MB (my call) | on the mouse in the open design, kept under *Downloaded* |
| the same, over 100 MB | the import window, as today (`import_model_dialog`) |
| `.zip` with a model inside (`warehouse.INSIDE_ZIP`) | on the mouse; a zip without one: as today |
| `.kmz` with a `.dae` model inside | on the mouse; otherwise Anthony's map import, as today |
| anything else (scans, DXF, GDB, SLPK, pictures, presets) | as today (`open_data`, picture drops) |

## Hand-off (how a second start reaches the open window)

- The main window listens on a `QLocalServer` named for this Windows user (`UserAccessOption`), started once the
  window is up.
- `__main__.py`, **before** the start card and the 3D engine load, and only when the command line holds file paths
  (not `--selftest`): connect with `QLocalSocket`; if someone answers, call `AllowSetForegroundWindow(ASFW_ANY)`,
  send the absolute paths (one UTF-8 JSON line), wait up to 2 s for "ok", and exit 0. Nobody answers: start as usual.
- The open window takes only paths to existing files, shows itself (restored if minimised, raised, activated) and
  sends each path through the function above.

## Left to the builder

The socket name, the exact message format, how the tests fake a second start, and whether a self-test check is
worth adding. Tests make no network calls and never touch real settings (`POSTTERRA_HOME`).
