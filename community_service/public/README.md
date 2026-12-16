# SketchMapper community presets

Doors, windows, ready buildings, whole components, materials and themes that SketchMapper users have shared.
Open **Designs > Community** in PostTerra SketchMapper to look through them and add one to your model.

## What is here

- `index.json`: the list the app reads (name, kind, category, author, picture, file, size and sha256 of each preset).
- `presets/<id>/<id>.ptpreset`: the preset itself, a zip of data only (JSON, pictures and mesh arrays; never code).
- `presets/<id>/thumb.png`: its picture.

Nothing here is edited by hand: presets come in through **Share to the community** in the app, an automatic check
makes sure each one is data only and within the limits, and the files are written by the publish job. Nobody looks at
them first, so please say when one should not be here (see **Taking a preset down**).

## Licence

Every preset is shared by its author under **CC0 1.0** (public domain): use it for anything, with no need to ask
or to credit anyone. Authors confirm, when they share, that the work is their own.

## Taking a preset down

If a preset is yours and should not be here, or breaks a rule, choose **Report…** in its ⋯ menu in the app, or open an issue in this repository with the preset's
id (from `index.json`). Once it is taken down, the app drops it from the list, and deletes any downloaded copy, the
next time it refreshes.
