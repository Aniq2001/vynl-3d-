# A roof of its own: free unless locked (14 Dec)

Owner, word for word: "make sure the roof can be edit height/width and can be pull and push. dont make it stick with
blocks unless user lock it with block".

Until now (roof pieces, 10 Dec) every roof piece was fitted to its walls again whenever they changed, and Move, Scale
and Push/Pull on a selected roof acted on the whole building. Now a roof is **free** unless the user **locks** it.

## The lock

- `RoofSpec.locked` (False = free). It rides with the roof's settings, so it survives Move, Scale, a hand edit, a new
  type picked in the Roof tool, Undo and saving.
- Saved only when True: a file with free roofs is byte for byte what it was before.
- **Old files open with free roofs.** Nobody could lock a roof before, and the owner's rule is "not stuck unless the user
  locks it". They look exactly the same when opened (roof pieces are saved as they are, never rebuilt on open); only a
  later wall change differs: the roof stays put.
- Lock / unlock: the roof's right-click menu ("Lock roof to walls", a tick) and Entity Info (a "Locked to walls" box,
  for the selected roof and for its building). One undo step each. Locking fits the roof onto its walls at once.
- A locked roof behaves exactly as before: fitted to its walls whenever they change, and Move / Scale / Push/Pull with
  it selected act on the whole building.

## A free roof when the walls change

- Walls raised, lowered, pushed, pulled, curved or a wall length typed: the roof stays exactly where it is. Raised walls
  go up into it; lowered walls leave a gap. Lock it to fit it back on.
- The whole building moved, turned, mirrored, scaled or copied (the walls clicked, not the roof): the roof goes with it,
  locked or not. It is one item in the building list.
- Roof tool settings (pitch, overhang, ...) and a new type are made on the roof's own footprint and height, so a moved
  or resized roof stays where it is.

## The roof selected on its own (Select: a click on the roof)

- **Labels** (click to type, as a building's size labels): `ridge` = height (a flat roof: `thick`), new `width` and
  `length` (eaves to eaves, across and along the ridge), `pitch` and `eaves` (overhang).
  - Height: a sloping roof's ridge over its eaves (rise); a flat roof's thickness; a hand-made roof stretched up from
    its eaves. Works locked or free.
  - Width / length: the roof stretched about its middle; its overhang and ridge height stay. A locked roof refuses
    ("its walls set its size: unlock it first").
- **Move** (Select drag, Move tool, arrow keys, Ctrl+Up / Down), **Rotate** and **Scale** (drag and stretch grips): the
  free roof alone. A roof made from settings stays a roof made from settings (a stretch builds it again on the
  stretched footprint).

## Push/Pull on a free roof (selected or not): the walls never change

- A face looking up (a slope, a flat top): drag up or down. Sloping roof: the ridge up or down (its height); flat roof:
  thicker or thinner; hand-made: stretched up from its eaves.
- A side face (a fascia, a gable end): that side of the roof out or in; the other side stays.
- The underside: pushed as a hand edit of the roof, as before.
- Typed distances and the double-click repeat do the same. A locked roof: as before.

## Where

`roofs.py` (the flag), new `roof_alone.py` (sizes, stretch, push: no Qt), `project.py` (roof pose, lock, sizes, push,
refit skips free roofs), new `ui/roofobject.py` (labels typed, roof-alone drags, menu, Entity Info), with one-line hooks
in `gui.py`, `ui/sizeboxes.py`, `ui/selectmove.py`, `ui/scalegrips.py`, `ui/facetools.py`, `ui/sketchup_extras.py`,
`ui/tray.py`.
