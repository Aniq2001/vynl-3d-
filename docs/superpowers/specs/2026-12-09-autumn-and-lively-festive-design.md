# Autumn theme, and livelier festive themes

Approved by the user on 12-09 ("Yes, go ahead"), after asking "make it come on by itself in April also make an autumn
design" and "make some update on every festive design so it can be more interactive and best look design".

## Intent
A seventh seasonal theme, Autumn, built like Sakura. And every festive theme (Chinese New Year, Hari Raya, Gawai,
Halloween, Christmas, Sakura, Autumn) becomes something you can play with and looks richer, without ever getting in
the way of work or slowing the app.

## Autumn
- Warm cream and amber colours on a light base, a burnt-orange accent.
- **Falling leaves** (`leaves` switch, beside `snow` and `petals`): maple leaves in red, orange, gold and brown tumble
  down where the snow and petals fall (bars, rails, panel cards, command bar, dialogs), never over the 3D view.
- A maple branch with autumn leaves hangs from the top bar (like the lanterns); a small orange-red maple tree with a
  few fallen leaves stands in the bottom row. Khubaib keeps his polo.
- On the calendar: **all of November** (day 1 November for the shared-month rule).
- Theme studio: a "Falling leaves" extra and "Autumn" as a decoration.

## Livelier, for all seven
- **Falling things react to the mouse**: snow, petals and leaves swirl aside round the pointer as it moves over the
  bars and panels. The pointer is read once per frame by the festive clock.
- **Depth and wind**: a few bigger, softer flakes, petals or leaves in front and fainter ones behind; a gentle wind
  that changes now and then moves them, the nearer ones more.
- **Decorations you can play with**: pointing at a hanging decoration (lantern, ketupat, jack-o'-lantern, blossom or
  maple branch) or a prop in the bottom row makes it swing or wobble. Clicking one sets off something small:
  Chinese New Year gold sparks; Hari Raya gold sparkles; Gawai the beads shimmer; Halloween the pumpkin glows and the
  bats fly out; Christmas sparkles, and the lights run a chase; Sakura a gust of petals; Autumn a gust of leaves.
- **Clicks stay safe**: only the decoration itself takes the click (hanging items sit in free space, props in their
  own place in the status row); every control works exactly as before. With animations off or Low graphics, nothing
  reacts and clicks fall through as today.
- **A welcome moment**: when a festive theme comes on (picked or by the calendar) a two-second flourish: fireworks
  with the dragon, sparkles round the ketupat, the beads shimmer, the bats fly, a snow flurry and a light chase, a
  petal or leaf gust.
- **Better looks**: lanterns, pelita, pumpkins and bulbs glow softly on dark backdrops; the bottom-row props are
  bigger (the row's height) and more detailed.
- Everything stops when animations are off or graphics are Low, as now; the 3D view never renders for any of it.

## Halloween ghosts (asked 12-09 during the build: "for halloween can you make ghost fade in and fade out")
- Small white sheet ghosts float where the snow falls (bars, rails, panel cards, command bar, dialogs), never over
  the 3D view. Each fades in, drifts slowly upward and sideways for a few seconds, fades out, and turns up somewhere
  else a little later. Shy: one near the pointer fades away faster.
- A `ghosts` switch like `snow`; the Halloween preset has it on; the Theme studio offers "Ghosts" as an extra.
- (Builder's calls: how many, their size, timing, see-through-ness.)

## Approaches
1. *Extend the festive machinery* (chosen): the same clock, paint hooks, stage and props; effects are short-lived
   records painted by the stage, props, lights and beads; the pointer and gusts are module state read per frame.
   Cheap, and own themes and shared presets get it all for free.
2. *A separate effects overlay over the whole window* (rejected): one more full-window layer repainting at 20 fps over
   every control, and clicks would need routing through it.
3. *Pre-rendered animations (GIF/sprites)* (rejected): fixed sizes, blurry on high-DPI screens, no reaction to the
   pointer.

## Left to the builder
Leaf shape and colours, effect particle counts, durations (about 1-2 s), swing size, glow strength, the props' exact
height and new details, wind strength; how clicks reach the stage (event filters on the band's own containers, never
an app-wide filter).
