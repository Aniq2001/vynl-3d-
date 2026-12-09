# A pet in the status row (12-09)

**Why:** the owner wants a small companion idling in the bottom row of the window, a cat, a dog or a penguin,
chosen in Customize. Some users don't want one, so it can be switched off. **The owner's call: off by default.**

## What the person sees
- **Where:** the pet lives in the status row (the bottom band with "Memory …"), in the free stretch between the end
  of the status message and the right corner, where the festive props and the size grip are.
  - It is small: about 22 px tall, drawn in the app's flat style with a thin outline, so it reads on light and dark themes.
- **Idling:** it sits and blinks (a cat swishes its tail, a dog wags, a penguin sways), looks round, now and then
  strolls a few steps along the row, and after a long quiet spell naps with a small "z".
- **Pointer and clicks:** when the pointer comes near, it looks at it (and wakes up). A click makes it do a happy hop
  with a small heart.
- **Settings:** Customize theme… › **Extras** has a **Pet** section:
  - "A pet in the status row" (on/off), off by default;
  - Cat / Dog / Penguin.

  It is one setting for the whole app, not per theme: it stays when the calendar changes the theme. It is remembered,
  and the studio's Undo changes covers it like the other layout switches.

## Never in the way
- It never covers the memory reading, a status message, the festive props or the size grip.
  - A long message pushes it to the right.
  - If the free stretch is too narrow for it, it is not shown.
- It is hidden in Present, because the status row is hidden there.
- It stands still (a sitting pet, no timer) when animations are off, graphics are Low or Balanced, or the app is in
  the background or minimised. Otherwise one small timer runs at 15 frames a second and repaints only the pet's own box.

## Approaches
1. **Chosen:** its own widget, a child of the status bar, moved along the free stretch, with its own timer.
   - Independent of the festive clock, which runs only for festive themes.
2. **Rejected:** a festive prop. Props belong to a theme, and the pet must not change with the theme.
3. **Rejected:** an overlay over the whole window. That is more work to keep off the controls, for nothing gained.

## Left to the builder
- The exact drawings, timings and colours.
- Where the code lives: `ui/pet.py` (the widget and its behaviour) and `ui/pet_art.py` (the drawings).
- How the settings are stored: `store.pet()` / `store.set_pet()`, carried in the window's layout dict as `pet` and
  `pet_kind`.

## Second round (12-09, the owner: "make it bit bigger ... make it walk left right, sleep and playing")
- **Bigger:** the drawing is 28 px tall (was 20). While the pet shows, the status row is at least 34 px tall; it goes
  back to its own height when the pet is switched off.
- **The whole stretch is the pet's:** the widget covers the free stretch, and the pet and its toy move inside it.
  Each tick repaints only where they were and where they are now.
- **Walks left and right:** strolls go 60-350 px, at 22 px/s, mostly the other way from the last stroll. After 15 s
  of sitting about, it goes for a stroll.
- **Plays:** at least every 40 s it fetches its toy: a ball of yarn (cat), a tennis ball (dog) or a snowball
  (penguin).
  - A game is 2-4 rounds. In each round it does a play bow and pats the toy, which rolls off, slows and bounces back
    off the ends of the stretch. Then it runs after the toy (the penguin slides on its belly).
  - After the last round the toy fades away. A click or a corner ends the game early.
- **Sleeps** after 35-55 s awake, for 18-35 s, with a "z". The pointer or a click wakes it.
