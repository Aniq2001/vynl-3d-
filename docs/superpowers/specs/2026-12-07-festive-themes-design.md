# PostTerra SketchMapper: Festive themes (Khubaib's outfits, decorations, the CNY dragon)

Status: approved by the user, 12-07. Builder check done; its one open question answered by the user (§4).

## 1. Intent

User, 12-07: *"here the the char theme and make theme for sketchmapper based on this char design. for cny theme make
the dragon animation like i draw in second images"*.

- **The character sheet** (`docs/superpowers/specs/2026-12-07-festive-themes/character_sheet.png`, 1280 x 353) shows Khubaib, the app's greeter, in five festival outfits, each with its props:

  | Festival | His outfit | Props on the sheet |
  |---|---|---|
  | Chinese New Year | red changshan, black trousers | a lantern on a stick in his hand; hanging lanterns; mandarin oranges; a red packet |
  | Halloween | vampire cape over his PostTerra polo | a pumpkin bucket in his hand; bats; pumpkins |
  | Hari Raya | blue baju Melayu, songkok, samping | a ketupat in his hand; a crescent moon and star; pelita (oil lamps on bamboo) |
  | Gawai | Iban/Dayak dress, hornbill-feather headdress | rice stalks in his hand; a tajau (jar) and rice stalks |
  | Christmas | Santa hat and scarf over his polo | a gift in his hand; a tree; gifts; snowflakes |

- **The second picture** (`docs/superpowers/specs/2026-12-07-festive-themes/dragon_wave.webp`, the app's window) has an orange wave drawn across the top bar and the view
  tab row, from near the *3D* tab on the left to near *Fit* on the right: the path the CNY dragon flies.
- **Why:** PostTerra is in Kuching, Sarawak. These are the festivals its users celebrate. The themes let the app, and its
  mascot, dress for the season.

**Decided by the user:**
- **A:** Khubaib in the 3D view wears the theme's outfit. This is a deliberate exception to the 12-05 rule that themes
  dress the UI only. Nothing else in the 3D view changes.
- **Approach 1:** grow the existing theme system (`ui/appearance.py` presets, `ui/festive.py` extras, the Theme studio).
  Decorations and the dragon are drawn in code, not pasted from the sheet.

## 2. Goals

- Five festive presets in the theme picker: **Chinese New Year, Hari Raya, Gawai, Halloween, Christmas**. Christmas
  already exists; it gains the sheet's touches.
- Each festive preset brings:
  - its colours (from the outfit);
  - its decorations, moving gently;
  - Khubaib's outfit in the 3D view.
- Chinese New Year: a dragon flies along the user's wave.
- Own copies made in the Theme studio keep the decorations, the outfit and the dragon. The studio's Extras tab
  controls them.

## 3. Non-goals

- Switching theme by itself on festival dates. *(my call; the user may ask later)*
- More festivals (Deepavali, Mid-Autumn...). Each is one more preset later.
- Changing the 3D view's buildings, ground, sky or grid.
- Sounds.

## 4. Anti-goals (a failure even if it works)

- A decoration covers a button or field, or catches a click.
- The 3D view redraws because something moves.
- The app gets slow, or text gets hard to read.
- Khubaib in costume ends up in a saved design or a 3D file (GLB, KMZ, SKP, ...). *(my call: the outfit is a seasonal
  screen touch)*
- **Pictures show the screen.** Decided by the user, 12-07: Present mode (F5) and saved pictures (*Save picture*,
  *Save screenshot…*) show exactly what is on screen, the outfit, decorations and dragon included. Nothing undresses
  him for a picture; to leave the costume out, the user switches to Light first.

## 5. The presets

Colours are sampled from the sheet *(my calls; the builder may nudge them for readability, text vs panel >= 4.5 : 1)*.

| Preset | Base | Accent | Highlight | Panel | Backdrop | Blobs | Extras |
|---|---|---|---|---|---|---|---|
| Chinese New Year | light | #c8102e red | #e0a526 gold | #fff6ee | #fde8dc | red, gold, orange, pink | decor cny, outfit cny, dragon |
| Hari Raya | light | #2f5fbd royal blue | #d4a017 gold | #f7f9ff | #e7eefc | blue, gold, ketupat green, pale blue | decor raya, outfit raya |
| Gawai | dark | #c0392b bead red | #e9c46a rice gold | #2a1d17 | #150e0a | tajau brown, bead red, rice gold, forest green | decor gawai, outfit gawai |
| Halloween | dark | #e8731a pumpkin | #8a5cc9 purple | #1c1620 | #0f0b12 | orange, purple, deep red, moss green | decor halloween, outfit halloween |
| Christmas | (unchanged) | | | | | | + decor christmas, outfit christmas; snow, lights, caps, star stay |

- **The picker** gets a third section, **Festive themes**, in calendar order: Chinese New Year, Hari Raya, Gawai,
  Halloween, Christmas. Christmas moves there from *Preset themes*, keeping its id `christmas`, so saved choices
  still work. The Theme studio's list does the same.
- **Text colours:**
  - light presets: dark warm or navy text, about #3a1a14 and #14233f;
  - dark presets: cream text, about #f4ead9 and #f1e9f5.

## 6. Decorations

**The stage** is the top band: the top bar plus the view tab row under it. Between *Scenes +* and *Fit* that row is
empty window backdrop, above the 3D view. That is where the user drew the dragon.

**In Present mode** (F5) the tab row and the status row are hidden. The top-bar decorations stay, the status-row props
go with their row, and the dragon's band is the top bar alone (its wave squeezed to that height). *(my call, following
the user's "pictures show the screen")*

**Small ground props** sit at the right end of the status row at the bottom of the window. *(my call: the only free
space at the bottom; the command bar and its buttons stay clear)*

**Rules for every decoration:**
- UI only: never over the 3D view. Clicks pass through them.
- A decoration that would cover a control at the current window size is not drawn.
- Drawn in code in the sheet's flat style: flat colours, soft shading, no outlines. Sharp at any screen scale.
- Moved by the existing festive clock (one timer, 20 frames a second), repainting only the decoration's own small
  area. It stops while the app is in the background or minimised. With animations off (the motion setting),
  decorations stand still.

| Decor | In the top band | At the status row's right end |
|---|---|---|
| cny | two red lanterns with gold tassels hanging from the top bar's lower edge into the tab row, swaying; the dragon (§7) | mandarin oranges and a red packet |
| raya | a gold crescent moon and star by the app name, in the place of the Christmas star; a ketupat hanging from the top bar, swaying | two pelita whose flames flicker |
| gawai | a beadwork band along the top bar's lower edge (the outfit's black, red, cream and yellow geometric pattern), like the Christmas lights strip | rice stalks swaying and a tajau |
| halloween | two jack-o'-lanterns hanging by their handles, swinging, faces flickering (added at the user's request, 12-07); three bats, wings flapping, drifting across the tab row now and then | two jack-o'-lanterns with a flickering glow |
| christmas | as today (snow, lights, snow caps, star) | a small tree and gifts |

## 7. The Chinese New Year dragon

- **Path:** the user's wave, taken from the second picture's orange stroke and stored as points scaled to the band. x
  runs 0..1 across the band's width. y runs 0..1 from the top bar's top to the 3D view's top. About two and a half
  waves:
  - it starts at the left by the *3D* tab, in the tab row;
  - it rises to crests in the top bar and dips into the tab row;
  - it ends near *Fit* on the right.

  The builder extracts the stroke: it is the orange-red colour, about (226, 120, 90).
- **Flight:**
  - left to right, about 5 s for one pass;
  - one pass when the theme is picked, then one every 15 s *(my call: lively but not nonstop)*;
  - none with animations off.
- **Look:**
  - an original Chinese dragon in the sheet's flat style;
  - a red body with a gold belly and scale marks, a gold mane, whiskers and horns, small claws, a flame-like tail;
  - about 300 px long at the normal window size, as a chain of segments that follows the path behind the head, so it
    snakes along the wave.
- **Layer:**
  - a see-through, click-through layer over the top band, in front of the tab buttons as in the user's drawing;
  - it repaints only the dragon's area while it flies, and nothing between passes;
  - clipped to the band, so it never reaches the 3D view.

## 8. Khubaib's outfits

- **Outfits:** `""` (his everyday PostTerra polo, `figures/khubaib.png` as today), `cny`, `raya`, `gawai`, `halloween`,
  `christmas`.
  - Each is cut from the sheet into `figures/khubaib_<outfit>.png`, a drawing on white paper, read by the existing
    cut-out code (paper and ground shadow removed).
  - What he holds stays: the lantern on a stick, the pumpkin bucket, the ketupat, the rice stalks, the gift.
  - Props standing beside him go: oranges, pumpkins, the jar, the tree.
- **Resolution:** each figure on the sheet is about 265 px tall, against 1,140 px for the everyday drawing.
  - They are enlarged with a smooth filter before cutting, so edges stay clean. They will still look softer than the
    everyday drawing up close.
  - A sharper picture can later replace one by being dropped into `figures/` under the same name.
- **Scale:**
  - All five on the sheet share one scale and one ground line.
  - 1.77 m is the man, from the top of his hair to his soles, measured on a figure without headwear (Halloween).
  - The Santa hat, songkok and headdress therefore stand above 1.77 m, as they should.
  - Each outfit's full height (soles to the top of whatever he wears) is measured once from the sheet and kept in a
    small table beside the pictures, `figures/khubaib_outfits.json`. The cut-out is scaled so its full height matches.
    *(my call: nothing in a lone picture says where his hair ends under a hat)*
  - So a sharper copy of the same drawing drops in with no change. A different drawing (another hat, pose or prop
    size) needs its one number changed; the README says how.
  - His feet stay at the spot he stands on.
- **Display only:**
  - The active theme decides which outfit every Khubaib in the open design shows. Changing the theme re-dresses them
    all at once.
  - Not an Undo step, and the design is not marked changed.
  - The design's own data, saved files, 3D exports and copies keep his everyday polo. Only the 3D view's drawing of a
    figure (source `figure:khubaib`) uses the outfit, so pictures of the view show it (§4). `Project.model_objects` also feeds exports, so the swap belongs
    in the view's drawing, not there.
- **His speech bubble** points just above the top of the costume.
- **His greeting** names the festival. *(my call)*

  | Outfit | Greeting |
  |---|---|
  | cny | "Gong Xi Fa Cai!" |
  | raya | "Selamat Hari Raya! Maaf zahir dan batin." |
  | gawai | "Selamat Hari Gawai! Gayu guru, gerai nyamai!" |
  | halloween | "Happy Halloween!" |
  | christmas | "Merry Christmas!" |

  The rest of his words stay the same.

## 9. Theme data and the studio

- **New Theme fields:**
  - `decor`: `""` | `cny` | `raya` | `gawai` | `halloween` | `christmas`;
  - `outfit`: `""` | the same five;
  - `dragon`: bool.
- **Files:**
  - `.pttheme` files carry the new fields.
  - Older files without them load with `""` / False.
  - Unknown values fall back, as today.
- **Studio's Extras tab:**
  - a *Decorations* choice;
  - a *Khubaib wears* choice;
  - a *Dragon* switch, next to the existing snow, lights, snow caps and star switches.
- **Editing:** a festive preset is edited like any preset. The first change makes "<name> (my copy)".

## 10. Speed

- **The clock:** one festive clock, as today.
  - Swaying, flickering and flapping keep it running while the window is in front, as the snow does now.
  - The dragon adds a short burst every 15 s.
- **Repainting:** only small areas are repainted. Nothing makes VTK render.
- **Caches:** outfit cut-outs and decoration pictures are made once and cached.

## 11. How it is checked

- **Unit tests:**
  - every festive preset loads, is readable, and round-trips through `.pttheme`;
  - old theme files still load;
  - each outfit cut-out is one piece with his feet at x = 0 on the ground, its full height as in
    `khubaib_outfits.json` (the Halloween man 1.77 m), and no ground shadow or props beside him;
  - the dragon's path stays inside the band;
  - no decoration overlaps a control or the 3D view at three window sizes;
  - dressing is display only: saving keeps the everyday polo, and a theme change adds no Undo step.
- **Window checks on the hidden desktop:**
  - each festive theme: the clock runs, the 3D view never renders for the decorations, Khubaib wears the outfit;
  - pictures of each festive theme with Khubaib, and three frames of the dragon's flight. Every picture is looked at.

## 12. Constraints

- **Wait for the Theme studio session.** Build only after that session (`local_d7f23898`) has finished its final
  review fixes: it edits `ui/appearance.py`, `ui/festive.py` and `ui/theme_studio.py`.
- **Same project rules as before:**
  - 5-minute auto-sync commits, no manual commits;
  - other sessions edit `gui.py` at the same time;
  - CRLF files are edited keeping their line ends;
  - window checks and pictures on the hidden desktop only;
  - one heavy job at a time on the 16 GB PC.

## 13. Left to the builder

- Exact positions and sizes of each decoration, and their animation curves.
- The dragon's drawing details.
- Fine-tuning the colours for readability.
- How the band's free space is found at each window size.
