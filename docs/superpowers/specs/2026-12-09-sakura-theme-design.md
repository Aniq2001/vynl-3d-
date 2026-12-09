# Sakura theme — short design (approved 12-09)

**What and why.** The user asked for "sakura tree design with pink leave falling around" and chose a *window theme*
(not a 3D tree for models): a theme that dresses the app the way the festive themes do, with pink petals falling.

**What the person sees** (approved as sketched):
- A theme called **Sakura** in the theme picker, after the festive themes (Festive themes section). Soft pink and white
  on a light base (the 3D view stays the light theme's white).
- **Falling petals**: pink cherry-blossom petals drift down, swaying and turning, over the bars, rails, panel cards,
  command bar and dialogs — the places Christmas snow falls — never over the 3D view. They stop when animations are off
  (or Low graphics), like the snow.
- **A blossom branch** hangs from the top bar into its free space, the way the lanterns do (never on a control or the
  3D view), swaying a little.
- **A small sakura tree** stands in the bottom status row, like the Christmas tree and gifts.
- **Khubaib** keeps his PostTerra polo.
- **April on the calendar** (user asked 12-09, after the first build): Sakura comes on by itself for all of April,
  like a festival's month (day 1 April for the shared-month rule; no festival shares April before the 2050s).
- In the Theme studio, "Falling petals" is an extra anyone can switch on for their own theme, and "Sakura" is one of
  the decoration choices.

**Approaches.**
1. *Built into the festive machinery* (chosen): a `petals` switch beside `snow`, drawn by the same festive clock and
   the same paint hooks; the branch and tree as two more drawn-in-code decorations. Same speed rules as the snow
   (Qt only; the 3D view never renders for it), and it works in own themes and shared presets for free.
2. *A separate overlay widget with its own timer*: a second animation loop and a window-sized overlay over the
   panels — more redraw cost, and it would cover controls.
3. *An animated picture (GIF/video)*: blurry at other sizes, can't fall behind the cards' contents, heavy.

**Non-goals.** No 3D sakura tree in Designs (offered as a later step), no new Khubaib outfit, no
change to the other themes.

**Builder's calls.** Exact colours (must pass `appearance.readable`), petal count/speed/shape, the art's drawing.
