# Paste a picture as a sticker (short design)

Approved in chat on 2026-12-10 ("Yes, build it").

## Intent

People find the picture they want for a wall (a logo, a sign, a poster) on Google or any website. Today they must
save it to a file first and then use Upload image. They want to copy the picture and paste it straight into
PostTerra, where it becomes a sticker ready to put on a wall or roof.

## What it does

- The Stickers page gets a dashed **paste box** under Upload image / Add text: "Paste a picture here" and, smaller,
  "copy any image · Ctrl+V". A **Paste** button sits inside it for people who don't use Ctrl+V.
- How to paste: click the box, then press Ctrl+V; or right-click the box and choose Paste; or press its Paste
  button. **Ctrl+V anywhere while the Stickers page shows** does the same (text boxes keep their own Ctrl+V).
- What it takes:
  - a picture copied in any browser (Copy image);
  - a screenshot (Win+Shift+S, Snipping Tool);
  - a picture copied from Word, PowerPoint or Paint;
  - a picture file copied in File Explorer.
- Transparency: a picture given as PNG (most browsers do) keeps its see-through parts.
- After a paste: the picture is saved in the sticker library as "Pasted picture" (a copied file keeps its own
  name), picked straight away, so the next click on a wall or roof places it. This is exactly what Upload image
  does. Rename it with right-click, as today.

## Non-goals and anti-goals

- **No downloading.** A copied link (Copy image address) is text, not a picture. The box says "That's a link, not a
  picture: right-click the picture and choose Copy image, then paste here." Nothing is fetched from websites
  (my call, approved with the design).
- Nothing on the clipboard, or plain text: "There's no picture to copy from: copy one first (right-click a picture ›
  Copy image, or Win+Shift+S)."
- A copied file that isn't a picture: "<name> isn't a picture (PNG, JPG, GIF, WebP…)."
- No new sticker look, no resizing of pasted pictures (Upload image doesn't either).
- Tests never touch the real clipboard.

## Approaches

1. **A paste box in the library panel, plus Ctrl+V on the Stickers page** (picked): visible, so people find it;
   Ctrl+V for those who know it. Reuses `add_library_image`, the same path as Upload image.
2. Only a "Paste" button next to Upload image: simplest, but no box to aim at and no Ctrl+V.
3. Ctrl+V only: invisible; most people would never find it.

## Left to the builder

The clipboard reader is one function shared with anything else that pastes pictures (the feedback window may use
it): `ui/paste_image.py`. Order of reading: PNG data, then the bitmap, then a copied file, then a link.

## Preview and size (added 2026-12-10, approved in chat: "A: size on wall", then "Yes, build it")

The user wants to see what they pasted and set how big it will be **on the wall** before sticking it (not crop or
zoom the picture itself).

- After a paste, the paste box shows, under its Paste button: a preview of the picture with its library name, a
  **Size** slider and a metres box, and a line like "4.00 × 2.67 m". The height keeps the picture's shape (the
  existing "Keep proportions" setting is honoured when it is off).
- The slider runs 0.1 m to 50 m on a log scale (the small sizes get most of the travel); the box takes any width
  from 0.05 m to 500 m, like the W box in Selected sticker.
- It is the same size the next wall click uses (the window's sticker width, `s_w`, as the W box in Selected sticker).
  After the sticker is placed it stays selected, so moving the slider resizes it; new stickers use that size too.
- Paste again shows the new picture. A small × closes the preview; picking another library tile, or selecting a
  placed sticker made from another picture, closes it too (so the slider never resizes something else).
- Only pasted pictures get the preview (library tiles could later).

Approaches: inside the paste box (picked: no extra window, the 3D view stays clear for the click); a pop-up after the
paste (an extra window to close every time, covering the view); opening the Selected sticker section before placing
(that section is about a sticker already on a wall: where it is, Delete).
