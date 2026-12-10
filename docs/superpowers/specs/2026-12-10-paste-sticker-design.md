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
