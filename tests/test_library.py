"""The sticker library: pictures kept on disk between sessions, in four categories, with starter stickers."""
import numpy as np

from postterra_sketchmapper.library import CATEGORIES, StickerLibrary


def red_img(w=16, h=8):
    img = np.zeros((h, w, 4), np.uint8)
    img[..., 0] = 220
    img[..., 3] = 255
    return img


def test_categories():
    assert CATEGORIES == ("Logos", "Text", "Signs", "Patterns")


def test_added_stickers_are_kept_on_disk(tmp_path):
    lib = StickerLibrary(tmp_path)
    lib.add("PostTerra", red_img(40, 20), "Logos")
    again = StickerLibrary(tmp_path).items()
    assert [(i.name, i.category) for i in again] == [("PostTerra", "Logos")] and again[0].image.shape == (20, 40, 4)


def test_rename_move_remove(tmp_path):
    lib = StickerLibrary(tmp_path)
    it = lib.add("a", red_img(), "Logos")
    it = lib.rename(it, "b")
    it = lib.move(it, "Signs")
    assert [(i.name, i.category) for i in lib.items()] == [("b", "Signs")] and it.path.exists()
    lib.remove(it)
    assert lib.items() == [] and not it.path.exists()


def test_same_name_gets_a_number(tmp_path):
    lib = StickerLibrary(tmp_path)
    lib.add("logo", red_img(), "Logos")
    lib.add("logo", red_img(), "Logos")
    assert sorted(i.name for i in lib.items()) == ["logo", "logo (2)"]


def test_unsafe_names_stay_inside_the_category_folder(tmp_path):
    it = StickerLibrary(tmp_path).add("a/b:c*?", red_img(), "Text")
    assert it.path.parent == tmp_path / "Text"


def test_filter_by_category_and_search(tmp_path):
    lib = StickerLibrary(tmp_path)
    lib.ensure_starters()
    assert {i.name for i in lib.items("Signs")} == {"OPEN", "SALE", "Arrow"}
    assert [i.name for i in lib.items(query="sa")] == ["SALE"]


def test_items_are_sorted_by_category_then_name(tmp_path):
    lib = StickerLibrary(tmp_path)
    lib.ensure_starters()
    assert [(i.category, i.name) for i in lib.items()] == [
        ("Logos", "PostTerra"), ("Text", "WELCOME"), ("Signs", "Arrow"), ("Signs", "OPEN"), ("Signs", "SALE"),
        ("Patterns", "Stripes")]


def test_starters_are_made_once(tmp_path):
    lib = StickerLibrary(tmp_path)
    assert lib.ensure_starters() == 6 and lib.ensure_starters() == 0
    lib.remove(lib.items("Logos")[0])
    assert StickerLibrary(tmp_path).ensure_starters() == 0 and len(lib.items()) == 5


def test_starter_looks(tmp_path):
    lib = StickerLibrary(tmp_path)
    lib.ensure_starters()
    by = {i.name: i.image for i in lib.items()}
    assert tuple(by["OPEN"][0, 0, :3]) == (0xD4, 0x53, 0x7E)  # the sign colour in the corner
    assert by["WELCOME"][0, 0, 3] == 0  # transparent background
    assert by["WELCOME"][..., 3].max() == 255  # but the letters are solid
    stripes = by["Stripes"][..., :3].reshape(-1, 3)
    colours = {tuple(c) for c in stripes}
    assert (0x37, 0x8A, 0xDD) in colours and (255, 255, 255) in colours


def test_a_broken_file_does_not_stop_the_library(tmp_path):
    lib = StickerLibrary(tmp_path)
    lib.add("good", red_img(), "Logos")
    (tmp_path / "Logos" / "broken.png").write_bytes(b"not a picture")
    items = lib.items()
    assert [i.name for i in items] == ["broken", "good"]
    assert items[0].image.ndim == 3 and items[0].image.shape[2] == 4  # a grey stand-in, not an error
    assert items[1].image.shape == (8, 16, 4)
