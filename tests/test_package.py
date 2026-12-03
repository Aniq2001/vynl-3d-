import postterra_sketchmapper
import postterra_sketchmapper.gui


def test_run_opens_the_app_through_gui_main(monkeypatch):
    calls = []
    monkeypatch.setattr(postterra_sketchmapper.gui, "main", lambda argv=None: calls.append(argv) or 0)

    assert postterra_sketchmapper.run(["postterra", "model.obj"]) == 0
    assert calls == [["postterra", "model.obj"]]


def test_the_app_icon_has_every_windows_size():
    from pathlib import Path

    from PIL import Image

    icons = Path(postterra_sketchmapper.__file__).parent / "icons"
    assert (icons / "app.svg").is_file() and (icons / "app.png").is_file()
    with Image.open(icons / "app.ico") as ico:
        assert {(16, 16), (32, 32), (48, 48), (256, 256)} <= set(ico.info["sizes"])
