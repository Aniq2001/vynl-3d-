import postterra_sketchmapper
import postterra_sketchmapper.gui


def test_run_opens_the_app_through_gui_main(monkeypatch):
    calls = []
    monkeypatch.setattr(postterra_sketchmapper.gui, "main", lambda argv=None: calls.append(argv) or 0)

    assert postterra_sketchmapper.run(["postterra", "model.obj"]) == 0
    assert calls == [["postterra", "model.obj"]]
