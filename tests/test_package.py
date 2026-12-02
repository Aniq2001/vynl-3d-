import vynl3d
import vynl3d.gui


def test_run_opens_the_app_through_gui_main(monkeypatch):
    calls = []
    monkeypatch.setattr(vynl3d.gui, "main", lambda argv=None: calls.append(argv) or 0)

    assert vynl3d.run(["vynl", "scan.las"]) == 0
    assert calls == [["vynl", "scan.las"]]
