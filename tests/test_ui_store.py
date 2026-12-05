"""Where the UI keeps its settings: a test-safe home folder, the theme and the recent files."""
from postterra_sketchmapper.ui import store


def test_home_override_keeps_settings_and_data_out_of_the_real_profile(tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path))
    s = store.settings()
    s.setValue("probe", 1)
    s.sync()
    assert (tmp_path / "settings.ini").exists()
    assert store.app_data_dir() == tmp_path / "data" and (tmp_path / "data").is_dir()


def test_theme_defaults_to_light_and_is_remembered(tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path))
    assert store.theme() == "light"
    store.set_theme("dark")
    assert store.theme() == "dark"
    store.set_theme("purple")  # anything unknown falls back to light
    assert store.theme() == "light"


def test_recent_files_newest_first_without_duplicates_and_at_most_8(tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path))
    for i in range(10):
        store.add_recent_file(f"C:/x/f{i}.bin")
    store.add_recent_file("C:/x/f3.bin")
    r = store.recent_files()
    assert r[0].endswith("f3.bin") and r[1].endswith("f9.bin")
    assert len(r) == 8 and len(set(r)) == 8


def test_settings_from_the_old_name_are_copied_once(tmp_path):
    from PySide6 import QtCore

    old = QtCore.QSettings(str(tmp_path / "old.ini"), QtCore.QSettings.IniFormat)
    old.setValue("theme", "dark")
    old.setValue("recent", ["a.obj"])
    new = QtCore.QSettings(str(tmp_path / "new.ini"), QtCore.QSettings.IniFormat)
    new.setValue("recent", ["b.obj"])

    store.copy_old_settings(new, old)

    assert new.value("theme") == "dark"
    assert new.value("recent") in (["b.obj"], "b.obj")  # what the new name already had is kept
    assert new.value(store._MIGRATED, False, type=bool)


def test_stickers_from_the_old_name_are_copied_once(tmp_path, monkeypatch):
    monkeypatch.delenv("POSTTERRA_HOME", raising=False)
    monkeypatch.setenv("APPDATA", str(tmp_path))
    monkeypatch.setattr(store.os, "name", "nt")
    old = tmp_path / store._OLD_APP / "stickers"
    old.mkdir(parents=True)
    (old / "logo.png").write_bytes(b"old logo")
    (old / "sign.png").write_bytes(b"old sign")
    new = tmp_path / store.APP / "stickers"
    new.mkdir(parents=True)
    (new / "sign.png").write_bytes(b"new sign")

    folder = store.app_data_dir()

    assert folder == tmp_path / store.APP
    assert (new / "logo.png").read_bytes() == b"old logo"
    assert (new / "sign.png").read_bytes() == b"new sign"  # never overwritten
    (old / "later.png").write_bytes(b"x")
    store.app_data_dir()
    assert not (new / "later.png").exists()  # only the first time


def test_ui_layout_defaults_and_bad_values():
    assert store.ui_layout() == {"mirror": False, "spacing": "normal", "icons": "normal"}
    store.set_ui_layout(mirror=True, spacing="roomy", icons="huge")
    assert store.ui_layout() == {"mirror": True, "spacing": "roomy", "icons": "normal"}
