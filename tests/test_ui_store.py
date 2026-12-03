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
