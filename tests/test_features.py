from pathlib import Path

import pytest

from postterra_sketchmapper import features, open_source


def test_every_feature_starts_off(monkeypatch):
    monkeypatch.delenv("POSTTERRA_FEATURES", raising=False)
    assert features.NAMES == ("skp_open", "sheets", "survey", "rooms", "speed", "floorplan")
    assert not any(features.enabled(n) for n in features.NAMES if not features.DEFAULTS[n])


def test_the_environment_switches_features_on(monkeypatch):
    monkeypatch.setenv("POSTTERRA_FEATURES", " Sheets ; survey ")
    assert features.enabled("sheets") and features.enabled("survey")
    assert features.enabled("rooms") is features.DEFAULTS["rooms"]
    monkeypatch.setenv("POSTTERRA_FEATURES", "all")
    assert all(features.enabled(n) for n in features.NAMES)


def test_an_unknown_feature_is_an_error():
    with pytest.raises(KeyError):
        features.enabled("sheet")


def test_open_source_parts_point_at_real_licence_files():
    pkg = Path(open_source.__file__).parent
    for name, licence, where in open_source.PARTS:
        assert name and licence and where.split(":", 1)[0] in ("file", "url"), (name, where)
        if where.startswith("file:"):
            assert (pkg / where[5:]).is_file(), where
