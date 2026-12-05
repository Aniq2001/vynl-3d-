"""Optional sounds: a tick on snaps, a chime after long jobs, a low tone on errors. Made by the app, off by default."""
import io
import wave

import numpy as np
import pytest

from postterra_sketchmapper.ui import sounds, store
from postterra_sketchmapper.ui.sounds import KINDS, VOLUME, Sounds, ensure_files, tone_wav


class _FakeEffect:
    """Stands in for QSoundEffect, so running the tests never makes a noise on the computer."""

    def __init__(self, path):
        self.path, self.plays = path, 0

    def play(self):
        self.plays += 1


@pytest.fixture(autouse=True)
def _silent(monkeypatch):
    monkeypatch.setattr(sounds, "_new_effect", _FakeEffect)


def test_a_real_effect_is_made_from_the_file_at_the_quiet_volume(qapp, monkeypatch):
    monkeypatch.undo()  # the real QSoundEffect: made but never played here
    path = ensure_files()["tick"]
    effect = sounds._new_effect(path)
    assert effect.source().toLocalFile().lower() == str(path).replace("\\", "/").lower()
    assert abs(effect.volume() - VOLUME) < 1e-6


def test_switched_on_a_sound_is_played_once_per_ask(qapp):
    s = Sounds()
    s.set_enabled(True)
    assert s.play("chime")
    effect = s._effects["chime"]
    assert effect.plays == 1 and effect.path.name == "chime.wav"


@pytest.mark.parametrize("kind,longest", [("tick", .05), ("chime", .5), ("error", .25)])
def test_each_sound_is_a_short_quiet_wav_without_clicks(kind, longest):
    w = wave.open(io.BytesIO(tone_wav(kind)))
    assert (w.getnchannels(), w.getsampwidth(), w.getframerate()) == (1, 2, 44100)
    a = np.frombuffer(w.readframes(w.getnframes()), "<i2") / 32767
    assert len(a) / 44100 <= longest and np.abs(a).max() <= 0.5
    assert abs(a[0]) < 0.02 and abs(a[-1]) < 0.02


def test_the_chime_has_two_notes():
    w = wave.open(io.BytesIO(tone_wav("chime")))
    a = np.frombuffer(w.readframes(w.getnframes()), "<i2") / 32767
    first, second = a[int(0.02 * 44100):int(0.10 * 44100)], a[int(0.16 * 44100):int(0.24 * 44100)]

    def pitch(part):
        spectrum = np.abs(np.fft.rfft(part))
        return np.fft.rfftfreq(len(part), 1 / 44100)[spectrum.argmax()]

    assert abs(pitch(first) - 660) < 30 and abs(pitch(second) - 880) < 30


def test_the_sound_files_are_written_once_into_the_app_folder():
    paths = ensure_files()
    first = {k: p.stat().st_mtime_ns for k, p in paths.items()}
    assert set(paths) == set(KINDS) and all(p.parent == store.app_data_dir() / "sounds" for p in paths.values())
    ensure_files()
    assert first == {k: p.stat().st_mtime_ns for k, p in paths.items()}


def test_sounds_are_off_until_switched_on(qapp):
    s = Sounds()
    assert store.sounds() is False and s.enabled is False
    assert s.play("tick") is False
    s.set_enabled(True)
    assert store.sounds() is True and s.play("tick") is True


def test_a_sound_plays_at_most_once_every_80_ms(qapp):
    s = Sounds()
    s.set_enabled(True)
    t = [0.0]
    s._clock = lambda: t[0]
    assert s.play("tick")
    t[0] = 0.05
    assert not s.play("chime")
    t[0] = 0.09
    assert s.play("chime")


def test_play_never_raises_when_the_sound_cannot_load(qapp, monkeypatch):
    s = Sounds()
    s.set_enabled(True)
    monkeypatch.setattr(sounds, "ensure_files", lambda: (_ for _ in ()).throw(OSError("disk full")))
    assert s.play("error") is False
    assert s.play("error") is False  # marked broken for the session: no second try


def test_an_unknown_sound_is_ignored(qapp):
    s = Sounds()
    s.set_enabled(True)
    assert s.play("trumpet") is False
