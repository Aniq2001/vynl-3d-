"""Optional sounds, made by the app itself (no sound files are downloaded): a soft tick when the cursor snaps to a
point, a two-note chime when a long job finishes, and a low tone on an error. They are off until switched on in
View > Sounds.

The sounds are written once as small WAV files into the app's data folder and played with QSoundEffect at a quiet
volume. A sound never plays more often than every MIN_GAP_S, and nothing here ever raises: a sound that cannot load
is skipped for the rest of the session.
"""
from __future__ import annotations

import io
import math
import time
import wave
from pathlib import Path

import numpy as np

from . import store

KINDS = ("tick", "chime", "error")
VOLUME = 0.35
MIN_GAP_S = 0.08
RATE = 44100
PEAK = 0.45  # of full scale
ATTACK_S = 0.003

# each sound is a list of notes: (frequency Hz, start s, length s)
_NOTES = {
    "tick": [(1800.0, 0.0, 0.025)],
    "chime": [(660.0, 0.0, 0.150), (880.0, 0.110, 0.150)],
    "error": [(220.0, 0.0, 0.180)],
}


def _note(freq: float, length: float) -> np.ndarray:
    """One note: a 3 ms rise, then an exponential fall to almost nothing, and a last 3 ms fade so it ends without a
    click."""
    n = max(1, int(round(length * RATE)))
    t = np.arange(n) / RATE
    env = np.exp(-4.0 * t / length)
    attack = max(1, int(ATTACK_S * RATE))
    env[:attack] *= np.linspace(0.0, 1.0, attack, endpoint=False)
    env[-attack:] *= np.linspace(1.0, 0.0, attack)
    return env * np.sin(2.0 * math.pi * freq * t)


def tone_wav(kind: str) -> bytes:
    """The sound *kind* (one of KINDS) as a mono 16-bit WAV."""
    notes = _NOTES[kind]
    total = max(start + length for _, start, length in notes)
    out = np.zeros(int(round(total * RATE)) + 1)
    for freq, start, length in notes:
        part = _note(freq, length)
        i = int(round(start * RATE))
        out[i:i + len(part)] += part[: len(out) - i]
    out *= PEAK / max(1e-9, float(np.abs(out).max()))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes((out * 32767).astype("<i2").tobytes())
    return buf.getvalue()


def ensure_files() -> dict[str, Path]:
    """The sound files, written into the app's data folder the first time."""
    folder = store.app_data_dir() / "sounds"
    folder.mkdir(parents=True, exist_ok=True)
    paths = {}
    for kind in KINDS:
        path = folder / f"{kind}.wav"
        if not path.exists():
            path.write_bytes(tone_wav(kind))
        paths[kind] = path
    return paths


def _new_effect(path: Path):
    """A QSoundEffect for the file at *path*, at the quiet volume (QtMultimedia is loaded only now)."""
    from PySide6 import QtCore, QtMultimedia

    from . import media

    media.load_ffmpeg()  # before Qt Multimedia's first use picks its backend: else Record the problem can't work
    effect = QtMultimedia.QSoundEffect()
    effect.setSource(QtCore.QUrl.fromLocalFile(str(path)))
    effect.setVolume(VOLUME)
    return effect


class Sounds:
    """Plays the app's sounds when they are switched on."""

    def __init__(self, parent=None):
        self._parent = parent
        self.enabled = store.sounds()
        self._effects: dict = {}
        self._broken = False
        self._last = -math.inf
        self._clock = time.monotonic

    def set_enabled(self, on: bool) -> None:
        self.enabled = bool(on)
        store.set_sounds(self.enabled)

    def play(self, kind: str) -> bool:
        """Play *kind*; True when it was asked to play (on, known, not too soon after the last, and loadable)."""
        if not self.enabled or self._broken or kind not in KINDS:
            return False
        now = self._clock()
        if now - self._last < MIN_GAP_S:
            return False
        try:
            effect = self._effects.get(kind)
            if effect is None:
                effect = self._effects[kind] = _new_effect(ensure_files()[kind])
            effect.play()
        except Exception:  # a missing sound system or a full disk must never stop the work
            self._broken = True
            return False
        self._last = now
        return True
