"""Qt's video encoder, made to load.

PySide6 ships Qt Multimedia's FFmpeg backend (plugins/multimedia/ffmpegmediaplugin.dll) together with the FFmpeg
DLLs it needs (avcodec, avformat, avutil, swresample, swscale) in the PySide6 folder. Windows does not look in that
folder when the plugin loads, so the plugin fails ("The specified module could not be found") and Qt quietly falls
back to its "windows" backend, which cannot record from pictures: QMediaRecorder then says "Failed to start
recording". Loading the five DLLs first (by full path) puts them in memory, where the plugin finds them by name.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

# the order they depend on each other: avutil first, avformat last
_ORDER = ("avutil-", "swresample-", "swscale-", "avcodec-", "avformat-")
_loaded: bool | None = None
_handles: list = []  # kept: a DLL is unloaded when its handle goes

CANNOT = "Recording needs Qt's video encoder, which could not be loaded on this PC."


def load_ffmpeg() -> bool:
    """Load PySide6's FFmpeg DLLs once, before any Qt Multimedia object is made. True when they are in memory (always
    True off Windows, where the plugin finds its libraries by itself)."""
    global _loaded
    if _loaded is not None:
        return _loaded
    if sys.platform != "win32":
        _loaded = True
        return _loaded
    try:
        import ctypes

        import PySide6

        folder = Path(PySide6.__file__).parent
        for prefix in _ORDER:
            found = sorted(folder.glob(f"{prefix}*.dll"))
            if not found:
                _loaded = False
                return _loaded
            _handles.append(ctypes.WinDLL(os.fspath(found[-1])))
        _loaded = True
    except (OSError, ImportError):
        _loaded = False
    return _loaded


_probed: tuple | None = None  # the encoder check, made once (FFmpeg tries every encoder it has: slow and chatty)


def can_record() -> tuple[bool, str]:
    """(True, "") when PostTerra can record an MP4 here; else (False, the reason, in plain words)."""
    global _probed
    if not load_ffmpeg():
        return False, CANNOT
    if _probed is None:
        _probed = _probe()
    return _probed


def _probe() -> tuple[bool, str]:
    try:
        from PySide6 import QtMultimedia as M

        fmt = M.QMediaFormat(M.QMediaFormat.FileFormat.MPEG4)
        codecs = fmt.supportedVideoCodecs(M.QMediaFormat.ConversionMode.Encode)
        if M.QMediaFormat.VideoCodec.H264 not in codecs:
            return False, "Recording needs an H.264 video encoder, and this PC has none Qt can use."
        if M.QMediaFormat.FileFormat.MPEG4 not in fmt.supportedFileFormats(M.QMediaFormat.ConversionMode.Encode):
            return False, CANNOT
    except Exception:
        return False, CANNOT
    return True, ""
