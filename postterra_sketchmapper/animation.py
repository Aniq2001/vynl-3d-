"""Pure-Python SketchUp-style Scene-to-Scene Walkthrough Animation Engine.

Zero Qt imports. Provides:
- Data model & validation/normalization for ``Project.animation_settings``
  (``AnimationSettings``, ``default_animation_settings``, ``normalize_animation_settings``).
- Exact timeline math (``build_timeline``, ``sample_camera_at``, ``total_duration``,
  ``frame_times``, ``format_timecode``) supporting per-scene ``include_in_animation``
  filtering, dwell delays, loop wrap-around, easing (``cubic`` | ``smoothstep`` | ``linear``),
  and smooth centripetal Catmull-Rom spline vs direct linear camera interpolation.
- Offline media exporter (``export_frames_to_media``, ``available_video_encoders``,
  ``MediaEncoderError``) supporting Animated GIF (Pillow), PNG image sequences, and
  MP4/AVI video via ``imageio`` / ``cv2`` / ``ffmpeg`` when available.
"""
from __future__ import annotations

import math
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np

# ------------------------------------------------------------------ constants & defaults
TRANSITION_MIN = 0.1
TRANSITION_MAX = 30.0
TRANSITION_DEFAULT = 2.5

DELAY_MIN = 0.0
DELAY_MAX = 15.0
DELAY_DEFAULT = 0.5

FPS_CHOICES: tuple[int, ...] = (15, 24, 30, 60)
FPS_DEFAULT = 24

LOOP_DEFAULT = True

EASINGS: tuple[str, ...] = ("cubic", "linear", "smoothstep")
EASING_DEFAULT = "cubic"

PATH_MODES: tuple[str, ...] = ("linear", "spline")
PATH_MODE_DEFAULT = "spline"

VIDEO_EXTS: tuple[str, ...] = (".mp4", ".avi", ".mov", ".mkv")


class MediaEncoderError(RuntimeError):
    """Raised when exporting to a video container whose encoder is unavailable."""


# ------------------------------------------------------------------ settings model
@dataclass(frozen=True)
class AnimationSettings:
    """Validated walkthrough animation settings persisted in ``Project.animation_settings``."""

    transition_seconds: float = TRANSITION_DEFAULT
    delay_seconds: float = DELAY_DEFAULT
    fps: int = FPS_DEFAULT
    loop: bool = LOOP_DEFAULT
    easing: str = EASING_DEFAULT
    path_mode: str = PATH_MODE_DEFAULT

    def to_dict(self) -> dict[str, Any]:
        return {
            "transition_seconds": float(self.transition_seconds),
            "delay_seconds": float(self.delay_seconds),
            "fps": int(self.fps),
            "loop": bool(self.loop),
            "easing": str(self.easing),
            "path_mode": str(self.path_mode),
        }

    @classmethod
    def from_dict(cls, raw: Any) -> "AnimationSettings":
        norm = normalize_animation_settings(raw)
        return cls(**norm)


def default_animation_settings() -> dict[str, Any]:
    """Return a fresh dict of default walkthrough animation settings."""
    return AnimationSettings().to_dict()


def _clamp_finite(value: Any, lo: float, hi: float, default: float) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(v):
        return default
    return min(hi, max(lo, v))


def normalize_animation_settings(raw: Any) -> dict[str, Any]:
    """Coerce any dict / AnimationSettings / corrupt input into a clean settings dict."""
    if isinstance(raw, AnimationSettings):
        d: dict[str, Any] = raw.to_dict()
    elif isinstance(raw, dict):
        d = raw
    else:
        d = {}

    transition = _clamp_finite(d.get("transition_seconds", TRANSITION_DEFAULT),
                               TRANSITION_MIN, TRANSITION_MAX, TRANSITION_DEFAULT)
    delay = _clamp_finite(d.get("delay_seconds", DELAY_DEFAULT),
                          DELAY_MIN, DELAY_MAX, DELAY_DEFAULT)

    raw_fps = d.get("fps", FPS_DEFAULT)
    try:
        fps_int = int(round(float(raw_fps)))
    except (TypeError, ValueError):
        fps_int = FPS_DEFAULT
    if fps_int not in FPS_CHOICES:
        fps_int = min(FPS_CHOICES, key=lambda c: abs(c - fps_int))

    raw_loop = d.get("loop", LOOP_DEFAULT)
    loop = bool(raw_loop) if isinstance(raw_loop, (bool, int, np.bool_)) else LOOP_DEFAULT

    raw_easing = str(d.get("easing", EASING_DEFAULT) or EASING_DEFAULT).strip().lower()
    easing = raw_easing if raw_easing in EASINGS else EASING_DEFAULT

    raw_path = str(d.get("path_mode", PATH_MODE_DEFAULT) or PATH_MODE_DEFAULT).strip().lower()
    path_mode = raw_path if raw_path in PATH_MODES else PATH_MODE_DEFAULT

    return {
        "transition_seconds": round(transition, 4),
        "delay_seconds": round(delay, 4),
        "fps": fps_int,
        "loop": loop,
        "easing": easing,
        "path_mode": path_mode,
    }


def coerce_settings(settings: Any) -> AnimationSettings:
    """Accept an ``AnimationSettings``, a ``dict``, or ``None`` and return validated settings."""
    if isinstance(settings, AnimationSettings):
        return AnimationSettings.from_dict(settings.to_dict())
    return AnimationSettings.from_dict(settings)


# ------------------------------------------------------------------ camera normalization
def _vec3(value: Any, default: tuple[float, float, float]) -> tuple[float, float, float]:
    try:
        arr = np.asarray(value, dtype=float).ravel()
        if arr.size >= 3 and np.all(np.isfinite(arr[:3])):
            return (float(arr[0]), float(arr[1]), float(arr[2]))
    except (TypeError, ValueError):
        pass
    return default


def _unit_up(vec: np.ndarray, fallback: tuple[float, float, float] = (0.0, 0.0, 1.0)) -> tuple[float, float, float]:
    norm = float(np.linalg.norm(vec))
    if not math.isfinite(norm) or norm < 1e-9:
        return fallback
    u = vec / norm
    return (float(u[0]), float(u[1]), float(u[2]))


def normalize_camera(camera: Any) -> dict[str, Any]:
    """Normalize a scene camera dict (accepting full SketchMapper keys or short aliases)."""
    cam = camera if isinstance(camera, dict) else {}
    pos = _vec3(cam.get("position", cam.get("pos")), (30.0, -30.0, 25.0))
    focal = _vec3(cam.get("focal_point", cam.get("focal")), (0.0, 0.0, 0.0))
    up_raw = _vec3(cam.get("up"), (0.0, 0.0, 1.0))
    up = _unit_up(np.asarray(up_raw, dtype=float))
    parallel = bool(cam.get("parallel", False))
    scale = _clamp_finite(cam.get("parallel_scale", cam.get("scale", 20.0)), 1e-4, 1e7, 20.0)
    fov = _clamp_finite(cam.get("view_angle", cam.get("fov", 30.0)), 1.0, 170.0, 30.0)
    return {
        "position": list(pos),
        "focal_point": list(focal),
        "up": list(up),
        "parallel": parallel,
        "parallel_scale": scale,
        "view_angle": fov,
    }


def scene_included(scene: Any) -> bool:
    """Return whether *scene* participates in walkthrough playback (defaults to True)."""
    if not isinstance(scene, dict):
        return False
    val = scene.get("include_in_animation", True)
    return True if val is None else bool(val)


# ------------------------------------------------------------------ timeline data structures
@dataclass(frozen=True)
class SceneKeyframe:
    """One active scene participating in the walkthrough timeline."""

    scene_index: int
    timeline_index: int
    name: str
    position: tuple[float, float, float]
    focal_point: tuple[float, float, float]
    up: tuple[float, float, float]
    parallel: bool
    parallel_scale: float
    view_angle: float


@dataclass(frozen=True)
class TimelineSegment:
    """One dwell or transition interval on the walkthrough timeline."""

    kind: str  # "dwell" | "transition"
    start_time: float
    end_time: float
    from_idx: int  # index in timeline.keyframes
    to_idx: int  # index in timeline.keyframes

    @property
    def duration(self) -> float:
        return max(0.0, self.end_time - self.start_time)


@dataclass(frozen=True)
class WalkthroughTimeline:
    """Immutable compiled walkthrough timeline ready for O(log N) / O(N) camera sampling."""

    keyframes: tuple[SceneKeyframe, ...]
    segments: tuple[TimelineSegment, ...]
    settings: AnimationSettings
    duration: float

    @property
    def scene_count(self) -> int:
        return len(self.keyframes)


@dataclass(frozen=True)
class CameraSample:
    """Interpolated camera state at a timestamp on a ``WalkthroughTimeline``."""

    position: tuple[float, float, float]
    focal_point: tuple[float, float, float]
    up: tuple[float, float, float]
    parallel: bool
    parallel_scale: float
    view_angle: float
    scene_index: int
    timeline_index: int
    scene_name: str
    phase: str  # "dwell" | "transition"
    progress: float  # 0.0..1.0 within current segment
    time_s: float

    # Convenient short aliases matching the spec
    @property
    def pos(self) -> tuple[float, float, float]:
        return self.position

    @property
    def focal(self) -> tuple[float, float, float]:
        return self.focal_point

    @property
    def scale(self) -> float:
        return self.parallel_scale

    @property
    def fov(self) -> float:
        return self.view_angle

    def to_camera_dict(self) -> dict[str, Any]:
        """Return a dict directly compatible with ``MainWindow._set_camera``."""
        return {
            "position": list(self.position),
            "focal_point": list(self.focal_point),
            "up": list(self.up),
            "parallel": bool(self.parallel),
            "parallel_scale": float(self.parallel_scale),
            "view_angle": float(self.view_angle),
        }


# ------------------------------------------------------------------ easing & Catmull-Rom math
def apply_easing(u: float, mode: str = EASING_DEFAULT) -> float:
    """Map linear segment fraction *u* in [0, 1] through the chosen easing curve."""
    t = min(1.0, max(0.0, float(u)))
    if mode == "linear":
        return t
    if mode == "smoothstep":
        return t * t * (3.0 - 2.0 * t)
    # "cubic": symmetric ease-in-out
    if t < 0.5:
        return 4.0 * t * t * t
    return 1.0 - ((-2.0 * t + 2.0) ** 3) * 0.5


def _catmull_rom_centripetal(
    p0: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    p3: np.ndarray,
    u: float,
    alpha: float = 0.5,
) -> np.ndarray:
    """Evaluate a centripetal Catmull-Rom spline between *p1* (u=0) and *p2* (u=1).

    Uses Barry-Goldman pyramidal evaluation with centripetal knot spacing (alpha=0.5),
    which prevents overshoots, cusps, and self-intersections when scene spacing varies.
    Falls back cleanly to linear interpolation when *p1* and *p2* coincide.
    """
    if u <= 0.0:
        return p1.copy()
    if u >= 1.0:
        return p2.copy()

    def _knot_dt(a: np.ndarray, b: np.ndarray) -> float:
        d = float(np.linalg.norm(b - a))
        return d ** alpha if d > 1e-9 else 0.0

    dt12 = _knot_dt(p1, p2)
    if dt12 <= 1e-9:
        return p1 + (p2 - p1) * u

    dt01 = _knot_dt(p0, p1)
    dt23 = _knot_dt(p2, p3)
    if dt01 <= 1e-9:
        dt01 = dt12
    if dt23 <= 1e-9:
        dt23 = dt12

    t0 = 0.0
    t1 = t0 + dt01
    t2 = t1 + dt12
    t3 = t2 + dt23
    t = t1 + u * (t2 - t1)

    A1 = ((t1 - t) / (t1 - t0)) * p0 + ((t - t0) / (t1 - t0)) * p1
    A2 = ((t2 - t) / (t2 - t1)) * p1 + ((t - t1) / (t2 - t1)) * p2
    A3 = ((t3 - t) / (t3 - t2)) * p2 + ((t - t2) / (t3 - t2)) * p3

    B1 = ((t2 - t) / (t2 - t0)) * A1 + ((t - t0) / (t2 - t0)) * A2
    B2 = ((t3 - t) / (t3 - t1)) * A2 + ((t - t1) / (t3 - t1)) * A3

    C = ((t2 - t) / (t2 - t1)) * B1 + ((t - t1) / (t2 - t1)) * B2
    return C


def _spline_neighbors(
    pts: Sequence[np.ndarray],
    from_idx: int,
    to_idx: int,
    loop: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (p0, p1, p2, p3) control points for segment *from_idx* -> *to_idx*."""
    n = len(pts)
    p1 = pts[from_idx]
    p2 = pts[to_idx]
    if n < 3:
        # With < 3 points, reflected phantoms collapse Catmull-Rom to a straight line
        return (2.0 * p1 - p2, p1, p2, 2.0 * p2 - p1)
    if loop:
        p0 = pts[(from_idx - 1) % n]
        p3 = pts[(to_idx + 1) % n]
        return (p0, p1, p2, p3)
    p0 = pts[from_idx - 1] if from_idx > 0 else (2.0 * p1 - p2)
    p3 = pts[to_idx + 1] if to_idx < n - 1 else (2.0 * p2 - p1)
    return (p0, p1, p2, p3)


# ------------------------------------------------------------------ public timeline API
def build_timeline(
    scenes: Sequence[dict[str, Any]],
    settings: AnimationSettings | dict[str, Any] | None = None,
) -> WalkthroughTimeline:
    """Compile included scenes and settings into a ``WalkthroughTimeline``."""
    cfg = coerce_settings(settings)
    keyframes: list[SceneKeyframe] = []
    for orig_idx, raw_scene in enumerate(scenes or ()):
        if not scene_included(raw_scene):
            continue
        cam = normalize_camera(raw_scene.get("camera"))
        name = str(raw_scene.get("name") or f"Scene {orig_idx + 1}")
        keyframes.append(
            SceneKeyframe(
                scene_index=orig_idx,
                timeline_index=len(keyframes),
                name=name,
                position=tuple(cam["position"]),  # type: ignore[arg-type]
                focal_point=tuple(cam["focal_point"]),  # type: ignore[arg-type]
                up=tuple(cam["up"]),  # type: ignore[arg-type]
                parallel=bool(cam["parallel"]),
                parallel_scale=float(cam["parallel_scale"]),
                view_angle=float(cam["view_angle"]),
            )
        )

    n = len(keyframes)
    segments: list[TimelineSegment] = []
    cursor = 0.0

    if n == 1:
        if cfg.delay_seconds > 0.0:
            segments.append(TimelineSegment("dwell", 0.0, cfg.delay_seconds, 0, 0))
            cursor = cfg.delay_seconds
    elif n >= 2:
        for i in range(n):
            if cfg.delay_seconds > 0.0:
                end = cursor + cfg.delay_seconds
                segments.append(TimelineSegment("dwell", cursor, end, i, i))
                cursor = end
            has_next = (i < n - 1) or cfg.loop
            if has_next:
                nxt = (i + 1) % n
                end = cursor + cfg.transition_seconds
                segments.append(TimelineSegment("transition", cursor, end, i, nxt))
                cursor = end

    return WalkthroughTimeline(
        keyframes=tuple(keyframes),
        segments=tuple(segments),
        settings=cfg,
        duration=float(cursor),
    )


def total_duration(timeline: WalkthroughTimeline) -> float:
    """Return total duration of *timeline* in seconds."""
    return float(timeline.duration)


def sample_camera_at(timeline: WalkthroughTimeline, time_s: float) -> CameraSample | None:
    """Sample interpolated camera state and active scene metadata at *time_s* seconds."""
    if not timeline.keyframes:
        return None

    cfg = timeline.settings
    dur = timeline.duration
    if dur <= 0.0 or not timeline.segments:
        kf = timeline.keyframes[0]
        return CameraSample(
            position=kf.position,
            focal_point=kf.focal_point,
            up=kf.up,
            parallel=kf.parallel,
            parallel_scale=kf.parallel_scale,
            view_angle=kf.view_angle,
            scene_index=kf.scene_index,
            timeline_index=kf.timeline_index,
            scene_name=kf.name,
            phase="dwell",
            progress=0.0,
            time_s=0.0,
        )

    raw_t = float(time_s)
    if not math.isfinite(raw_t):
        raw_t = 0.0
    if cfg.loop:
        t = raw_t % dur
    else:
        t = min(dur, max(0.0, raw_t))

    # Locate active segment (exact end_time of non-looping timeline lands on last segment)
    seg = timeline.segments[-1]
    for candidate in timeline.segments:
        if t < candidate.end_time:
            seg = candidate
            break

    seg_dur = seg.duration
    u = 0.0 if seg_dur <= 1e-12 else min(1.0, max(0.0, (t - seg.start_time) / seg_dur))
    kf_a = timeline.keyframes[seg.from_idx]
    kf_b = timeline.keyframes[seg.to_idx]

    if seg.kind == "dwell" or seg.from_idx == seg.to_idx:
        return CameraSample(
            position=kf_a.position,
            focal_point=kf_a.focal_point,
            up=kf_a.up,
            parallel=kf_a.parallel,
            parallel_scale=kf_a.parallel_scale,
            view_angle=kf_a.view_angle,
            scene_index=kf_a.scene_index,
            timeline_index=kf_a.timeline_index,
            scene_name=kf_a.name,
            phase="dwell",
            progress=u,
            time_s=t,
        )

    eased = apply_easing(u, cfg.easing)
    use_spline = cfg.path_mode == "spline" and len(timeline.keyframes) >= 3

    if use_spline:
        positions = [np.asarray(k.position, dtype=float) for k in timeline.keyframes]
        focals = [np.asarray(k.focal_point, dtype=float) for k in timeline.keyframes]
        ups = [np.asarray(k.up, dtype=float) for k in timeline.keyframes]
        p0, p1, p2, p3 = _spline_neighbors(positions, seg.from_idx, seg.to_idx, cfg.loop)
        f0, f1, f2, f3 = _spline_neighbors(focals, seg.from_idx, seg.to_idx, cfg.loop)
        u0, u1, u2, u3 = _spline_neighbors(ups, seg.from_idx, seg.to_idx, cfg.loop)
        pos_vec = _catmull_rom_centripetal(p0, p1, p2, p3, eased)
        foc_vec = _catmull_rom_centripetal(f0, f1, f2, f3, eased)
        up_vec = _catmull_rom_centripetal(u0, u1, u2, u3, eased)
    else:
        pos_a, pos_b = np.asarray(kf_a.position, dtype=float), np.asarray(kf_b.position, dtype=float)
        foc_a, foc_b = np.asarray(kf_a.focal_point, dtype=float), np.asarray(kf_b.focal_point, dtype=float)
        up_a, up_b = np.asarray(kf_a.up, dtype=float), np.asarray(kf_b.up, dtype=float)
        pos_vec = pos_a + (pos_b - pos_a) * eased
        foc_vec = foc_a + (foc_b - foc_a) * eased
        up_vec = up_a + (up_b - up_a) * eased

    up_norm = _unit_up(up_vec, fallback=kf_a.up)
    parallel = kf_b.parallel if eased >= 0.5 else kf_a.parallel
    scale = kf_a.parallel_scale + (kf_b.parallel_scale - kf_a.parallel_scale) * eased
    fov = kf_a.view_angle + (kf_b.view_angle - kf_a.view_angle) * eased

    active_kf = kf_b if u >= 0.5 else kf_a
    return CameraSample(
        position=(float(pos_vec[0]), float(pos_vec[1]), float(pos_vec[2])),
        focal_point=(float(foc_vec[0]), float(foc_vec[1]), float(foc_vec[2])),
        up=up_norm,
        parallel=parallel,
        parallel_scale=float(scale),
        view_angle=float(fov),
        scene_index=active_kf.scene_index,
        timeline_index=active_kf.timeline_index,
        scene_name=active_kf.name,
        phase="transition",
        progress=u,
        time_s=t,
    )


def frame_times(timeline: WalkthroughTimeline, fps: int | None = None) -> list[float]:
    """Return exact frame timestamps (seconds) for exporting *timeline* at *fps*."""
    if not timeline.keyframes:
        return []
    rate = int(fps) if fps is not None else int(timeline.settings.fps)
    if rate <= 0:
        raise ValueError(f"fps must be positive, got {rate!r}")
    dur = timeline.duration
    if dur <= 0.0:
        return [0.0]
    if timeline.settings.loop:
        # Exclude duplicate wrap frame at t == dur so the loop repeats seamlessly
        count = max(1, int(round(dur * rate)))
        return [i / rate for i in range(count)]
    count = max(2, int(round(dur * rate)) + 1)
    return [min(dur, i / rate) for i in range(count)]


def format_timecode(seconds: float) -> str:
    """Format seconds as ``MM:SS.d`` (e.g. ``00:02.4``)."""
    t = max(0.0, float(seconds)) if math.isfinite(float(seconds)) else 0.0
    total_tenths = int(round(t * 10.0))
    mins, rem_tenths = divmod(total_tenths, 600)
    secs = rem_tenths / 10.0
    return f"{mins:02d}:{secs:04.1f}"


# ------------------------------------------------------------------ offline media export
def _to_rgb_array(frame: Any) -> np.ndarray:
    """Convert a numpy array or PIL Image into a contiguous HxWx3 uint8 RGB array."""
    from PIL import Image

    if isinstance(frame, Image.Image):
        arr = np.asarray(frame.convert("RGB"), dtype=np.uint8)
    else:
        arr = np.asarray(frame)
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        elif arr.ndim == 3 and arr.shape[2] == 4:
            arr = arr[..., :3]
        elif arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"Expected HxWx3 or HxWx4 image frame, got shape {arr.shape}")
        if arr.dtype != np.uint8:
            if np.issubdtype(arr.dtype, np.floating) and float(np.nanmax(arr)) <= 1.0:
                arr = np.clip(np.rint(arr * 255.0), 0, 255).astype(np.uint8)
            else:
                arr = np.clip(arr, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr)


def _even_frame(rgb: np.ndarray) -> np.ndarray:
    """Ensure even width and height (required by H.264 / yuv420p video encoders)."""
    h, w = rgb.shape[:2]
    eh = h - (h % 2)
    ew = w - (w % 2)
    if eh < 2 or ew < 2:
        from PIL import Image

        im = Image.fromarray(rgb, mode="RGB").resize((max(2, ew), max(2, eh)))
        return np.ascontiguousarray(np.asarray(im, dtype=np.uint8))
    if (eh, ew) != (h, w):
        return np.ascontiguousarray(rgb[:eh, :ew, :])
    return rgb


def available_video_encoders() -> list[str]:
    """Return available MP4/AVI video encoder backends on this machine."""
    found: list[str] = []
    try:
        import imageio  # noqa: F401
        import imageio_ffmpeg  # noqa: F401

        found.append("imageio-ffmpeg")
    except Exception:
        pass
    try:
        import cv2  # noqa: F401

        found.append("opencv")
    except Exception:
        pass
    if shutil.which("ffmpeg"):
        found.append("ffmpeg")
    return found


def _export_video_imageio(frames: list[np.ndarray], out_path: Path, fps: int) -> bool:
    try:
        import imageio
    except Exception:
        return False
    ext = out_path.suffix.lower()
    kwargs: dict[str, Any] = {"fps": fps}
    if ext == ".mp4":
        kwargs["codec"] = "libx264"
        kwargs["quality"] = 8
        kwargs["macro_block_size"] = 1
    try:
        writer = imageio.get_writer(str(out_path), **kwargs)
    except Exception:
        try:
            writer = imageio.get_writer(str(out_path), fps=fps)
        except Exception:
            return False
    try:
        for rgb in frames:
            writer.append_data(_even_frame(rgb))
    except Exception:
        return False
    finally:
        try:
            writer.close()
        except Exception:
            pass
    return out_path.is_file() and out_path.stat().st_size > 0


def _export_video_cv2(frames: list[np.ndarray], out_path: Path, fps: int) -> bool:
    try:
        import cv2
    except Exception:
        return False
    first = _even_frame(frames[0])
    h, w = first.shape[:2]
    fourcc_codes = ("avc1", "mp4v") if out_path.suffix.lower() == ".mp4" else ("MJPG", "XVID")
    for code in fourcc_codes:
        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*code), float(fps), (w, h))
        if not writer.isOpened():
            writer.release()
            continue
        try:
            for rgb in frames:
                ev = _even_frame(rgb)
                if ev.shape[:2] != (h, w):
                    ev = cv2.resize(ev, (w, h), interpolation=cv2.INTER_AREA)
                writer.write(cv2.cvtColor(ev, cv2.COLOR_RGB2BGR))
        finally:
            writer.release()
        if out_path.is_file() and out_path.stat().st_size > 0:
            return True
    return False


def _export_video_ffmpeg(frames: list[np.ndarray], out_path: Path, fps: int) -> bool:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return False
    from PIL import Image

    with tempfile.TemporaryDirectory(prefix="ptsm_anim_") as tmp_dir:
        tmp = Path(tmp_dir)
        for idx, rgb in enumerate(frames, start=1):
            Image.fromarray(_even_frame(rgb), mode="RGB").save(tmp / f"frame_{idx:04d}.png", format="PNG")
        cmd = [
            ffmpeg,
            "-y",
            "-framerate",
            str(fps),
            "-i",
            str(tmp / "frame_%04d.png"),
        ]
        if out_path.suffix.lower() == ".mp4":
            cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
        cmd.append(str(out_path))
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
        return proc.returncode == 0 and out_path.is_file() and out_path.stat().st_size > 0


def export_frames_to_media(
    frames_rgb: Iterable[Any],
    out_path: str | Path,
    fps: int = FPS_DEFAULT,
    *,
    loop: bool = True,
    progress_cb: Callable[[int, int], None] | None = None,
) -> Path:
    """Export RGB frames to Animated GIF, PNG image sequence, or MP4/AVI video.

    - ``.gif``: encoded offline via Pillow (``save_all=True``).
    - Directory path (no suffix) or ``.png``: writes ``frame_0001.png``, ``frame_0002.png``, …
      offline via Pillow.
    - ``.mp4`` / ``.avi`` / ``.mov`` / ``.mkv``: tries ``imageio`` (ffmpeg), ``cv2``, then
      ``ffmpeg`` on PATH; raises ``MediaEncoderError`` with a friendly fallback hint to GIF
      or PNG sequence if no video encoder is installed.

    Returns the output ``Path`` (file path for GIF/video, directory path for PNG folder).
    """
    from PIL import Image

    rate = int(fps)
    if rate <= 0:
        raise ValueError(f"fps must be positive, got {fps!r}")

    frames = [_to_rgb_array(f) for f in frames_rgb]
    if not frames:
        raise ValueError("Cannot export walkthrough animation with zero frames.")

    dest = Path(out_path)
    ext = dest.suffix.lower()
    total = len(frames)

    # 1. Animated GIF (always works offline via Pillow)
    if ext == ".gif":
        dest.parent.mkdir(parents=True, exist_ok=True)
        pil_frames: list[Image.Image] = []
        for idx, rgb in enumerate(frames, start=1):
            pil_frames.append(Image.fromarray(rgb, mode="RGB"))
            if progress_cb is not None:
                progress_cb(idx, total)
        duration_ms = max(10, int(round(1000.0 / rate)))
        pil_frames[0].save(
            dest,
            format="GIF",
            save_all=True,
            append_images=pil_frames[1:],
            duration=duration_ms,
            loop=0 if loop else 1,
        )
        return dest

    # 2. PNG Image Sequence (directory or .png path; always works offline via Pillow)
    if ext == "" or ext == ".png":
        if ext == "":
            out_dir = dest
            prefix = "frame"
            result_path = out_dir
        else:
            out_dir = dest.parent
            prefix = dest.stem or "frame"
            result_path = out_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        for idx, rgb in enumerate(frames, start=1):
            frame_file = out_dir / f"{prefix}_{idx:04d}.png"
            Image.fromarray(rgb, mode="RGB").save(frame_file, format="PNG")
            if progress_cb is not None:
                progress_cb(idx, total)
        return result_path

    # 3. Video containers (.mp4 / .avi / .mov / .mkv)
    if ext in VIDEO_EXTS:
        dest.parent.mkdir(parents=True, exist_ok=True)
        if progress_cb is not None:
            progress_cb(0, total)
        for backend in (_export_video_imageio, _export_video_cv2, _export_video_ffmpeg):
            if backend(frames, dest, rate):
                if progress_cb is not None:
                    progress_cb(total, total)
                return dest
        raise MediaEncoderError(
            f"No video encoder (imageio-ffmpeg, OpenCV, or ffmpeg on PATH) is available to write {ext.upper()}. "
            "Export as Animated GIF (.gif) or PNG Image Sequence instead — both work completely offline."
        )

    raise ValueError(
        f"Unsupported walkthrough export format {ext!r}. "
        "Choose .gif, .mp4, .avi, .png, or an output folder for a PNG sequence."
    )
