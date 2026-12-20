"""CPU media preparation, keyframe sampling, and FFmpeg output verification."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

from PIL import Image, ImageOps

from m3_pipeline.references import FPS, frame_count, reference_canvas

_RESOLVED: dict[str, str] = {}


def executable(name: str) -> str:
    """Resolve ffmpeg/ffprobe: env var, then PATH, then static_ffmpeg download."""
    key = name.lower()
    if key not in ("ffmpeg", "ffprobe"):
        raise ValueError(f"Unknown media executable {name!r}; expected 'ffmpeg' or 'ffprobe'")
    if key in _RESOLVED:
        return _RESOLVED[key]
    env_override = os.environ.get(name.upper())
    if env_override and Path(env_override).is_file():
        _RESOLVED[key] = env_override
        return env_override
    found = shutil.which(name)
    if found:
        _RESOLVED[key] = found
        return found
    from static_ffmpeg import run as static_run

    ffmpeg, ffprobe = static_run.get_or_fetch_platform_executables_else_raise()
    resolved = ffmpeg if key == "ffmpeg" else ffprobe
    _RESOLVED[key] = resolved
    return resolved


def run(command: list[str], timeout: float | None = 600.0) -> str:
    """Run a subprocess, raising RuntimeError with stderr on failure or hang."""
    completed = subprocess.run(
        command,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"Command failed ({completed.returncode}): {' '.join(map(str, command))}\n"
            f"{completed.stderr.strip()}"
        )
    return completed.stdout


def probe(path: str | Path) -> dict:
    """Return ffprobe JSON (format + streams) for one media file."""
    output = run([
        executable("ffprobe"), "-v", "error",
        "-print_format", "json",
        "-show_format", "-show_streams",
        str(path),
    ])
    return json.loads(output)


def _has_audio(probe_data: dict) -> bool:
    return any(stream.get("codec_type") == "audio" for stream in probe_data.get("streams", []))


def prepare_image(
    source: str | Path,
    destination: str | Path,
    width: int,
    height: int,
    mode: str = "match",
) -> str:
    """Resize one reference image onto its 32-pixel-snapped canvas.

    ``match`` scales the source dimensions toward the output area (source
    aspect preserved); ``max`` letterboxes at the ``MAX_REFERENCE_EDGE`` cap.
    """
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(source) as image:
        rgb = ImageOps.exif_transpose(image).convert("RGB")
        rw, rh = reference_canvas(*rgb.size, width, height, mode)
        rgb.resize((rw, rh), Image.LANCZOS).save(destination, format="PNG")
    return str(destination)


def prepare_video(
    source: str | Path,
    destination: str | Path,
    duration: float,
    width: int,
    height: int,
    start: float = 0.0,
    include_audio: bool = True,
) -> dict:
    """Cut and rescale one reference clip to exact 24fps ``17k+5`` frame counts.

    The clip is scaled to ``reference_canvas`` of its rotation-aware source
    dimensions (source aspect preserved inside the request), never stretched.
    """
    frames = frame_count(duration)
    seconds = frames / FPS
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    source_info = probe(source)
    video_stream = next(s for s in source_info["streams"] if s["codec_type"] == "video")
    # Respect portrait/rotation metadata; ffmpeg applies autorotation before scaling.
    rotation = next((s.get("rotation", 0) for s in video_stream.get("side_data_list", []) if "rotation" in s), 0)
    iw, ih = video_stream["width"], video_stream["height"]
    if abs(rotation) % 180 == 90:
        iw, ih = ih, iw
    rw, rh = reference_canvas(iw, ih, width, height)
    source_audio = _has_audio(source_info)
    paired_audio = include_audio and source_audio
    filter_chain = (
        f"scale={rw}:{rh}:flags=lanczos,fps={FPS},setsar=1,"
        f"tpad=stop_mode=clone:stop_duration={seconds:.6f},"
        f"trim=duration={seconds:.6f},setpts=PTS-STARTPTS"
    )
    command = [
        executable("ffmpeg"), "-nostdin", "-v", "error", "-y",
        "-ss", f"{start:.6f}", "-i", str(source),
        "-vf", filter_chain,
        "-frames:v", str(frames),
    ]
    if paired_audio:
        command += ["-af", "apad", "-c:a", "aac", "-ac", "2", "-ar", "48000", "-t", f"{seconds:.6f}"]
    else:
        command += ["-an"]
    command += [
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(destination),
    ]
    run(command)
    rendered = count_frames(destination)
    if rendered != frames:
        raise RuntimeError(
            f"Prepared reference video {destination} has {rendered} frames, expected {frames}"
        )
    info = {
        "path": str(destination),
        "source_width": iw,
        "source_height": ih,
        "width": rw,
        "height": rh,
        "frames": frames,
        "usable_frames": frames,
        "duration": seconds,
        "paired_audio": paired_audio,
        "start": start,
    }
    return info


def prepare_audio(source: str | Path, destination: str | Path, duration: float) -> str:
    """Trim one audio track to ``duration`` seconds of stereo 48 kHz PCM."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    run([
        executable("ffmpeg"), "-nostdin", "-v", "error", "-y",
        "-i", str(source),
        "-t", f"{duration:.6f}",
        "-vn", "-ac", "2", "-ar", "48000",
        "-c:a", "pcm_s16le",
        str(destination),
    ])
    return str(destination)


def count_frames(path: str | Path) -> int:
    """Count decoded video frames exactly via ffprobe -count_frames."""
    output = run([
        executable("ffprobe"), "-v", "error",
        "-select_streams", "v:0",
        "-count_frames",
        "-show_entries", "stream=nb_read_frames",
        "-print_format", "json",
        str(path),
    ])
    streams = json.loads(output).get("streams", [])
    if not streams:
        raise RuntimeError(f"Output has no video stream: {path}")
    return int(streams[0].get("nb_read_frames") or 0)


def verify_output(path: str | Path, expected_frames: int | None = None) -> dict:
    """Probe a rendered output and enforce the full generation contract.

    Requires video AND native generated audio, H.264/AAC codecs, 24 fps,
    the exact decoded frame count when given, and A/V durations within 150 ms.
    """
    info = probe(path)
    video_streams = [s for s in info.get("streams", []) if s.get("codec_type") == "video"]
    audio_streams = [s for s in info.get("streams", []) if s.get("codec_type") == "audio"]
    if not video_streams or not audio_streams:
        raise RuntimeError("Generated MP4 must contain video AND native generated audio")
    video = video_streams[0]
    audio = audio_streams[0]
    if video.get("codec_name") != "h264" or audio.get("codec_name") != "aac":
        raise RuntimeError("Expected H.264 video and AAC audio")
    numerator, denominator = (int(part) for part in video["avg_frame_rate"].split("/"))
    if abs(numerator / denominator - FPS) > 0.01:
        raise RuntimeError("Generated video must be 24 fps")
    frame_total = count_frames(path)
    info["frame_count"] = frame_total
    if expected_frames is not None and frame_total != expected_frames:
        raise RuntimeError(
            f"Output frame count mismatch for {path}: expected {expected_frames}, got {frame_total}"
        )
    video_duration = float(video.get("duration") or 0)
    audio_duration = float(audio.get("duration") or 0)
    if abs(video_duration - audio_duration) > 0.15:
        raise RuntimeError("Generated audio/video durations differ by more than 150 ms")
    return info


def sample_video_frames(
    source: str | Path,
    destination_dir: str | Path,
    max_frames: int = 6,
) -> list[str]:
    """Extract evenly spaced RGB PNG keyframes for multimodal analysis."""
    destination = Path(destination_dir)
    destination.mkdir(parents=True, exist_ok=True)
    info = probe(source)
    video_stream = next(s for s in info["streams"] if s["codec_type"] == "video")
    duration = float(info.get("format", {}).get("duration") or 0) or _stream_duration(video_stream)
    if duration <= 0:
        raise RuntimeError(f"Cannot determine duration of {source}")
    extracted: list[str] = []
    for index in range(max_frames):
        moment = (index + 0.5) / max_frames * duration
        target = destination / f"frame_{index:02d}.png"
        run([
            executable("ffmpeg"), "-nostdin", "-v", "error", "-y",
            "-ss", f"{moment:.6f}", "-i", str(source),
            "-frames:v", "1",
            str(target),
        ])
        extracted.append(str(target))
    return extracted


def _stream_duration(stream: dict) -> float:
    raw = stream.get("duration")
    if raw:
        return float(raw)
    rate = stream.get("avg_frame_rate") or stream.get("r_frame_rate") or "24/1"
    try:
        numerator, denominator = rate.split("/")
        frames = float(stream.get("nb_frames") or 0)
        return frames * float(denominator) / float(numerator)
    except (ValueError, ZeroDivisionError):
        return 0.0
