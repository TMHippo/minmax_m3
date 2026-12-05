"""CPU media preparation, keyframe sampling, and FFmpeg output verification."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

from PIL import Image

from m3_pipeline.references import FPS, frame_count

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
    """Resize a reference image onto a snapped canvas ('match' stretches, 'max' letterboxes)."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(source) as image:
        rgb = image.convert("RGB")
        if mode == "match":
            resized = rgb.resize((width, height), Image.LANCZOS)
        elif mode == "max":
            scale = min(width / rgb.width, height / rgb.height)
            fitted = rgb.resize(
                (max(1, round(rgb.width * scale)), max(1, round(rgb.height * scale))),
                Image.LANCZOS,
            )
            canvas = Image.new("RGB", (width, height), (0, 0, 0))
            canvas.paste(
                fitted,
                ((width - fitted.width) // 2, (height - fitted.height) // 2),
            )
            resized = canvas
        else:
            raise ValueError(f"Unknown prepare_image mode {mode!r}; expected 'match' or 'max'")
        resized.save(destination, format="PNG")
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
    """Cut and rescale one reference clip to exact 24fps ``17k+5`` frame counts."""
    frames = frame_count(duration)
    seconds = frames / FPS
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    source_info = probe(source)
    source_audio = _has_audio(source_info)
    paired_audio = include_audio and source_audio
    filter_chain = (
        f"scale={width}:{height}:flags=lanczos,fps={FPS},"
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
        "width": width,
        "height": height,
        "frames": frames,
        "usable_frames": frames,
        "duration": seconds,
        "paired_audio": paired_audio,
    }
    return info


def prepare_audio(source: str | Path, destination: str | Path, duration: float) -> str:
    """Trim one audio track to ``duration`` seconds of stereo 48 kHz AAC."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    run([
        executable("ffmpeg"), "-nostdin", "-v", "error", "-y",
        "-i", str(source),
        "-t", f"{duration:.6f}",
        "-c:a", "aac", "-ac", "2", "-ar", "48000",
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
    """Probe a rendered output and optionally assert its exact frame count."""
    info = probe(path)
    video_streams = [s for s in info.get("streams", []) if s.get("codec_type") == "video"]
    if not video_streams:
        raise RuntimeError(f"Output has no video stream: {path}")
    frame_total = count_frames(path)
    info["frame_count"] = frame_total
    if expected_frames is not None and frame_total != expected_frames:
        raise RuntimeError(
            f"Output frame count mismatch for {path}: expected {expected_frames}, got {frame_total}"
        )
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
