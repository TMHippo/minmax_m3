from pathlib import Path
from PIL import Image
import pytest

from m3_pipeline.media import (
    executable, prepare_audio, prepare_image, prepare_video,
    probe, run, sample_video_frames, verify_output,
)


def _make_fixture_video(path: Path, audio: bool = True, duration: float = 3.2) -> Path:
    cmd = [executable("ffmpeg"), "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=30"]
    if audio:
        cmd += ["-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000", "-c:a", "aac", "-ac", "2", "-ar", "48000"]
    run(cmd + ["-t", str(duration), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-shortest", str(path)])
    return path


def test_prepare_image_video_audio_and_verify_output(tmp_path):
    raw_img = tmp_path / "raw.png"
    Image.new("RGB", (2400, 1600), (120, 80, 200)).save(raw_img)
    prep_img = tmp_path / "prep.png"
    prepare_image(raw_img, prep_img, 1056, 608, mode="match")
    with Image.open(prep_img) as im:
        assert im.size[0] % 32 == 0 and im.size[1] % 32 == 0

    src_vid = _make_fixture_video(tmp_path / "src.mp4", audio=True, duration=3.2)
    prep_vid = tmp_path / "ref.mp4"
    info = prepare_video(src_vid, prep_vid, duration=3.1, width=640, height=480, start=0.0, include_audio=True)
    assert info["usable_frames"] % 17 == 5
    assert info["paired_audio"] is True

    verified = verify_output(prep_vid, expected_frames=info["frames"])
    assert any(s["codec_type"] == "audio" for s in verified["streams"])

    keyframes = sample_video_frames(prep_vid, tmp_path / "frames", max_frames=4)
    assert len(keyframes) == 4 and all(Path(p).is_file() for p in keyframes)
