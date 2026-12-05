from pathlib import Path
from unittest.mock import MagicMock
from PIL import Image
import pytest

from m3_pipeline.client import ComfyExecutionError
from m3_pipeline.config import M3Config
from m3_pipeline.m3_client import M3Client
from m3_pipeline.media import executable, run
from m3_pipeline.pipeline import GenerationError, MiniMaxH3Pipeline, fallback_attempts


def _valid_mp4(path: Path, frames: int = 73) -> Path:
    dur = frames / 24.0
    run([
        executable("ffmpeg"), "-nostdin", "-v", "error", "-y",
        "-f", "lavfi", "-i", "testsrc2=size=864x480:rate=24",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000",
        "-frames:v", str(frames), "-t", f"{dur:.6f}",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-ar", "48000", "-ac", "2", str(path),
    ])
    return path


def test_pipeline_runs_m3_director_oom_fallback_and_qa(tmp_path):
    char_img = tmp_path / "char.png"
    Image.new("RGB", (512, 512), (50, 100, 150)).save(char_img)
    fixture_mp4 = _valid_mp4(tmp_path / "fixture.mp4", frames=73)

    comfy = MagicMock()
    comfy.upload.side_effect = lambda p, sub: f"{sub}/{Path(p).name}"
    calls = {"n": 0}

    def fake_exec(graph, timeout, progress):
        calls["n"] += 1
        if calls["n"] == 1:
            raise ComfyExecutionError({"exception_type": "torch.OutOfMemoryError", "exception_message": "CUDA out of memory"})
        return {"outputs": {"92": {"gifs": [{"filename": "clip.mp4", "subfolder": "h3", "type": "output"}], "h3_report": [{"stages_seconds": {"h3_sampling": 12.3}}]}}}

    comfy.execute.side_effect = fake_exec
    comfy.download.side_effect = lambda item, dest: (Path(dest).write_bytes(fixture_mp4.read_bytes()), str(dest))[1]

    m3 = MagicMock(spec=M3Client)
    m3.is_online.return_value = True
    scene = {"scene_description": "Crisp studio dance with <Picture 1>.", "asset_warnings": []}
    # One director answer per attempt (OOM retry runs the director again) + one judge verdict.
    m3.chat_json.side_effect = [
        scene,
        dict(scene),
        {"scores": {"identity": 0.95, "garment": 0.93, "anatomy": 0.91, "motion_sync": 0.94}, "issues": [], "suggested_prompt_delta": ""},
    ]

    pipe = MiniMaxH3Pipeline(root=tmp_path / "rt", client=comfy, m3_client=m3, progress=None)
    res = pipe.generate(
        prompt="Dance in studio", character_images=[char_img], duration=3.0, megapixels=0.6,
        seed=123, oom_fallback=True, use_m3_director=True, use_m3_qa=True,
    )
    assert Path(res.video_path).is_file()
    assert res.performance_report["fallback_used"] is True
    assert res.director_plan["source"] == "m3_api"
    assert res.qa_verdict["status"] == "pass"
