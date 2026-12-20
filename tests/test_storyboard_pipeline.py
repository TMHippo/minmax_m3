from pathlib import Path
from unittest.mock import MagicMock
from PIL import Image

from m3_pipeline.config import M3Config
from m3_pipeline.m3_client import M3Client
from m3_pipeline.m3_storyboard import M3StoryboardPlanner
from m3_pipeline.media import executable, probe, run
from m3_pipeline.pipeline import GenerationResult
from m3_pipeline.storyboard_pipeline import MiniMaxStoryboardPipeline


def _make_shot_mp4(path: Path, frames: int) -> Path:
    run([
        executable("ffmpeg"), "-nostdin", "-v", "error", "-y",
        "-f", "lavfi", "-i", "testsrc2=size=864x480:rate=24",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000",
        "-frames:v", str(frames), "-t", f"{frames / 24.0:.6f}",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-ar", "48000", "-ac", "2", str(path),
    ])
    return path


def test_storyboard_pipeline_chains_continuity_rerenders_flagged_shot_and_concats(tmp_path):
    char = tmp_path / "char.png"
    Image.new("RGB", (512, 512), (20, 40, 60)).save(char)
    video_pipe = MagicMock()
    video_pipe.paths = MagicMock(root=tmp_path)
    calls = []

    def fake_gen(**kwargs):
        idx = len(calls) + 1
        calls.append(kwargs)
        mp4 = _make_shot_mp4(tmp_path / f"shot_{idx}.mp4", frames=73)
        verdict = {"status": "rerender", "recommend_rerender": True, "suggested_prompt_delta": "Fix hands."} if idx == 1 else {"status": "pass", "recommend_rerender": False, "suggested_prompt_delta": ""}
        return GenerationResult(str(mp4), str(tmp_path / f"r_{idx}.json"), str(tmp_path / f"w_{idx}.json"), kwargs["seed"], [], {"frame_count": 73}, None, verdict)

    video_pipe.generate.side_effect = fake_gen
    planner = M3StoryboardPlanner(M3Client(M3Config(mode="offline")))
    sb = MiniMaxStoryboardPipeline(video_pipe, planner=planner)
    result = sb.generate("Two-shot neon walk", character_images=[char], total_duration=6.0, max_shot_duration=3.0, max_rerenders=1)
    assert len(calls) == 3  # Shot 1 initial + Shot 1 rerender + Shot 2 with continuity frame guide
    assert len(calls[2]["frame_guides"]) == 1 and calls[2]["frame_guides"][0][0] == 0
    info = probe(result.video_path)
    video_stream = next(s for s in info["streams"] if s["codec_type"] == "video")
    assert int(video_stream["nb_frames"]) == 146
