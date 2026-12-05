import json
import numpy as np
from unittest.mock import MagicMock

from m3_pipeline.dance_quality import compare_poses, review_section, write_review_index
from m3_pipeline.dance_reports import fail_report
from m3_pipeline.media import executable, run


def _poses(frames: int = 30) -> np.ndarray:
    p = np.full((frames, 33, 3), 0.5, dtype=float)
    p[:, :, 2] = 1.0
    p[:, [11, 12], 1] = 0.3
    p[:, [23, 24], 1] = 0.6
    p[:, :, 0] += np.arange(frames)[:, None] * 0.002
    return p


def test_pose_comparison_catches_travel_jump_and_occlusion():
    a = _poses(60)
    assert compare_poses(a, a)["status"] == "pass"
    jumped = a.copy()
    jumped[30, :, 0] += 0.35
    res = compare_poses(a, jumped)
    assert res["status"] == "fail" and 30 in res["severe_jump_frames"]
    occluded = a.copy()
    occluded[:, :, 2] = 0.0
    assert compare_poses(a, occluded)["status"] == "inconclusive"


def test_review_section_fuses_side_by_side_mp4_with_m3_visual_judge_and_fail_report(tmp_path):
    for name in ("src.mp4", "gen.mp4"):
        run([executable("ffmpeg"), "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=160x128:rate=24", "-frames:v", "24", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(tmp_path / name)])
    judge = MagicMock()
    judge.evaluate.return_value = MagicMock(
        status="rerender", scores={"identity": 0.5}, issues=["Face drift"],
        suggested_prompt_delta="Lock face to <Picture 1>.", recommend_rerender=True, source="m3_api",
    )
    quality = review_section(tmp_path / "src.mp4", tmp_path / "gen.mp4", tmp_path / "sec1", mode="preview", m3_judge=judge)
    assert quality["status"] == "flagged"
    assert quality["m3_verdict"]["recommend_rerender"] is True

    report_path = tmp_path / "report.json"
    report_path.write_text(json.dumps({
        "job_id": "d-1", "status": "running",
        "sections": [
            {"index": 1, "status": "completed", "start_frame": 0, "end_frame": 24},
            {"index": 2, "status": "running", "start_frame": 24, "end_frame": 48},
            {"index": 3, "status": "planned", "start_frame": 48, "end_frame": 72},
        ],
    }))
    fail_report(report_path, "CUDA error", status="failed", section_index=2, stage="h3_sampling")
    updated = json.loads(report_path.read_text())
    assert updated["sections"][0]["status"] == "completed"
    assert updated["sections"][1]["status"] == "failed"
    assert updated["sections"][2]["status"] == "cancelled"
