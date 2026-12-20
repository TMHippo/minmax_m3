from unittest.mock import MagicMock
from m3_pipeline.config import M3Config
from m3_pipeline.m3_client import M3Client
from m3_pipeline.m3_qa import M3VisualJudge
from m3_pipeline.m3_storyboard import M3StoryboardPlanner


def test_visual_judge_combines_pose_failures_and_m3_scores():
    offline_judge = M3VisualJudge(M3Client(M3Config(mode="offline")))
    verdict = offline_judge.evaluate([], motion_report={"status": "fail", "bad_frames": [3, 4, 5]})
    assert verdict.status == "rerender" and verdict.recommend_rerender is True

    online_client = MagicMock()
    online_client.is_online.return_value = True
    online_client.chat_json.return_value = {
        "scores": {"identity": 0.92, "garment": 0.45, "anatomy": 0.88, "motion_sync": 0.90},
        "issues": ["Sleeve color drifted from red to black"],
        "suggested_prompt_delta": "Strictly keep bright crimson sleeves from <Picture 2>.",
    }
    v2 = M3VisualJudge(online_client).evaluate([], motion_report={"status": "pass"}, min_score=0.7)
    assert v2.status == "rerender" and v2.recommend_rerender is True
    assert "crimson" in v2.suggested_prompt_delta


def test_storyboard_planner_bounds_shots_and_sums_to_total_duration():
    planner = M3StoryboardPlanner(M3Client(M3Config(mode="offline")))
    plan = planner.plan("Cyberpunk fashion showcase in Tokyo rain", total_duration=14.0, max_shot_duration=5.0, outfit_count=2)
    assert len(plan.shots) == 3
    assert abs(sum(s.duration for s in plan.shots) - 14.0) < 1e-6
    assert all(0.2 <= s.duration <= 5.0 for s in plan.shots)
    assert plan.shots[0].use_previous_last_frame is False
    assert plan.shots[1].use_previous_last_frame is True
