import json
from pathlib import Path
from unittest.mock import MagicMock

from m3_pipeline.dance_quality import approved
from m3_pipeline.dance_resume import AutoRerenderController, approve_sections, archive_section, selected_sections
from m3_pipeline.dance_workflow import plan_sections, plan_transitions
from m3_pipeline.wan_dance import wan_commands


def test_selective_rerender_invalidates_only_same_outfit_and_adjacent_bridges(tmp_path):
    clip = tmp_path / "kept.mp4"
    clip.write_bytes(b"mp4")
    stable = plan_sections(720, ["a", "b", "c"])
    report = {"sections": stable + plan_transitions(stable)}
    for s in report["sections"]:
        s.update(status="completed", video_path=str(clip))
    chosen = selected_sections(report, [1])
    assert {s["index"] for s in stable if s["index"] in chosen} == {s["index"] for s in stable if s["outfit_index"] == 1}
    assert (len(stable) + 1) in chosen and (len(stable) + 2) not in chosen


def test_auto_rerender_controller_stops_when_clean_or_max_rounds_reached(tmp_path):
    clip = tmp_path / "kept.mp4"
    clip.write_bytes(b"v1")
    report_path = tmp_path / "report.json"
    report_path.write_text(json.dumps({
        "status": "completed",
        "sections": [
            {"index": 1, "outfit_index": 1, "kind": "stable", "status": "completed", "video_path": str(clip), "quality": {"status": "flagged"}},
            {"index": 2, "outfit_index": 2, "kind": "stable", "status": "completed", "video_path": str(clip), "quality": {"status": "needs_review"}},
        ],
    }))
    comfy = MagicMock()
    comfy.check.return_value = {"H3DanceResume": {}}

    def fake_execute(graph, timeout=21600, progress=None):
        data = json.loads(report_path.read_text())
        data["sections"][0]["quality"]["status"] = "needs_review"
        report_path.write_text(json.dumps(data))
        return {"status": {"completed": True}}

    comfy.execute.side_effect = fake_execute
    ctrl = AutoRerenderController(comfy, max_rounds=2)
    summary = ctrl.run(report_path, "h3/dance/d-1", base_seed=500)
    assert summary["rounds_executed"] == 1
    assert summary["remaining_flagged"] == []


def test_wan_commands_preserve_30fps_preprocess_and_separate_python():
    pre, gen = wan_commands({
        "wan_repository": "/opt/wan", "checkpoint_directory": "/opt/ckpt",
        "python": "/opt/wan/.venv/bin/python", "reference_video": "d.mp4", "outfit_character_image": "c.png",
    }, "/tmp/out")
    assert pre[0] == gen[0] == "/opt/wan/.venv/bin/python"
    assert pre[pre.index("--fps") + 1] == "30"
