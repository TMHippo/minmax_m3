import json
from pathlib import Path

import pytest

from m3_pipeline.cli import benchmark_job, main


def _out(capsys):
    return json.loads(capsys.readouterr().out)


def test_cli_preflight_serve_and_serve_m3(capsys, tmp_path, monkeypatch):
    monkeypatch.setenv("MM3_ROOT", str(tmp_path / "rt"))
    assert main(["preflight", "--local"]) == 0
    report = _out(capsys)
    assert report["passed"] is True and report["ffmpeg"] and report["ffprobe"]

    assert main(["serve", "--print-command"]) == 0
    assert "main.py" in capsys.readouterr().out

    assert main(["serve-m3", "--engine", "vllm", "--print-command"]) == 0
    vllm = capsys.readouterr().out
    assert "--block-size 128" in vllm and "--tool-call-parser minimax_m3" in vllm

    assert main(["serve-m3", "--engine", "sglang", "--print-command"]) == 0
    sglang = capsys.readouterr().out
    assert "--watchdog-timeout 3600" in sglang and "--skip-server-warmup" in sglang


def test_cli_direct_and_storyboard_plan_only(capsys, tmp_path):
    from PIL import Image

    char = tmp_path / "character.png"
    outfit = tmp_path / "outfit.png"
    Image.new("RGB", (64, 64), (10, 20, 30)).save(char)
    Image.new("RGB", (64, 64), (40, 50, 60)).save(outfit)
    job = tmp_path / "direct-job.json"
    job.write_text(json.dumps({"prompt": "Studio dance", "character_images": [str(char)],
                               "clothing_images": [str(outfit)]}), encoding="utf-8")
    assert main(["direct", "--job", str(job)]) == 0
    plan = _out(capsys)
    assert plan["source"] == "deterministic_fallback"
    assert "<Picture 1>" in plan["effective_prompt"]

    assert main(["storyboard", "--job", "examples/m3-storyboard-job.json", "--plan-only"]) == 0
    plan = _out(capsys)
    assert plan["shots"] and abs(sum(shot["duration"] for shot in plan["shots"]) - plan["total_duration"]) < 1e-6


def test_cli_benchmark_staging_rules():
    job = {
        "prompt": "dance", "reference_video": "d.mp4", "character_images": ["c.png"],
        "clothing_images": ["o.png"], "oom_fallback": True, "steps": 30, "turbo": False,
    }
    smoke = benchmark_job(job, "smoke")
    assert smoke["oom_fallback"] is False
    assert smoke["duration"] == 3.0 and smoke["steps"] == 25
    for field in ("reference_video", "reference_audio", "character_images", "clothing_images", "additional_reference_images"):
        assert field not in smoke
    identity = benchmark_job(job, "identity-motion")
    assert identity["reference_video"] == "d.mp4" and "clothing_images" not in identity
    clothing = benchmark_job(job, "clothing")
    assert clothing["clothing_images"] == ["o.png"]
    with pytest.raises(ValueError):
        benchmark_job(job, "resolution")
    assert benchmark_job(job, "resolution", megapixels=0.8)["megapixels"] == 0.8
    with pytest.raises(ValueError):
        benchmark_job(job, "nonsense")


def test_cli_benchmark_generate_receives_only_generate_kwargs(capsys, monkeypatch, tmp_path):
    import m3_pipeline.cli as cli_module
    from m3_pipeline.pipeline import GenerationResult

    received = {}

    def fake_generate(self, **kwargs):
        received.update(kwargs)
        return GenerationResult("v.mp4", "r.json", "w.json", 1, [], {}, None, None)

    monkeypatch.setattr("m3_pipeline.pipeline.MiniMaxH3Pipeline.generate", fake_generate)
    job_file = tmp_path / "job.json"
    job_file.write_text(json.dumps({"prompt": "dance"}), encoding="utf-8")
    assert main(["benchmark", "--job", str(job_file), "--stage", "smoke"]) == 0
    payload = _out(capsys)
    assert "benchmark_stage" not in received
    assert payload["benchmark_stage"] == "smoke"


def test_cli_export_workflows_and_dance_wan_plan_only(capsys, tmp_path):
    target = tmp_path / "wf"
    assert main(["export-workflows", "--directory", str(target)]) == 0
    exported = {p.name for p in target.glob("*.json")}
    assert len(exported) >= 12
    capsys.readouterr()

    assert main(["dance-wan", "--job", "examples/wan-dance-job.json", "--plan-only"]) == 0
    report = _out(capsys)
    assert report["status"] == "planned" and len(report["commands"]) == 2


def test_mm3_console_help():
    import subprocess

    result = subprocess.run([".venv/bin/mm3", "--help"], capture_output=True, text=True, cwd=Path(__file__).parents[1])
    assert result.returncode == 0
    for command in ("preflight", "download-models", "serve", "serve-m3", "generate", "benchmark",
                    "direct", "storyboard", "dance-quality-setup", "dance-review", "dance-resume",
                    "dance-auto-qa", "dance-wan", "export-workflows"):
        assert command in result.stdout


def test_media_subcommands_accept_root(tmp_path):
    from m3_pipeline.cli import parser

    # download-models / preflight / serve each take --root; parse must not reject it.
    for argv in (
        ["download-models", "--root", str(tmp_path), "--profile", "int8-encoder"],
        ["preflight", "--root", str(tmp_path), "--local"],
        ["serve", "--root", str(tmp_path), "--print-command"],
    ):
        args = parser().parse_args(argv)
        assert args.root == str(tmp_path)
