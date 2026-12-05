"""Unified mm3 command line interface."""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import shutil
import sys
from pathlib import Path

PROGRAM = "mm3"
DEFAULT_STORYBOARD_DURATION = 10.0


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog=PROGRAM, description="Hybrid MiniMax-M3 + MiniMax-H3 video, dance, and storyboard pipeline.")
    subs = ap.add_subparsers(dest="command", required=True)

    p = subs.add_parser("preflight", help="Check RAM, GPU, kernels, media tools, and the M3 endpoint")
    p.add_argument("--profile", default=None)
    p.add_argument("--kernels", action="store_true", help="Run CUDA quantized-kernel and SageAttention smokes")
    p.add_argument("--local", action="store_true", help="Developer-machine mode: no GPU required")
    p.add_argument("--check-m3", action="store_true", help="Probe the configured MiniMax-M3 endpoint")
    p.add_argument("--root", default=None)
    p.add_argument("--output", default=None, help="Write the JSON report to this path")

    p = subs.add_parser("download-models", help="Download and verify the H3 checkpoints")
    p.add_argument("--profile", default=None)
    p.add_argument("--root", default=None)
    p.add_argument("--verify-existing", action="store_true", help="Re-hash files already on disk")

    p = subs.add_parser("serve", help="Run the managed ComfyUI H3 server")
    p.add_argument("--port", type=int, default=8188)
    p.add_argument("--profile", default=None)
    p.add_argument("--root", default=None)
    p.add_argument("--print-command", action="store_true")

    p = subs.add_parser("serve-m3", help="Serve a self-hosted MiniMax-M3 cluster engine")
    p.add_argument("--engine", choices=["vllm", "sglang"], default="vllm")
    p.add_argument("--profile", default="m3.1-flash-nvfp4")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--tp-size", type=int, default=None)
    p.add_argument("--model-dir", default=None)
    p.add_argument("--print-command", action="store_true")

    p = subs.add_parser("generate", help="Run one single-clip Ref2VA generation from a job JSON")
    p.add_argument("--job", required=True)
    p.add_argument("--server", default=os.environ.get("MM3_SERVER_URL", "http://127.0.0.1:8188"))
    p.add_argument("--profile", default=None)
    p.add_argument("--root", default=None)
    p.add_argument("--no-m3-director", action="store_true")
    p.add_argument("--m3-qa", action="store_true")

    p = subs.add_parser("benchmark", help="Run one benchmark stage from a job JSON")
    p.add_argument("--job", required=True)
    p.add_argument("--stage", required=True,
                   choices=["smoke", "five-second", "target", "identity-motion", "clothing", "resolution"])
    p.add_argument("--megapixels", type=float, default=None)
    p.add_argument("--server", default=os.environ.get("MM3_SERVER_URL", "http://127.0.0.1:8188"))
    p.add_argument("--profile", default=None)
    p.add_argument("--root", default=None)

    p = subs.add_parser("direct", help="Preview the M3 director prompt without any GPU spend")
    p.add_argument("--job", required=True)
    p.add_argument("--output", default=None)

    p = subs.add_parser("storyboard", help="Plan or render a multi-shot storyboard from a job JSON")
    p.add_argument("--job", required=True)
    p.add_argument("--server", default=os.environ.get("MM3_SERVER_URL", "http://127.0.0.1:8188"))
    p.add_argument("--profile", default=None)
    p.add_argument("--root", default=None)
    p.add_argument("--plan-only", action="store_true")
    p.add_argument("--output", default=None, help="Write the plan JSON to this path")

    p = subs.add_parser("dance-quality-setup", help="Download the verified MediaPipe pose model")
    p.add_argument("--directory", required=True)

    p = subs.add_parser("dance-review", help="Approve dance sections after visual review")
    p.add_argument("--report", required=True)
    p.add_argument("--approve", type=int, nargs="*", default=[])
    p.add_argument("--note", default="")

    p = subs.add_parser("dance-resume", help="Rerender selected dance sections, or assemble reviewed ones")
    p.add_argument("--job-directory", required=True, help="Server-relative output/mm3/dance path")
    p.add_argument("--sections", type=int, nargs="*", default=[])
    p.add_argument("--seed", type=int, default=-1)
    p.add_argument("--server", default=os.environ.get("MM3_SERVER_URL", "http://127.0.0.1:8188"))
    p.add_argument("--timeout", type=int, default=21600)

    p = subs.add_parser("dance-auto-qa", help="Run the closed-loop M3 auto-rerender controller")
    p.add_argument("--report", required=True)
    p.add_argument("--job-directory", required=True)
    p.add_argument("--max-rounds", type=int, default=2)
    p.add_argument("--seed", type=int, default=100000)
    p.add_argument("--server", default=os.environ.get("MM3_SERVER_URL", "http://127.0.0.1:8188"))
    p.add_argument("--timeout", type=int, default=21600)

    p = subs.add_parser("dance-wan", help="Run or plan the Wan2.2-Animate comparison job")
    p.add_argument("--job", required=True)
    p.add_argument("--plan-only", action="store_true")

    p = subs.add_parser("export-workflows", help="Copy all workflow JSONs to a directory")
    p.add_argument("--directory", required=True)

    return ap


def read_job(path) -> dict:
    job = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(job, dict):
        raise ValueError(f"Job file must contain a JSON object: {path}")
    return job


def benchmark_job(job: dict, stage: str, megapixels: float | None = None) -> dict:
    """Strip a job to one benchmark stage; a failed requested size must not pass."""
    job = dict(job)
    job["oom_fallback"] = False
    job["steps"] = 25
    job["turbo"] = False
    if stage == "smoke":
        job.update(duration=3.0, megapixels=0.98)
    elif stage == "five-second":
        job.update(duration=5.0, megapixels=0.98)
    elif stage == "target":
        job.update(duration=15.0, megapixels=0.98)
    elif stage in ("identity-motion", "clothing", "resolution"):
        job.update(duration=5.0, megapixels=0.98)
    else:
        raise ValueError(f"Unknown benchmark stage {stage!r}")
    if stage in ("smoke", "five-second", "target"):
        for field in ("reference_video", "reference_audio", "character_images", "clothing_images", "additional_reference_images"):
            job.pop(field, None)
        job["prompt"] = "A full-body dancer performs a simple dance in a studio. Natural motion, soft lighting and synchronized rhythmic music."
    if stage == "identity-motion":
        job.pop("clothing_images", None)
        if not job.get("reference_video") or not job.get("character_images"):
            raise ValueError("identity-motion benchmark requires a character image and reference video")
    if stage in ("clothing", "resolution"):
        if not all(job.get(k) for k in ("reference_video", "character_images", "clothing_images")):
            raise ValueError("This benchmark requires dance video, character image and clothing image")
    if stage == "resolution":
        if megapixels not in (0.7, 0.8, 0.98):
            raise ValueError("Choose --megapixels 0.7, 0.8 or 0.98; test each separately")
        job["megapixels"] = megapixels
    job["benchmark_stage"] = stage
    return job


def _emit(value, output=None):
    text = json.dumps(value, indent=2)
    if output:
        from m3_pipeline.config import write_json
        write_json(output, value)
    print(text)


def _pipeline(args, **kwargs):
    from m3_pipeline.config import DEFAULT_H3_PROFILE
    from m3_pipeline.pipeline import MiniMaxH3Pipeline

    profile = kwargs.get("profile") or args.profile or os.environ.get("MM3_H3_PROFILE") or DEFAULT_H3_PROFILE
    return MiniMaxH3Pipeline(args.server, args.root, profile,
                             os.environ.get("MM3_HTTP_USERNAME"), os.environ.get("MM3_HTTP_PASSWORD"),
                             progress=lambda message: print(message, file=sys.stderr, flush=True))


def run(args) -> int:
    if args.command == "preflight":
        from m3_pipeline.preflight import preflight

        root = args.root or os.environ.get("MM3_ROOT") or "/data/minimax-m3"
        report = preflight(root, args.profile or "int8-encoder", args.kernels, not args.local, args.check_m3)
        _emit(report, args.output)
        return 0 if report["passed"] else 1

    if args.command == "download-models":
        from m3_pipeline.config import RuntimePaths
        from m3_pipeline.models import ModelManager

        paths = RuntimePaths(Path(args.root).expanduser().resolve()) if args.root else RuntimePaths.default()
        paths.create()
        verified = ModelManager(paths.models, args.profile or "int8-encoder").download(verify_existing=args.verify_existing)
        _emit(verified)
        return 0

    if args.command == "serve":
        from m3_pipeline.config import RuntimePaths
        from m3_pipeline.server import serve

        root = args.root or os.environ.get("MM3_ROOT") or "/data/minimax-m3"
        printed = serve(root, args.port, args.print_command, args.profile or "int8-encoder")
        if printed:
            print(printed)
        return 0

    if args.command == "serve-m3":
        from m3_pipeline.server import serve_m3

        printed = serve_m3(args.engine, args.profile, args.port, args.tp_size, args.model_dir, args.print_command)
        if printed:
            print(printed)
        return 0

    if args.command == "generate":
        job = read_job(args.job)
        job.setdefault("use_m3_director", True)
        if args.no_m3_director:
            job["use_m3_director"] = False
        if args.m3_qa:
            job["use_m3_qa"] = True
        result = _pipeline(args).generate(**job)
        _emit(dataclasses.asdict(result))
        return 0

    if args.command == "benchmark":
        job = benchmark_job(read_job(args.job), args.stage, args.megapixels)
        stage = job.pop("benchmark_stage")  # bookkeeping only; generate() rejects unknown kwargs
        result = _pipeline(args).generate(**job)
        payload = dataclasses.asdict(result)
        payload["benchmark_stage"] = stage
        _emit(payload)
        return 0

    if args.command == "direct":
        from m3_pipeline.m3_client import M3Client
        from m3_pipeline.m3_director import M3Director
        from m3_pipeline.references import ReferenceManager
        from m3_pipeline.media import sample_video_frames

        job = read_job(args.job)
        refs = ReferenceManager.images(job.get("character_images") or [], job.get("clothing_images") or [],
                                       job.get("additional_reference_images") or [])
        refs = ReferenceManager.mapping(refs, job.get("reference_video"), bool(job.get("paired_audio")), job.get("reference_audio"))
        keyframes = []
        if job.get("reference_video") and Path(job["reference_video"]).expanduser().is_file():
            keyframes = sample_video_frames(job["reference_video"], Path("direct-keyframes"), max_frames=4)
        plan = M3Director(M3Client()).direct_ref2va(job.get("prompt", ""), refs, video_keyframes=keyframes)
        _emit(dataclasses.asdict(plan), args.output)
        return 0

    if args.command == "storyboard":
        from m3_pipeline.config import write_json
        from m3_pipeline.m3_client import M3Client
        from m3_pipeline.m3_storyboard import M3StoryboardPlanner

        job = read_job(args.job)
        plan = M3StoryboardPlanner(M3Client()).plan(
            job["concept"],
            total_duration=job.get("total_duration", DEFAULT_STORYBOARD_DURATION),
            max_shot_duration=job.get("max_shot_duration", 5.0),
            outfit_count=job.get("outfit_count", len(job.get("clothing_images") or []) or 1),
            aspect_ratio=job.get("aspect_ratio", "16:9"),
        )
        data = dataclasses.asdict(plan)
        data["total_duration"] = job.get("total_duration", DEFAULT_STORYBOARD_DURATION)
        if args.plan_only:
            _emit(data, job.get("output") if args.output is None else args.output)
            return 0
        from m3_pipeline.storyboard_pipeline import MiniMaxStoryboardPipeline

        result = MiniMaxStoryboardPipeline(_pipeline(args), planner=M3StoryboardPlanner(M3Client())).generate(
            job["concept"],
            character_images=job.get("character_images") or [],
            clothing_images=job.get("clothing_images") or [],
            reference_audio=job.get("reference_audio"),
            total_duration=job.get("total_duration", DEFAULT_STORYBOARD_DURATION),
            max_shot_duration=job.get("max_shot_duration", 5.0),
            megapixels=job.get("megapixels", 0.98),
            aspect_ratio=job.get("aspect_ratio", "16:9"),
            seed=job.get("seed", 123456789),
            continuity=job.get("continuity", True),
            max_rerenders=job.get("max_rerenders", 1),
            steps=job.get("steps", 25),
            turbo=job.get("turbo", False),
        )
        _emit(dataclasses.asdict(result))
        return 0

    if args.command == "dance-quality-setup":
        from m3_pipeline.dance_quality import download_pose_model

        _emit(download_pose_model(Path(args.directory) / "pose_landmarker_lite.task"))
        return 0

    if args.command == "dance-review":
        from m3_pipeline.dance_resume import approve_sections

        if not args.approve:
            report = json.loads(Path(args.report).read_text())
            _emit({section["index"]: {"status": section.get("status"),
                                      "quality": (section.get("quality") or {}).get("status")}
                   for section in report["sections"]})
            return 0
        _emit(approve_sections(args.report, args.approve, args.note)["sections"])
        return 0

    if args.command == "dance-resume":
        from m3_pipeline.client import ComfyClient

        client = ComfyClient(args.server, os.environ.get("MM3_HTTP_USERNAME"), os.environ.get("MM3_HTTP_PASSWORD"))
        info = client.check()
        if "H3DanceResume" not in info:
            raise RuntimeError("Restart ComfyUI after updating the dance custom nodes")
        graph = {"1": {"class_type": "H3DanceResume", "inputs": {
            "job_directory": args.job_directory, "sections": json.dumps(args.sections), "seed": args.seed}}}
        _emit(client.execute(graph, timeout=args.timeout, progress=lambda s: print(s, file=sys.stderr, flush=True)))
        return 0

    if args.command == "dance-auto-qa":
        from m3_pipeline.client import ComfyClient
        from m3_pipeline.dance_resume import AutoRerenderController
        from m3_pipeline.m3_client import M3Client
        from m3_pipeline.m3_qa import M3VisualJudge

        client = ComfyClient(args.server, os.environ.get("MM3_HTTP_USERNAME"), os.environ.get("MM3_HTTP_PASSWORD"))
        judge = M3VisualJudge(M3Client())
        summary = AutoRerenderController(client, judge=judge, max_rounds=args.max_rounds).run(
            args.report, args.job_directory, base_seed=args.seed, timeout=args.timeout)
        _emit(summary)
        return 0

    if args.command == "dance-wan":
        from m3_pipeline.wan_dance import run_wan_job

        _emit(run_wan_job(args.job, plan_only=args.plan_only))
        return 0

    if args.command == "export-workflows":
        from m3_pipeline.config import ASSETS

        target = Path(args.directory)
        target.mkdir(parents=True, exist_ok=True)
        copied = []
        for source in sorted((ASSETS / "workflows").glob("*.json")):
            shutil.copy2(source, target / source.name)
            copied.append(source.name)
        _emit({"directory": str(target), "workflows": copied})
        return 0

    raise ValueError(f"Unknown command {args.command!r}")


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    try:
        return run(args)
    except KeyboardInterrupt:
        print(f"{PROGRAM}: interrupted", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"{PROGRAM}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
