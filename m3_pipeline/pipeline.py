"""Single-clip Ref2VA pipeline with M3 director/QA hooks and an OOM ladder."""

from __future__ import annotations

import dataclasses
import json
import secrets
import time
import uuid
from pathlib import Path

from m3_pipeline.client import ComfyClient, ComfyExecutionError
from m3_pipeline.config import DEFAULT_H3_PROFILE, RuntimePaths, write_json
from m3_pipeline.locking import file_lock
from m3_pipeline.media import prepare_audio, prepare_image, prepare_video, sample_video_frames, verify_output
from m3_pipeline.m3_client import M3Client
from m3_pipeline.m3_director import M3Director
from m3_pipeline.m3_qa import M3VisualJudge
from m3_pipeline.references import (
    FPS,
    PromptBuilder,
    Reference,
    ReferenceManager,
    canvas,
    frame_count,
)
from m3_pipeline.workflow import add_frame_guides, build_workflow, validate_graph


class GenerationError(RuntimeError):
    """One failed generation attempt; carries the job report path."""

    def __init__(self, message: str, report_path):
        super().__init__(message)
        self.report_path = str(report_path)


@dataclasses.dataclass(frozen=True)
class GenerationResult:
    """Outcome of one single-clip generation, including M3 plans and verdicts."""

    video_path: str
    report_path: str
    workflow_path: str
    seed: int
    reference_mapping: list
    performance_report: dict
    director_plan: dict | None
    qa_verdict: dict | None


AliasName = "MiniMaxM3VideoPipeline"


def fallback_attempts(megapixels: float, mode: str) -> list[tuple[float, str, int, str]]:
    """Bounded retries; never increase an already smaller requested canvas."""
    attempts = [
        (megapixels, mode, 0, "requested settings"),
        (megapixels, "match", 1, "OOM cleanup, encoder offload, match references"),
        (megapixels, "match", 2, "stronger dynamic residency headroom"),
    ]
    for reduced in (0.5, 0.4):
        if reduced < megapixels:
            attempts.append((reduced, "match", 2, f"reduce canvas to {reduced} MP"))
    return attempts


class MiniMaxH3Pipeline:
    """Client-side runner for one H3 Ref2VA generation on a ComfyUI server."""

    def __init__(
        self,
        server_url: str = "http://127.0.0.1:8188",
        root: str | Path | None = None,
        profile: str = DEFAULT_H3_PROFILE,
        username: str | None = None,
        password: str | None = None,
        client: ComfyClient | None = None,
        m3_client: M3Client | None = None,
        progress=print,
    ):
        self.paths = RuntimePaths(Path(root).expanduser().resolve()) if root else RuntimePaths.default()
        self.profile = profile
        self.client = client or ComfyClient(server_url, username, password)
        self.m3_client = m3_client
        self.progress = progress

    def generate(
        self,
        prompt: str,
        reference_video: str | Path | None = None,
        character_images=(),
        clothing_images=(),
        additional_reference_images=(),
        reference_audio: str | Path | None = None,
        duration: float = 15.0,
        megapixels: float = 0.98,
        seed: int | None = None,
        *,
        aspect_ratio: str = "16:9",
        ref_image_size: str = "max",
        include_video_audio: bool = True,
        reference_video_start: float = 0.0,
        scheduler: str = "simple",
        steps: int = 25,
        turbo: bool = False,
        oom_fallback: bool = False,
        use_m3_director: bool = True,
        use_m3_qa: bool = False,
        frame_guides: tuple[tuple[int, str | Path], ...] = (),
        timeout: float = 21600,
    ) -> GenerationResult:
        length = frame_count(duration)
        canvas(megapixels, aspect_ratio)
        if ref_image_size not in ("match", "max"):
            raise ValueError("ref_image_size must be match or max")
        if scheduler not in ("simple", "beta", "normal"):
            raise ValueError("scheduler must be simple, beta or normal")
        if not isinstance(turbo, bool):
            raise ValueError("turbo must be a boolean")
        if isinstance(steps, bool) or not isinstance(steps, int) or not 1 <= steps <= 100:
            raise ValueError("steps must be an integer between 1 and 100")
        if turbo and steps != 4:
            raise ValueError("Turbo requires exactly four steps; disable turbo for base sampling")
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        if seed is None:
            seed = secrets.randbits(63)
        if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**64:
            raise ValueError("seed must be an integer in [0, 2**64)")
        images = ReferenceManager.images(character_images, clothing_images, additional_reference_images)
        for path in (reference_video, reference_audio):
            if path and not Path(path).expanduser().is_file():
                raise FileNotFoundError(path)
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a nonempty string")
        self.paths.create()
        with file_lock(self.paths.root / "locks" / "generation.lock"):
            return self._generate(
                prompt, images, reference_video, reference_audio, duration, megapixels,
                length, seed, aspect_ratio, ref_image_size, include_video_audio,
                reference_video_start, scheduler, steps, turbo, oom_fallback,
                use_m3_director, use_m3_qa, frame_guides, timeout,
            )

    def _direct(
        self,
        prompt: str,
        images: list[Reference],
        reference_video: str | Path | None,
        reference_keyframes: list[str],
    ) -> dict | None:
        """Run the M3 director when online; return the plan as a plain dict."""
        if not (self.m3_client and self.m3_client.is_online()):
            return None
        director = M3Director(self.m3_client)
        try:
            plan = director.direct_ref2va(prompt, images, video_keyframes=reference_keyframes)
            return dataclasses.asdict(plan)
        except Exception as error:
            return {
                "effective_prompt": PromptBuilder.build(prompt, images),
                "scene_notes": "",
                "outfit_durations": [],
                "transition_seconds": 0.0,
                "asset_warnings": [f"M3 director failed: {error}"],
                "source": "deterministic_fallback",
            }

    def _judge(
        self,
        video_path: str | Path,
        section_prompt: str,
    ) -> dict | None:
        """Run the M3 visual judge on sampled keyframes of the generated video."""
        if not (self.m3_client and self.m3_client.is_online()):
            return None
        frames = sample_video_frames(video_path, Path(video_path).parent / "qa-frames", max_frames=6)
        judge = M3VisualJudge(self.m3_client)
        verdict = judge.evaluate(frames, motion_report=None, section_prompt=section_prompt)
        return dataclasses.asdict(verdict)

    def _generate(
        self,
        prompt: str,
        images: list[Reference],
        video: str | Path | None,
        audio: str | Path | None,
        duration: float,
        megapixels: float,
        length: int,
        seed: int,
        aspect: str,
        mode: str,
        include_audio: bool,
        video_start: float,
        scheduler: str,
        steps: int,
        turbo: bool,
        oom_fallback: bool,
        use_m3_director: bool,
        use_m3_qa: bool,
        frame_guides: tuple,
        timeout: float,
    ) -> GenerationResult:
        job_id = time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + "-" + uuid.uuid4().hex[:10]
        job_dir = self.paths.root / "jobs" / job_id
        job_dir.mkdir(parents=True)
        started = time.monotonic()
        report_path = job_dir / "report.json"
        report: dict = {
            "job_id": job_id, "status": "preparing", "seed": seed,
            "requested_duration": duration, "actual_duration": length / FPS, "frame_count": length,
            "profile": self.profile, "requested_megapixels": megapixels, "steps": steps,
            "turbo": turbo, "scheduler": scheduler, "attempts": [],
        }
        write_json(report_path, report)
        try:
            self.client.check()
            attempts = fallback_attempts(megapixels, mode) if oom_fallback else [(megapixels, mode, 0, "requested settings")]
            for index, (mp, ref_mode, memory_level, reason) in enumerate(attempts):
                width, height = canvas(mp, aspect)
                attempt_id = f"{job_id}-a{index + 1}"
                work = job_dir / f"attempt-{index + 1}"
                work.mkdir()
                prep_start = time.monotonic()
                uploaded_images = []
                for i, image in enumerate(images):
                    prepared = work / f"picture-{i + 1}.png"
                    prepare_image(image.path, prepared, width, height, ref_mode)
                    uploaded_images.append(self.client.upload(prepared, attempt_id))
                video_info = None
                uploaded_video = None
                reference_keyframes: list[str] = []
                if video:
                    prepared = work / "reference.mp4"
                    video_info = prepare_video(Path(video).expanduser(), prepared, length / FPS,
                                               width, height, video_start, include_audio)
                    uploaded_video = self.client.upload(prepared, attempt_id)
                    reference_keyframes = sample_video_frames(prepared, work / "reference-frames", max_frames=4)
                uploaded_audio = None
                if audio:
                    prepared = work / "reference-audio.wav"
                    prepare_audio(Path(audio).expanduser(), prepared, length / FPS)
                    uploaded_audio = self.client.upload(prepared, attempt_id)
                paired = bool(video_info and video_info["paired_audio"])
                refs = ReferenceManager.mapping(images, video, paired, audio)
                director_plan = self._direct(prompt, refs, video, reference_keyframes) if use_m3_director else None
                if director_plan and director_plan.get("effective_prompt"):
                    effective_prompt = director_plan["effective_prompt"]
                else:
                    effective_prompt = PromptBuilder.build(prompt, refs)
                PromptBuilder.validate_tags(effective_prompt, refs)
                graph = validate_graph(build_workflow(
                    prompt=effective_prompt, images=uploaded_images,
                    video=uploaded_video, audio=uploaded_audio, include_video_audio=paired,
                    width=width, height=height, length=length, seed=seed, job_id=attempt_id,
                    memory_level=memory_level, ref_image_size=ref_mode, profile=self.profile,
                    scheduler=scheduler, steps=steps, turbo=turbo,
                ))
                if frame_guides:
                    uploaded_guides = [
                        (frame, self.client.upload(path, attempt_id))
                        for frame, path in frame_guides
                    ]
                    add_frame_guides(graph, uploaded_guides)
                graph["201"]["inputs"]["reference_mapping"] = json.dumps([r.dict() for r in refs])
                workflow_path = work / "workflow-api.json"
                write_json(workflow_path, graph)
                write_json(work / "references.json", [r.dict() for r in refs])
                (work / "prompt.txt").write_text(effective_prompt + "\n", encoding="utf-8")
                attempt = {
                    "attempt": index + 1, "job_id": attempt_id, "reason": reason,
                    "megapixels": mp, "width": width, "height": height,
                    "ref_image_size": ref_mode, "memory_level": memory_level,
                    "preprocessing_seconds": time.monotonic() - prep_start,
                    "reference_video": video_info, "workflow_path": str(workflow_path),
                }
                report["attempts"].append(attempt)
                report.update(status="running", reference_mapping=[r.dict() for r in refs])
                write_json(report_path, report)
                if self.progress:
                    self.progress(f"Attempt {index + 1}: {width}x{height}, {length} frames, seed {seed}; {reason}")
                attempt_start = time.monotonic()
                try:
                    history = self.client.execute(graph, timeout, self.progress)
                except ComfyExecutionError as exc:
                    attempt.update(status="oom" if exc.is_oom else "failed", error=exc.details,
                                   wall_seconds=time.monotonic() - attempt_start)
                    telemetry = self.paths.output / "mm3" / attempt_id / "telemetry.json"
                    if telemetry.is_file():
                        attempt["server"] = json.loads(telemetry.read_text())
                    write_json(report_path, report)
                    if not exc.is_oom:
                        raise
                    continue
                outputs = history.get("outputs", {}).get("92", {})
                candidates = [
                    item for value in outputs.values() if isinstance(value, list)
                    for item in value
                    if isinstance(item, dict) and item.get("filename", "").endswith(".mp4")
                ]
                if not candidates:
                    raise RuntimeError("ComfyUI finished without an MP4 output")
                video_path = self.client.download(candidates[0], job_dir / "generated.mp4")
                media = verify_output(video_path, length)
                attempt.update(status="completed", wall_seconds=time.monotonic() - attempt_start,
                               server=(outputs.get("h3_report") or [None])[0])
                total = time.monotonic() - started
                qa_verdict = self._judge(video_path, effective_prompt) if use_m3_qa else None
                report.update(
                    status="completed", video_path=str(video_path), total_wall_seconds=total,
                    compute_seconds_per_output_second=total / (length / FPS),
                    effective_megapixels=mp, effective_width=width, effective_height=height,
                    fallback_used=index > 0, media=media,
                    director_plan=director_plan, qa_verdict=qa_verdict,
                )
                write_json(report_path, report)
                return GenerationResult(
                    str(video_path), str(report_path), str(workflow_path), seed,
                    [r.dict() for r in refs], report, director_plan, qa_verdict,
                )
            if not oom_fallback:
                raise RuntimeError("CUDA OOM at requested quality; automatic quality reductions are disabled")
            raise RuntimeError("CUDA OOM fallback exhausted, including available 0.5/0.4 MP reductions; duration was preserved")
        except Exception as exc:
            report.update(status="failed", error=str(exc), total_wall_seconds=time.monotonic() - started)
            write_json(report_path, report)
            raise GenerationError(f"{exc} (report: {report_path})", report_path) from exc


MiniMaxM3VideoPipeline = MiniMaxH3Pipeline
