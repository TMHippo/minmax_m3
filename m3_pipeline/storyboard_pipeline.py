"""Multi-shot storyboard-to-video pipeline with continuity chaining and concat."""

from __future__ import annotations

import dataclasses
import time
import uuid
from pathlib import Path

from m3_pipeline.config import write_json
from m3_pipeline.m3_storyboard import M3StoryboardPlanner, ShotSpec, StoryboardPlan
from m3_pipeline.media import count_frames, executable, run, verify_output
from m3_pipeline.pipeline import GenerationResult, MiniMaxH3Pipeline
from m3_pipeline.references import FPS


@dataclasses.dataclass
class StoryboardResult:
    """Outcome of one storyboard render: final video plus per-shot metadata."""

    video_path: str
    report_path: str
    shots: list[dict]
    storyboard_plan: dict


def _extract_last_frame(video_path: str | Path, destination: str | Path) -> str:
    """Extract the final frame of a rendered shot as a PNG continuity guide."""
    frames = count_frames(video_path)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    run([
        executable("ffmpeg"), "-nostdin", "-v", "error", "-y",
        "-i", str(video_path),
        "-vf", f"select=gte(n\\,{frames - 1})",
        "-frames:v", "1",
        str(destination),
    ])
    if not destination.is_file():
        raise RuntimeError(f"Continuity frame extraction produced no file: {destination}")
    return str(destination)


class MiniMaxStoryboardPipeline:
    """Render a storyboard plan shot-by-shot, chain continuity, and concat."""

    def __init__(self, video_pipeline: MiniMaxH3Pipeline, planner: M3StoryboardPlanner | None = None):
        self.video_pipeline = video_pipeline
        self.planner = planner or M3StoryboardPlanner()

    def generate(
        self,
        concept: str,
        *,
        character_images=(),
        clothing_images=(),
        reference_audio=None,
        total_duration: float = 10.0,
        max_shot_duration: float = 5.0,
        megapixels: float = 0.98,
        aspect_ratio: str = "16:9",
        seed: int = 123456789,
        continuity: bool = True,
        max_rerenders: int = 1,
        steps: int = 25,
        turbo: bool = False,
    ) -> StoryboardResult:
        plan: StoryboardPlan = self.planner.plan(
            concept,
            total_duration=total_duration,
            max_shot_duration=max_shot_duration,
            outfit_count=len(clothing_images) or 1,
            aspect_ratio=aspect_ratio,
        )
        root = Path(self.video_pipeline.paths.root)
        job_id = time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + "-" + uuid.uuid4().hex[:10]
        job_dir = root / "jobs" / ("storyboard-" + job_id)
        job_dir.mkdir(parents=True, exist_ok=True)
        report_path = job_dir / "report.json"
        report: dict = {"job_id": job_id, "concept": concept, "status": "running", "shots": []}
        write_json(report_path, report)

        completed: list[tuple[ShotSpec, GenerationResult]] = []
        guides: tuple[tuple[int, str], ...] = ()
        try:
            for spec in plan.shots:
                shot_seed = seed + spec.index
                prompt = spec.prompt
                attempts = 0
                while True:
                    result: GenerationResult = self.video_pipeline.generate(
                        prompt=prompt,
                        character_images=character_images,
                        clothing_images=clothing_images,
                        reference_audio=reference_audio,
                        duration=spec.duration,
                        megapixels=megapixels,
                        seed=shot_seed,
                        aspect_ratio=aspect_ratio,
                        steps=steps,
                        turbo=turbo,
                        use_m3_qa=True,
                        frame_guides=guides,
                    )
                    attempts += 1
                    verdict = result.qa_verdict or {}
                    if not verdict.get("recommend_rerender") or attempts > max_rerenders:
                        break
                    shot_seed += 1
                    delta = verdict.get("suggested_prompt_delta") or ""
                    if delta:
                        prompt = f"{prompt} {delta}".strip()
                completed.append((spec, result))
                shot_record = {
                    "index": spec.index,
                    "prompt": prompt,
                    "duration": spec.duration,
                    "video_path": result.video_path,
                    "seed": result.seed,
                    "qa_verdict": result.qa_verdict,
                    "attempts": attempts,
                }
                report["shots"].append(shot_record)
                write_json(report_path, report)
                if continuity and spec.index < plan.shots[-1].index:
                    guide = _extract_last_frame(
                        result.video_path,
                        job_dir / f"continuity-{spec.index}.png",
                    )
                    guides = ((0, guide),)

            total_frames = 0
            concat_list = job_dir / "shots.txt"
            lines = []
            for spec, result in completed:
                total_frames += count_frames(result.video_path)
                lines.append("file '" + str(Path(result.video_path).resolve()) + "'")
            concat_list.write_text("\n".join(lines) + "\n", encoding="utf-8")
            final_path = job_dir / "storyboard.mp4"
            run([
                executable("ffmpeg"), "-nostdin", "-v", "error", "-y",
                "-f", "concat", "-safe", "0", "-i", str(concat_list),
                "-c", "copy", str(final_path),
            ])
            verify_output(final_path, total_frames)
            report.update(
                status="completed",
                video_path=str(final_path),
                total_frames=total_frames,
                storyboard_plan=dataclasses.asdict(plan),
            )
            write_json(report_path, report)
            return StoryboardResult(
                str(final_path), str(report_path), report["shots"], dataclasses.asdict(plan),
            )
        except Exception as exc:
            report.update(status="failed", error=str(exc))
            write_json(report_path, report)
            raise
