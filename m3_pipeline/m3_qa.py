"""M3 multimodal visual QA judge for generated keyframes and pose reports."""

from __future__ import annotations

import dataclasses
from pathlib import Path

from m3_pipeline.m3_client import M3Client

JUDGE_SYSTEM_PROMPT = (
    "You are the visual QA judge of a dance video pipeline. You receive side-by-side "
    "keyframes (source reference on the left, generated output on the right), an "
    "optional pose motion report, and the section prompt. Score identity, garment, "
    "anatomy, and motion_sync each between 0.0 and 1.0. Return one JSON object with "
    "keys: scores (object), issues (list of strings), suggested_prompt_delta (one "
    "English sentence to fix the worst issue, or empty string)."
)


@dataclasses.dataclass
class VisualQAVerdict:
    """Combined pose + multimodal verdict for one rendered section."""

    status: str
    scores: dict[str, float]
    issues: list[str]
    suggested_prompt_delta: str
    recommend_rerender: bool
    source: str


class M3VisualJudge:
    """Fuse deterministic pose screening with multimodal M3 scoring."""

    def __init__(self, client: M3Client | None = None):
        self.client = client or M3Client()

    def evaluate(
        self,
        review_frames: list[str | Path],
        motion_report: dict | None = None,
        section_prompt: str = "",
        min_score: float = 0.7,
    ) -> VisualQAVerdict:
        motion = motion_report or {}
        pose_failed = motion.get("status") == "fail"
        scores: dict[str, float] = {}
        issues: list[str] = []
        delta = ""
        source = "deterministic_fallback"

        if pose_failed:
            issues.append(
                "Pose screening failed on frames: "
                + ", ".join(str(frame) for frame in motion.get("bad_frames") or [])
            )
            delta = "Keep the dancer inside the frame and follow the reference motion timing exactly."

        if self.client.is_online():
            user_text = (
                f"Section prompt: {section_prompt}\n\n"
                f"Pose motion report: {motion}\n\n"
                "Judge the generated output against the reference and return the JSON verdict."
            )
            try:
                answer = self.client.chat_json(
                    JUDGE_SYSTEM_PROMPT,
                    user_text,
                    image_paths=list(review_frames),
                )
                raw_scores = answer.get("scores") or {}
                scores = {
                    str(key): float(value)
                    for key, value in raw_scores.items()
                    if isinstance(value, (int, float)) and not isinstance(value, bool)
                }
                issues += [str(item) for item in answer.get("issues") or []]
                delta = str(answer.get("suggested_prompt_delta") or delta)
                source = "m3_api"
            except Exception as error:
                issues.append(f"M3 visual judging unavailable: {error}")

        if scores:
            worst = min(scores.values())
            if worst < min_score:
                score_status = "rerender"
            elif worst < min_score + 0.1:
                score_status = "warn"
            else:
                score_status = "pass"
        else:
            score_status = "pass"

        if pose_failed:
            status = "rerender"
            recommend = True
        else:
            status = score_status
            recommend = status == "rerender"

        return VisualQAVerdict(
            status=status,
            scores=scores,
            issues=issues,
            suggested_prompt_delta=delta,
            recommend_rerender=recommend,
            source=source,
        )
