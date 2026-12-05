"""M3 storyboard planner: concept to bounded multi-shot specifications."""

from __future__ import annotations

import dataclasses
import math
from typing import Any

from m3_pipeline.m3_client import M3Client
from m3_pipeline.references import ASPECTS

PLANNER_SYSTEM_PROMPT = (
    "You are the storyboard architect of a dance and fashion video pipeline. Turn the "
    "concept into a shot list. Return one JSON object with keys: title (short English "
    "string) and shots (list of objects with keys: duration (positive seconds), prompt "
    "(English shot description), camera_note (English string), clothing_indices (list "
    "of zero-based outfit indexes used in this shot)). The shot durations must sum to "
    "the requested total duration and each must stay within the maximum shot duration."
)

SHOT_MIN_DURATION = 0.5


def _fit_durations(raw: list[float], total_duration: float, upper: float) -> list[float] | None:
    """Clamp durations into [SHOT_MIN_DURATION, upper] and fit their sum exactly."""
    floors = [SHOT_MIN_DURATION] * len(raw)
    caps = [upper] * len(raw)
    result = [min(max(value, floors[i]), caps[i]) for i, value in enumerate(raw)]
    for _ in range(len(raw) * 2 + 1):
        diff = total_duration - sum(result)
        if abs(diff) < 1e-9:
            break
        for i in range(len(result)):
            if abs(total_duration - sum(result)) < 1e-9:
                break
            room = (caps[i] - result[i]) if diff > 0 else (result[i] - floors[i])
            shift = max(min(abs(total_duration - sum(result)), room), 0.0)
            result[i] += shift if diff > 0 else -shift
    if abs(total_duration - sum(result)) > 0.01:
        return None
    return result


@dataclasses.dataclass
class ShotSpec:
    """One renderable shot of a storyboard."""

    index: int
    duration: float
    prompt: str
    use_previous_last_frame: bool
    clothing_indices: list[int]
    camera_note: str


@dataclasses.dataclass
class StoryboardPlan:
    """A complete storyboard: bounded shots with continuity flags."""

    title: str
    aspect_ratio: str
    shots: list[ShotSpec]
    source: str


def _split_equal(total_duration: float, max_shot_duration: float) -> list[float]:
    count = max(1, math.ceil(total_duration / max_shot_duration))
    base = round(total_duration / count, 6)
    durations = [base] * count
    durations[-1] = round(total_duration - base * (count - 1), 6)
    return durations


def _offline_shots(concept: str, total_duration: float, max_shot_duration: float, outfit_count: int) -> list[ShotSpec]:
    cameras = [
        "steady medium shot",
        "slow push-in on the dancer",
        "wide establishing angle",
        "low-angle hero shot",
        "close detail on outfit details",
    ]
    shots: list[ShotSpec] = []
    for index, duration in enumerate(_split_equal(total_duration, max_shot_duration)):
        clothing = [index % outfit_count] if outfit_count > 0 else []
        shots.append(ShotSpec(
            index=index,
            duration=duration,
            prompt=f"Shot {index + 1}: {concept}. Continue the same dancer, outfit plan, and scene lighting.",
            use_previous_last_frame=index > 0,
            clothing_indices=clothing,
            camera_note=cameras[index % len(cameras)],
        ))
    return shots


def _normalize_plan_shots(raw: Any, total_duration: float, max_shot_duration: float, outfit_count: int, concept: str) -> list[ShotSpec] | None:
    """Clamp and rescale M3 shot durations; None when the answer is unusable."""
    if not isinstance(raw, list) or not raw:
        return None
    upper = min(15.0, max_shot_duration)
    durations: list[float] = []
    prompts: list[str] = []
    cameras: list[str] = []
    clothing: list[list[int]] = []
    for entry in raw:
        if not isinstance(entry, dict):
            return None
        duration = entry.get("duration")
        if not isinstance(duration, (int, float)) or isinstance(duration, bool) or duration <= 0:
            return None
        durations.append(float(duration))
        prompts.append(str(entry.get("prompt") or concept))
        cameras.append(str(entry.get("camera_note") or ""))
        indices = entry.get("clothing_indices")
        clothing.append(
            [int(i) % outfit_count for i in indices if isinstance(i, (int, float))]
            if isinstance(indices, list) and outfit_count > 0
            else []
        )
    fitted = _fit_durations(durations, total_duration, upper)
    if fitted is None:
        return None
    return [
        ShotSpec(
            index=index,
            duration=duration,
            prompt=prompts[index],
            use_previous_last_frame=index > 0,
            clothing_indices=clothing[index],
            camera_note=cameras[index],
        )
        for index, duration in enumerate(fitted)
    ]


class M3StoryboardPlanner:
    """Plan concept into bounded shots, online or with deterministic splitting."""

    def __init__(self, client: M3Client | None = None):
        self.client = client or M3Client()

    def plan(
        self,
        concept: str,
        total_duration: float = 15.0,
        max_shot_duration: float = 5.0,
        outfit_count: int = 1,
        aspect_ratio: str = "16:9",
    ) -> StoryboardPlan:
        if aspect_ratio not in ASPECTS:
            raise ValueError(f"Unknown aspect ratio {aspect_ratio!r}; expected one of {sorted(ASPECTS)}")
        shots = _offline_shots(concept, total_duration, max_shot_duration, outfit_count)
        title = concept.strip().split(".")[0][:60] or "Storyboard"
        source = "deterministic_fallback"
        if self.client.is_online():
            user_text = (
                f"Concept: {concept}\n"
                f"Total duration: {total_duration} seconds\n"
                f"Maximum shot duration: {max_shot_duration} seconds\n"
                f"Outfit count: {outfit_count}\n"
                f"Aspect ratio: {aspect_ratio}\n\n"
                "Return the JSON storyboard object."
            )
            try:
                answer = self.client.chat_json(PLANNER_SYSTEM_PROMPT, user_text)
                normalized = _normalize_plan_shots(
                    answer.get("shots"), total_duration, max_shot_duration, outfit_count, concept
                )
                if normalized is not None:
                    shots = normalized
                    title = str(answer.get("title") or title)[:60]
                    source = "m3_api"
            except Exception:
                pass
        return StoryboardPlan(
            title=title,
            aspect_ratio=aspect_ratio,
            shots=shots,
            source=source,
        )
