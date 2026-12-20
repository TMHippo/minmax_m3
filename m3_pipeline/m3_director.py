"""M3 multimodal director: prompt synthesis and dance beat/section planning."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

from m3_pipeline.m3_client import M3Client
from m3_pipeline.references import (
    CLOTHING_ROLE,
    Reference,
    ReferenceManager,
    PromptBuilder,
)

DIRECTOR_SYSTEM_PROMPT = (
    "You are the pre-production director of a dance video pipeline. You receive the "
    "user prompt, the connected reference tags with their roles, and optional keyframe "
    "excerpts. Produce one JSON object with keys: scene_description (a single English "
    "paragraph that enriches the user prompt with scene, lighting, camera, and garment "
    "details, referencing ONLY the connected tags verbatim), outfit_durations (list of "
    "positive seconds, one per outfit, summing to the total duration), transition_seconds "
    "(positive number), asset_warnings (list of strings about missing or conflicting "
    "assets). Never invent new <Picture N>, <Video N>, or <Audio N> tags."
)

DURATION_TOLERANCE = 0.05


@dataclasses.dataclass
class DirectorPlan:
    """Resolved direction output, either from M3 or the deterministic fallback."""

    effective_prompt: str
    scene_notes: str
    outfit_durations: list[float]
    transition_seconds: float
    asset_warnings: list[str]
    source: str


def _equal_durations(total_duration: float, count: int) -> list[float]:
    if count <= 0:
        return []
    base = round(total_duration / count, 6)
    durations = [base] * count
    durations[-1] = round(total_duration - base * (count - 1), 6)
    return durations


def _normalize_durations(values: Any, total_duration: float, count: int) -> list[float] | None:
    """Return exact-summing positive durations, or None when M3's answer is invalid."""
    if not isinstance(values, list) or len(values) != count:
        return None
    cleaned: list[float] = []
    for value in values:
        if not isinstance(value, (int, float)) or isinstance(value, bool) or value <= 0:
            return None
        cleaned.append(float(value))
    total = sum(cleaned)
    if total <= 0 or abs(total - total_duration) > DURATION_TOLERANCE:
        return None
    scale = total_duration / total
    scaled = [round(value * scale, 6) for value in cleaned]
    scaled[-1] = round(total_duration - sum(scaled[:-1]), 6)
    return scaled


class M3Director:
    """Synthesize Ref2VA prompts and outfit timelines, online or deterministically."""

    def __init__(self, client: M3Client | None = None):
        self.client = client or M3Client()

    def direct_ref2va(
        self,
        user_prompt: str,
        references: list[Reference],
        video_keyframes: list[str | Path] = (),
    ) -> DirectorPlan:
        """Merge M3 scene notes into a validated prompt, falling back when offline or invalid."""
        deterministic = PromptBuilder.build(user_prompt, references)
        warnings: list[str] = []
        scene_notes = ""
        source = "deterministic_fallback"
        effective_prompt = deterministic
        if self.client.is_online():
            context = "\n".join(f"{ref.tag}: {ref.role}" for ref in references)
            user_text = (
                f"User prompt: {user_prompt}\n\nConnected references:\n{context}\n\n"
                "Return the JSON direction object."
            )
            try:
                answer = self.client.chat_json(
                    DIRECTOR_SYSTEM_PROMPT,
                    user_text,
                    image_paths=list(video_keyframes),
                )
                candidate = answer.get("scene_description") or ""
                warnings = [str(item) for item in answer.get("asset_warnings") or []]
                merged = PromptBuilder.build(str(candidate), references)
                effective_prompt = merged
                scene_notes = str(candidate)
                source = "m3_api"
            except Exception as error:
                warnings.append(f"M3 direction rejected, using deterministic prompt: {error}")
        return DirectorPlan(
            effective_prompt=effective_prompt,
            scene_notes=scene_notes,
            outfit_durations=[],
            transition_seconds=0.0,
            asset_warnings=warnings,
            source=source,
        )

    def direct_dance(
        self,
        user_prompt: str,
        total_duration: float,
        outfit_images: list[str | Path],
        character_image: str | Path | None = None,
        background_image: str | Path | None = None,
        video_keyframes: list[str | Path] = (),
        default_transition: float = 1.0,
    ) -> DirectorPlan:
        """Plan outfit change timings, online or as equal-duration intervals."""
        if not outfit_images:
            raise ValueError("direct_dance requires at least one outfit image")
        count = len(outfit_images)
        equal = _equal_durations(total_duration, count)
        warnings: list[str] = []
        scene_notes = ""
        durations = equal
        transition = default_transition
        source = "deterministic_fallback"

        prompt_parts = [user_prompt.strip()]
        tags = ReferenceManager.images(
            [character_image] if character_image else [],
            [str(path) for path in outfit_images],
            [background_image] if background_image else [],
        )
        outfit_tags = [reference.tag for reference in tags if reference.role == CLOTHING_ROLE]
        if outfit_tags:
            prompt_parts.append(
                "Wardrobe timeline: " + ", ".join(
                    f"{tag} is worn during outfit {index + 1}"
                    for index, tag in enumerate(outfit_tags)
                ) + ". Change outfits exactly at the planned timestamps with a smooth, natural transition."
            )
        prompt_parts.append(f"Total dance duration is {total_duration:.2f} seconds at 24 fps.")
        effective_prompt = " ".join(prompt_parts)

        if self.client.is_online():
            context = "\n".join(f"{reference.tag}: {reference.role}" for reference in tags)
            user_text = (
                f"User prompt: {user_prompt}\n"
                f"Total duration: {total_duration} seconds\n"
                f"Outfit count: {count}\n\n"
                f"Connected references:\n{context}\n\n"
                "Return the JSON direction object."
            )
            try:
                answer = self.client.chat_json(
                    DIRECTOR_SYSTEM_PROMPT,
                    user_text,
                    image_paths=list(video_keyframes),
                )
                normalized = _normalize_durations(
                    answer.get("outfit_durations"), total_duration, count
                )
                if normalized is not None:
                    durations = normalized
                    scene_notes = str(answer.get("scene_description") or "")
                    transition = answer.get("transition_seconds")
                    transition = (
                        float(transition) if isinstance(transition, (int, float)) and transition > 0
                        else default_transition
                    )
                    warnings = [str(item) for item in answer.get("asset_warnings") or []]
                    source = "m3_api"
                else:
                    warnings.append("M3 outfit durations invalid; using equal intervals.")
            except Exception as error:
                warnings.append(f"M3 direction rejected, using equal intervals: {error}")
        return DirectorPlan(
            effective_prompt=effective_prompt,
            scene_notes=scene_notes,
            outfit_durations=durations,
            transition_seconds=transition,
            asset_warnings=warnings,
            source=source,
        )
