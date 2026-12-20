"""Browser-facing MiniMax-M3 director, planner, review, and storyboard nodes.

Import-clean without ComfyUI: plain INPUT_TYPES dicts, env-driven dual mode.
"""

from __future__ import annotations

import dataclasses
import json

from m3_pipeline.m3_client import M3Client
from m3_pipeline.m3_director import M3Director
from m3_pipeline.m3_qa import M3VisualJudge
from m3_pipeline.m3_storyboard import M3StoryboardPlanner
from m3_pipeline.references import ReferenceManager

CATEGORY = "MM3 Intelligence"


def _split_lines(value: str) -> list[str]:
    return [line.strip() for line in value.splitlines() if line.strip()]


class M3DirectorPromptNode:
    """Enrich a Ref2VA prompt with scene, lighting, and garment direction."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "prompt": ("STRING", {"default": "A realistic full-body dance with cinematic lighting.", "multiline": True}),
            "images": ("STRING", {"default": "", "multiline": True, "tooltip": "Reference image paths, one per line (character first, then clothing)."}),
            "reference_video": ("STRING", {"default": "", "tooltip": "Optional dance video path for paired reference mapping."}),
        }}
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("prompt", "director_plan_json")
    FUNCTION = "direct"
    CATEGORY = CATEGORY

    def direct(self, prompt, images="", reference_video=""):
        paths = _split_lines(images)
        refs = ReferenceManager.images(paths)
        refs = ReferenceManager.mapping(refs, reference_video or None)
        plan = M3Director(M3Client()).direct_ref2va(prompt, refs)
        return plan.effective_prompt, json.dumps(dataclasses.asdict(plan))


class M3SectionPlannerNode:
    """Plan outfit change timings for a wardrobe-change dance."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "prompt": ("STRING", {"default": "A smooth wardrobe-change dance.", "multiline": True}),
            "total_seconds": ("FLOAT", {"default": 15.0, "min": 0.5, "max": 90.0}),
            "outfit_images": ("STRING", {"default": "", "multiline": True, "tooltip": "Outfit image paths, one per line, in appearance order."}),
            "transition_seconds": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 3.0}),
        }}
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("outfit_durations_json", "plan_json")
    FUNCTION = "plan"
    CATEGORY = CATEGORY

    def plan(self, prompt, total_seconds, outfit_images, transition_seconds=1.0):
        paths = _split_lines(outfit_images)
        plan = M3Director(M3Client()).direct_dance(
            prompt, total_duration=float(total_seconds), outfit_images=paths,
            default_transition=float(transition_seconds),
        )
        return json.dumps(plan.outfit_durations), json.dumps(dataclasses.asdict(plan))


class M3VisualReviewNode:
    """Judge one section's side-by-side review video with the M3 visual judge."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "review_video": ("STRING", {"default": "", "tooltip": "Path to a side-by-side review.mp4 (source left, generated right). Empty runs pose-report-only judging."}),
            "section_prompt": ("STRING", {"default": "", "multiline": True}),
            "motion_report": ("STRING", {"default": "", "tooltip": "Optional JSON pose screening report."}),
        }}
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("verdict_json", "status")
    FUNCTION = "review"
    CATEGORY = CATEGORY

    def review(self, review_video, section_prompt="", motion_report=""):
        motion = json.loads(motion_report) if motion_report.strip() else None
        frames = []
        if review_video.strip():
            from m3_pipeline.media import sample_video_frames
            from pathlib import Path

            target = Path(review_video)
            frames = sample_video_frames(target, target.parent / "m3-frames", max_frames=6)
        verdict = M3VisualJudge(M3Client()).evaluate(frames, motion_report=motion, section_prompt=section_prompt)
        return json.dumps(dataclasses.asdict(verdict)), verdict.status


class M3StoryboardNode:
    """Turn one concept into a bounded multi-shot storyboard plan."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "concept": ("STRING", {"default": "A neon-lit fashion showcase.", "multiline": True}),
            "total_duration": ("FLOAT", {"default": 15.0, "min": 0.5, "max": 90.0}),
            "max_shot_duration": ("FLOAT", {"default": 5.0, "min": 0.5, "max": 15.0}),
            "outfit_count": ("INT", {"default": 1, "min": 1, "max": 9}),
            "aspect_ratio": (["16:9", "9:16", "1:1"],),
        }}
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("storyboard_plan_json", "preview_text")
    FUNCTION = "storyboard"
    CATEGORY = CATEGORY

    def storyboard(self, concept, total_duration=15.0, max_shot_duration=5.0, outfit_count=1, aspect_ratio="16:9"):
        plan = M3StoryboardPlanner(M3Client()).plan(
            concept,
            total_duration=float(total_duration),
            max_shot_duration=float(max_shot_duration),
            outfit_count=int(outfit_count),
            aspect_ratio=aspect_ratio,
        )
        data = dataclasses.asdict(plan)
        preview = "\n\n".join(
            f"Shot {shot['index'] + 1} ({shot['duration']:.2f}s): {shot['prompt']}"
            for shot in data["shots"]
        )
        return json.dumps(data), preview


NODE_CLASS_MAPPINGS = {cls.__name__: cls for cls in (
    M3DirectorPromptNode, M3SectionPlannerNode, M3VisualReviewNode, M3StoryboardNode)}
