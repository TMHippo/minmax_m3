# M3 Director, Visual QA, and Storyboard Planner

MiniMax-M3 is the brain; MiniMax-H3 is the renderer. Every M3 touchpoint is dual-mode: online
(`MM3_MODE=api` + `MM3_API_BASE` + `MM3_API_KEY`) or a deterministic fallback, so the pipeline
completes either way and `source` in every plan/verdict tells you which path ran
(`m3_api` or `deterministic_fallback`).

All M3 traffic goes through `M3Client` (`m3_client.py`): OpenAI-compatible `chat/completions`,
bearer auth, `chat_template_kwargs: {"thinking": ...}` control, retries on 429/502/503/504,
`chat_json` for strict-JSON answers, and image data-URL encoding (EXIF-transposed, long edge 1024).

## Director (`m3_director.py`)

`M3Director.direct_ref2va(user_prompt, references, video_keyframes=())` returns:

```python
DirectorPlan(
    effective_prompt=...,      # enriched prompt actually sent to H3
    scene_notes=...,           # staging, lighting, camera intent
    outfit_durations=[],       # always empty for Ref2VA (single clip)
    transition_seconds=0.0,    # always 0.0 for Ref2VA
    asset_warnings=[...],      # e.g. missing reference roles
    source=...,                # "m3_api" | "deterministic_fallback"
)
```

`M3Director.direct_dance(...)` is the multi-outfit variant: it fills `outfit_durations` and
`transition_seconds` from the music plan. Offline fallback: `PromptBuilder.build(prompt, refs)` —
deterministic role-tagged prompt, equal outfit durations. Any online failure also degrades to this
(with an `asset_warnings` note) rather than failing the generation.

Preview without GPU spend: `mm3 direct --job job.json`.

## Visual QA (`m3_qa.py`)

`M3VisualJudge.evaluate(review_frames, motion_report, section_prompt, min_score=0.7)` fuses two
signals:

1. **Pose screening** (deterministic, MediaPipe, see [dance-quality.md](dance-quality.md)).
   `motion_report["status"] == "fail"` sets `recommend_rerender = True` unconditionally — a pose
   failure cannot be scored away by good LLM grades.
2. **Multimodal scores** (online only): M3 grades the sampled frames against the section prompt
   (identity, outfit fidelity, motion match, consistency, 0.0-1.0). `worst < min_score` -> rerender;
   `worst < min_score + 0.1` -> `warn`; otherwise `pass`.

```python
VisualQAVerdict(status=..., scores={...}, issues=[...],
                suggested_prompt_delta=..., recommend_rerender=..., source=...)
```

`suggested_prompt_delta` feeds the rerender prompt for the next round. Offline, the judge still
enforces the pose verdict (status from pose screening only).

## Storyboard planner (`m3_storyboard.py`)

`M3StoryboardPlanner.plan(concept, total_duration, max_shot_duration, outfit_count, aspect_ratio)`
returns `StoryboardPlan(title, aspect_ratio, shots, source)` where each `ShotSpec` is:

```python
ShotSpec(index=..., duration=..., prompt=..., use_previous_last_frame=...,
         clothing_indices=[...], camera_note=...)
```

Caps respected: no shot exceeds `max_shot_duration`; `_fit_durations` refits online durations to the
requested total and falls back to the offline equal split if the refit fails. `use_previous_last_frame`
chains shots for continuity (`MiniMaxStoryboardPipeline` extracts the last frame of each shot and
uploads it as the next shot's start image; QA rerenders use seed+1 plus `suggested_prompt_delta`).

Run it: `mm3 storyboard --job examples/m3-storyboard-job.json [--plan-only]`.
