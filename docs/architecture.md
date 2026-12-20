# Architecture

One Python package (`m3_pipeline`), one managed ComfyUI server, one optional MiniMax-M3 endpoint.

```
job JSON ──> mm3 CLI ──> MiniMaxH3Pipeline ──> ComfyClient ──> ComfyUI (H3 nodes, one 16 GB GPU)
                │                │                                   │
                │                ├──> M3Director / M3VisualJudge ──> M3Client ──> MiniMax-M3 endpoint
                │                └──> media.py (ffmpeg prep + verify)
                └──> storyboard / dance engines compose the pipeline per section
```

## Module map

| Module | Responsibility |
| --- | --- |
| `config.py` | Paths (`RuntimePaths`), model inventory + SHA256s, H3 profiles, M3 cluster specs, `M3Config.from_env` (`MM3_MODE`, `MM3_API_BASE`, `MM3_API_KEY`, `H3_ROOT`/`H3_PROFILE` fallbacks) |
| `references.py` | H3-native math: `frame_count` (`17k+5` @ 24 FPS), 32-px canvas snapping within MAX_PIXELS, `ReferenceManager` (role mapping, paired-audio guard), `PromptBuilder` (tag validation) |
| `media.py` | ffmpeg/ffprobe resolution (env → PATH → static_ffmpeg), exact-frame `prepare_video` (tpad+trim), `prepare_audio`/`prepare_image`, `count_frames` (ffprobe `-count_frames`), `verify_output`, keyframe sampling |
| `models.py` | `ModelManager` disk-guarded downloads, SHA256 verification |
| `client.py` | `ComfyClient`: `/object_info` capability check, `/upload/image`, `/prompt` + `/history` polling, `/view` download, OOM classification, timeouts never cancel a running job |
| `workflow.py` | Deterministic graph build + `validate_graph` (rejects bool slots), frame-guide injection |
| `m3_client.py` | OpenAI-compatible chat client for M3: bearer auth, retries on 429/502/503/504, `chat_json`, image data-URL encoding, `chat_template_kwargs` thinking control |
| `m3_director.py` | `M3Director.direct_ref2va`: effective prompt, scene notes, outfit durations, transitions; `deterministic_fallback` when offline or on any API failure |
| `m3_qa.py` | `M3VisualJudge.evaluate`: identity/outfit/motion/consistency scores + pose fail -> rerender verdict |
| `m3_storyboard.py` | `M3StoryboardPlanner`: concept -> shots (scene, outfit, duration), cap-aware refit, offline split fallback |
| `pipeline.py` | `MiniMaxH3Pipeline`: locks, per-attempt prep/upload/graph/execute, OOM ladder (`fallback_attempts`), M3 director/QA hooks, telemetry, `report.json` |
| `storyboard_pipeline.py` | `MiniMaxStoryboardPipeline`: per-shot renders, continuity via last-frame carry, QA-driven rerender (seed+1 + prompt delta), ffmpeg concat |
| `dance_workflow.py` | Multi-outfit dance engine: `plan_sections`/`plan_transitions` (bridges overwrite, disjoint), frame-exact slicing, per-section graphs |
| `dance_quality.py` | MediaPipe torso-scaled pose scoring on section keyframes |
| `dance_reports.py` | Section report schema, status rollup, review notes |
| `dance_resume.py` | `approve_sections`, selective `H3DanceResume` rerender, `AutoRerenderController` closed loop (M3 QA -> rerender seed+1, bounded rounds) |
| `wan_dance.py` | Wan2.2-Animate comparison job (plan/render) |
| `attention.py` / `server_runtime.py` | Scoped SageAttention policy: diffusion + video_vae get sage (CUDA fp16/bf16); text_encoder + audio_vae keep pytorch SDPA; INT8 attention disabled during VAE decode; ExitStack restores on exception |
| `preflight.py` | RAM/GPU/tool/kernel/M3-endpoint checks before any spend |
| `server.py` | Managed ComfyUI launch (`serve`) and M3 engine command builders (`serve_m3`) |
| `server_nodes.py` / `dance_nodes.py` / `dance_fast_nodes.py` / `m3_nodes.py` | ComfyUI custom nodes (shared loaders, dance sections, fast joins, M3 director/QA nodes) |
| `cli.py` | 14 `mm3` subcommands, benchmark stage stripping, workflow export |

## Data flow (single clip)

1. `mm3 generate --job job.json` -> `MiniMaxH3Pipeline.generate(**job)` under `generation.lock`.
2. Per attempt: snap canvas, `prepare_*` all media to exact frames, upload to ComfyUI.
3. Optional M3 director -> `effective_prompt` (fallback: `PromptBuilder.build`).
4. `build_workflow` + `validate_graph`; node 92 receives `mm3/`-prefixed output naming and the
   `reference_mapping` JSON; frame guides inject as nodes 500/501 when provided.
5. `ComfyClient.execute` polls `/history`; OOM errors advance the ladder (encoder offload -> residency
   headroom -> 0.5 MP -> 0.4 MP), failures fail fast.
6. Download MP4, `verify_output` asserts the exact frame count, telemetry + `report.json` written.
7. Optional `M3VisualJudge` on sampled frames -> `qa_verdict` in the report.

## Multi-section dance flow

`plan_sections` cuts the music into outfit sections + bridge transitions (frame-exact, disjoint);
each section renders through the same single-clip path with its outfit image; `dance_quality`
scores pose; flagged sections rerender via `H3DanceResume` (selective, seed+1) — manually through
`mm3 dance-resume` or automatically through `AutoRerenderController` (`mm3 dance-auto-qa`).
`storyboard_pipeline` does the same for planned shots with last-frame continuity.

## Dual-mode M3

Every M3 call goes through `M3Client`. `MM3_MODE=api` requires `MM3_API_BASE` (+ key); offline mode
or any API error produces the deterministic fallback path, so pipelines always complete and tests
never need the network. `mm3 preflight --check-m3` probes the endpoint before GPU spend.
