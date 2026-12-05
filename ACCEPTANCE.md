# Acceptance

Evidence for the approved plan (18 tasks, 6 sprints) on branch `feature/pipeline_model`.
Automated evidence is reproducible with the commands below; GPU quality evidence requires a
16 GB instance and is listed separately.

## Verification suite (all green on 2026-12-05)

```bash
.venv/bin/pytest -v                      # 57 tests
node tests/dance_uploads.mjs             # upload widget scenarios, 10 uploads
bash -n setup.sh scripts/*.sh            # shell syntax gate
.venv/bin/python scripts/build_workflows.py && git status --porcelain  # generator idempotency
git diff --check                         # whitespace hygiene
```

## Coverage by plan area

| Area | Evidence |
| --- | --- |
| Config, models, disk guard | `tests/test_config_and_models.py` — profiles, SHA256 mismatch raise, disk guard counts only missing files |
| H3-native frame/canvas math | `tests/test_references.py` — `17k+5` snapping, 32-px canvas, MAX_PIXELS clamp, paired-audio guard |
| Media exactness | `tests/test_media.py` — exact-frame prepare (tpad+trim), `count_frames` via ffprobe, verify_output mismatch raise |
| M3 client | `tests/test_m3_client.py` — bearer auth, retries on 429/502/503/504, chat_json, image data URLs |
| Director / QA / storyboard | `tests/test_m3_director.py`, `tests/test_m3_qa_and_storyboard.py` — offline fallbacks, pose-fail forces rerender, cap-aware `_fit_durations` |
| ComfyUI client + workflows | `tests/test_client_and_workflow.py` — OOM classification, non-canceling timeout, bool-slot rejection; `tests/test_workflows_and_web.py` |
| Single-clip pipeline | `tests/test_pipeline.py` — OOM ladder down to 0.4 MP, frame guides, lock, telemetry, report |
| Storyboard continuity | `tests/test_storyboard_pipeline.py` — last-frame carry, QA rerender seed+1 + prompt delta, concat frame total |
| Dance engine | `tests/test_dance_workflow.py` — sections/transitions disjoint+frame-exact, slice/assemble round trip |
| Pose QA | `tests/test_dance_quality.py` — torso-scaled travel jump, occlusion inconclusive, review + index |
| Resume + auto-QA | `tests/test_dance_resume_and_wan.py` — selective rerender, controller rounds/seed offsets, Wan plan |
| Runtime + attention policy | `tests/test_runtime_attention_and_server.py` — scoped SageAttention (VAE/text_encoder excluded), preflight, server launchers |
| Custom nodes | `tests/test_comfy_nodes_mocked.py`, `tests/dance_uploads.mjs` — mocked ComfyUI imports, browser upload widgets |
| CLI | `tests/test_cli.py` — 14 subcommands, benchmark stripping, profile defaults |
| Deployment scripts | `tests/test_vast_scripts.py` — real Bash flow with tool mocks: setup/preflight-fail/storage, Vast service lifecycle, RunPod pod create+ssh bootstrap, Colab T4 session bootstrap+release, M3 cluster VRAM gate (420 GiB refusal) + serving |
| End-to-end smoke | `tests/test_e2e_smoke.py` — CLI → fake ComfyUI HTTP server → real ffmpeg output with exact frames; dance slice/assemble + closed-loop auto-QA round; 13 workflow exports + CLI surface; foreign-script + whitespace hygiene |

## Delivered capabilities

- Single-clip Ref2VA generation with M3 director prompt enrichment and optional M3 QA
- Multi-outfit dance videos with music: frame-exact section slicing, bridge transitions or fast
  joins, per-section pose screening, human review, selective resume, closed-loop auto-rerender
- Multi-shot storyboards with last-frame continuity and QA-driven rerenders
- Photo dance presets (identity/outfit/background from one photograph)
- Dual-mode M3: online API or deterministic offline fallback everywhere
- Managed ComfyUI server with scoped SageAttention policy and low-VRAM profiles (16 GB target)
- Self-hosted M3 serving (vLLM/SGLang) with VRAM gating
- Multi-provider deployment: Vast.ai, RunPod, Google Colab CLI (T4), one shared `setup.sh`
- 13 deterministic ComfyUI workflow presets + browser upload controls
- Unified `mm3` CLI (14 subcommands) and example job specs

## Manual GPU verification (requires a real 16 GB instance)

1. `bash setup.sh` on an RTX 5060 Ti 16 GB CUDA 13.0 instance; set `MM3_MODE=api`,
   `MM3_API_BASE`, `MM3_API_KEY` (or deploy `scripts/setup_m3_cluster.sh` on an H100/H200 box).
2. `mm3 preflight --kernels --check-m3` — must pass before any spend.
3. `mm3 benchmark --job examples/ref2va-job.json --stage smoke` through `--stage clothing`;
   record frame accuracy, audio sync, identity/outfit fidelity, and VRAM headroom here:
   - smoke: **PASSED on Google Colab L4 (2026-12-05)** — 1344x768, 73 frames @ 24 FPS, seed
     123456789, ~6-8 min including model load (SageAttention 2.2.0 sm89, driver 580.82).
     Clip verified frame-exact on the client; see `smoke-clip.mp4`. Fixed on the way:
     preflight T4 VRAM gate, SDPA fallback below sm80, `ComfyUI/` layout, `--root` argv
     order, `benchmark_stage` kwarg, remote bootstrap robustness.
   - five-second: _pending GPU run_
   - target: _pending GPU run_
   - identity-motion: _pending GPU run_
   - clothing: _pending GPU run_
4. Import `m3_directed_dance_ui.json` or `dance_scene_multiple_outfits_ui.json` into ComfyUI and
   verify visual continuity and synchronized audio on `review.mp4`: _pending GPU run_

## Known boundaries

- Pose QA needs `pip install -e ".[vision]"` and the MediaPipe model download
  (`mm3 dance-quality-setup`); offline CI runs the deterministic pieces only.
- `count_frames` decodes the whole file (exact, not metadata-trusting); large outputs cost a
  ffprobe pass.
- Colab T4 serves the H3 renderer; an M3 cluster needs >= 250 GiB total VRAM elsewhere.
