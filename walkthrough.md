# Branch Walkthrough: `feature/pipeline_model`

What was built, where it lives, what to review closely, and how to verify it.
Final whole-branch review verdict: all 12 findings fixed (commit `b8383a3`); verification suite
green (57 pytest tests, node upload suite, shell syntax gate, workflow-generator idempotency,
`git diff --check` clean).

## What this branch delivers

A hybrid dance-video pipeline: MiniMax-H3 renders (Ref2VA, one 16 GB GPU, managed ComfyUI server);
MiniMax-M3 plans, directs, and QA-judges (dual-mode: online API or deterministic offline fallback,
so everything runs and tests pass with no GPU and no network).

- **Single clip**: `mm3 generate --job examples/ref2va-job.json` — reference video (motion + music),
  character/clothing images, exact `17k+5` frames @ 24 FPS, OOM ladder, `report.json` per job.
- **Multi-outfit dance with music**: music sliced into frame-exact outfit sections + bridge
  transitions, per-section pose QA (MediaPipe torso-scaled), human review (`review.mp4` side-by-side),
  selective rerender (`H3DanceResume`), closed-loop auto-QA (`AutoRerenderController`).
- **Storyboards**: M3 plans shots; last-frame continuity carry; QA-driven rerenders; ffmpeg concat.
- **Deployment**: Vast.ai / RunPod / Google Colab CLI wrappers around one provider-agnostic
  `setup.sh`; self-hosted M3 cluster (vLLM/SGLang) with VRAM gating.
- **13 deterministic workflow presets** + browser upload controls; unified `mm3` CLI (14 subcommands).

## Commit map (oldest first)

| Sprint | Commits | Content |
| --- | --- | --- |
| 1 | foundation | config/models, references frame math, media exactness |
| 2 | M3 brain | M3Client, Director, VisualJudge, StoryboardPlanner |
| 3 | render path | ComfyClient, workflow builder, single-clip + storyboard pipelines |
| 4 | dance engine | sections/transitions, pose QA, resume + auto-QA, Wan comparison |
| 5 | runtime | attention policy, preflight, server launchers, custom nodes, workflow presets |
| 6 | CLI + deploy + docs | `mm3` CLI, provider scripts, docs/, ACCEPTANCE.md, E2E smoke suite |

## Where to look closely

1. **Frame math and slicing** — `m3_pipeline/references.py` (`frame_count`, `canvas`) and
   `m3_pipeline/dance_workflow.py` (`plan_sections`/`plan_transitions`, generation-coordinate
   anchors). Every frame is accounted for exactly once; bridges overwrite, never duplicate.
2. **OOM ladder and timeouts** — `m3_pipeline/pipeline.py` `fallback_attempts` (bounded, reductions
   only) and `m3_pipeline/client.py` `execute` (timeout raises without canceling a running job).
3. **Attention policy** — `m3_pipeline/attention.py`: sage for diffusion + video VAE only;
   text encoder and audio VAE keep pytorch SDPA; INT8 attention disabled during VAE decode.
4. **Dual-mode M3** — every call site degrades offline (`pipeline._direct/_judge`, director, QA,
   storyboard, dance nodes). `source` fields in plans/verdicts tell you which path ran.
5. **Deployment scripts** — `scripts/providers.sh`, `setup_runpod.sh` / `setup_colab.sh` (heredoc
   remote scripts with `%q` quoting), `vast.sh` / `runpod.sh` / `colab.sh` service management,
   `setup_m3_cluster.sh` + `vast_m3.sh` (VRAM gate before install, detached tmux, restart waits
   for the port to free).
6. **Secrets** — all `.mm3-*.env` files are 0600 via umask 077; ngrok config uses O_EXCL + 0600.

## Test map

| Suite | Covers |
| --- | --- |
| `tests/test_config_and_models.py` | profiles, SHA256, disk guard |
| `tests/test_references.py` | `17k+5`, canvas snap, role mapping |
| `tests/test_media.py` | exact-frame prepare, count_frames, verify |
| `tests/test_m3_client.py` | auth, retries, chat_json, images |
| `tests/test_m3_director.py`, `test_m3_qa_and_storyboard.py` | offline fallbacks, pose-fail forces rerender, duration refit |
| `tests/test_client_and_workflow.py`, `test_pipeline.py` | OOM classification, graph validation, ladder, frame guides |
| `tests/test_storyboard_pipeline.py` | continuity carry, rerender seed+1, concat totals |
| `tests/test_dance_workflow.py` | frame-exact sections, slice/assemble round trip |
| `tests/test_dance_quality.py` | torso-scaled pose verdicts, review index |
| `tests/test_dance_resume_and_wan.py` | selective rerender, controller rounds |
| `tests/test_runtime_attention_and_server.py` | attention scoping, preflight, launchers |
| `tests/test_comfy_nodes_mocked.py`, `tests/dance_uploads.mjs` | node imports, browser uploads |
| `tests/test_cli.py` | 14 subcommands, benchmark stripping |
| `tests/test_vast_scripts.py` | real Bash flow with tool mocks: Vast/RunPod/Colab/cluster |
| `tests/test_e2e_smoke.py` | CLI → fake ComfyUI HTTP → real ffmpeg output; dance loop; examples pinned to signatures; hygiene |

## Verify it yourself

```bash
.venv/bin/pytest -q
node tests/dance_uploads.mjs
bash -n setup.sh scripts/*.sh
.venv/bin/python scripts/build_workflows.py && git status --porcelain   # no diffs = idempotent
git diff --check
```

## GPU-only acceptance (needs a real 16 GB instance)

Listed in [ACCEPTANCE.md](ACCEPTANCE.md): `bash setup.sh` on the instance, `mm3 preflight --kernels
--check-m3`, the five benchmark stages, and a visual check of `review.mp4` from a dance workflow.
Those boxes stay pending until someone runs them on real hardware.

## Known boundaries

- Pose QA needs the `[vision]` extra + MediaPipe model download; CI exercises the deterministic parts.
- `count_frames` decodes files fully (exact, slower than trusting metadata).
- Colab T4 (16 GB) fits the H3 renderer only; an M3 cluster needs >= 250 GiB total VRAM elsewhere.
