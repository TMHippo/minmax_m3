# minmax_m3

Hybrid dance-video pipeline: [MiniMax-H3](https://github.com/Comfy-Org/ComfyUI) (Ref2VA audio-driven
video on one 16 GB GPU) for pixels, [MiniMax-M3 / M3.1-Flash](https://huggingface.co/MiniMaxAI)
(multimodal MoE LLM) for planning, prompt direction, and visual QA. Build videos of a character
dancing to music with mid-dance outfit changes.

Two modes for every M3 call: `MM3_MODE=api` talks to a MiniMax-M3 endpoint (MiniMax API, a
self-hosted vLLM/SGLang cluster, or any OpenAI-compatible server); `MM3_MODE=offline` uses
deterministic fallbacks so the whole pipeline runs and tests pass with no GPU and no network.

## Install

```bash
bash setup.sh                 # full install: tools, ComfyUI, deps, models, preflight, server start
bash setup.sh --skip-download # tools and deps only
bash setup.sh --no-start      # everything except starting ComfyUI
```

Or as a library/CLI only:

```bash
pip install -e ".[vision]"    # adds opencv + mediapipe for dance pose QA
mm3 --help
```

`setup.sh` targets Linux x86-64 + NVIDIA (Vast.ai, RunPod, and Colab GPU runtimes all work).
See `scripts/providers.sh`: `MM3_PROVIDER=vast|runpod|colab` selects the instance wrapper.

## Quickstart

```bash
# 1. One-command install on a GPU box (downloads H3 checkpoints, starts ComfyUI)
bash setup.sh

# 2. Generate one clip from a job spec (offline M3 mode needs no API key)
mm3 generate --job examples/ref2va-job.json

# 3. M3-directed clip with an outfit reference
mm3 generate --job examples/m3-directed-dance-job.json

# 4. Multi-shot storyboard (M3 plans shots; bridging keeps continuity)
mm3 storyboard --job examples/m3-storyboard-job.json

# 5. Multi-outfit dance with music: open the dance workflow in ComfyUI
mm3 export-workflows --directory workflows && \
  # load workflows/m3_directed_dance_ui.json (or dance_scene_multiple_outfits_ui.json)
  # at http://localhost:8188, wire your photos + music, and queue
```

Point `MM3_MODE=api`, `MM3_API_BASE`, `MM3_API_KEY` at any MiniMax-M3 endpoint to enable the
director/QA/storyboard LLM paths. `examples/m3-directed-dance-job.json` shows a full dance job.

## What the pipeline does

1. **References**: character/clothing/extra images plus an optional dance video (motion + embedded
   music) and music audio. Frames are snapped to the H3-native `17k+5` count at 24 FPS; canvases to
   32 px within the 1344x768 MAX_PIXELS budget.
2. **M3 director** (optional, online): turns your prompt + references into an effective prompt with
   scene notes, outfit durations, and transition timing. Falls back deterministically offline.
3. **H3 Ref2VA**: one ComfyUI graph renders the clip; an OOM ladder retries smaller canvases.
4. **M3 visual QA** (optional): samples keyframes, scores identity/outfit/motion/consistency,
   and can drive closed-loop section rerenders.
5. **Dance engine**: slices the music into outfit sections (frame-exact), renders each section,
   QA-checks pose via MediaPipe + M3, and rerenders flagged sections with seed+1 automatically.

13 workflow presets ship under `m3_pipeline/assets/workflows/`; `mm3 export-workflows --directory DIR`
copies them out for the ComfyUI browser.

## CLI

`mm3` (aka `python -m m3_pipeline`): `preflight`, `download-models`, `serve`, `serve-m3`,
`generate`, `benchmark`, `direct`, `storyboard`, `dance-quality-setup`, `dance-review`,
`dance-resume`, `dance-auto-qa`, `dance-wan`, `export-workflows`.

## Deployment

| Target | Setup | Manage |
| --- | --- | --- |
| Vast.ai instance | `MM3_PROVIDER=vast bash scripts/setup_vast.sh` | `bash scripts/vast.sh start\|stop\|restart\|status\|logs` |
| RunPod pod | `MM3_PROVIDER=runpod bash scripts/setup_runpod.sh` | `bash scripts/runpod.sh ...` |
| Google Colab (T4) | `MM3_PROVIDER=colab bash scripts/setup_colab.sh` | `bash scripts/colab.sh ... release` |
| Self-hosted M3 cluster | `bash scripts/setup_m3_cluster.sh --engine vllm` | `bash scripts/vast_m3.sh ...` |

Every provider wrapper runs the same provider-agnostic `setup.sh` inside the instance.

## Docs

- [docs/architecture.md](docs/architecture.md) — module map and data flow
- [docs/m3-director-and-qa.md](docs/m3-director-and-qa.md) — director, visual judge, storyboard planner
- [docs/photo-dance-workflows.md](docs/photo-dance-workflows.md) — photo dance and fast-join presets
- [docs/dance-quality.md](docs/dance-quality.md) — pose QA, section review, auto-rerender loop
- [docs/m3-cluster-serving.md](docs/m3-cluster-serving.md) — vLLM/SGLang serving for M3
- [ACCEPTANCE.md](ACCEPTANCE.md) — acceptance evidence

## Development

```bash
pip install -e ".[dev]"
pytest                          # 57 tests, hermetic (mock ComfyUI nodes, fake tools)
node tests/dance_uploads.mjs    # browser-JS upload widget scenarios
bash -n setup.sh scripts/*.sh   # shell syntax gate
python scripts/build_workflows.py  # regenerate deterministic workflow presets
```

The test suite needs no GPU, no network, and no system ffmpeg (`static_ffmpeg` covers media tests).
