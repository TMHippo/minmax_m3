# `minmax_m3` Hybrid Multimodal Pipelines — Multi-Sprint Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:subagent-driven-development` to implement this plan task-by-task across all 6 Sprints. Every task MUST follow TDD (failing test -> minimal implementation -> passing test -> commit) followed by an independent Subagent Task Review (Spec Compliance + Code Quality). Steps use checkbox (`- [ ]`) syntax for tracking.

## Goal Description

Build a complete, production-ready **Hybrid `MiniMax-M3` + `MiniMax-H3` Video, Dance & Storyboard Pipeline Platform** inside `/home/hientm/work/minmax_m3` (`feature/pipeline_model`), combining every capability of the reference repository [hostvideo](file:///home/hientm/work/hostvideo) (`Comfy-Org/MiniMax-H3` 16 GB GPU Ref2VA, Photo+Dance presets, Multi-Outfit Wardrobe-Change Dance, MediaPipe Pose QA, selective resume, and Vast.ai automation) with **`MiniMax-M3` / `M3.1-Flash` multimodal intelligence** (AI Prompt Director, Beat/Section Planner, Storyboard-to-Video multi-shot pipeline, Closed-Loop Visual QA Auto-Rerender, ComfyUI M3 nodes, and Vast.ai vLLM/SGLang self-hosting scripts).

**Architecture:** Layered Python package (`m3_pipeline`, CLI `mm3`) + ComfyUI custom node extensions (`custom_nodes/m3_*`) + Vast.ai operational scripts (`scripts/*`). `MiniMax-M3` connects via an OpenAI-compatible multimodal client (`MM3_MODE=auto|api|offline`) with 100% deterministic standalone fallback when offline, while `MiniMax-H3` executes via profiled ComfyUI graphs with dynamic FP16 CPU video decoding, shared model loaders, and scoped SageAttention 2.2.0 dispatch.

**Tech Stack:** Python >=3.11 (`requests`, `Pillow`, `huggingface-hub`, `psutil`; optional `numpy`, `mediapipe`, `opencv-python-headless`; dev `pytest`, `static-ffmpeg`), ComfyUI (pinned `e9027f2b30f37bb3052714eb08fcf479542f4fc0`), PyTorch 2.13.0 / CUDA 13.0, SageAttention 2.2.0, vLLM / SGLang (for self-hosted M3 clusters), Node.js (browser widget tests), Bash (`flock`, `tmux`).

---

## Global Constraints

1. **Strict English Only:** Every CLI flag, help text, log message, docstring, code identifier, workflow JSON instruction, test assertion, commit message, and documentation file MUST be written in English.
2. **Native H3 Frame & Canvas Rules:** Frame counts follow `17k + 5` at `FPS = 24` up to `MAX_FRAMES = 362` (`15.0833s`). Output resolutions snap to `32` pixels and never exceed `MAX_PIXELS = 1344 * 768` (`1,032,192` px) or `16384` per axis.
3. **Turbo Guard:** `turbo=True` is strictly coupled to `steps == 4` and loads `minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors`; quality defaults are `steps=25, turbo=False, scheduler="simple", ref_image_size="max", megapixels=0.98`.
4. **Dual-Mode M3 + Standalone Fallback:** Every `MiniMax-M3` feature (`M3Director`, `M3VisualJudge`, `M3StoryboardPlanner`) MUST support OpenAI-compatible API calls (`MM3_MODE=api` or `auto` with `MM3_API_BASE` configured) AND deterministic offline fallback (`MM3_MODE=offline` or unconfigured API) with zero network requirement.
5. **vLLM / SGLang Mandatory Flags for Self-Hosted M3:** Self-hosted `MiniMax-M3` / `M3.1-Flash` vLLM commands MUST enforce `--block-size 128`, `--tool-call-parser minimax_m3`, `--reasoning-parser minimax_m3`, and `--trust-remote-code`; SGLang commands MUST enforce `--trust-remote-code`, `--watchdog-timeout 3600`, and `--skip-server-warmup`.
6. **Zero Binary Bloat or Hardcoded Credentials:** Never commit model weights, generated `.mp4` job outputs, API keys, or historical Vast IP addresses.
7. **Local Test Hermeticity:** `media.executable()` resolves `FFMPEG`/`FFPROBE` env vars -> `PATH` -> `static_ffmpeg` Python fallback so all FFmpeg/FFprobe media tests run for real on developer machines without `sudo apt`.

---

## User Review Required

> [!IMPORTANT]
> **6-Sprint Autonomous Execution Workflow**
> Once you approve this plan, I will commit the English design spec (`docs/superpowers/specs/2026-11-28-minimax-m3-hybrid-pipelines-design.md`) and this plan (`docs/superpowers/plans/2026-11-28-minimax-m3-hybrid-pipelines-plan.md`) to branch `feature/pipeline_model`, initialize the SDD progress ledger, and execute **Sprints 1 through 6 (Tasks 1–18)** sequentially. After **every task**, an independent Reviewer Subagent will verify Spec Compliance and Code Quality before advancing, followed by a Sprint Gate test run and a Final Whole-Branch Review.

> [!NOTE]
> **CLI Command & Environment Prefix**
> To cleanly distinguish this hybrid platform from `hostvideo` (`h3` / `H3_*`), the CLI entrypoint is named **`mm3`** (`python -m m3_pipeline`), with environment variables prefixed **`MM3_*`** (`MM3_ROOT`, `MM3_PROFILE`, `MM3_PORT`, `MM3_API_BASE`, `MM3_API_KEY`, `MM3_MODEL`, `MM3_MODE`), while also accepting `H3_ROOT` / `H3_PROFILE` / `H3_PORT` fallbacks for backward compatibility with existing Vast templates.

> [!NOTE]
> **Amendment (2026-12-05, user-approved):** Task 17 deployment scope is **multi-provider**. Besides Vast.ai, the same `setup.sh`/service layer must also target **RunPod** and **Google Colab** via the `google-colab-cli` tool (`uv tool install google-colab-cli`; `colab new -s <name> --gpu T4`, `colab ssh -s <name> -- <command>`, `colab exec -s <name> -f <script>`, `colab stop -s <name>`). A Colab T4 (16 GB VRAM) is a supported single-GPU H3 target. Provider differences are isolated in `scripts/providers.sh` so `setup.sh` stays provider-agnostic.

---

## Proposed Changes Overview

```mermaid
flowchart LR
    S1["Sprint 1 (Tasks 1-3)\nFoundation, Models & Media"] --> S2["Sprint 2 (Tasks 4-6)\nMiniMax-M3 Director, QA & Storyboard"]
    S2 --> S3["Sprint 3 (Tasks 7-9)\nComfyUI Client, Ref2VA & Storyboard Pipe"]
    S3 --> S4["Sprint 4 (Tasks 10-12)\nMulti-Outfit Dance, Pose QA & Auto-Rerender"]
    S4 --> S5["Sprint 5 (Tasks 13-15)\nLow-VRAM Runtime, Custom Nodes & Workflows"]
    S5 --> S6["Sprint 6 (Tasks 16-18)\n`mm3` CLI, Vast Dual-Stack Scripts & Docs"]
```

| Sprint | Tasks | Key Deliverables (`[NEW]` / `[MODIFY]`) | Sprint Gate Verification |
|---|---|---|---|
| **Sprint 1: Core Foundation & Media** | Tasks 1–3 | `[NEW]` `pyproject.toml`, `.gitignore`, `m3_pipeline/{config,locking,models,references,media}.py`, `m3_pipeline/assets/*` | `pytest tests/test_config_and_models.py tests/test_references.py tests/test_media.py -v` |
| **Sprint 2: MiniMax-M3 Intelligence** | Tasks 4–6 | `[NEW]` `m3_pipeline/{m3_client,m3_director,m3_qa,m3_storyboard}.py` | `pytest tests/test_m3_client.py tests/test_m3_director.py tests/test_m3_qa_and_storyboard.py -v` |
| **Sprint 3: Ref2VA & Storyboard Pipelines** | Tasks 7–9 | `[NEW]` `m3_pipeline/{client,workflow,pipeline,storyboard_pipeline}.py`, `ref2va_api.json` | `pytest tests/test_client_and_workflow.py tests/test_pipeline.py tests/test_storyboard_pipeline.py -v` |
| **Sprint 4: Multi-Outfit Dance & Auto-QA** | Tasks 10–12 | `[NEW]` `m3_pipeline/{dance_workflow,dance_media,dance_quality,dance_reports,dance_resume,wan_dance}.py` | `pytest tests/test_dance_workflow.py tests/test_dance_quality.py tests/test_dance_resume_and_wan.py -v` |
| **Sprint 5: Runtime, Nodes & Browser UI** | Tasks 13–15 | `[NEW]` `m3_pipeline/{attention,server_runtime,preflight,server,server_nodes,dance_nodes,dance_fast_nodes,m3_nodes}.py`, `custom_nodes/*`, `scripts/build_workflows.py` | `pytest tests/test_runtime_attention_and_server.py tests/test_comfy_nodes_mocked.py tests/test_workflows_and_web.py -v && node tests/dance_uploads.mjs` |
| **Sprint 6: CLI, Multi-Provider Ops & Docs** | Tasks 16–18 | `[NEW]` `m3_pipeline/cli.py`, `setup.sh`, `scripts/{runtime_env,providers,setup_vast,start_comfy,vast,setup_runpod,runpod,setup_colab,colab,setup_m3_cluster,vast_m3,configure_ngrok,start_ngrok}.*`, `examples/*`, `docs/*`, `[MODIFY]` `README.md` | Full `pytest -v`, `node tests/dance_uploads.mjs`, `bash -n scripts/*.sh setup.sh`, `mm3 --help` |

---

## Sprint 1: Core Foundation, Configuration, Manifests & Media Engine

### Task 1: Project Packaging, Runtime Config, File Locking & Verified Model Manager

**Files:**
- Create: `pyproject.toml`
- Create: `.gitignore`
- Create: `m3_pipeline/__init__.py`
- Create: `m3_pipeline/__main__.py`
- Create: `m3_pipeline/config.py`
- Create: `m3_pipeline/locking.py`
- Create: `m3_pipeline/models.py`
- Create: `m3_pipeline/assets/models.json`
- Create: `m3_pipeline/assets/provenance.json`
- Create: `m3_pipeline/assets/WORKFLOW_LICENSE.txt`
- Create: `m3_pipeline/assets/workflows/official_ref2va.json` (copied verbatim from `/home/hientm/work/hostvideo/h3_pipeline/assets/workflows/official_ref2va.json` with verified SHA256)
- Test: `tests/test_config_and_models.py`

**Interfaces:**
- Consumes: Standard library + `huggingface_hub`
- Produces:
  - `m3_pipeline.config`: `ASSETS: Path`, `COMFY_REVISION: str`, `TEMPLATE_REVISION: str`, `H3_MODEL_REPO = "Comfy-Org/MiniMax-H3"`, `H3_MODEL_REVISION: str`, `H3_PROFILES = ("primary", "fp8", "int8-encoder", "fp8-int8-encoder")`, `DEFAULT_H3_PROFILE = "int8-encoder"`, `M3_CLUSTER_PROFILES: dict`, `M3Config` dataclass (`mode`, `api_base`, `api_key`, `model`, `thinking`, `timeout`, `from_env()`), `RuntimePaths` dataclass (`root`, `comfy`, `models`, `input`, `output`, `create()`, `default()`), `model_files(profile=DEFAULT_H3_PROFILE) -> dict`, `m3_cluster_spec(profile="m3.1-flash-nvfp4") -> dict`, `write_json(path, value)`
  - `m3_pipeline.locking`: `file_lock(path)` context manager raising `RuntimeError` on contention
  - `m3_pipeline.models`: `digest(path) -> str`, `ModelManager(root, profile=DEFAULT_H3_PROFILE)` with `.verify(hashes=False) -> list[dict]` and `.download(fetch=None, verify_existing=False) -> list[dict]`

- [ ] **Step 1: Bootstrap `.venv` with `uv` (`pytest`, `static-ffmpeg`, editable package) and write failing tests in `tests/test_config_and_models.py`**

```python
import hashlib
from pathlib import Path
from unittest.mock import patch
import pytest

from m3_pipeline.config import (
    ASSETS, DEFAULT_H3_PROFILE, H3_PROFILES, M3Config, RuntimePaths,
    m3_cluster_spec, model_files, write_json,
)
from m3_pipeline.locking import file_lock
from m3_pipeline.models import ModelManager


def test_h3_profiles_and_m3_cluster_specs():
    for profile in H3_PROFILES:
        files = model_files(profile)
        assert set(files) == {"diffusion", "encoder", "video_vae", "audio_vae", "lora"}
        assert ("fp8" in files["diffusion"]["path"]) == profile.startswith("fp8")
    with pytest.raises(ValueError):
        model_files("bf16")
    spec = m3_cluster_spec("m3.1-flash-nvfp4")
    assert spec["repo_id"] == "MiniMaxAI/MiniMax-M3.1-Flash"
    assert spec["block_size"] == 128


def test_m3_config_resolves_auto_api_and_offline(monkeypatch):
    monkeypatch.delenv("MM3_API_BASE", raising=False)
    monkeypatch.delenv("MM3_API_KEY", raising=False)
    monkeypatch.setenv("MM3_MODE", "auto")
    cfg = M3Config.from_env()
    assert cfg.effective_mode == "offline"
    monkeypatch.setenv("MM3_API_BASE", "http://127.0.0.1:8000/v1")
    assert M3Config.from_env().effective_mode == "api"


def test_file_lock_blocks_concurrent_holder(tmp_path):
    lock_path = tmp_path / "locks" / "test.lock"
    with file_lock(lock_path):
        with pytest.raises(RuntimeError, match="holds"):
            with file_lock(lock_path):
                pass


def test_model_manager_resumes_verifies_and_guards_disk_space(tmp_path):
    data = b"verified-safetensors-payload"
    sha = hashlib.sha256(data).hexdigest()
    mgr = ModelManager(tmp_path)
    mgr.files = {"vae": {"path": "vae/test.safetensors", "size": len(data), "sha256": sha}}
    attempts = {"n": 0}

    def fake_fetch(**kwargs):
        attempts["n"] += 1
        target = Path(kwargs["local_dir"]) / kwargs["filename"]
        target.parent.mkdir(parents=True, exist_ok=True)
        if attempts["n"] == 1:
            raise ConnectionError("network drop")
        target.write_bytes(data)
        return str(target)

    with patch("m3_pipeline.models.shutil.disk_usage", return_value=type("U", (), {"free": 20 * 1024**3})()):
        with pytest.raises(ConnectionError):
            mgr.download(fetch=fake_fetch)
        verified = mgr.download(fetch=fake_fetch)
        assert verified[0]["valid"] is True
    with patch("m3_pipeline.models.shutil.disk_usage", return_value=type("U", (), {"free": 1024})()):
        mgr2 = ModelManager(tmp_path / "empty")
        mgr2.files = mgr.files
        with pytest.raises(RuntimeError, match="free"):
            mgr2.download(fetch=fake_fetch)
```

- [ ] **Step 2: Run `pytest` to confirm failure**
  Run: `.venv/bin/pytest tests/test_config_and_models.py -v`
  Expected: FAIL (`ModuleNotFoundError: No module named 'm3_pipeline'`).

- [ ] **Step 3: Implement `pyproject.toml`, `.gitignore`, `m3_pipeline/config.py`, `locking.py`, `models.py`, and `assets/*`**
  - Copy `official_ref2va.json` and `WORKFLOW_LICENSE.txt` from `/home/hientm/work/hostvideo/h3_pipeline/assets/` and verify `official_ref2va.json` matches SHA256 `afeea99e9fd5a1456df348e0573e289c1243f2f28546fc95c1c963f808d61ddb`.
  - Populate `models.json` with all 5 `Comfy-Org/MiniMax-H3` checkpoints (`diffusion`, `diffusion_fp8`, `encoder`, `encoder_int8`, `video_vae`, `audio_vae`, `lora`) at revision `e5eb578a89295337b8ff433a035929ce0279e0b6` plus `m3_clusters` (`m3.1-flash-nvfp4`, `m3-mxfp8`, `m3-nvfp4`) defining `repo_id`, `min_vram_gb`, `default_tp`, `block_size: 128`, `tool_call_parser: "minimax_m3"`, `reasoning_parser: "minimax_m3"`.
  - Implement `RuntimePaths.default()` checking `MM3_ROOT` -> `H3_ROOT` -> `/data/minimax-m3`.
  - Implement `M3Config` with `effective_mode` property (`"offline"` when `mode == "offline"` or `mode == "auto"` without `api_base`; `"api"` when `api_base` is set or `mode == "api"`, raising `ValueError` if `mode == "api"` and `api_base` is missing).

- [ ] **Step 4: Run tests and verify pass**
  Run: `.venv/bin/pytest tests/test_config_and_models.py -v`
  Expected: PASS.

- [ ] **Step 5: Commit & Run Task 1 Subagent Review**
  Run: `git add .gitignore pyproject.toml m3_pipeline tests/test_config_and_models.py && git commit -m "feat(core): add config, model manifests, locking, and verified downloader"`

---

### Task 2: Native `17k+5` Frame Math, Canvas Snapping & Reference Prompt Engine

**Files:**
- Create: `m3_pipeline/references.py`
- Test: `tests/test_references.py`

**Interfaces:**
- Consumes: `math`, `re`, `pathlib.Path`
- Produces:
  - `FPS = 24`, `MAX_FRAMES = 362`, `MAX_PIXELS = 1344 * 768`, `ASPECTS = {"16:9": (16, 9), "9:16": (9, 16), "1:1": (1, 1)}`
  - `frame_count(duration: float) -> int`
  - `canvas(megapixels: float, aspect_ratio: str = "16:9") -> tuple[int, int]`
  - `reference_canvas(width: int, height: int, output_width: int, output_height: int, mode: str = "match") -> tuple[int, int]`
  - `Reference(tag: str, role: str, path: str)` with `.dict() -> dict`
  - `facial_motion_prompt(identity_reference: str) -> str`
  - `ReferenceManager.images(character_images=(), clothing_images=(), additional_reference_images=()) -> list[Reference]`
  - `ReferenceManager.mapping(images, video=None, paired_audio=False, audio=None) -> list[Reference]`
  - `PromptBuilder.validate_tags(prompt: str, references: list[Reference]) -> None`
  - `PromptBuilder.build(prompt: str, references: list[Reference]) -> str`

- [ ] **Step 1: Write failing tests in `tests/test_references.py`**

```python
import pytest
from m3_pipeline.references import (
    FPS, MAX_FRAMES, MAX_PIXELS, PromptBuilder, ReferenceManager,
    canvas, frame_count, reference_canvas,
)


def test_frame_count_follows_17k_plus_5_rule():
    assert frame_count(3.0) == 73
    assert frame_count(5.0) == 124
    assert frame_count(15.0) == 362
    for ms in range(200, 15001, 29):
        fc = frame_count(ms / 1000.0)
        assert fc % 17 == 5 and 5 <= fc <= MAX_FRAMES
    for bad in (0.0, 0.1, 15.5, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            frame_count(bad)


def test_canvas_and_reference_canvas_respect_32px_grid_and_cap():
    assert canvas(0.98, "16:9") == (1344, 768)
    assert canvas(1.0, "16:9") == (1344, 768)
    assert canvas(0.6, "16:9") == (1056, 608)
    for aspect in ("16:9", "9:16", "1:1"):
        for mp in (0.1, 0.4, 0.6, 0.8, 0.98, 1.0):
            w, h = canvas(mp, aspect)
            assert w % 32 == 0 and h % 32 == 0 and w * h <= MAX_PIXELS
    rw, rh = reference_canvas(4000, 3000, 1344, 768, "max")
    assert rw % 32 == 0 and rh % 32 == 0 and min(rw, rh) <= 2048


def test_deterministic_reference_mapping_and_tag_validation(tmp_path):
    files = [tmp_path / f"img_{i}.png" for i in range(4)]
    for f in files:
        f.write_bytes(b"png")
    imgs = ReferenceManager.images([files[0]], [files[1], files[2]], [files[3]])
    refs = ReferenceManager.mapping(imgs, "dance.mp4", paired_audio=True, audio="song.wav")
    assert [r.tag for r in refs] == [
        "<Picture 1>", "<Picture 2>", "<Picture 3>", "<Picture 4>",
        "<Audio 1>", "<Video 1>", "<Audio 2>",
    ]
    built = PromptBuilder.build("Perform hip-hop choreography in studio lighting.", refs)
    assert "Use <Picture 1> for facial identity" in built
    assert "Transfer the visible facial performance from <Video 1>" in built
    with pytest.raises(ValueError, match="not connected"):
        PromptBuilder.build("Look like <Picture 8>", refs)
```

- [ ] **Step 2: Run test to verify failure**
  Run: `.venv/bin/pytest tests/test_references.py -v`
  Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `m3_pipeline/references.py`**
  Implement exact `17k+5` formula `n = max(5, round(duration * FPS)); return n + (5 - n % 17) % 17`, `canvas`, `reference_canvas`, `ReferenceManager` (max 9 images, paired audio `<Audio 1>` before `<Video 1>`), `PromptBuilder.validate_tags`, and `PromptBuilder.build` with explicit facial identity vs. video facial performance separation.

- [ ] **Step 4: Run test to verify pass**
  Run: `.venv/bin/pytest tests/test_references.py -v`
  Expected: PASS.

- [ ] **Step 5: Commit & Run Task 2 Subagent Review**
  Run: `git add m3_pipeline/references.py tests/test_references.py && git commit -m "feat(references): add 17k+5 frame math, canvas snapping, and prompt builder"`

---

### Task 3: CPU Media Preparation, Keyframe Sampling & FFmpeg Verification Layer

**Files:**
- Create: `m3_pipeline/media.py`
- Test: `tests/test_media.py`

**Interfaces:**
- Consumes: `m3_pipeline.references` (`FPS`, `reference_canvas`), `PIL`, `ffmpeg`/`ffprobe` (or `static_ffmpeg`)
- Produces:
  - `executable(name: str) -> str` (checks `os.environ[name.upper()]` -> `shutil.which(name)` -> `static_ffmpeg.run.get_or_fetch_platform_executables_else_raise()`)
  - `run(command: list[str]) -> str`
  - `probe(path: str | Path) -> dict`
  - `prepare_image(source, destination, width, height, mode="match") -> str`
  - `prepare_video(source, destination, duration, width, height, start=0, include_audio=True) -> dict`
  - `prepare_audio(source, destination, duration) -> str`
  - `verify_output(path, expected_frames=None) -> dict`
  - `sample_video_frames(source, destination_dir, max_frames=6) -> list[str]` (extracts evenly spaced RGB PNG keyframes for `MiniMax-M3` multimodal analysis)

- [ ] **Step 1: Write failing tests in `tests/test_media.py`**

```python
from pathlib import Path
from PIL import Image
import pytest

from m3_pipeline.media import (
    executable, prepare_audio, prepare_image, prepare_video,
    probe, run, sample_video_frames, verify_output,
)


def _make_fixture_video(path: Path, audio: bool = True, duration: float = 3.2) -> Path:
    cmd = [executable("ffmpeg"), "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=30"]
    if audio:
        cmd += ["-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000", "-c:a", "aac", "-ac", "2", "-ar", "48000"]
    run(cmd + ["-t", str(duration), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-shortest", str(path)])
    return path


def test_prepare_image_video_audio_and_verify_output(tmp_path):
    raw_img = tmp_path / "raw.png"
    Image.new("RGB", (2400, 1600), (120, 80, 200)).save(raw_img)
    prep_img = tmp_path / "prep.png"
    prepare_image(raw_img, prep_img, 1056, 608, mode="match")
    with Image.open(prep_img) as im:
        assert im.size[0] % 32 == 0 and im.size[1] % 32 == 0

    src_vid = _make_fixture_video(tmp_path / "src.mp4", audio=True, duration=3.2)
    prep_vid = tmp_path / "ref.mp4"
    info = prepare_video(src_vid, prep_vid, duration=3.1, width=640, height=480, start=0.0, include_audio=True)
    assert info["usable_frames"] % 17 == 5
    assert info["paired_audio"] is True

    verified = verify_output(prep_vid, expected_frames=info["frames"])
    assert any(s["codec_type"] == "audio" for s in verified["streams"])

    keyframes = sample_video_frames(prep_vid, tmp_path / "frames", max_frames=4)
    assert len(keyframes) == 4 and all(Path(p).is_file() for p in keyframes)
```

- [ ] **Step 2: Run test to verify failure**
  Run: `.venv/bin/pytest tests/test_media.py -v`
  Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `m3_pipeline/media.py`**
  Include `static_ffmpeg` auto-resolution in `executable()` so `ffmpeg` and `ffprobe` always work out-of-the-box in `.venv`, implement rotation-aware `prepare_video`, `prepare_image`, `prepare_audio`, `verify_output`, and `sample_video_frames`.

- [ ] **Step 4: Run Sprint 1 Gate Verification**
  Run: `.venv/bin/pytest tests/test_config_and_models.py tests/test_references.py tests/test_media.py -v`
  Expected: All Sprint 1 tests PASS.

- [ ] **Step 5: Commit & Run Task 3 Subagent Review**
  Run: `git add m3_pipeline/media.py tests/test_media.py && git commit -m "feat(media): add ffmpeg preprocessing, output verification, and keyframe sampler"`

---

## Sprint 2: MiniMax-M3 Multimodal Intelligence Layer

### Task 4: Dual-Mode MiniMax-M3 Multimodal Client & Reasoning/JSON Parser

**Files:**
- Create: `m3_pipeline/m3_client.py`
- Test: `tests/test_m3_client.py`

**Interfaces:**
- Consumes: `m3_pipeline.config.M3Config`, `requests`, `base64`
- Produces:
  - `M3ClientError(RuntimeError)`
  - `encode_image_data_url(path: str | Path, max_edge: int = 1024) -> str`
  - `strip_thinking(text: str) -> tuple[str, str]` (returns `(clean_content, reasoning_trace)` handling `<think>...</think>` tags)
  - `extract_json_object(text: str) -> dict`
  - `M3Client(config: M3Config | None = None, session=None)`:
    - `.is_online() -> bool`
    - `.chat(system_prompt: str, user_text: str, image_paths: list[str | Path] = (), temperature: float = 0.2, max_tokens: int = 2048) -> dict` (sends multimodal `image_url` + text messages and `chat_template_kwargs={"thinking": config.thinking}`, retries up to 2 times on HTTP 429/502/503/504)
    - `.chat_json(system_prompt: str, user_text: str, image_paths: list[str | Path] = (), temperature: float = 0.1) -> dict`

- [ ] **Step 1: Write failing tests in `tests/test_m3_client.py`**

```python
from unittest.mock import MagicMock
from PIL import Image
import pytest

from m3_pipeline.config import M3Config
from m3_pipeline.m3_client import M3Client, encode_image_data_url, extract_json_object, strip_thinking


def test_strip_thinking_and_extract_json_from_minimax_m3_output():
    raw = "<think>\nAnalyze dancer posture and outfit contrast.\n</think>\n```json\n{\"status\": \"pass\", \"score\": 0.94}\n```"
    clean, reasoning = strip_thinking(raw)
    assert "posture" in reasoning
    assert extract_json_object(clean) == {"status": "pass", "score": 0.94}


def test_multimodal_chat_json_formats_images_and_thinking_kwargs(tmp_path):
    img = tmp_path / "char.png"
    Image.new("RGB", (256, 256), (255, 0, 0)).save(img)
    session = MagicMock()
    response = MagicMock(ok=True, status_code=200)
    response.json.return_value = {
        "choices": [{
            "message": {
                "reasoning_content": "Checked character outfit.",
                "content": '{"prompt": "Studio dance", "transition_seconds": 1.0}',
            }
        }]
    }
    session.post.return_value = response
    cfg = M3Config(mode="api", api_base="http://127.0.0.1:8000/v1", api_key="test-key", model="MiniMaxAI/MiniMax-M3.1-Flash", thinking="adaptive")
    client = M3Client(cfg, session=session)
    assert client.is_online() is True
    result = client.chat_json("You are a director.", "Analyze assets", image_paths=[img])
    assert result["prompt"] == "Studio dance"
    sent_payload = session.post.call_args.kwargs["json"]
    assert sent_payload["chat_template_kwargs"] == {"thinking": "adaptive"}
    content_parts = sent_payload["messages"][1]["content"]
    assert any(p["type"] == "image_url" and p["image_url"]["url"].startswith("data:image/jpeg;base64,") for p in content_parts)
```

- [ ] **Step 2: Run test to verify failure**
  Run: `.venv/bin/pytest tests/test_m3_client.py -v`
  Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `m3_pipeline/m3_client.py`**
  Downscale oversized vision inputs in memory to `max_edge=1024` JPEG data URLs so API payloads stay fast, pass `Authorization: Bearer <api_key>` when set, parse both `reasoning_content` (from vLLM `--reasoning-parser minimax_m3`) and inline `<think>...</think>` blocks, and extract valid JSON objects reliably.

- [ ] **Step 4: Run test to verify pass**
  Run: `.venv/bin/pytest tests/test_m3_client.py -v`
  Expected: PASS.

- [ ] **Step 5: Commit & Run Task 4 Subagent Review**
  Run: `git add m3_pipeline/m3_client.py tests/test_m3_client.py && git commit -m "feat(m3): add dual-mode MiniMax-M3 multimodal client and reasoning parser"`

---

### Task 5: M3 Multimodal Director (Ref2VA Prompt Synthesis & Dance Beat/Section Planner)

**Files:**
- Create: `m3_pipeline/m3_director.py`
- Test: `tests/test_m3_director.py`

**Interfaces:**
- Consumes: `m3_pipeline.m3_client.M3Client`, `m3_pipeline.references` (`PromptBuilder`, `Reference`)
- Produces:
  - `DirectorPlan` dataclass (`effective_prompt: str`, `scene_notes: str`, `outfit_durations: list[float]`, `transition_seconds: float`, `asset_warnings: list[str]`, `source: str` — `"m3_api"` or `"deterministic_fallback"`)
  - `M3Director(client: M3Client | None = None)`:
    - `.direct_ref2va(user_prompt: str, references: list[Reference], video_keyframes: list[str | Path] = ()) -> DirectorPlan`
    - `.direct_dance(user_prompt: str, total_duration: float, outfit_images: list[str | Path], character_image: str | Path | None = None, background_image: str | Path | None = None, video_keyframes: list[str | Path] = (), default_transition: float = 1.0) -> DirectorPlan`

- [ ] **Step 1: Write failing tests in `tests/test_m3_director.py`**

```python
from unittest.mock import MagicMock
from m3_pipeline.config import M3Config
from m3_pipeline.m3_client import M3Client
from m3_pipeline.m3_director import M3Director
from m3_pipeline.references import Reference


def test_director_offline_fallback_builds_deterministic_prompt_and_equal_durations():
    director = M3Director(M3Client(M3Config(mode="offline")))
    refs = [
        Reference("<Picture 1>", "character identity and appearance", "/tmp/c.png"),
        Reference("<Picture 2>", "clothing and garment details", "/tmp/o.png"),
        Reference("<Video 1>", "choreography, body movement, facial expressions, head movement, timing and camera movement", "/tmp/d.mp4"),
    ]
    plan = director.direct_ref2va("Energetic K-pop dance in neon studio.", refs)
    assert plan.source == "deterministic_fallback"
    assert "<Picture 1>" in plan.effective_prompt and "<Video 1>" in plan.effective_prompt

    dance_plan = director.direct_dance("Smooth dance", total_duration=12.0, outfit_images=["a.png", "b.png", "c.png"])
    assert dance_plan.outfit_durations == [4.0, 4.0, 4.0]


def test_director_rejects_hallucinated_tags_from_m3_and_falls_back_safely(tmp_path):
    mock_client = MagicMock()
    mock_client.is_online.return_value = True
    mock_client.chat_json.return_value = {
        "scene_description": "Use <Picture 9> which is unconnected!",
        "asset_warnings": [],
    }
    refs = [Reference("<Picture 1>", "character identity and appearance", str(tmp_path / "c.png"))]
    (tmp_path / "c.png").write_bytes(b"x")
    plan = M3Director(mock_client).direct_ref2va("Studio dance", refs)
    assert "<Picture 9>" not in plan.effective_prompt
    assert "<Picture 1>" in plan.effective_prompt
```

- [ ] **Step 2: Run test to verify failure**
  Run: `.venv/bin/pytest tests/test_m3_director.py -v`
  Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `m3_pipeline/m3_director.py`**
  Ensure `direct_ref2va` feeds actual image references + `video_keyframes` to `M3Client`, merges M3's scene/lighting/garment notes into `PromptBuilder.build(..., references)` while strictly enforcing `PromptBuilder.validate_tags`, and ensures `direct_dance` validates that `outfit_durations` are positive numbers summing exactly to `total_duration` (normalizing minor float rounding or falling back to equal intervals if invalid).

- [ ] **Step 4: Run test to verify pass**
  Run: `.venv/bin/pytest tests/test_m3_director.py -v`
  Expected: PASS.

- [ ] **Step 5: Commit & Run Task 5 Subagent Review**
  Run: `git add m3_pipeline/m3_director.py tests/test_m3_director.py && git commit -m "feat(m3-director): add multimodal prompt director and beat-aligned section planner"`

---

### Task 6: M3 Multimodal Visual QA Judge & Storyboard Script Planner

**Files:**
- Create: `m3_pipeline/m3_qa.py`
- Create: `m3_pipeline/m3_storyboard.py`
- Test: `tests/test_m3_qa_and_storyboard.py`

**Interfaces:**
- Consumes: `m3_pipeline.m3_client.M3Client`, `m3_pipeline.references` (`ASPECTS`)
- Produces:
  - `VisualQAVerdict` dataclass (`status: str` in `{"pass", "warn", "rerender"}`, `scores: dict[str, float]`, `issues: list[str]`, `suggested_prompt_delta: str`, `recommend_rerender: bool`, `source: str`)
  - `M3VisualJudge(client: M3Client | None = None)` -> `.evaluate(review_frames: list[str | Path], motion_report: dict | None = None, section_prompt: str = "", min_score: float = 0.7) -> VisualQAVerdict`
  - `ShotSpec` dataclass (`index: int`, `duration: float`, `prompt: str`, `use_previous_last_frame: bool`, `clothing_indices: list[int]`, `camera_note: str`)
  - `StoryboardPlan` dataclass (`title: str`, `aspect_ratio: str`, `shots: list[ShotSpec]`, `source: str`)
  - `M3StoryboardPlanner(client: M3Client | None = None)` -> `.plan(concept: str, total_duration: float = 15.0, max_shot_duration: float = 5.0, outfit_count: int = 1, aspect_ratio: str = "16:9") -> StoryboardPlan`

- [ ] **Step 1: Write failing tests in `tests/test_m3_qa_and_storyboard.py`**

```python
from unittest.mock import MagicMock
from m3_pipeline.config import M3Config
from m3_pipeline.m3_client import M3Client
from m3_pipeline.m3_qa import M3VisualJudge
from m3_pipeline.m3_storyboard import M3StoryboardPlanner


def test_visual_judge_combines_pose_failures_and_m3_scores():
    offline_judge = M3VisualJudge(M3Client(M3Config(mode="offline")))
    verdict = offline_judge.evaluate([], motion_report={"status": "fail", "bad_frames": [3, 4, 5]})
    assert verdict.status == "rerender" and verdict.recommend_rerender is True

    online_client = MagicMock()
    online_client.is_online.return_value = True
    online_client.chat_json.return_value = {
        "scores": {"identity": 0.92, "garment": 0.45, "anatomy": 0.88, "motion_sync": 0.90},
        "issues": ["Sleeve color drifted from red to black"],
        "suggested_prompt_delta": "Strictly keep bright crimson sleeves from <Picture 2>.",
    }
    v2 = M3VisualJudge(online_client).evaluate([], motion_report={"status": "pass"}, min_score=0.7)
    assert v2.status == "rerender" and v2.recommend_rerender is True
    assert "crimson" in v2.suggested_prompt_delta


def test_storyboard_planner_bounds_shots_and_sums_to_total_duration():
    planner = M3StoryboardPlanner(M3Client(M3Config(mode="offline")))
    plan = planner.plan("Cyberpunk fashion showcase in Tokyo rain", total_duration=14.0, max_shot_duration=5.0, outfit_count=2)
    assert len(plan.shots) == 3
    assert abs(sum(s.duration for s in plan.shots) - 14.0) < 1e-6
    assert all(0.2 <= s.duration <= 5.0 for s in plan.shots)
    assert plan.shots[0].use_previous_last_frame is False
    assert plan.shots[1].use_previous_last_frame is True
```

- [ ] **Step 2: Run test to verify failure**
  Run: `.venv/bin/pytest tests/test_m3_qa_and_storyboard.py -v`
  Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `m3_pipeline/m3_qa.py` and `m3_pipeline/m3_storyboard.py`**
  - In `M3VisualJudge.evaluate`: if `motion_report` has `status == "fail"`, mark `recommend_rerender = True`; if M3 is online, inspect `review_frames` and compute minimum dimension score against `min_score` (`< min_score` -> `"rerender"`, `< min_score + 0.1` -> `"warn"`, else `"pass"`).
  - In `M3StoryboardPlanner.plan`: parse M3 shot list (clamping each shot to `[0.5, min(15.0, max_shot_duration)]` and scaling durations to `total_duration`), with clean deterministic multi-shot splitting when offline.

- [ ] **Step 4: Run Sprint 2 Gate Verification**
  Run: `.venv/bin/pytest tests/test_m3_client.py tests/test_m3_director.py tests/test_m3_qa_and_storyboard.py -v`
  Expected: All Sprint 2 tests PASS.

- [ ] **Step 5: Commit & Run Task 6 Subagent Review**
  Run: `git add m3_pipeline/m3_qa.py m3_pipeline/m3_storyboard.py tests/test_m3_qa_and_storyboard.py && git commit -m "feat(m3-qa-storyboard): add multimodal visual QA judge and storyboard planner"`

---

## Sprint 3: ComfyUI H3 Single-Clip Ref2VA & Multi-Shot Storyboard Pipelines

### Task 7: ComfyUI REST Client & H3 Workflow Graph Builder

**Files:**
- Create: `m3_pipeline/client.py`
- Create: `m3_pipeline/workflow.py`
- Create: `m3_pipeline/assets/workflows/ref2va_api.json`
- Test: `tests/test_client_and_workflow.py`

**Interfaces:**
- Consumes: `m3_pipeline.config` (`ASSETS`, `DEFAULT_H3_PROFILE`, `model_files`), `requests`
- Produces:
  - `ComfyExecutionError(RuntimeError)` with `.details` and `.is_oom -> bool`
  - `ComfyClient(url="http://127.0.0.1:8188", username=None, password=None)` with `.check()`, `.upload(path, subfolder)`, `.execute(graph, timeout=7200, progress=None)`, `.download(item, destination)`
  - `build_workflow(*, prompt, images, video, audio, include_video_audio, width, height, length, seed, job_id, memory_level=0, ref_image_size="max", profile=DEFAULT_H3_PROFILE, scheduler="simple", steps=25, turbo=False) -> dict`
  - `add_frame_guides(graph: dict, guides: list[tuple[int, str | Path]]) -> dict`
  - `validate_graph(graph: dict) -> dict`

- [ ] **Step 1: Write failing tests in `tests/test_client_and_workflow.py`**

```python
from unittest.mock import patch
import pytest

from m3_pipeline.client import ComfyClient, ComfyExecutionError
from m3_pipeline.workflow import add_frame_guides, build_workflow, validate_graph


def test_workflow_graph_wiring_turbo_guard_and_frame_guides():
    g = validate_graph(build_workflow(
        prompt="studio dance", images=["job/c.png", "job/o.png"], video="job/d.mp4",
        audio="job/a.wav", include_video_audio=True, width=1344, height=768,
        length=124, seed=42, job_id="job-1",
    ))
    assert g["136"]["inputs"]["ref_images.ref_image_0"] == ["300", 0]
    assert g["136"]["inputs"]["ref_video_audios.ref_video_audio_0"] == ["310", 1]
    assert g["121"]["inputs"]["video_ready"] == ["122", 0]
    assert "145" not in g

    g_turbo = validate_graph(build_workflow(
        prompt="fast", images=[], video=None, audio=None, include_video_audio=False,
        width=864, height=480, length=73, seed=7, job_id="job-t", turbo=True, steps=4,
    ))
    assert g_turbo["126"]["inputs"]["model"] == ["145", 0]
    with pytest.raises(ValueError, match="four steps"):
        build_workflow(prompt="bad", images=[], video=None, audio=None, include_video_audio=False,
                       width=864, height=480, length=73, seed=7, job_id="job-b", turbo=True, steps=25)

    add_frame_guides(g, [(0, "start.png"), (123, "end.png")])
    validate_graph(g)
    assert g["126"]["inputs"]["conditioning"] == ["503", 0]


def test_comfy_client_oom_classification_and_non_destructive_timeout():
    client = ComfyClient("http://127.0.0.1:8188")
    err = ComfyExecutionError({"exception_type": "torch.OutOfMemoryError", "exception_message": "CUDA out of memory"})
    assert err.is_oom is True
    assert ComfyExecutionError({"exception_type": "ValueError", "exception_message": "bad input"}).is_oom is False

    resp = type("R", (), {"json": lambda self: {"prompt_id": "pid-99"}})()
    with patch.object(client, "request", return_value=resp) as req, patch("m3_pipeline.client.time.monotonic", side_effect=[0, 5]):
        with pytest.raises(TimeoutError, match="pid-99"):
            client.execute({}, timeout=1)
        assert req.call_count == 1
```

- [ ] **Step 2: Run test to verify failure**
  Run: `.venv/bin/pytest tests/test_client_and_workflow.py -v`
  Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `m3_pipeline/client.py`, `m3_pipeline/workflow.py`, and `m3_pipeline/assets/workflows/ref2va_api.json`**
  Ensure `ref2va_api.json` uses the profiled `H3Begin`, `H3RecordSettings`, `H3UNETLoader`, `H3CLIPLoader`, `H3VAELoader`, `H3ReferenceToVideo`, `H3Scheduler`, `H3Sampler`, `H3VideoDecode`, `H3AudioDecode`, `CreateVideo`, and `H3SaveVideo` nodes with `video_ready` serialization between video decode and audio decode.

- [ ] **Step 4: Run test to verify pass**
  Run: `.venv/bin/pytest tests/test_client_and_workflow.py -v`
  Expected: PASS.

- [ ] **Step 5: Commit & Run Task 7 Subagent Review**
  Run: `git add m3_pipeline/client.py m3_pipeline/workflow.py m3_pipeline/assets/workflows/ref2va_api.json tests/test_client_and_workflow.py && git commit -m "feat(comfy-client): add ComfyUI REST client and H3 API workflow builder"`

---

### Task 8: Single-Clip Ref2VA Pipeline (`MiniMaxH3Pipeline` with M3 Director & QA Hooks)

**Files:**
- Create: `m3_pipeline/pipeline.py`
- Test: `tests/test_pipeline.py`

**Interfaces:**
- Consumes: `m3_pipeline.client`, `m3_pipeline.config`, `m3_pipeline.locking`, `m3_pipeline.media`, `m3_pipeline.references`, `m3_pipeline.workflow`, `m3_pipeline.m3_director`, `m3_pipeline.m3_qa`
- Produces:
  - `GenerationError(RuntimeError)` with `.report_path`
  - `GenerationResult` dataclass (`video_path`, `report_path`, `workflow_path`, `seed`, `reference_mapping`, `performance_report`, `director_plan`, `qa_verdict`)
  - `fallback_attempts(megapixels: float, mode: str) -> list[tuple[float, str, int, str]]`
  - `MiniMaxH3Pipeline(server_url="http://127.0.0.1:8188", root=None, profile=DEFAULT_H3_PROFILE, username=None, password=None, client=None, m3_client=None, progress=print)` with `.generate(..., use_m3_director=True, use_m3_qa=False, frame_guides=()) -> GenerationResult`
  - Alias: `MiniMaxM3VideoPipeline = MiniMaxH3Pipeline`

- [ ] **Step 1: Write failing tests in `tests/test_pipeline.py`**

```python
from pathlib import Path
from unittest.mock import MagicMock
from PIL import Image
import pytest

from m3_pipeline.client import ComfyExecutionError
from m3_pipeline.config import M3Config
from m3_pipeline.m3_client import M3Client
from m3_pipeline.media import executable, run
from m3_pipeline.pipeline import GenerationError, MiniMaxH3Pipeline, fallback_attempts


def _valid_mp4(path: Path, frames: int = 73) -> Path:
    dur = frames / 24.0
    run([
        executable("ffmpeg"), "-nostdin", "-v", "error", "-y",
        "-f", "lavfi", "-i", "testsrc2=size=864x480:rate=24",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000",
        "-frames:v", str(frames), "-t", f"{dur:.6f}",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-ar", "48000", "-ac", "2", str(path),
    ])
    return path


def test_pipeline_runs_m3_director_oom_fallback_and_qa(tmp_path):
    char_img = tmp_path / "char.png"
    Image.new("RGB", (512, 512), (50, 100, 150)).save(char_img)
    fixture_mp4 = _valid_mp4(tmp_path / "fixture.mp4", frames=73)

    comfy = MagicMock()
    comfy.upload.side_effect = lambda p, sub: f"{sub}/{Path(p).name}"
    calls = {"n": 0}

    def fake_exec(graph, timeout, progress):
        calls["n"] += 1
        if calls["n"] == 1:
            raise ComfyExecutionError({"exception_type": "torch.OutOfMemoryError", "exception_message": "CUDA out of memory"})
        return {"outputs": {"92": {"gifs": [{"filename": "clip.mp4", "subfolder": "h3", "type": "output"}], "h3_report": [{"stages_seconds": {"h3_sampling": 12.3}}]}}}

    comfy.execute.side_effect = fake_exec
    comfy.download.side_effect = lambda item, dest: (Path(dest).write_bytes(fixture_mp4.read_bytes()), str(dest))[1]

    m3 = MagicMock(spec=M3Client)
    m3.is_online.return_value = True
    m3.chat_json.side_effect = [
        {"scene_description": "Crisp studio dance with <Picture 1>.", "asset_warnings": []},
        {"scores": {"identity": 0.95, "garment": 0.93, "anatomy": 0.91, "motion_sync": 0.94}, "issues": [], "suggested_prompt_delta": ""},
    ]

    pipe = MiniMaxH3Pipeline(root=tmp_path / "rt", client=comfy, m3_client=m3, progress=None)
    res = pipe.generate(
        prompt="Dance in studio", character_images=[char_img], duration=3.0, megapixels=0.6,
        seed=123, oom_fallback=True, use_m3_director=True, use_m3_qa=True,
    )
    assert Path(res.video_path).is_file()
    assert res.performance_report["fallback_used"] is True
    assert res.director_plan["source"] == "m3_api"
    assert res.qa_verdict["status"] == "pass"
```

- [ ] **Step 2: Run test to verify failure**
  Run: `.venv/bin/pytest tests/test_pipeline.py -v`
  Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `m3_pipeline/pipeline.py`**
  Support `frame_guides` injection (uploaded to ComfyUI input subfolder so multi-shot storyboard continuity frames constrain `t=0`), `use_m3_director`, `use_m3_qa`, bounded `fallback_attempts`, `generation.lock`, and full JSON `report.json` output.

- [ ] **Step 4: Run test to verify pass**
  Run: `.venv/bin/pytest tests/test_pipeline.py -v`
  Expected: PASS.

- [ ] **Step 5: Commit & Run Task 8 Subagent Review**
  Run: `git add m3_pipeline/pipeline.py tests/test_pipeline.py && git commit -m "feat(pipeline): add single-clip Ref2VA pipeline with M3 director, QA, and OOM ladder"`

---

### Task 9: Multi-Shot M3 Storyboard-to-Video Pipeline

**Files:**
- Create: `m3_pipeline/storyboard_pipeline.py`
- Test: `tests/test_storyboard_pipeline.py`

**Interfaces:**
- Consumes: `m3_pipeline.m3_storyboard.M3StoryboardPlanner`, `m3_pipeline.pipeline.MiniMaxH3Pipeline`, `m3_pipeline.media`, `m3_pipeline.config.write_json`
- Produces:
  - `StoryboardResult` dataclass (`video_path: str`, `report_path: str`, `shots: list[dict]`, `storyboard_plan: dict`)
  - `MiniMaxStoryboardPipeline(video_pipeline: MiniMaxH3Pipeline, planner: M3StoryboardPlanner | None = None)`:
    - `.generate(concept: str, *, character_images=(), clothing_images=(), reference_audio=None, total_duration: float = 10.0, max_shot_duration: float = 5.0, megapixels: float = 0.98, aspect_ratio: str = "16:9", seed: int = 123456789, continuity: bool = True, max_rerenders: int = 1, steps: int = 25, turbo: bool = False) -> StoryboardResult`

- [ ] **Step 1: Write failing tests in `tests/test_storyboard_pipeline.py`**

```python
from pathlib import Path
from unittest.mock import MagicMock
from PIL import Image

from m3_pipeline.config import M3Config
from m3_pipeline.m3_client import M3Client
from m3_pipeline.m3_storyboard import M3StoryboardPlanner
from m3_pipeline.media import executable, probe, run
from m3_pipeline.pipeline import GenerationResult
from m3_pipeline.storyboard_pipeline import MiniMaxStoryboardPipeline


def _make_shot_mp4(path: Path, frames: int) -> Path:
    run([
        executable("ffmpeg"), "-nostdin", "-v", "error", "-y",
        "-f", "lavfi", "-i", "testsrc2=size=864x480:rate=24",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000",
        "-frames:v", str(frames), "-t", f"{frames / 24.0:.6f}",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-ar", "48000", "-ac", "2", str(path),
    ])
    return path


def test_storyboard_pipeline_chains_continuity_rerenders_flagged_shot_and_concats(tmp_path):
    char = tmp_path / "char.png"
    Image.new("RGB", (512, 512), (20, 40, 60)).save(char)
    video_pipe = MagicMock()
    video_pipe.paths = MagicMock(root=tmp_path)
    calls = []

    def fake_gen(**kwargs):
        idx = len(calls) + 1
        calls.append(kwargs)
        mp4 = _make_shot_mp4(tmp_path / f"shot_{idx}.mp4", frames=73)
        verdict = {"status": "rerender", "recommend_rerender": True, "suggested_prompt_delta": "Fix hands."} if idx == 1 else {"status": "pass", "recommend_rerender": False, "suggested_prompt_delta": ""}
        return GenerationResult(str(mp4), str(tmp_path / f"r_{idx}.json"), str(tmp_path / f"w_{idx}.json"), kwargs["seed"], [], {"frame_count": 73}, None, verdict)

    video_pipe.generate.side_effect = fake_gen
    planner = M3StoryboardPlanner(M3Client(M3Config(mode="offline")))
    sb = MiniMaxStoryboardPipeline(video_pipe, planner=planner)
    result = sb.generate("Two-shot neon walk", character_images=[char], total_duration=6.0, max_shot_duration=3.0, max_rerenders=1)
    assert len(calls) == 3  # Shot 1 initial + Shot 1 rerender + Shot 2 with continuity frame guide
    assert len(calls[2]["frame_guides"]) == 1 and calls[2]["frame_guides"][0][0] == 0
    info = probe(result.video_path)
    video_stream = next(s for s in info["streams"] if s["codec_type"] == "video")
    assert int(video_stream["nb_frames"]) == 146
```

- [ ] **Step 2: Run test to verify failure**
  Run: `.venv/bin/pytest tests/test_storyboard_pipeline.py -v`
  Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `m3_pipeline/storyboard_pipeline.py`**
  Extract last frame of shot `k` via FFmpeg when `continuity=True` and pass `frame_guides=[(0, last_frame_png)]` into shot `k+1`; honour `max_rerenders` when `qa_verdict["recommend_rerender"]` is true (incrementing seed + appending `suggested_prompt_delta`); concatenate all completed shots seamlessly with FFmpeg `concat` + `verify_output`.

- [ ] **Step 4: Run Sprint 3 Gate Verification**
  Run: `.venv/bin/pytest tests/test_client_and_workflow.py tests/test_pipeline.py tests/test_storyboard_pipeline.py -v`
  Expected: All Sprint 3 tests PASS.

- [ ] **Step 5: Commit & Run Task 9 Subagent Review**
  Run: `git add m3_pipeline/storyboard_pipeline.py tests/test_storyboard_pipeline.py && git commit -m "feat(storyboard): add multi-shot M3 storyboard-to-video pipeline with continuity"`

---

## Sprint 4: Multi-Section Wardrobe-Change Dance Engine, Pose QA & Auto-Rerender

### Task 10: Dance Timeline Planner, Transition Bridges & Frame-Indexed Media Engine

**Files:**
- Create: `m3_pipeline/dance_workflow.py`
- Create: `m3_pipeline/dance_media.py`
- Test: `tests/test_dance_workflow.py`

**Interfaces:**
- Consumes: `m3_pipeline.references`, `m3_pipeline.media`
- Produces:
  - `m3_pipeline.dance_workflow`: `KEEP_ORIGINAL = "Keep original"`, `dance_canvas(width, height, megapixels)`, `plan_sections(total_frames, outfits, outfit_durations=(), max_section_seconds=5, context_frames=12)`, `plan_transitions(sections, seconds=1.0)`, `assembly_plan(sections, transitions)`, `guide_frames(section)`, `section_references(anchor, character, background, outfit, previous_frame=None, from_outfit=None)`, `dance_prompt(...)`
  - `m3_pipeline.dance_media`: `normalize_dance_video`, `extract_frame`, `slice_dance_video`, `assemble_dance_video`

- [ ] **Step 1: Write failing tests in `tests/test_dance_workflow.py`**

```python
import numpy as np
from PIL import Image
import pytest

from m3_pipeline.dance_media import assemble_dance_video, extract_frame, normalize_dance_video, slice_dance_video
from m3_pipeline.dance_workflow import (
    assembly_plan, dance_canvas, dance_prompt, guide_frames,
    plan_sections, plan_transitions, section_references,
)
from m3_pipeline.media import executable, probe, run, verify_output


def test_plan_sections_and_transitions_preserve_every_frame_and_ceiling():
    sections = plan_sections(720, ["o1.png", "o2.png", "o3.png"], max_section_seconds=5, context_frames=12)
    assert sum(s["keep_frames"] for s in sections) == 720
    assert all(s["generation_frames"] <= 120 and s["generation_frames"] % 17 == 5 for s in sections)
    bridges = plan_transitions(sections, seconds=1.0)
    assert len(bridges) == 2
    pieces = assembly_plan(sections, bridges)
    assert [f for p in pieces for f in range(p["start_frame"], p["end_frame"])] == list(range(720))


def test_frame_exact_slice_and_assemble_keep_motion_and_audio(tmp_path):
    src = tmp_path / "src.mp4"
    run([
        executable("ffmpeg"), "-nostdin", "-v", "error", "-y",
        "-f", "lavfi", "-i", "testsrc2=size=160x128:rate=30",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000",
        "-t", "3.1", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(src),
    ])
    norm = tmp_path / "norm.mp4"
    meta = normalize_dance_video(src, norm, 160, 128)
    total = int(meta["streams"][0]["nb_frames"])
    clips = []
    for s in plan_sections(total, ["a.png", "b.png"], context_frames=4):
        ref = tmp_path / f"ref_{s['index']}.mp4"
        slice_dance_video(norm, ref, s["reference_start_frame"], s["generation_frames"], pad=True)
        kept = tmp_path / f"kept_{s['index']}.mp4"
        slice_dance_video(ref, kept, s["trim_start_frame"], s["keep_frames"])
        clips.append(kept)
    out = tmp_path / "assembled.mp4"
    assemble_dance_video(clips, out, total, norm)
    verify_output(out, total)
    for f in (0, total // 2, total - 1):
        extract_frame(norm, tmp_path / "a.png", f)
        extract_frame(out, tmp_path / "b.png", f)
        assert abs(np.asarray(Image.open(tmp_path / "a.png"), dtype=float) - np.asarray(Image.open(tmp_path / "b.png"), dtype=float)).mean() < 5.0
```

- [ ] **Step 2: Run test to verify failure**
  Run: `.venv/bin/pytest tests/test_dance_workflow.py -v`
  Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `m3_pipeline/dance_workflow.py` and `m3_pipeline/dance_media.py`**
  Preserve `hostvideo`'s audited `17k+5` generation budget rounding *before* context allocation, bridge replacement logic, `preserve_aspect` padding for scene-locked photos, and exact frame-index FFmpeg trimming/concatenation.

- [ ] **Step 4: Run test to verify pass**
  Run: `.venv/bin/pytest tests/test_dance_workflow.py -v`
  Expected: PASS.

- [ ] **Step 5: Commit & Run Task 10 Subagent Review**
  Run: `git add m3_pipeline/dance_workflow.py m3_pipeline/dance_media.py tests/test_dance_workflow.py && git commit -m "feat(dance): add multi-outfit timeline planner, bridge transitions, and frame-exact media slicing"`

---

### Task 11: CPU Pose Screening, M3-Fused Section Review & Executor Failure Reporting

**Files:**
- Create: `m3_pipeline/dance_quality.py`
- Create: `m3_pipeline/dance_reports.py`
- Test: `tests/test_dance_quality.py`

**Interfaces:**
- Consumes: `m3_pipeline.media`, `m3_pipeline.m3_qa.M3VisualJudge`, `m3_pipeline.config.write_json`, `numpy`
- Produces:
  - `m3_pipeline.dance_quality`: `POSE_MODEL_URL`, `POSE_MODEL_SHA256`, `sha256(path)`, `download_pose_model(destination)`, `require_pose(model)`, `compare_poses(source, generated, ...)`, `extract_poses(video, model)`, `review_section(source, generated, folder, *, pose_model=None, mode="preview", m3_judge=None, section_prompt="")`, `approved(section)`, `write_review_index(report, folder)`
  - `m3_pipeline.dance_reports`: `fail_report(path, error, status="failed", section_index=None, stage=None, server=None)`, `register_report(path)`, `install_execution_reporting()`

- [ ] **Step 1: Write failing tests in `tests/test_dance_quality.py`**

```python
import json
import numpy as np
from unittest.mock import MagicMock

from m3_pipeline.dance_quality import compare_poses, review_section, write_review_index
from m3_pipeline.dance_reports import fail_report
from m3_pipeline.media import executable, run


def _poses(frames: int = 30) -> np.ndarray:
    p = np.full((frames, 33, 3), 0.5, dtype=float)
    p[:, :, 2] = 1.0
    p[:, [11, 12], 1] = 0.3
    p[:, [23, 24], 1] = 0.6
    p[:, :, 0] += np.arange(frames)[:, None] * 0.002
    return p


def test_pose_comparison_catches_travel_jump_and_occlusion():
    a = _poses(60)
    assert compare_poses(a, a)["status"] == "pass"
    jumped = a.copy()
    jumped[30, :, 0] += 0.35
    res = compare_poses(a, jumped)
    assert res["status"] == "fail" and 30 in res["severe_jump_frames"]
    occluded = a.copy()
    occluded[:, :, 2] = 0.0
    assert compare_poses(a, occluded)["status"] == "inconclusive"


def test_review_section_fuses_side_by_side_mp4_with_m3_visual_judge_and_fail_report(tmp_path):
    for name in ("src.mp4", "gen.mp4"):
        run([executable("ffmpeg"), "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=160x128:rate=24", "-frames:v", "24", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(tmp_path / name)])
    judge = MagicMock()
    judge.evaluate.return_value = MagicMock(
        status="rerender", scores={"identity": 0.5}, issues=["Face drift"],
        suggested_prompt_delta="Lock face to <Picture 1>.", recommend_rerender=True, source="m3_api",
    )
    quality = review_section(tmp_path / "src.mp4", tmp_path / "gen.mp4", tmp_path / "sec1", mode="preview", m3_judge=judge)
    assert quality["status"] == "flagged"
    assert quality["m3_verdict"]["recommend_rerender"] is True

    report_path = tmp_path / "report.json"
    report_path.write_text(json.dumps({
        "job_id": "d-1", "status": "running",
        "sections": [
            {"index": 1, "status": "completed", "start_frame": 0, "end_frame": 24},
            {"index": 2, "status": "running", "start_frame": 24, "end_frame": 48},
            {"index": 3, "status": "planned", "start_frame": 48, "end_frame": 72},
        ],
    }))
    fail_report(report_path, "CUDA error", status="failed", section_index=2, stage="h3_sampling")
    updated = json.loads(report_path.read_text())
    assert updated["sections"][0]["status"] == "completed"
    assert updated["sections"][1]["status"] == "failed"
    assert updated["sections"][2]["status"] == "cancelled"
```

- [ ] **Step 2: Run test to verify failure**
  Run: `.venv/bin/pytest tests/test_dance_quality.py -v`
  Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `m3_pipeline/dance_quality.py` and `m3_pipeline/dance_reports.py`**
  Enhance `review_section` so when `m3_judge` is provided (or `mode == "m3_auto"`), it samples keyframes from `review.mp4` (side-by-side source left / generated right!), passes them + any `motion` pose dictionary into `m3_judge.evaluate(...)`, embeds `m3_verdict` into `quality.json`, and flags `status = "flagged"` when either Pose QA fails OR `m3_verdict.recommend_rerender` is True.

- [ ] **Step 4: Run test to verify pass**
  Run: `.venv/bin/pytest tests/test_dance_quality.py -v`
  Expected: PASS.

- [ ] **Step 5: Commit & Run Task 11 Subagent Review**
  Run: `git add m3_pipeline/dance_quality.py m3_pipeline/dance_reports.py tests/test_dance_quality.py && git commit -m "feat(dance-quality): add torso-normalized pose screening, M3 visual review, and failure reporting"`

---

### Task 12: Selective Section Rerender, Closed-Loop M3 Auto-QA Controller & Wan Comparison

**Files:**
- Create: `m3_pipeline/dance_resume.py`
- Create: `m3_pipeline/wan_dance.py`
- Test: `tests/test_dance_resume_and_wan.py`

**Interfaces:**
- Consumes: `m3_pipeline.dance_quality`, `m3_pipeline.m3_qa.M3VisualJudge`, `m3_pipeline.client.ComfyClient`, `m3_pipeline.config.write_json`
- Produces:
  - `m3_pipeline.dance_resume`: `selected_sections(report, selected)`, `archive_section(work, index)`, `archive_job(work)`, `approve_sections(report_path, indices, note)`, `AutoRerenderController(comfy_client, judge: M3VisualJudge | None = None, max_rounds: int = 2)` -> `.run(report_path: Path, job_directory: str, base_seed: int = 100000, timeout: int = 21600) -> dict`
  - `m3_pipeline.wan_dance`: `wan_commands(job, output)`, `run_wan_job(job_path, plan_only=False)`

- [ ] **Step 1: Write failing tests in `tests/test_dance_resume_and_wan.py`**

```python
import json
from pathlib import Path
from unittest.mock import MagicMock

from m3_pipeline.dance_quality import approved
from m3_pipeline.dance_resume import AutoRerenderController, approve_sections, archive_section, selected_sections
from m3_pipeline.dance_workflow import plan_sections, plan_transitions
from m3_pipeline.wan_dance import wan_commands


def test_selective_rerender_invalidates_only_same_outfit_and_adjacent_bridges(tmp_path):
    clip = tmp_path / "kept.mp4"
    clip.write_bytes(b"mp4")
    stable = plan_sections(720, ["a", "b", "c"])
    report = {"sections": stable + plan_transitions(stable)}
    for s in report["sections"]:
        s.update(status="completed", video_path=str(clip))
    chosen = selected_sections(report, [1])
    assert {s["index"] for s in stable if s["index"] in chosen} == {s["index"] for s in stable if s["outfit_index"] == 1}
    assert (len(stable) + 1) in chosen and (len(stable) + 2) not in chosen


def test_auto_rerender_controller_stops_when_clean_or_max_rounds_reached(tmp_path):
    clip = tmp_path / "kept.mp4"
    clip.write_bytes(b"v1")
    report_path = tmp_path / "report.json"
    report_path.write_text(json.dumps({
        "status": "completed",
        "sections": [
            {"index": 1, "outfit_index": 1, "kind": "stable", "status": "completed", "video_path": str(clip), "quality": {"status": "flagged"}},
            {"index": 2, "outfit_index": 2, "kind": "stable", "status": "completed", "video_path": str(clip), "quality": {"status": "needs_review"}},
        ],
    }))
    comfy = MagicMock()
    comfy.check.return_value = {"H3DanceResume": {}}

    def fake_execute(graph, timeout=21600, progress=None):
        data = json.loads(report_path.read_text())
        data["sections"][0]["quality"]["status"] = "needs_review"
        report_path.write_text(json.dumps(data))
        return {"status": {"completed": True}}

    comfy.execute.side_effect = fake_execute
    ctrl = AutoRerenderController(comfy, max_rounds=2)
    summary = ctrl.run(report_path, "h3/dance/d-1", base_seed=500)
    assert summary["rounds_executed"] == 1
    assert summary["remaining_flagged"] == []


def test_wan_commands_preserve_30fps_preprocess_and_separate_python():
    pre, gen = wan_commands({
        "wan_repository": "/opt/wan", "checkpoint_directory": "/opt/ckpt",
        "python": "/opt/wan/.venv/bin/python", "reference_video": "d.mp4", "outfit_character_image": "c.png",
    }, "/tmp/out")
    assert pre[0] == gen[0] == "/opt/wan/.venv/bin/python"
    assert pre[pre.index("--fps") + 1] == "30"
```

- [ ] **Step 2: Run test to verify failure**
  Run: `.venv/bin/pytest tests/test_dance_resume_and_wan.py -v`
  Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `m3_pipeline/dance_resume.py` and `m3_pipeline/wan_dance.py`**
  Implement `AutoRerenderController` so it inspects unapproved `flagged` / incomplete sections (and optionally runs `M3VisualJudge` on unjudged `review.mp4` files), submits `H3DanceResume` graphs with incremented deterministic seeds up to `max_rounds`, records every round in `auto_qa_history`, and stops immediately once `remaining_flagged` is empty.

- [ ] **Step 4: Run Sprint 4 Gate Verification**
  Run: `.venv/bin/pytest tests/test_dance_workflow.py tests/test_dance_quality.py tests/test_dance_resume_and_wan.py -v`
  Expected: All Sprint 4 tests PASS.

- [ ] **Step 5: Commit & Run Task 12 Subagent Review**
  Run: `git add m3_pipeline/dance_resume.py m3_pipeline/wan_dance.py tests/test_dance_resume_and_wan.py && git commit -m "feat(dance-resume): add selective section rerender, closed-loop M3 auto-QA controller, and Wan comparison"`

---

## Sprint 5: ComfyUI Custom Nodes, Low-VRAM / SageAttention Runtime & Browser Workflows

### Task 13: Server Telemetry, Dynamic Low-VRAM Manager, Scoped SageAttention & Dual-Stack Server Commands

**Files:**
- Create: `m3_pipeline/attention.py`
- Create: `m3_pipeline/server_runtime.py`
- Create: `m3_pipeline/preflight.py`
- Create: `m3_pipeline/server.py`
- Test: `tests/test_runtime_attention_and_server.py`

**Interfaces:**
- Consumes: `m3_pipeline.config`, `psutil`
- Produces:
  - `m3_pipeline.attention`: `SAGE_VERSION = "2.2.0"`, `SAGE_REVISION = "d1a57a546c3d395b1ffcbeecc66d81db76f3b4b5"`, `POLICY`, `metadata()`, `attention_policy(monitor, stage)`
  - `m3_pipeline.server_runtime`: `PerformanceMonitor`, `MemoryManager`, `begin`, `current`, `memory`, `stage`, `finish`, `model_activity`, `measure_method`
  - `m3_pipeline.preflight`: `allocated_ram()`, `kernel_smoke(profile)`, `attention_smoke()`, `m3_endpoint_smoke(config=None)`, `preflight(root, profile=DEFAULT_H3_PROFILE, kernels=False, require_gpu=True, check_m3=False)`
  - `m3_pipeline.server`: `comfy_command(paths, port=8188)` (aliased as `command`), `serve(root, port=8188, print_command=False, profile=DEFAULT_H3_PROFILE)`, `m3_vllm_command(profile="m3.1-flash-nvfp4", port=8000, tp_size=None, model_dir=None) -> list[str]`, `m3_sglang_command(profile="m3.1-flash-nvfp4", port=8000, tp_size=None, model_dir=None) -> list[str]`, `serve_m3(engine="vllm", profile="m3.1-flash-nvfp4", port=8000, tp_size=None, model_dir=None, print_command=False)`

- [ ] **Step 1: Write failing tests in `tests/test_runtime_attention_and_server.py`**

```python
from pathlib import Path
from m3_pipeline.config import RuntimePaths
from m3_pipeline.preflight import preflight
from m3_pipeline.server import comfy_command, m3_sglang_command, m3_vllm_command


def test_comfy_vllm_and_sglang_commands_enforce_mandatory_flags(tmp_path):
    cmd = comfy_command(RuntimePaths(tmp_path), port=8188)
    assert "--use-sage-attention" in cmd and "--fp16-intermediates" in cmd and "--cache-none" in cmd

    vllm_cmd = m3_vllm_command(profile="m3.1-flash-nvfp4", port=8000, tp_size=4)
    assert "--block-size" in vllm_cmd and vllm_cmd[vllm_cmd.index("--block-size") + 1] == "128"
    assert "--tool-call-parser" in vllm_cmd and vllm_cmd[vllm_cmd.index("--tool-call-parser") + 1] == "minimax_m3"
    assert "--reasoning-parser" in vllm_cmd and vllm_cmd[vllm_cmd.index("--reasoning-parser") + 1] == "minimax_m3"
    assert "--trust-remote-code" in vllm_cmd

    sgl_cmd = m3_sglang_command(profile="m3-mxfp8", port=8000, tp_size=8)
    assert "--watchdog-timeout" in sgl_cmd and sgl_cmd[sgl_cmd.index("--watchdog-timeout") + 1] == "3600"
    assert "--skip-server-warmup" in sgl_cmd and "--trust-remote-code" in sgl_cmd


def test_local_preflight_passes_on_dev_machine(tmp_path):
    report = preflight(tmp_path, require_gpu=False)
    assert report["passed"] is True
    assert report["ffmpeg"] is not None and report["ffprobe"] is not None
```

- [ ] **Step 2: Run test to verify failure**
  Run: `.venv/bin/pytest tests/test_runtime_attention_and_server.py -v`
  Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `attention.py`, `server_runtime.py`, `preflight.py`, and `server.py`**
  Also include a CPU/mocked-module test in `test_runtime_attention_and_server.py` verifying that `attention_policy` disables `COMFY_KITCHEN_INT8_ATTENTION_IS_AVAILABLE` during `video_vae_decode`, routes `text_encoder` and `audio_vae` to PyTorch SDPA, counts successful backend dispatches, and restores all patched attributes even if an exception is raised! (Note: use `m3_pipeline.media.executable("ffmpeg")` inside `preflight()` so `ffmpeg` resolved via `static_ffmpeg` also counts!)

- [ ] **Step 4: Run test to verify pass**
  Run: `.venv/bin/pytest tests/test_runtime_attention_and_server.py -v`
  Expected: PASS.

- [ ] **Step 5: Commit & Run Task 13 Subagent Review**
  Run: `git add m3_pipeline/attention.py m3_pipeline/server_runtime.py m3_pipeline/preflight.py m3_pipeline/server.py tests/test_runtime_attention_and_server.py && git commit -m "feat(server): add low-VRAM runtime, scoped SageAttention policy, preflight, and M3/H3 server launchers"`

---

### Task 14: ComfyUI Custom Nodes (H3 Native Adapters, Shared-Loader Dance Expansion & M3 Director Nodes)

**Files:**
- Create: `m3_pipeline/server_nodes.py`
- Create: `m3_pipeline/dance_nodes.py`
- Create: `m3_pipeline/dance_fast_nodes.py`
- Create: `m3_pipeline/m3_nodes.py`
- Create: `custom_nodes/m3_lowvram/__init__.py`
- Create: `custom_nodes/m3_native_adapters/__init__.py`
- Create: `custom_nodes/m3_dance_fast/__init__.py`
- Create: `custom_nodes/m3_director/__init__.py`
- Test: `tests/test_comfy_nodes_mocked.py`

**Interfaces:**
- Consumes: `m3_pipeline.server_runtime`, `m3_pipeline.dance_workflow`, `m3_pipeline.dance_media`, `m3_pipeline.dance_quality`, `m3_pipeline.m3_director`, `m3_pipeline.m3_qa`, `m3_pipeline.m3_storyboard`, plus ComfyUI server modules when loaded inside ComfyUI
- Produces:
  - `server_nodes.py`: `H3Begin`, `H3RecordSettings`, `H3UNETLoader`, `H3CLIPLoader`, `H3VAELoader`, `H3LoraLoader`, `H3ReferenceToVideo`, `H3DanceAddGuide`, `H3Sampler`, `H3Scheduler`, `H3VideoDecode`, `H3AudioDecode`, `H3SaveVideo`, `H3LoadReferenceVideo`, `H3LoadReferenceImage`, `H3ReferencePrompt`, `comfy_entrypoint`
  - `dance_nodes.py`: `add_section_graph` (shared model loaders across all sections!), `H3DanceWorkflow` (upgraded with optional `use_m3_director: BOOLEAN` and `use_m3_qa: BOOLEAN`), `H3SceneDanceMultipleOutfits`, `H3SceneDanceSingleOutfit`, `H3PhotoDance`, `H3DanceBeginSection`, `H3DanceLoadImage`, `H3DanceExtractGuide`, `H3DanceSaveAnchors`, `H3DanceSaveSection`, `H3DanceAssemble`, `H3DanceResume`
  - `dance_fast_nodes.py`: `H3DanceWorkflowFast`, `H3SceneDanceMultipleOutfitsFast`, `H3SceneDanceSingleOutfitFast`, `H3PhotoDanceFast`
  - `m3_nodes.py`: `M3DirectorPromptNode`, `M3SectionPlannerNode`, `M3VisualReviewNode`, `M3StoryboardNode` (`NODE_CLASS_MAPPINGS` exposed via `custom_nodes/m3_director/__init__.py`)

- [ ] **Step 1: Write failing tests in `tests/test_comfy_nodes_mocked.py`**
  Test (using lightweight `sys.modules` ComfyUI stubs so no 50 GiB ComfyUI checkout is needed locally):
  1. `add_section_graph` across 3 sections + anchor passes creates **exactly 4 shared model loader nodes** (`models_127`, `models_128`, `models_119`, `models_120`, plus `models_145` when `turbo=True`) instead of duplicating loaders per section.
  2. `M3DirectorPromptNode`, `M3SectionPlannerNode`, `M3VisualReviewNode`, and `M3StoryboardNode` register valid `INPUT_TYPES`, `RETURN_TYPES`, `FUNCTION`, and execute cleanly in both API and offline modes.
  3. Custom node package entrypoints (`custom_nodes/m3_lowvram`, `m3_native_adapters`, `m3_dance_fast`, `m3_director`) import and expose expected `NODE_CLASS_MAPPINGS` / `WEB_DIRECTORY` / `comfy_entrypoint`.

- [ ] **Step 2: Run test to verify failure**
  Run: `.venv/bin/pytest tests/test_comfy_nodes_mocked.py -v`
  Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `server_nodes.py`, `dance_nodes.py`, `dance_fast_nodes.py`, `m3_nodes.py`, and `custom_nodes/*/__init__.py`**
  Keep helper functions like `add_section_graph` import-clean before top-level ComfyUI imports (or guard ComfyUI-only runtime imports cleanly) and wire `use_m3_director` / `use_m3_qa` into `H3DanceWorkflow` and `H3DanceSaveSection` as optional defaults (`False` by default on existing `hostvideo`-compatible widgets so widget indices remain 100% compatible, plus dedicated `M3*` nodes for explicit M3 browser workflows!).

- [ ] **Step 4: Run test to verify pass**
  Run: `.venv/bin/pytest tests/test_comfy_nodes_mocked.py -v`
  Expected: PASS.

- [ ] **Step 5: Commit & Run Task 14 Subagent Review**
  Run: `git add m3_pipeline/server_nodes.py m3_pipeline/dance_nodes.py m3_pipeline/dance_fast_nodes.py m3_pipeline/m3_nodes.py custom_nodes tests/test_comfy_nodes_mocked.py && git commit -m "feat(comfy-nodes): add H3 low-VRAM/dance custom nodes, shared loaders, and M3 director/QA nodes"`

---

### Task 15: Browser JS Upload/Director Widgets & Deterministic Workflow Generator

**Files:**
- Create: `custom_nodes/m3_lowvram/web/dance_workflow.js`
- Create: `custom_nodes/m3_dance_fast/web/dance_fast.js`
- Create: `scripts/build_workflows.py`
- Create: Generated JSON files under `m3_pipeline/assets/workflows/` (`ref2va_16gb_ui.json`, `ref2va_quality_5s_098mp.json`, `dance_general_ui.json`, `dance_scene_single_outfit_ui.json`, `dance_scene_multiple_outfits_ui.json`, `dance_photo_ui.json`, `dance_photo_fast_joins_ui.json`, `dance_scene_single_outfit_fast_joins_ui.json`, `dance_scene_multiple_outfits_fast_joins_ui.json`, `m3_directed_dance_ui.json`, `m3_storyboard_ui.json`)
- Create: `tests/dance_uploads.mjs`
- Test: `tests/test_workflows_and_web.py`

**Interfaces:**
- Consumes: `m3_pipeline.config`, `m3_pipeline/assets/workflows/official_ref2va.json`
- Produces:
  - 12 validated browser & API workflow JSONs in `m3_pipeline/assets/workflows/`
  - Browser upload extensions for multi-outfit ordering, character/scene photos, and edited pose anchors

- [ ] **Step 1: Write failing tests in `tests/test_workflows_and_web.py` and `tests/dance_uploads.mjs`**
  Verify:
  1. Running `scripts/build_workflows.py` produces deterministic JSON matching every file on disk without rewriting.
  2. `official_ref2va.json` matches its provenance SHA256, and `ref2va_16gb_ui.json` + `m3_directed_dance_ui.json` + `m3_storyboard_ui.json` are acyclic graphs with valid link/slot types.
  3. `node tests/dance_uploads.mjs` passes mocked DOM/API upload tests across `H3DanceWorkflow`, `H3SceneDanceSingleOutfit`, `H3SceneDanceMultipleOutfits`, `H3PhotoDance`, and fast variants.

- [ ] **Step 2: Run tests to verify failure**
  Run: `.venv/bin/pytest tests/test_workflows_and_web.py -v`
  Expected: FAIL.

- [ ] **Step 3: Implement `dance_workflow.js`, `dance_fast.js`, `scripts/build_workflows.py`, and generate workflow JSONs**
  Include `m3_directed_dance_ui.json` (wiring `M3SectionPlannerNode` + `M3DirectorPromptNode` into `H3DanceWorkflow`) and `m3_storyboard_ui.json` (wiring `M3StoryboardNode` preview/export in ComfyUI), plus all `hostvideo` single-clip, photo-dance, multi-outfit, and fast-joins presets.

- [ ] **Step 4: Run Sprint 5 Gate Verification**
  Run: `.venv/bin/pytest tests/test_runtime_attention_and_server.py tests/test_comfy_nodes_mocked.py tests/test_workflows_and_web.py -v && node tests/dance_uploads.mjs`
  Expected: All Sprint 5 Python + Node.js tests PASS.

- [ ] **Step 5: Commit & Run Task 15 Subagent Review**
  Run: `git add custom_nodes scripts/build_workflows.py m3_pipeline/assets/workflows tests/dance_uploads.mjs tests/test_workflows_and_web.py && git commit -m "feat(workflows): add ComfyUI browser JS controls and build all H3 and M3 workflow presets"`

---

## Sprint 6: Unified `mm3` CLI, Vast.ai Dual-Stack Deployment Scripts, Examples & Documentation

### Task 16: Unified `mm3` CLI & Ready-to-Run Examples

**Files:**
- Create: `m3_pipeline/cli.py`
- Create: `examples/ref2va-job.json`
- Create: `examples/m3-directed-dance-job.json`
- Create: `examples/m3-storyboard-job.json`
- Create: `examples/wan-dance-job.json`
- Create: `examples/python_generate.py`
- Test: `tests/test_cli.py`

**Interfaces:**
- Consumes: All `m3_pipeline` modules
- Produces:
  - CLI `mm3` (`python -m m3_pipeline`) subcommands (all 100% English `--help` & JSON output):
    - `preflight` (`--profile`, `--kernels`, `--local`, `--check-m3`, `--output`)
    - `download-models` (`--profile`, `--verify-existing`)
    - `serve` (`--port`, `--profile`, `--print-command`)
    - `serve-m3` (`--engine {vllm,sglang}`, `--profile {m3.1-flash-nvfp4,m3-mxfp8,m3-nvfp4}`, `--port`, `--tp-size`, `--model-dir`, `--print-command`)
    - `generate` (`--job`, `--server`, `--profile`, `--no-m3-director`, `--m3-qa`)
    - `benchmark` (`--job`, `--stage {smoke,five-second,target,identity-motion,clothing,resolution}`, `--megapixels`, `--server`, `--profile`)
    - `direct` (`--job`, `--output` — runs `M3Director` standalone to preview generated prompts, section timings & asset warnings without GPU spend!)
    - `storyboard` (`--job`, `--server`, `--profile`, `--plan-only`)
    - `dance-quality-setup` (`--directory`)
    - `dance-review` (`--report`, `--approve`, `--note`)
    - `dance-resume` (`--job-directory`, `--sections`, `--seed`, `--server`, `--timeout`)
    - `dance-auto-qa` (`--report`, `--job-directory`, `--max-rounds`, `--seed`, `--server`)
    - `dance-wan` (`--job`, `--plan-only`)
    - `export-workflows` (`--directory`)

- [ ] **Step 1: Write failing tests in `tests/test_cli.py`**
  Test `mm3` subcommands: `preflight --local`, `serve --print-command`, `serve-m3 --engine vllm --print-command`, `serve-m3 --engine sglang --print-command`, `direct --job examples/ref2va-job.json`, `storyboard --job examples/m3-storyboard-job.json --plan-only`, `benchmark` job staging rules (verifying `oom_fallback=False` and exact stage stripping), `export-workflows`, and `dance-wan --plan-only`.

- [ ] **Step 2: Run test to verify failure**
  Run: `.venv/bin/pytest tests/test_cli.py -v`
  Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `m3_pipeline/cli.py`, update `m3_pipeline/__init__.py` & `__main__.py`, and create `examples/*`**
  Expose clean top-level imports in `m3_pipeline/__init__.py` (`MiniMaxH3Pipeline`, `MiniMaxM3VideoPipeline`, `MiniMaxStoryboardPipeline`, `M3Client`, `M3Director`, `M3VisualJudge`, `M3StoryboardPlanner`).

- [ ] **Step 4: Run test to verify pass**
  Run: `.venv/bin/pytest tests/test_cli.py -v && .venv/bin/mm3 --help`
  Expected: PASS and clean English CLI help output.

- [ ] **Step 5: Commit & Run Task 16 Subagent Review**
  Run: `git add m3_pipeline/__init__.py m3_pipeline/__main__.py m3_pipeline/cli.py examples tests/test_cli.py && git commit -m "feat(cli): add unified mm3 CLI and example job specifications"`

---

### Task 17: Multi-Provider GPU Deployment Scripts (Vast.ai 16GB H3 + Multi-GPU M3 Cluster + RunPod + Google Colab CLI)

**Files:**
- Create: `setup.sh`
- Create: `scripts/runtime_env.sh`
- Create: `scripts/providers.sh`
- Create: `scripts/setup_vast.sh`
- Create: `scripts/start_comfy.sh`
- Create: `scripts/vast.sh`
- Create: `scripts/setup_runpod.sh`
- Create: `scripts/runpod.sh`
- Create: `scripts/setup_colab.sh`
- Create: `scripts/colab.sh`
- Create: `scripts/setup_m3_cluster.sh`
- Create: `scripts/vast_m3.sh`
- Create: `scripts/configure_ngrok.py`
- Create: `scripts/start_ngrok.sh`
- Test: `tests/test_vast_scripts.py`

**Interfaces:**
- Consumes: `m3_pipeline` CLI (`mm3`), Bash, `flock`, `tmux`, `uv`, `git`, `curl`
- Produces:
  - One-command 1x 16GB GPU Vast setup (`bash setup.sh`) saving `.mm3-vast.env` (`0600` permissions), installing pinned ComfyUI + Python 3.11 + PyTorch 2.13/cu130 + SageAttention 2.2.0 (`--no-build-isolation`), symlinking all 4 `custom_nodes/m3_*`, running kernel preflight, exporting all 12 browser workflows, downloading SHA256-verified H3 checkpoints, and starting managed `tmux` service (`scripts/vast.sh start|stop|restart|status|logs`).
  - One-command Multi-GPU Vast setup (`bash scripts/setup_m3_cluster.sh --engine vllm --profile m3.1-flash-nvfp4`) verifying total cluster VRAM (>=250 GiB for NVFP4, >=420 GiB for MXFP8), installing vLLM/SGLang, downloading HuggingFace weights, and managing detached `tmux` serving via `scripts/vast_m3.sh start|stop|restart|status|logs` exposing `/v1/models` health check!
  - Provider-agnostic bootstrap: `setup.sh` sources `scripts/providers.sh` so the identical H3 stack installs on a RunPod pod (`scripts/runpod.sh start|stop|restart|status|logs` via the RunPod CLI/API, persistent volume under `/workspace`) and on a Google Colab runtime (`scripts/colab.sh start|stop|status` driving `google-colab-cli`: `colab new -s mm3 --gpu T4 --high-mem`, `colab ssh -s mm3 -- bash setup.sh`, `colab exec -s mm3 -f <script>`, `colab stop -s mm3`). Each provider wrapper handles its own instance creation/teardown and then reuses the same in-instance install steps.

- [ ] **Step 1: Write failing hermetic mock-driver tests in `tests/test_vast_scripts.py`**
  Test:
  1. `bash setup.sh` with spaces in paths downloads models, builds SageAttention once (reusing on rerun), writes `0600` `.mm3-vast.env`, launches mock HTTP ComfyUI server on `MM3_PORT`, refuses to rerun while live, and stops cleanly via `scripts/vast.sh stop`.
  2. `bash scripts/setup_m3_cluster.sh` verifies multi-GPU VRAM sum, writes `.mm3-cluster.env`, launches mock `/v1/models` server with `--block-size 128 --tool-call-parser minimax_m3 --reasoning-parser minimax_m3`, and responds cleanly to `scripts/vast_m3.sh status|stop`.
  3. `bash -n` syntax check passes on every `.sh` file in the repository.
  4. `scripts/colab.sh` and `scripts/runpod.sh` drive mock `colab` / `runpod` executables: `colab.sh start` allocates a T4 session (`colab new -s mm3 --gpu T4`), installs via `colab ssh`, reports `colab status`, and stops via `colab stop`; `runpod.sh` mirrors the same lifecycle. `setup.sh` runs unchanged after either provider's instance bootstrap (provider detected via `MM3_PROVIDER`).

- [ ] **Step 2: Run test to verify failure**
  Run: `.venv/bin/pytest tests/test_vast_scripts.py -v`
  Expected: FAIL (scripts missing).

- [ ] **Step 3: Implement `setup.sh` and `scripts/*` (`chmod +x` on executable shell scripts)**

- [ ] **Step 4: Run test to verify pass**
  Run: `.venv/bin/pytest tests/test_vast_scripts.py -v && bash -n setup.sh scripts/*.sh`
  Expected: PASS.

- [ ] **Step 5: Commit & Run Task 17 Subagent Review**
  Run: `git add setup.sh scripts tests/test_vast_scripts.py && git commit -m "feat(vast): add 16GB ComfyUI H3 and multi-GPU M3 vLLM/SGLang setup and service scripts"`

---

### Task 18: Complete English Documentation, End-to-End Smoke Suite & Repository Audit

**Files:**
- Modify: `README.md`
- Create: `docs/architecture.md`
- Create: `docs/m3-director-and-qa.md`
- Create: `docs/photo-dance-workflows.md`
- Create: `docs/dance-quality.md`
- Create: `docs/m3-cluster-serving.md`
- Create: `ACCEPTANCE.md`
- Test: `tests/test_e2e_smoke.py`

**Interfaces:**
- Consumes: Entire `minmax_m3` repository
- Produces:
  - Comprehensive English operator & developer documentation
  - End-to-end synthetic multi-pipeline smoke suite (`tests/test_e2e_smoke.py`) exercising:
    1. `M3Director` -> `MiniMaxH3Pipeline` single-clip Ref2VA + QA
    2. `M3StoryboardPlanner` -> `MiniMaxStoryboardPipeline` multi-shot continuity video
    3. Multi-outfit `plan_sections` + `plan_transitions` + `slice_dance_video` + `assemble_dance_video` + `compare_poses` + `review_section` + `AutoRerenderController`
    4. All 12 exported workflow JSONs & CLI commands
    5. Repository hygiene check (no non-ASCII/Vietnamese strings in CLI/docs/code, no untracked artifacts, `git diff --check` clean)

- [ ] **Step 1: Write failing E2E smoke & repository audit test in `tests/test_e2e_smoke.py`**
- [ ] **Step 2: Run test to verify failure**
  Run: `.venv/bin/pytest tests/test_e2e_smoke.py -v`
  Expected: FAIL (`README.md` incomplete / `docs/*` missing).
- [ ] **Step 3: Write `README.md`, `ACCEPTANCE.md`, and `docs/*.md` in clear, authoritative English**
- [ ] **Step 4: Run Full Sprint 6 & Whole-Repository Verification Suite**
  Run: `.venv/bin/pytest -v && node tests/dance_uploads.mjs && bash -n setup.sh scripts/*.sh && .venv/bin/python scripts/build_workflows.py && git diff --check`
  Expected: 100% PASS with zero warnings or dirty diffs.
- [ ] **Step 5: Commit, Run Task 18 Subagent Review & Trigger Final Whole-Branch Code Review**
  Run: `git add README.md ACCEPTANCE.md docs tests/test_e2e_smoke.py && git commit -m "docs: add complete English documentation, acceptance checklist, and E2E smoke suite"`

---

## Verification Plan

### Automated Tests
Every task runs its targeted `pytest` module during TDD, every Sprint runs its cumulative Sprint Gate, and completion requires all of the following commands to exit `0`:

```bash
# 1. Complete Python unit, FFmpeg media, M3 multimodal, mocked ComfyUI node, CLI, Vast script, and E2E tests
.venv/bin/pytest -v

# 2. Browser custom-node upload & anchor widget tests
node tests/dance_uploads.mjs

# 3. Shell syntax & workflow generator idempotency checks
bash -n setup.sh scripts/*.sh
.venv/bin/python scripts/build_workflows.py
git status --porcelain
git diff --check
```

### Subagent Review Gates (`superpowers:subagent-driven-development`)
- **Per-Task Review (18x):** Fresh Reviewer Subagent inspects `git diff BASE..HEAD` against the task brief and Global Constraints for **Spec Compliance** and **Code Quality** before marking any task complete in the SDD ledger.
- **Final Whole-Branch Review (1x):** Independent Senior Reviewer Subagent (`superpowers:requesting-code-review`) audits `git diff main..HEAD` across all 6 Sprints before generating the final `walkthrough.md`.

### Manual GPU Verification (On Vast.ai Instance)
After merging/deploying onto Vast.ai:
1. Run `bash setup.sh` on an RTX 5060 Ti 16 GB CUDA 13.0 instance and configure `MM3_API_BASE` + `MM3_API_KEY` (or deploy `scripts/setup_m3_cluster.sh` on an H100/H200 cluster).
2. Run `mm3 benchmark --job examples/ref2va-job.json --stage smoke` through `--stage clothing` and record visual quality observations in `ACCEPTANCE.md`.
3. Import `m3_directed_dance_ui.json` or `dance_scene_multiple_outfits_ui.json` into ComfyUI (`http://localhost:8188`) and verify visual continuity and synchronized audio on `review.mp4`.
