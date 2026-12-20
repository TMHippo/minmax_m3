# `minmax_m3` Hybrid Multimodal Video & Dance Pipeline — Design Specification

**Date:** 2026-11-28  
**Repository:** `/home/hientm/work/minmax_m3` (`feature/pipeline_model`)  
**Reference Baseline:** `/home/hientm/work/hostvideo` (`so1vanlaso1/hostvideo`)  
**Language Policy:** 100% English across CLI, code, workflow JSONs, tests, commits, and documentation.

---

## 1. Purpose & Success Criteria

Build a production-grade **Hybrid MiniMax-M3 + MiniMax-H3** media generation platform in `minmax_m3` that:
1. Preserves and upgrades **every pipeline and hardware guarantee** from `hostvideo` (`Comfy-Org/MiniMax-H3` native audio-video generation on a single 16 GB GPU such as RTX 5060 Ti on Vast.ai, `17k+5` frame alignment, 32-pixel canvas snapping, INT8 ConvRot + scoped SageAttention 2.2.0, dynamic FP16 CPU video decoding, shared model loaders across multi-section graphs, MediaPipe CPU pose screening, artifact-bound section review, and selective resume).
2. Integrates **`MiniMax-M3` / `MiniMax-M3.1-Flash`** (1M-context Multimodal MoE LLM) as an **AI Pre-Production Director, Beat/Section Planner, Storyboard Architect, and Closed-Loop Visual QA Judge**.
3. Supports **Flexible Dual-Mode Serving + Deterministic Standalone Fallback**:
   - **API Mode (Default when `MM3_API_BASE` / `MM3_API_KEY` are set):** Calls an OpenAI-compatible `/v1/chat/completions` endpoint (MiniMax official API, OpenRouter, or remote self-hosted vLLM/SGLang) so a single 16 GB Vast.ai GPU runs `MiniMax-H3` with zero extra VRAM overhead.
   - **Self-Hosted M3 Cluster Mode:** Ships turn-key Vast.ai multi-GPU cluster scripts (`setup_m3_cluster.sh`, `vast_m3.sh`, `mm3 serve-m3`) for `MiniMaxAI/MiniMax-M3-MXFP8`, `nvidia/MiniMax-M3-NVFP4`, and `MiniMaxAI/MiniMax-M3.1-Flash` using vLLM (`--block-size 128 --tool-call-parser minimax_m3 --reasoning-parser minimax_m3`) and SGLang (`--attention-backend aiter --moe-runner-backend triton`).
   - **Standalone Offline Fallback (`MM3_MODE=offline` or unconfigured API):** Automatically degrades gracefully to deterministic `PromptBuilder`, equal-duration `plan_sections`, template storyboards, and MediaPipe CPU pose screening—guaranteeing 100% offline operational parity with `hostvideo`.

---

## 2. Architectural Approaches Considered

### Approach A (Recommended): Layered Modular Package (`m3_pipeline`) with Pluggable Intelligence & Thin ComfyUI Adapters
- **Structure:** Cleanly separate (1) Pure domain/media/planning math, (2) Pluggable `M3Client` + Director/QA/Storyboard engines with deterministic fallbacks, (3) HTTP `ComfyClient` + Graph Builders + Client Pipelines, and (4) ComfyUI Server Runtime + Custom Nodes (`custom_nodes/m3_*`).
- **Pros:**
  - Every layer can be unit- and integration-tested locally in `<5s` without requiring a 50 GiB GPU checkout.
  - Zero coupling between M3 LLM availability and H3 video rendering reliability.
  - Preserves ComfyUI's native H3 model management without duplicating checkpoint RAM.
- **Cons:** Slightly more files (~22 focused modules) than a monolithic script, mitigated by strict interface contracts.

### Approach B: Monolithic ComfyUI-Only Custom Node Pack
- **Structure:** Put all M3 API calls, media slicing, storyboard loops, and auto-rerendering exclusively inside ComfyUI custom nodes.
- **Pros:** Everything lives inside ComfyUI's Python process.
- **Cons:** Hard to run headless batch jobs, remote clients cannot orchestrate multi-shot storyboards or closed-loop rerenders cleanly, and testing requires booting ComfyUI.

### Approach C: External Orchestrator Replacing ComfyUI with Raw Diffusers
- **Structure:** Bypass ComfyUI and build a custom PyTorch/Diffusers inference server for H3 + M3.
- **Pros:** Single custom HTTP API.
- **Cons:** Violates `hostvideo`'s proven Comfy-Org repackaged INT8 ConvRot + Aimdo dynamic VRAM + browser workflow ecosystem, risking severe regressions on 16 GB GPUs.

**Decision:** **Approach A** is selected for modularity, testability, 16 GB VRAM safety, and full parity across both CLI/SDK and ComfyUI browser users.

---

## 3. System Architecture & Data Flow

```mermaid
flowchart TD
    User["User (CLI `mm3` / Python SDK / ComfyUI Browser)"]

    subgraph Intelligence["MiniMax-M3 Intelligence Layer (Dual-Mode + Offline Fallback)"]
        M3Client["M3Client (OpenAI-Compatible Vision/Text + Reasoning Parser)"]
        Director["M3Director (Prompt Synthesis + Outfit Timing)"]
        Storyboard["M3StoryboardPlanner (Concept -> Multi-Shot Specs)"]
        QAJudge["M3VisualJudge (Keyframe + Pose Multimodal QA)"]
    end

    subgraph Orchestration["Client & Pipeline Orchestration (`m3_pipeline`)"]
        Ref2VA["MiniMaxH3Pipeline (Single-Clip Ref2VA + OOM Ladder)"]
        StoryPipe["MiniMaxStoryboardPipeline (Multi-Shot Continuity + Concat)"]
        DancePlan["Dance Planner & AutoRerenderController"]
        Media["CPU Media Engine (FFmpeg 24fps, 17k+5, Lanczos, Pose QA)"]
    end

    subgraph ComfyServer["Vast.ai 16GB GPU — Managed ComfyUI H3 Server"]
        Nodes["Custom Nodes: m3_lowvram, m3_native_adapters, m3_dance_fast, m3_director"]
        Runtime["MemoryManager (FP16 CPU Decode) + Scoped SageAttention 2.2.0"]
        H3Weights["Comfy-Org/MiniMax-H3 Checkpoints (INT8 ConvRot + Audio VAE)"]
    end

    subgraph M3Cluster["Optional Vast.ai Multi-GPU Cluster (`setup_m3_cluster.sh`)"]
        vLLM["vLLM (--block-size 128, minimax_m3 parsers) / SGLang"]
    end

    User --> Orchestration
    User --> Nodes
    Orchestration --> Intelligence
    Nodes --> Intelligence
    M3Client -.->|"HTTPS API or Remote RPC"| vLLM
    Orchestration -->|"HTTP /upload, /prompt, /history, /view"| ComfyServer
    Nodes --> Runtime --> H3Weights
    Orchestration --> Media
    QAJudge -->|"Bounded Rerender Signal"| DancePlan
```

---

## 4. Component Boundaries & Responsibilities

| Subsystem | Modules | Responsibility |
|---|---|---|
| **Foundation & Models** | `config.py`, `locking.py`, `models.py`, `references.py`, `media.py` | Runtime directories, env resolution, `flock` concurrency guards, SHA256-verified resumable HuggingFace downloads, `17k+5` frame math, 32px canvas snapping, deterministic `<Picture N>`/`<Video 1>`/`<Audio N>` tags, FFmpeg preprocessing & output verification. |
| **M3 Multimodal Layer** | `m3_client.py`, `m3_director.py`, `m3_qa.py`, `m3_storyboard.py` | Dual-mode multimodal LLM client (`auto`/`api`/`offline`), `<think>` stripping, JSON schema extraction, Ref2VA & Dance prompt/timing director, multimodal keyframe visual QA judge, and multi-shot storyboard planner. |
| **Client Pipelines** | `client.py`, `workflow.py`, `pipeline.py`, `storyboard_pipeline.py` | ComfyUI REST client, API graph builder & validator, single-clip Ref2VA runner with optional OOM retry ladder, and multi-shot storyboard runner with frame-continuity chaining. |
| **Dance & Quality Engine** | `dance_workflow.py`, `dance_media.py`, `dance_quality.py`, `dance_reports.py`, `dance_resume.py`, `wan_dance.py` | Multi-outfit timeline & bridge planner, exact 24fps frame slicing/concatenation, MediaPipe CPU pose torso-scaled error & jump screening, side-by-side `review.mp4` + HTML index, artifact-bound section approvals, selective dependency-aware resume, closed-loop M3 auto-rerender controller, and isolated Wan2.2-Animate comparison. |
| **ComfyUI Server & Nodes** | `attention.py`, `server_runtime.py`, `preflight.py`, `server.py`, `server_nodes.py`, `dance_nodes.py`, `dance_fast_nodes.py`, `m3_nodes.py`, `custom_nodes/*` | Scoped SageAttention 2.2.0 enforcement, 250ms RAM/VRAM telemetry, FP16 CPU VAE decode, shared-model-loader graph expansion, fast-join dance variants, browser M3 Director/QA nodes, and JS upload widgets. |
| **CLI & Vast Ops** | `cli.py`, `setup.sh`, `scripts/*` | Unified `mm3` CLI, 1x 16GB Vast ComfyUI installer/daemon (`setup_vast.sh`, `vast.sh`), multi-GPU Vast M3 vLLM/SGLang installer/daemon (`setup_m3_cluster.sh`, `vast_m3.sh`), and workflow exporter (`build_workflows.py`). |

---

## 5. Error Handling & Safety Invariants

1. **Tag Integrity Guard:** Even when `M3Director` writes an enhanced prompt, `PromptBuilder` validates that every `<Picture N>`, `<Video 1>`, and `<Audio N>` tag in the generated prompt matches a connected reference input; if M3 hallucinates an unconnected tag, `M3Director` catches it and falls back cleanly to the deterministic prompt.
2. **Non-Destructive Timeouts & Locks:** Client timeouts report the `prompt_id` without killing an active ComfyUI job. Non-blocking `flock` locks (`setup.lock`, `server.lock`, `generation.lock`, `.download.lock`) prevent overlapping mutations.
3. **Bounded Loops Everywhere:** OOM retries (`max 5` steps down to `0.4 MP` only when `oom_fallback=True`) and M3 Visual QA auto-rerenders (`max_rerenders`, default `2`, with archived section attempts under `section-N/attempts/`) never loop infinitely.
4. **Shared Model Loaders:** Multi-section dance expansion links every section and anchor pass to a single shared quartet of `H3UNETLoader`, `H3CLIPLoader`, and two `H3VAELoader` nodes (plus one `H3LoraLoader` when Turbo is enabled), preventing multi-section checkpoint RAM accumulation when ComfyUI runs with `--cache-none`.

---

## 6. Verification & Testing Strategy

- **Unit & Media Integration Tests (`pytest`):** Exercise every math rule, reference mapping, FFmpeg video/audio slice & concat (backed by `static-ffmpeg` automatically when system `ffmpeg` is absent), SHA256 model resume, M3 multimodal JSON parsing & offline fallbacks, ComfyUI graph schemas, pose error/jump detection, selective rerender invalidation, and closed-loop auto-rerender state machines.
- **Mocked ComfyUI Node & Browser Widget Tests (`pytest` + `node`):** Verify custom node registration, shared-loader graph expansion, executor failure propagation, and DOM/API upload controls (`node tests/dance_uploads.mjs`).
- **Hermetic Vast Script Tests (`pytest`):** Execute the real Bash scripts (`setup.sh`, `scripts/vast.sh`, `scripts/setup_m3_cluster.sh`, `scripts/vast_m3.sh`) against local mock `nvidia-smi`, `nvcc`, `tmux`, `flock`, `vllm`, and HTTP health endpoints.
- **Per-Task & Final Subagent Code Reviews:** Every task in the implementation plan undergoes an independent Subagent Spec Compliance + Code Quality review before advancing, followed by a whole-branch review at completion.
