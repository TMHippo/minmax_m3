"""Server launchers: managed ComfyUI H3 server and self-hosted M3 vLLM/SGLang."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from m3_pipeline.config import COMFY_REVISION, DEFAULT_H3_PROFILE, RuntimePaths, m3_cluster_spec

command = None  # alias set below to comfy_command


def comfy_command(paths, port=8188):
    return [sys.executable, str(paths.comfy / "main.py"), "--listen", "127.0.0.1", "--port", str(port),
            "--models-directory", str(paths.models), "--input-directory", str(paths.input),
            "--output-directory", str(paths.output), "--temp-directory", str(paths.root / "temp"),
            "--user-directory", str(paths.root / "user"), "--enable-dynamic-vram", "--fp16-intermediates",
            "--reserve-vram", "1", "--use-sage-attention", "--cache-none", "--preview-method", "none"]


command = comfy_command


def serve(root, port=8188, print_command=False, profile=DEFAULT_H3_PROFILE):
    paths = RuntimePaths(Path(root).expanduser().resolve())
    cmd = comfy_command(paths, port)
    if print_command:
        import shlex
        return shlex.join(cmd)
    if not paths.comfy.is_dir():
        raise RuntimeError("ComfyUI is not installed; run setup.sh first")
    actual = subprocess.run(["git", "rev-parse", "HEAD"], cwd=paths.comfy, capture_output=True, text=True, check=True).stdout.strip()
    if actual != COMFY_REVISION:
        raise RuntimeError("ComfyUI revision differs from the validated node contract; rerun setup or explicitly validate the update")
    paths.create()
    from m3_pipeline.preflight import preflight
    from m3_pipeline.config import write_json
    report = preflight(paths.root, profile=profile, kernels=True)
    write_json(paths.root / "locks" / "preflight.json", report)
    if not report["passed"]:
        raise RuntimeError("Server preflight failed: " + "; ".join(report["errors"]))
    os.execv(sys.executable, cmd)


def m3_vllm_command(profile="m3.1-flash-nvfp4", port=8000, tp_size=None, model_dir=None) -> list[str]:
    spec = m3_cluster_spec(profile)
    tp = tp_size or spec["default_tp"]
    return [
        "vllm", "serve", model_dir or spec["repo_id"],
        "--port", str(port),
        "--tensor-parallel-size", str(tp),
        "--block-size", str(spec["block_size"]),
        "--tool-call-parser", spec["tool_call_parser"],
        "--reasoning-parser", spec["reasoning_parser"],
        "--trust-remote-code",
    ]


def m3_sglang_command(profile="m3.1-flash-nvfp4", port=8000, tp_size=None, model_dir=None) -> list[str]:
    spec = m3_cluster_spec(profile)
    tp = tp_size or spec["default_tp"]
    return [
        sys.executable, "-m", "sglang.launch_server",
        "--model-path", model_dir or spec["repo_id"],
        "--port", str(port),
        "--tp-size", str(tp),
        "--watchdog-timeout", "3600",
        "--skip-server-warmup",
        "--trust-remote-code",
    ]


def serve_m3(engine="vllm", profile="m3.1-flash-nvfp4", port=8000, tp_size=None, model_dir=None, print_command=False):
    if engine == "vllm":
        cmd = m3_vllm_command(profile, port, tp_size, model_dir)
    elif engine == "sglang":
        cmd = m3_sglang_command(profile, port, tp_size, model_dir)
    else:
        raise ValueError("engine must be 'vllm' or 'sglang'")
    if print_command:
        import shlex
        return shlex.join(cmd)
    os.execvp(cmd[0], cmd)
