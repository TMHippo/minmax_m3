"""Runtime configuration, directory layout, and asset manifests for m3_pipeline."""

from __future__ import annotations

import dataclasses
import json
import os
import uuid
from pathlib import Path
from typing import Any

ASSETS: Path = Path(__file__).resolve().parent / "assets"
COMFY_REVISION: str = "e9027f2b30f37bb3052714eb08fcf479542f4fc0"
TEMPLATE_REVISION: str = "0e5c5efb32ba6f3365d6da07da64aaf668157042"
H3_MODEL_REPO: str = "Comfy-Org/MiniMax-H3"
H3_MODEL_REVISION: str = "e5eb578a89295337b8ff433a035929ce0279e0b6"
H3_PROFILES = ("primary", "fp8", "int8-encoder", "fp8-int8-encoder")
DEFAULT_H3_PROFILE = "int8-encoder"

DEFAULT_M3_MODEL: str = "MiniMaxAI/MiniMax-M3.1-Flash"

_PROFILE_DIFFUSION = {
    "primary": "diffusion",
    "fp8": "diffusion_fp8",
    "int8-encoder": "diffusion",
    "fp8-int8-encoder": "diffusion_fp8",
}
_PROFILE_ENCODER = {
    "primary": "encoder",
    "fp8": "encoder",
    "int8-encoder": "encoder_int8",
    "fp8-int8-encoder": "encoder_int8",
}


def _load_manifest() -> dict[str, Any]:
    manifest = json.loads((ASSETS / "models.json").read_text(encoding="utf-8"))
    return manifest


def model_files(profile: str = DEFAULT_H3_PROFILE) -> dict[str, dict[str, Any]]:
    """Return the five H3 checkpoint entries selected for ``profile``."""
    if profile not in _PROFILE_DIFFUSION:
        raise ValueError(f"Unknown H3 profile {profile!r}; expected one of {H3_PROFILES}")
    manifest = _load_manifest()
    files = manifest["files"]
    selected = {
        "diffusion": files[_PROFILE_DIFFUSION[profile]],
        "encoder": files[_PROFILE_ENCODER[profile]],
        "video_vae": files["video_vae"],
        "audio_vae": files["audio_vae"],
        "lora": files["lora"],
    }
    return {key: dict(value) for key, value in selected.items()}


def m3_cluster_spec(profile: str = "m3.1-flash-nvfp4") -> dict[str, Any]:
    """Return serving parameters for one self-hosted MiniMax-M3 cluster profile."""
    manifest = _load_manifest()
    clusters = manifest["m3_clusters"]
    if profile not in clusters:
        raise ValueError(f"Unknown M3 cluster profile {profile!r}; expected one of {sorted(clusters)}")
    return dict(clusters[profile])


M3_CLUSTER_PROFILES: dict[str, dict[str, Any]] = _load_manifest()["m3_clusters"]


@dataclasses.dataclass
class M3Config:
    """Connection settings for the dual-mode MiniMax-M3 intelligence layer."""

    mode: str = "auto"
    api_base: str | None = None
    api_key: str | None = None
    model: str = DEFAULT_M3_MODEL
    thinking: str = "adaptive"
    timeout: float = 120.0

    @classmethod
    def from_env(cls) -> "M3Config":
        mode = os.environ.get("MM3_MODE", "auto").strip().lower()
        timeout_raw = os.environ.get("MM3_TIMEOUT")
        return cls(
            mode=mode,
            api_base=os.environ.get("MM3_API_BASE") or None,
            api_key=os.environ.get("MM3_API_KEY") or None,
            model=os.environ.get("MM3_MODEL") or DEFAULT_M3_MODEL,
            thinking=os.environ.get("MM3_THINKING", "adaptive"),
            timeout=float(timeout_raw) if timeout_raw else 120.0,
        )

    @property
    def effective_mode(self) -> str:
        if self.mode == "offline":
            return "offline"
        if self.mode == "api":
            if not self.api_base:
                raise ValueError("MM3_MODE=api requires MM3_API_BASE to be set")
            return "api"
        if self.mode == "auto":
            return "api" if self.api_base else "offline"
        raise ValueError(f"Unknown MM3_MODE {self.mode!r}; expected auto, api, or offline")


@dataclasses.dataclass
class RuntimePaths:
    """Standard directory layout under one runtime root."""

    root: Path
    comfy: Path | None = None
    models: Path | None = None
    input: Path | None = None
    output: Path | None = None

    def __post_init__(self) -> None:
        self.root = Path(self.root)
        if self.comfy is None:
            # Matches the layout setup_vast.sh creates: $MM3_ROOT/ComfyUI.
            self.comfy = self.root / "ComfyUI"
        if self.models is None:
            self.models = self.root / "models"
        if self.input is None:
            self.input = self.root / "input"
        if self.output is None:
            self.output = self.root / "output"

    @classmethod
    def default(cls) -> "RuntimePaths":
        root = os.environ.get("MM3_ROOT") or os.environ.get("H3_ROOT") or "/data/minimax-m3"
        return cls(Path(root).expanduser())

    def create(self) -> "RuntimePaths":
        for path in (self.root, self.comfy, self.models, self.input, self.output):
            path.mkdir(parents=True, exist_ok=True)
        return self


def write_json(path: str | Path, value: Any) -> Path:
    """Write ``value`` as pretty JSON atomically and return the target path."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(target)
    return target
