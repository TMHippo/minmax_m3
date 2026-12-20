"""SHA256-verified, resumable HuggingFace model downloads for the H3 stack."""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path
from typing import Any, Callable

from m3_pipeline.config import (
    DEFAULT_H3_PROFILE,
    H3_MODEL_REPO,
    H3_MODEL_REVISION,
    model_files,
)

DOWNLOAD_HEADROOM_BYTES = 4 * 1024**3

Fetch = Callable[..., str]


def digest(path: str | Path) -> str:
    """Return the SHA256 hex digest of a file, streaming in 1 MiB chunks."""
    sha = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


class ModelManager:
    """Verify and download the Comfy-Org/MiniMax-H3 checkpoints for one profile."""

    def __init__(self, root: str | Path, profile: str = DEFAULT_H3_PROFILE):
        self.root = Path(root)
        self.profile = profile
        self.repo_id = H3_MODEL_REPO
        self.revision = H3_MODEL_REVISION
        self.files: dict[str, dict[str, Any]] = model_files(profile)

    def _target(self, spec: dict[str, Any]) -> Path:
        return self.root / spec["path"]

    def verify(self, hashes: bool = False) -> list[dict[str, Any]]:
        """Report existence, size, and (optionally) SHA256 validity for every file."""
        results: list[dict[str, Any]] = []
        for key, spec in self.files.items():
            target = self._target(spec)
            exists = target.is_file()
            entry: dict[str, Any] = {
                "key": key,
                "path": str(target),
                "exists": exists,
                "expected_size": spec.get("size"),
                "size": None,
                "expected_sha256": spec.get("sha256"),
                "valid": False,
            }
            if exists:
                try:
                    entry["size"] = target.stat().st_size
                except OSError:
                    exists = False
                    entry["exists"] = False
            if entry["exists"]:
                size_ok = spec.get("size") is None or entry["size"] == spec["size"]
                hash_ok = True
                if hashes and spec.get("sha256"):
                    hash_ok = digest(target) == spec["sha256"]
                entry["valid"] = bool(size_ok and hash_ok)
            results.append(entry)
        return results

    def _default_fetch(self, **kwargs: Any) -> str:
        from huggingface_hub import hf_hub_download

        return hf_hub_download(
            repo_id=self.repo_id,
            revision=self.revision,
            filename=kwargs["filename"],
            local_dir=kwargs["local_dir"],
        )

    def download(
        self,
        fetch: Fetch | None = None,
        verify_existing: bool = False,
    ) -> list[dict[str, Any]]:
        """Download every missing file (resumably), verifying each SHA256 afterwards."""
        fetch = fetch or self._default_fetch
        report = self.verify(hashes=verify_existing)
        by_key = {entry["key"]: entry for entry in report}
        missing: list[tuple[str, dict[str, Any]]] = []
        for key, spec in self.files.items():
            entry = by_key[key]
            if verify_existing and entry["exists"] and entry["valid"]:
                continue
            missing.append((key, spec))
        required = sum(spec.get("size") or 0 for _, spec in missing)
        if required:
            self.root.mkdir(parents=True, exist_ok=True)
            free = shutil.disk_usage(self.root).free
            if free < required + DOWNLOAD_HEADROOM_BYTES:
                raise RuntimeError(
                    f"Insufficient free disk space at {self.root}: "
                    f"{free} bytes free, {required + DOWNLOAD_HEADROOM_BYTES} bytes required"
                )
        for key, spec in missing:
            target = self._target(spec)
            fetch(filename=spec["path"], local_dir=str(self.root))
            sha = digest(target) if target.is_file() else None
            if spec.get("sha256") and sha != spec["sha256"]:
                raise RuntimeError(
                    f"Downloaded file failed SHA256 verification: {target} "
                    f"(expected {spec['sha256']}, got {sha})"
                )
        return self.verify(hashes=True)
