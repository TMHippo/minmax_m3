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
