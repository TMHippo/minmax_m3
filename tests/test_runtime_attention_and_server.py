import sys
import types
import pytest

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


class _Monitor:
    def __init__(self):
        self.data = {}


@pytest.fixture()
def comfy_stubs(monkeypatch):
    torch_stub = types.ModuleType("torch")
    torch_stub.float16 = "fp16"
    torch_stub.bfloat16 = "bf16"

    attn = types.ModuleType("comfy.ldm.modules.attention")
    attn.attention_pytorch = lambda q, k, v, *a, **kw: "pt"
    attn.SAGE_ATTENTION_IS_AVAILABLE = True
    attn.AttentionTensorContainer = type("AttentionTensorContainer", (), {})
    attn.sageattn = lambda *a, **k: "sage"

    model = types.ModuleType("comfy.ldm.minimax.model")
    model.optimized_attention = lambda *a, **k: "orig_diffusion"
    vae = types.ModuleType("comfy.ldm.minimax.vae")
    vae.optimized_attention = lambda *a, **k: "orig_video_vae"
    vae.COMFY_KITCHEN_INT8_ATTENTION_IS_AVAILABLE = True

    llama = types.ModuleType("comfy.text_encoders.llama")
    llama.optimized_attention_for_device = lambda *a, **k: "orig_text"
    qwen = types.ModuleType("comfy.text_encoders.qwen_vl")
    qwen.optimized_attention_for_device = lambda *a, **k: "orig_text"

    ops = types.ModuleType("comfy.ops")
    ops.scaled_dot_product_attention = lambda *a, **k: "orig_sdpa"

    kitchen = types.ModuleType("comfy_kitchen")
    kitchen.flash_attention_decode_is_available = lambda *a, **k: True

    comfy_pkg = types.ModuleType("comfy")
    ldm_pkg = types.ModuleType("comfy.ldm")
    modules_pkg = types.ModuleType("comfy.ldm.modules")
    minimax_pkg = types.ModuleType("comfy.ldm.minimax")
    encoders_pkg = types.ModuleType("comfy.text_encoders")
    comfy_pkg.ldm = ldm_pkg
    ldm_pkg.modules = modules_pkg
    ldm_pkg.minimax = minimax_pkg
    comfy_pkg.ops = ops
    comfy_pkg.text_encoders = encoders_pkg
    encoders_pkg.llama = llama
    encoders_pkg.qwen_vl = qwen
    minimax_pkg.model = model
    minimax_pkg.vae = vae

    for name, module in [
        ("torch", torch_stub),
        ("comfy", comfy_pkg),
        ("comfy.ldm", ldm_pkg),
        ("comfy.ldm.modules", modules_pkg),
        ("comfy.ldm.modules.attention", attn),
        ("comfy.ldm.minimax", minimax_pkg),
        ("comfy.ldm.minimax.model", model),
        ("comfy.ldm.minimax.vae", vae),
        ("comfy.text_encoders", encoders_pkg),
        ("comfy.text_encoders.llama", llama),
        ("comfy.text_encoders.qwen_vl", qwen),
        ("comfy.ops", ops),
        ("comfy_kitchen", kitchen),
    ]:
        monkeypatch.setitem(sys.modules, name, module)
    return types.SimpleNamespace(torch=torch_stub, attn=attn, model=model, vae=vae,
                                 llama=llama, qwen=qwen, ops=ops, kitchen=kitchen)


def test_attention_policy_scopes_backends_and_restores_on_exception(comfy_stubs):
    from m3_pipeline.attention import attention_policy

    vae, attn, ops, kitchen = comfy_stubs.vae, comfy_stubs.attn, comfy_stubs.ops, comfy_stubs.kitchen
    monitor = _Monitor()
    cpu_tensor = types.SimpleNamespace(device=types.SimpleNamespace(type="cpu"), dtype="f32")

    with pytest.raises(RuntimeError, match="boom"):
        with attention_policy(monitor, "video_vae_decode"):
            assert vae.COMFY_KITCHEN_INT8_ATTENTION_IS_AVAILABLE is False
            vae.optimized_attention(cpu_tensor, cpu_tensor, cpu_tensor)
            raise RuntimeError("boom")
    assert vae.COMFY_KITCHEN_INT8_ATTENTION_IS_AVAILABLE is True
    assert attn.attention_pytorch(cpu_tensor, cpu_tensor, cpu_tensor) == "pt"

    with attention_policy(monitor, "video_vae_decode"):
        vae.optimized_attention(cpu_tensor, cpu_tensor, cpu_tensor)
        text_fn = comfy_stubs.llama.optimized_attention_for_device("any")
        assert callable(text_fn)
        text_fn(cpu_tensor, cpu_tensor, cpu_tensor)
        assert comfy_stubs.qwen.optimized_attention_for_device("any")(cpu_tensor, cpu_tensor, cpu_tensor) is not None
    assert vae.COMFY_KITCHEN_INT8_ATTENTION_IS_AVAILABLE is True
    calls = monitor.data["attention"]["effective_calls"]
    assert calls["video_vae"]["pytorch"] == 2
    assert calls["text_encoder"]["pytorch"] == 2

    with attention_policy(monitor, "audio_vae_decode"):
        assert ops.scaled_dot_product_attention() == "orig_sdpa"
    assert calls["audio_vae"]["pytorch"] == 1
    assert kitchen.flash_attention_decode_is_available() is True
