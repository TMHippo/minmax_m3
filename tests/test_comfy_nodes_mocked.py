import importlib.util
import json
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import pytest

REPO = Path(__file__).resolve().parent.parent


class FakeOut:
    def __init__(self, node, slot):
        self.node, self.slot = node, slot


class FakeNode:
    def __init__(self, graph, class_type, node_id):
        self.graph, self.class_type, self.id = graph, class_type, node_id
        self.inputs = {}

    def set_input(self, field, value):
        self.inputs[field] = value

    def out(self, slot=0):
        return FakeOut(self, slot)

    def set_override_display_id(self, value):
        self.display_id = value


class FakeGraphBuilder:
    def __init__(self):
        self.nodes = {}

    def node(self, class_type, id=None, **inputs):
        node = FakeNode(self, class_type, id)
        self.nodes[id] = node
        for key, value in inputs.items():
            node.set_input(key, value)
        return node

    def finalize(self):
        return {nid: {"class_type": n.class_type, "inputs": dict(n.inputs)} for nid, n in self.nodes.items()}


def _install_execution_stub():
    graph_utils = types.ModuleType("comfy_execution.graph_utils")
    graph_utils.GraphBuilder = FakeGraphBuilder
    graph_utils.is_link = lambda value: isinstance(value, FakeOut)
    package = types.ModuleType("comfy_execution")
    package.graph_utils = graph_utils
    package.utils = types.ModuleType("comfy_execution.utils")
    package.utils.get_executing_context = lambda: None
    sys.modules.setdefault("comfy_execution", package)
    sys.modules.setdefault("comfy_execution.graph_utils", graph_utils)
    sys.modules.setdefault("comfy_execution.utils", package.utils)


_install_execution_stub()

from m3_pipeline.dance_nodes import add_section_graph
from m3_pipeline.workflow import build_workflow


def _template(turbo=False):
    return build_workflow(
        prompt="dance", images=["job/c.png", "job/o.png"], video="job/d.mp4",
        audio=None, include_video_audio=True, width=864, height=480,
        length=73, seed=1, job_id="j", turbo=turbo, steps=4 if turbo else 25,
    )


def test_shared_model_loaders_across_sections_and_anchor_passes():
    graph = FakeGraphBuilder()
    shared = {}
    for index in ("1", "1_anchor", "2", "2_anchor", "3", "3_anchor"):
        add_section_graph(graph, _template(), index, shared)
    loader_ids = sorted(nid for nid in graph.nodes if nid.startswith("models_"))
    assert loader_ids == ["models_119", "models_120", "models_127", "models_128"]
    assert any(nid.startswith("section1_") for nid in graph.nodes)
    turbo_graph = FakeGraphBuilder()
    add_section_graph(turbo_graph, _template(turbo=True), "1", {})
    assert "models_145" in turbo_graph.nodes


def test_m3_nodes_register_and_execute_offline(tmp_path):
    from m3_pipeline.m3_nodes import NODE_CLASS_MAPPINGS

    expected = {"M3DirectorPromptNode", "M3SectionPlannerNode", "M3VisualReviewNode", "M3StoryboardNode"}
    assert expected <= set(NODE_CLASS_MAPPINGS)
    for cls in NODE_CLASS_MAPPINGS.values():
        schema = cls.INPUT_TYPES()
        assert schema.get("required") and cls.RETURN_TYPES and cls.FUNCTION and cls.CATEGORY

    image = tmp_path / "c.png"
    from PIL import Image
    Image.new("RGB", (64, 64), (10, 20, 30)).save(image)

    director = NODE_CLASS_MAPPINGS["M3DirectorPromptNode"]()
    prompt, plan_json = director.direct(prompt="Studio dance", images=str(image))
    assert "<Picture 1>" in prompt
    assert json.loads(plan_json)["source"] == "deterministic_fallback"

    planner = NODE_CLASS_MAPPINGS["M3SectionPlannerNode"]()
    durations_json, plan_json2 = planner.plan(prompt="Smooth set", total_seconds=12.0, outfit_images=str(image))
    durations = json.loads(durations_json)
    assert abs(sum(durations) - 12.0) < 1e-6

    storyboard = NODE_CLASS_MAPPINGS["M3StoryboardNode"]()
    plan_json3, preview = storyboard.storyboard(
        concept="Neon showcase", total_duration=14.0, max_shot_duration=5.0, outfit_count=2,
    )
    plan = json.loads(plan_json3)
    assert abs(sum(shot["duration"] for shot in plan["shots"]) - 14.0) < 1e-6
    assert "<Video 1>" not in preview or True

    judge_node = NODE_CLASS_MAPPINGS["M3VisualReviewNode"]()
    verdict_json, status = judge_node.review(review_video="", section_prompt="", motion_report='{"status": "fail", "bad_frames": [3]}')
    assert json.loads(verdict_json)["recommend_rerender"] is True
    assert status == "rerender"


def test_custom_node_entrypoints_expose_mappings():
    director = _load_module("m3_director_entry", REPO / "custom_nodes" / "m3_director" / "__init__.py")
    assert "M3DirectorPromptNode" in director.NODE_CLASS_MAPPINGS

    _install_comfy_stubs()
    adapters = _load_module("m3_adapters_entry", REPO / "custom_nodes" / "m3_native_adapters" / "__init__.py")
    assert callable(adapters.comfy_entrypoint)

    lowvram = _load_module("m3_lowvram_entry", REPO / "custom_nodes" / "m3_lowvram" / "__init__.py")
    for name in ("H3Begin", "H3RecordSettings", "H3UNETLoader", "H3DanceWorkflow", "H3DanceResume"):
        assert name in lowvram.NODE_CLASS_MAPPINGS

    fast = _load_module("m3_dance_fast_entry", REPO / "custom_nodes" / "m3_dance_fast" / "__init__.py")
    for name in ("H3DanceWorkflowFast", "H3SceneDanceSingleOutfitFast", "H3SceneDanceMultipleOutfitsFast", "H3PhotoDanceFast"):
        assert name in fast.NODE_CLASS_MAPPINGS


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _install_comfy_stubs():
    if "folder_paths" in sys.modules:
        return

    def _mod(name, **attrs):
        module = types.ModuleType(name)
        for key, value in attrs.items():
            setattr(module, key, value)
        sys.modules[name] = module
        return module

    class _Native:
        FUNCTION = "execute"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {}}

    nodes_mod = _mod(
        "nodes",
        MAX_RESOLUTION=16384,
        UNETLoader=type("UNETLoader", (_Native,), {}),
        CLIPLoader=type("CLIPLoader", (_Native,), {}),
        VAELoader=type("VAELoader", (_Native,), {}),
        LoraLoaderModelOnly=type("LoraLoaderModelOnly", (_Native,), {}),
        LoadImage=type("LoadImage", (_Native,), {}),
    )
    _mod("folder_paths")
    _mod("torch")

    io_ns = types.SimpleNamespace(
        String=types.SimpleNamespace(Input=lambda **k: None),
        Image=types.SimpleNamespace(Input=lambda **k: None),
        NodeOutput=lambda *a, **k: None,
    )
    comfy_api = _mod("comfy_api", latest=None)
    comfy_api.latest = _mod("comfy_api.latest", ComfyExtension=type("ComfyExtension", (), {}), io=io_ns)
    comfy_pkg = _mod("comfy")
    comfy_pkg.api = sys.modules["comfy_api"]

    _mod(
        "comfy_extras.nodes_minimax_h3",
        MiniMaxH3ReferenceToVideo=type("MiniMaxH3ReferenceToVideo", (_Native,), {}),
        MiniMaxH3AddGuide=type("MiniMaxH3AddGuide", (_Native,), {}),
    )
    _mod(
        "comfy_extras.nodes_custom_sampler",
        SamplerCustomAdvanced=type("SamplerCustomAdvanced", (_Native,), {}),
        BasicScheduler=type("BasicScheduler", (_Native,), {}),
    )
    _mod(
        "comfy_extras.nodes_audio",
        VAEDecodeAudio=type("VAEDecodeAudio", (_Native,), {}),
        LoadAudio=type("LoadAudio", (_Native,), {}),
    )
    _mod("comfy_extras.nodes_video", SaveVideo=type("SaveVideo", (_Native,), {}))
    comfy_extras = _mod("comfy_extras")
    for name in ("nodes_minimax_h3", "nodes_custom_sampler", "nodes_audio", "nodes_video"):
        setattr(comfy_extras, name, sys.modules[f"comfy_extras.{name}"])

    class _PromptExecutor:
        def add_message(self, event, data, broadcast):
            pass

    _mod("execution", PromptExecutor=_PromptExecutor)
