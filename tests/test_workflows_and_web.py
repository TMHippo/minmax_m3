import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
WORKFLOWS = REPO / "m3_pipeline" / "assets" / "workflows"
EXPECTED_FILES = {
    "ref2va_api.json",
    "ref2va_16gb_ui.json",
    "ref2va_quality_5s_098mp.json",
    "dance_general_ui.json",
    "dance_scene_single_outfit_ui.json",
    "dance_scene_multiple_outfits_ui.json",
    "dance_photo_ui.json",
    "dance_photo_fast_joins_ui.json",
    "dance_scene_single_outfit_fast_joins_ui.json",
    "dance_scene_multiple_outfits_fast_joins_ui.json",
    "m3_directed_dance_ui.json",
    "m3_storyboard_ui.json",
}


def _hashes():
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(WORKFLOWS.glob("*.json"))}


def test_build_workflows_deterministic_and_complete():
    before = _hashes()
    assert EXPECTED_FILES <= set(before), f"missing workflows: {EXPECTED_FILES - set(before)}"
    subprocess.run(
        [sys.executable, str(REPO / "scripts" / "build_workflows.py")],
        check=True, capture_output=True, text=True, cwd=REPO,
    )
    assert _hashes() == before, "build_workflows.py rewrote committed workflow files"


def test_official_template_matches_provenance():
    from m3_pipeline.config import ASSETS

    digest = hashlib.sha256((WORKFLOWS / "official_ref2va.json").read_bytes()).hexdigest()
    provenance = json.loads((ASSETS / "provenance.json").read_text())
    assert digest == provenance["template_sha256"]


def _ui_graph(name):
    return json.loads((WORKFLOWS / name).read_text())


def _check_ui_graph(graph):
    by_id = {node["id"]: node for node in graph["nodes"]}
    for link in graph.get("links", []):
        assert len(link) == 6, f"malformed link: {link}"
        link_id, origin, origin_slot, target, target_slot, typ = link
        assert origin in by_id and target in by_id, f"dangling link {link_id}"
        outputs = by_id[origin].get("outputs") or []
        inputs = by_id[target].get("inputs") or []
        assert origin_slot < len(outputs), f"bad output slot in link {link_id}"
        assert target_slot < len(inputs), f"bad input slot in link {link_id}"
        assert inputs[target_slot].get("link") == link_id
        assert outputs[origin_slot].get("type") == typ, f"slot type mismatch on link {link_id}"
    # Acyclicity via Kahn's algorithm over widget/output links.
    edges = {node_id: [] for node_id in by_id}
    indegree = {node_id: 0 for node_id in by_id}
    for _, origin, _, target, _, _ in graph.get("links", []):
        if origin != target:
            edges[origin].append(target)
            indegree[target] += 1
    queue = [node_id for node_id, degree in indegree.items() if degree == 0]
    visited = 0
    while queue:
        current = queue.pop()
        visited += 1
        for neighbor in edges[current]:
            indegree[neighbor] -= 1
            if indegree[neighbor] == 0:
                queue.append(neighbor)
    assert visited == len(by_id), "workflow graph contains a cycle"


@pytest.mark.parametrize("name", ["ref2va_16gb_ui.json", "m3_directed_dance_ui.json", "m3_storyboard_ui.json"])
def test_m3_and_ref2va_ui_graphs_are_valid(name):
    _check_ui_graph(_ui_graph(name))


def test_m3_directed_dance_wires_director_into_dance_node():
    graph = _ui_graph("m3_directed_dance_ui.json")
    by_id = {node["id"]: node for node in graph["nodes"]}
    kinds = {node["type"] for node in graph["nodes"]}
    assert {"M3DirectorPromptNode", "H3DanceWorkflow"} <= kinds
    links = [link for link in graph["links"] if by_id[link[1]]["type"] == "M3DirectorPromptNode"]
    assert links and by_id[links[0][3]]["type"] == "H3DanceWorkflow"
    assert links[0][5] == "STRING"


def test_fast_join_variants_use_boundary_anchors():
    for name, kind in (
        ("dance_photo_fast_joins_ui.json", "H3PhotoDanceFast"),
        ("dance_scene_single_outfit_fast_joins_ui.json", "H3SceneDanceSingleOutfitFast"),
        ("dance_scene_multiple_outfits_fast_joins_ui.json", "H3SceneDanceMultipleOutfitsFast"),
    ):
        graph = _ui_graph(name)
        node = graph["nodes"][0]
        assert node["type"] == kind
        assert "boundary" in node["widgets_values"]


def test_node_upload_widget_suite_passes():
    result = subprocess.run(["node", str(REPO / "tests" / "dance_uploads.mjs")], capture_output=True, text=True, cwd=REPO)
    assert result.returncode == 0, result.stdout + result.stderr
