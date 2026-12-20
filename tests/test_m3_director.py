from unittest.mock import MagicMock
from m3_pipeline.config import M3Config
from m3_pipeline.m3_client import M3Client
from m3_pipeline.m3_director import M3Director
from m3_pipeline.references import Reference


def test_director_offline_fallback_builds_deterministic_prompt_and_equal_durations(tmp_path):
    director = M3Director(M3Client(M3Config(mode="offline")))
    refs = [
        Reference("<Picture 1>", "character identity and appearance", "/tmp/c.png"),
        Reference("<Picture 2>", "clothing and garment details", "/tmp/o.png"),
        Reference("<Video 1>", "choreography, body movement, facial expressions, head movement, timing and camera movement", "/tmp/d.mp4"),
    ]
    plan = director.direct_ref2va("Energetic K-pop dance in neon studio.", refs)
    assert plan.source == "deterministic_fallback"
    assert "<Picture 1>" in plan.effective_prompt and "<Video 1>" in plan.effective_prompt

    outfits = []
    for name in ("a", "b", "c"):
        outfit = tmp_path / f"{name}.png"
        outfit.write_bytes(b"x")
        outfits.append(str(outfit))
    dance_plan = director.direct_dance("Smooth dance", total_duration=12.0, outfit_images=outfits)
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
