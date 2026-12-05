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
