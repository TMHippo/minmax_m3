from unittest.mock import patch
import pytest

from m3_pipeline.client import ComfyClient, ComfyExecutionError
from m3_pipeline.workflow import add_frame_guides, build_workflow, validate_graph


def test_workflow_graph_wiring_turbo_guard_and_frame_guides():
    g = validate_graph(build_workflow(
        prompt="studio dance", images=["job/c.png", "job/o.png"], video="job/d.mp4",
        audio="job/a.wav", include_video_audio=True, width=1344, height=768,
        length=124, seed=42, job_id="job-1",
    ))
    assert g["136"]["inputs"]["ref_images.ref_image_0"] == ["300", 0]
    assert g["136"]["inputs"]["ref_video_audios.ref_video_audio_0"] == ["310", 1]
    assert g["121"]["inputs"]["video_ready"] == ["122", 0]
    assert "145" not in g

    g_turbo = validate_graph(build_workflow(
        prompt="fast", images=[], video=None, audio=None, include_video_audio=False,
        width=864, height=480, length=73, seed=7, job_id="job-t", turbo=True, steps=4,
    ))
    assert g_turbo["126"]["inputs"]["model"] == ["145", 0]
    with pytest.raises(ValueError, match="four steps"):
        build_workflow(prompt="bad", images=[], video=None, audio=None, include_video_audio=False,
                       width=864, height=480, length=73, seed=7, job_id="job-b", turbo=True, steps=25)

    add_frame_guides(g, [(0, "start.png"), (123, "end.png")])
    validate_graph(g)
    assert g["126"]["inputs"]["conditioning"] == ["503", 0]


def test_comfy_client_oom_classification_and_non_destructive_timeout():
    client = ComfyClient("http://127.0.0.1:8188")
    err = ComfyExecutionError({"exception_type": "torch.OutOfMemoryError", "exception_message": "CUDA out of memory"})
    assert err.is_oom is True
    assert ComfyExecutionError({"exception_type": "ValueError", "exception_message": "bad input"}).is_oom is False

    resp = type("R", (), {"json": lambda self: {"prompt_id": "pid-99"}})()
    with patch.object(client, "request", return_value=resp) as req, patch("m3_pipeline.client.time.monotonic", side_effect=[0, 5]):
        with pytest.raises(TimeoutError, match="pid-99"):
            client.execute({}, timeout=1)
        assert req.call_count == 1
