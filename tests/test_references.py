import pytest
from m3_pipeline.references import (
    FPS, MAX_FRAMES, MAX_PIXELS, PromptBuilder, ReferenceManager,
    canvas, frame_count, reference_canvas,
)


def test_frame_count_follows_17k_plus_5_rule():
    assert frame_count(3.0) == 73
    assert frame_count(5.0) == 124
    assert frame_count(15.0) == 362
    for ms in range(200, 15001, 29):
        fc = frame_count(ms / 1000.0)
        assert fc % 17 == 5 and 5 <= fc <= MAX_FRAMES
    for bad in (0.0, 0.1, 15.5, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            frame_count(bad)


def test_canvas_and_reference_canvas_respect_32px_grid_and_cap():
    assert canvas(0.98, "16:9") == (1344, 768)
    assert canvas(1.0, "16:9") == (1344, 768)
    assert canvas(0.6, "16:9") == (1056, 608)
    for aspect in ("16:9", "9:16", "1:1"):
        for mp in (0.1, 0.4, 0.6, 0.8, 0.98, 1.0):
            w, h = canvas(mp, aspect)
            assert w % 32 == 0 and h % 32 == 0 and w * h <= MAX_PIXELS
    rw, rh = reference_canvas(4000, 3000, 1344, 768, "max")
    assert rw % 32 == 0 and rh % 32 == 0 and min(rw, rh) <= 2048


def test_deterministic_reference_mapping_and_tag_validation(tmp_path):
    files = [tmp_path / f"img_{i}.png" for i in range(4)]
    for f in files:
        f.write_bytes(b"png")
    imgs = ReferenceManager.images([files[0]], [files[1], files[2]], [files[3]])
    refs = ReferenceManager.mapping(imgs, "dance.mp4", paired_audio=True, audio="song.wav")
    assert [r.tag for r in refs] == [
        "<Picture 1>", "<Picture 2>", "<Picture 3>", "<Picture 4>",
        "<Audio 1>", "<Video 1>", "<Audio 2>",
    ]
    built = PromptBuilder.build("Perform hip-hop choreography in studio lighting.", refs)
    assert "Use <Picture 1> for facial identity" in built
    assert "Transfer the visible facial performance from <Video 1>" in built
    with pytest.raises(ValueError, match="not connected"):
        PromptBuilder.build("Look like <Picture 8>", refs)
