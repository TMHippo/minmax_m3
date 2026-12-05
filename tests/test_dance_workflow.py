import numpy as np
from PIL import Image
import pytest

from m3_pipeline.dance_media import assemble_dance_video, extract_frame, normalize_dance_video, slice_dance_video
from m3_pipeline.dance_workflow import (
    assembly_plan, dance_canvas, dance_prompt, guide_frames,
    plan_sections, plan_transitions, section_references,
)
from m3_pipeline.media import executable, probe, run, verify_output


def test_plan_sections_and_transitions_preserve_every_frame_and_ceiling():
    sections = plan_sections(720, ["o1.png", "o2.png", "o3.png"], max_section_seconds=5, context_frames=12)
    assert sum(s["keep_frames"] for s in sections) == 720
    assert all(s["generation_frames"] <= 120 and s["generation_frames"] % 17 == 5 for s in sections)
    bridges = plan_transitions(sections, seconds=1.0)
    assert len(bridges) == 2
    pieces = assembly_plan(sections, bridges)
    assert [f for p in pieces for f in range(p["start_frame"], p["end_frame"])] == list(range(720))


def test_frame_exact_slice_and_assemble_keep_motion_and_audio(tmp_path):
    src = tmp_path / "src.mp4"
    run([
        executable("ffmpeg"), "-nostdin", "-v", "error", "-y",
        "-f", "lavfi", "-i", "testsrc2=size=160x128:rate=30",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000",
        "-t", "3.1", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(src),
    ])
    norm = tmp_path / "norm.mp4"
    meta = normalize_dance_video(src, norm, 160, 128)
    total = int(meta["streams"][0]["nb_frames"])
    clips = []
    for s in plan_sections(total, ["a.png", "b.png"], context_frames=4):
        ref = tmp_path / f"ref_{s['index']}.mp4"
        slice_dance_video(norm, ref, s["reference_start_frame"], s["generation_frames"], pad=True)
        kept = tmp_path / f"kept_{s['index']}.mp4"
        slice_dance_video(ref, kept, s["trim_start_frame"], s["keep_frames"])
        clips.append(kept)
    out = tmp_path / "assembled.mp4"
    assemble_dance_video(clips, out, total, norm)
    verify_output(out, total)
    for f in (0, total // 2, total - 1):
        extract_frame(norm, tmp_path / "a.png", f)
        extract_frame(out, tmp_path / "b.png", f)
        assert abs(np.asarray(Image.open(tmp_path / "a.png"), dtype=float) - np.asarray(Image.open(tmp_path / "b.png"), dtype=float)).mean() < 5.0
