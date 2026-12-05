"""Python SDK example: one M3-directed Ref2VA generation with visual QA.

Run from the repository root after 'uv pip install -e ".[dev]"' and with a
ComfyUI server running ('mm3 serve'):
    .venv/bin/python examples/python_generate.py
"""

from m3_pipeline import M3Client, M3Director, M3StoryboardPlanner
from m3_pipeline.pipeline import MiniMaxM3VideoPipeline
from m3_pipeline.references import ReferenceManager

pipeline = MiniMaxM3VideoPipeline(
    server_url="http://127.0.0.1:8188",
    root="/data/minimax-m3",
    progress=print,
)

result = pipeline.generate(
    prompt="Energetic studio dance, cinematic lighting, native synchronized audio.",
    reference_video="input/dance.mp4",
    character_images=["input/character.png"],
    clothing_images=["input/outfit.png"],
    duration=5.0,
    megapixels=0.98,
    seed=123456789,
    oom_fallback=True,
    use_m3_director=True,
    use_m3_qa=True,
)
print("video:", result.video_path)
print("report:", result.report_path)
print("director:", result.director_plan and result.director_plan["source"])
print("qa:", result.qa_verdict and result.qa_verdict["status"])

# Standalone M3 helpers work without a GPU.
refs = ReferenceManager.images(["input/character.png"], ["input/outfit.png"])
director = M3Director(M3Client())
plan = director.direct_ref2va("Neon studio dance", refs)
print("effective prompt:", plan.effective_prompt)

planner = M3StoryboardPlanner(M3Client())
storyboard = planner.plan("Tokyo rain fashion walk", total_duration=10.0, outfit_count=2)
print("shots:", [(shot.index, shot.duration) for shot in storyboard.shots])
