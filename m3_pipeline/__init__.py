"""Hybrid MiniMax-M3 + MiniMax-H3 video, dance, and storyboard pipeline platform."""

from m3_pipeline.m3_client import M3Client, M3ClientError
from m3_pipeline.m3_director import M3Director
from m3_pipeline.m3_qa import M3VisualJudge
from m3_pipeline.m3_storyboard import M3StoryboardPlanner
from m3_pipeline.pipeline import MiniMaxH3Pipeline, MiniMaxM3VideoPipeline
from m3_pipeline.storyboard_pipeline import MiniMaxStoryboardPipeline

__version__ = "0.1.0"

__all__ = [
    "M3Client",
    "M3ClientError",
    "M3Director",
    "M3VisualJudge",
    "M3StoryboardPlanner",
    "MiniMaxH3Pipeline",
    "MiniMaxM3VideoPipeline",
    "MiniMaxStoryboardPipeline",
    "__version__",
]
