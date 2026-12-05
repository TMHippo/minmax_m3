"""Native H3 frame math, 32-pixel canvas snapping, and reference prompt engine."""

from __future__ import annotations

import dataclasses
import math
import re
from pathlib import Path

FPS = 24
MAX_FRAMES = 362
MAX_PIXELS = 1344 * 768
MAX_REFERENCE_EDGE = 2048
GRID = 32
ASPECTS = {"16:9": (16, 9), "9:16": (9, 16), "1:1": (1, 1), "3:2": (3, 2)}

MIN_DURATION = 0.2
MAX_DURATION = MAX_FRAMES / FPS

TAG_PATTERN = re.compile(r"<(Picture|Video|Audio) (\d+)>")

CHARACTER_ROLE = "character identity and appearance"
CLOTHING_ROLE = "clothing and garment details"
ADDITIONAL_ROLE = "additional visual style and scene reference"
VIDEO_ROLE = "choreography, body movement, facial expressions, head movement, timing and camera movement"
PAIRED_AUDIO_ROLE = "soundtrack, rhythm and audio atmosphere paired with <Video 1>"
AUDIO_ROLE = "standalone sound, music or voice reference"

MAX_IMAGES = 9


def frame_count(duration: float) -> int:
    """Return the native ``17k + 5`` frame count for a duration in seconds."""
    if duration is None:
        raise ValueError("duration is required")
    try:
        duration = float(duration)
    except (TypeError, ValueError) as error:
        raise ValueError(f"duration must be a number, got {duration!r}") from error
    if not (MIN_DURATION <= duration <= MAX_DURATION):
        raise ValueError(
            f"duration must be between {MIN_DURATION} and {MAX_DURATION:.4f} seconds, got {duration}"
        )
    # Exact expression from the pinned official ComfyMathExpression node.
    n = max(5, round(duration * FPS))
    return n + (5 - n % 17) % 17


def canvas(megapixels: float, aspect_ratio: str = "16:9") -> tuple[int, int]:
    """Snap a megapixel target onto the 32-pixel grid without exceeding MAX_PIXELS."""
    if not math.isfinite(megapixels) or not 0.1 <= megapixels <= 1:
        raise ValueError("megapixels must be between 0.1 and 1.0")
    if aspect_ratio not in ASPECTS:
        raise ValueError(f"Unknown aspect ratio {aspect_ratio!r}; expected one of {sorted(ASPECTS)}")
    ratio_w, ratio_h = ASPECTS[aspect_ratio]
    scale = math.sqrt(megapixels * 1024 * 1024 / (ratio_w * ratio_h))
    width, height = round(ratio_w * scale / GRID) * GRID, round(ratio_h * scale / GRID) * GRID
    # A nominal 1.0 MP rounds above H3's trained area. Use its native cap.
    while width * height > MAX_PIXELS:
        if width / height >= ratio_w / ratio_h:
            width -= GRID
        else:
            height -= GRID
    return max(GRID, width), max(GRID, height)


def reference_canvas(
    width: int,
    height: int,
    output_width: int,
    output_height: int,
    mode: str = "match",
) -> tuple[int, int]:
    """Compute the 32-pixel-snapped canvas for one reference image.

    ``match`` scales the source dimensions toward the output area, preserving
    the source aspect; ``max`` keeps the source aspect at the largest size
    whose shorter side fits within ``MAX_REFERENCE_EDGE``.
    """
    if mode not in ("match", "max"):
        raise ValueError("ref_image_size must be match or max")
    if mode == "match":
        scale = min(1.0, math.sqrt(output_width * output_height / (width * height)))
    else:
        scale = min(1.0, MAX_REFERENCE_EDGE / min(width, height))
    return max(GRID, round(width * scale / GRID) * GRID), max(GRID, round(height * scale / GRID) * GRID)


@dataclasses.dataclass(frozen=True)
class Reference:
    """One connected reference input addressed by its native H3 tag."""

    tag: str
    role: str
    path: str

    def dict(self) -> dict:
        return {"tag": self.tag, "role": self.role, "path": self.path}


def facial_motion_prompt(identity_reference: str) -> str:
    """Separate static facial identity from the source video's performance."""
    return (f"Use {identity_reference} for facial identity, facial proportions, skin tone and hair throughout the shot. "
            "Transfer the visible facial performance from <Video 1> at the corresponding moments: "
            "eye blinks, gaze changes, eyebrow movements, smiles, mouth opening and lip movements, "
            "and head turns and tilts, synchronized with the source body movement. "
            "Preserve the selected character's facial identity as their expression changes; "
            "do not import a different person's facial features. "
            "The character photograph and generated continuity images must not freeze the facial expression or head pose. "
            "Follow the visible mouth movement in the video rather than inventing speech or lip sync from the music. "
            "When the source face is hidden or unclear, maintain natural temporal continuity without inventing exaggerated expressions.")


class ReferenceManager:
    """Deterministic <Picture N>/<Video 1>/<Audio N> mapping over user inputs."""

    @staticmethod
    def images(
        character_images=(),
        clothing_images=(),
        additional_reference_images=(),
    ) -> list[Reference]:
        refs: list[Reference] = []
        for role, paths in ((CHARACTER_ROLE, character_images or ()),
                            (CLOTHING_ROLE, clothing_images or ()),
                            (ADDITIONAL_ROLE, additional_reference_images or ())):
            if isinstance(paths, (str, Path)):
                raise ValueError("Image groups must be lists, not a single path")
            for path in paths:
                p = Path(path).expanduser().resolve()
                if not p.is_file():
                    raise FileNotFoundError(p)
                refs.append(Reference(f"<Picture {len(refs) + 1}>", role, str(p)))
        if len(refs) > MAX_IMAGES:
            raise ValueError(f"At most {MAX_IMAGES} reference images are supported, got {len(refs)}")
        return refs

    @staticmethod
    def mapping(
        images,
        video=None,
        paired_audio: bool = False,
        audio=None,
    ) -> list[Reference]:
        if len(images) > MAX_IMAGES:
            raise ValueError(f"At most {MAX_IMAGES} reference images are supported, got {len(images)}")
        if paired_audio and video is None:
            raise ValueError("paired_audio=True requires a reference video")
        refs = list(images)
        audio_index = 1
        if video:
            # Native H3 presents paired audio before that video to Qwen.
            if paired_audio:
                refs.append(Reference("<Audio 1>", PAIRED_AUDIO_ROLE, str(video)))
                audio_index += 1
            refs.append(Reference("<Video 1>", VIDEO_ROLE, str(video)))
        if audio:
            refs.append(Reference(f"<Audio {audio_index}>", AUDIO_ROLE, str(audio)))
        return refs


class PromptBuilder:
    """Validate and enrich prompts against the connected reference set."""

    @staticmethod
    def validate_tags(prompt: str, references: list[Reference]) -> None:
        connected = {reference.tag for reference in references}
        for match in TAG_PATTERN.finditer(prompt):
            tag = match.group(0)
            if tag not in connected:
                raise ValueError(f"{tag} is referenced in the prompt but not connected as an input")

    @classmethod
    def build(cls, prompt: str, references: list[Reference]) -> str:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a nonempty string")
        cls.validate_tags(prompt, references)
        tags = {reference.tag for reference in references}
        descriptions = [f"{reference.tag} defines {reference.role}." for reference in references]
        identity = [reference.tag for reference in references if reference.role.startswith("character")]
        clothing = [reference.tag for reference in references if reference.role.startswith("clothing")]
        instructions = []
        if identity:
            instructions.append(f"Use {', '.join(identity)} for the same person's face, hair, identity and body proportions throughout the shot.")
        if clothing:
            instructions.append(f"Dress the person in the clothing from {', '.join(clothing)}; maintain garment shape, color, patterns and details throughout the shot.")
        if "<Video 1>" in tags:
            instructions.append("Follow <Video 1> for choreography, pose sequence, facial performance, timing and camera motion.")
            instructions.append(facial_motion_prompt(', '.join(identity) if identity else "the original dancer in <Video 1>"))
        if any(reference.tag.startswith("<Audio") for reference in references):
            instructions.append("Generate native synchronized audio guided by the assigned audio references.")
        else:
            instructions.append("Generate native synchronized audio appropriate to the scene.")
        return "\n\n".join(descriptions + instructions + [prompt.strip(), "One continuous shot, natural body motion, coherent hands and limbs, consistent identity and outfit."])
