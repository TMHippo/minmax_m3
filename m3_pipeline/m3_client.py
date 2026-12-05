"""Dual-mode MiniMax-M3 multimodal client (OpenAI-compatible API or offline)."""

from __future__ import annotations

import base64
import io
import json
import re
import time
from pathlib import Path
from typing import Any

import requests
from PIL import Image, ImageOps

from m3_pipeline.config import M3Config

RETRY_STATUS_CODES = {429, 502, 503, 504}
MAX_RETRIES = 2
THINK_PATTERN = re.compile(r"<think>(.*?)</think>", re.DOTALL)


class M3ClientError(RuntimeError):
    """Raised when the MiniMax-M3 API cannot be reached or returns invalid output."""


def encode_image_data_url(path: str | Path, max_edge: int = 1024) -> str:
    """Encode an image as a downscaled JPEG ``data:`` URL for vision payloads."""
    source = Path(path)
    with Image.open(source) as image:
        rgb = ImageOps.exif_transpose(image).convert("RGB")
        edge = max(rgb.width, rgb.height)
        if edge > max_edge:
            scale = max_edge / edge
            rgb = rgb.resize(
                (max(1, round(rgb.width * scale)), max(1, round(rgb.height * scale))),
                Image.LANCZOS,
            )
        buffer = io.BytesIO()
        rgb.save(buffer, format="JPEG", quality=90)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def strip_thinking(text: str) -> tuple[str, str]:
    """Split inline ``<think>...</think>`` blocks into (clean, reasoning trace)."""
    traces: list[str] = []

    def _collect(match: re.Match) -> str:
        traces.append(match.group(1).strip())
        return ""

    clean = THINK_PATTERN.sub(_collect, text).strip()
    return clean, "\n\n".join(traces)


def extract_json_object(text: str) -> dict:
    """Extract the first valid JSON object from model output."""
    candidate = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", candidate, re.DOTALL)
    if fence:
        candidate = fence.group(1)
    else:
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start != -1 and end > start:
            candidate = candidate[start:end + 1]
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError as error:
        raise M3ClientError(f"MiniMax-M3 returned invalid JSON: {text[:200]!r}") from error
    if not isinstance(parsed, dict):
        raise M3ClientError(f"MiniMax-M3 returned a non-object JSON payload: {text[:200]!r}")
    return parsed


class M3Client:
    """Thin multimodal chat client for MiniMax-M3 / M3.1-Flash endpoints."""

    def __init__(self, config: M3Config | None = None, session=None):
        self.config = config or M3Config.from_env()
        self.session = session or requests.Session()

    def is_online(self) -> bool:
        return self.config.effective_mode == "api"

    def chat(
        self,
        system_prompt: str,
        user_text: str,
        image_paths: list[str | Path] = (),
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ) -> dict:
        """Send one multimodal chat completion, retrying transient HTTP failures."""
        if not self.is_online():
            raise M3ClientError("MiniMax-M3 client is offline; effective_mode is not 'api'")
        content: list[dict[str, Any]] = [
            {"type": "image_url", "image_url": {"url": encode_image_data_url(path)}}
            for path in image_paths
        ]
        content.append({"type": "text", "text": user_text})
        payload: dict[str, Any] = {
            "model": self.config.model,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": content},
            ],
            "chat_template_kwargs": {"thinking": self.config.thinking},
        }
        headers = {}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        url = self.config.api_base.rstrip("/") + "/chat/completions"
        attempt = 0
        while True:
            response = self.session.post(
                url,
                json=payload,
                headers=headers,
                timeout=self.config.timeout,
            )
            if response.status_code in RETRY_STATUS_CODES and attempt < MAX_RETRIES:
                attempt += 1
                time.sleep(min(2.0 * attempt, 5.0))
                continue
            if not response.ok:
                raise M3ClientError(
                    f"MiniMax-M3 API returned HTTP {response.status_code}: {response.text[:300]}"
                )
            try:
                return response.json()
            except ValueError as error:
                raise M3ClientError(f"MiniMax-M3 API returned non-JSON output: {response.text[:300]}") from error

    def chat_json(
        self,
        system_prompt: str,
        user_text: str,
        image_paths: list[str | Path] = (),
        temperature: float = 0.1,
    ) -> dict:
        """Chat and parse the assistant message into a JSON object."""
        response = self.chat(
            system_prompt,
            user_text,
            image_paths=image_paths,
            temperature=temperature,
        )
        try:
            message = response["choices"][0]["message"]
        except (KeyError, IndexError, TypeError) as error:
            raise M3ClientError(f"Unexpected MiniMax-M3 response shape: {response}") from error
        content = message.get("content") or ""
        content, _inline_reasoning = strip_thinking(content)
        return extract_json_object(content)
