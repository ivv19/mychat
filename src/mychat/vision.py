"""Vision description via a Qwen-VL model (OpenAI-compatible endpoint).

DeepSeek's chat API is text-only, so screenshots and photos are described by a
Qwen-VL vision model first and the resulting text is handed to the chat model.
This keeps the "eyes" (Qwen-VL) and the "brain" (DeepSeek) as separate,
replaceable pieces — the same shape as the dedicated memory extractor.
"""

from __future__ import annotations

import base64
import logging
from typing import Any

import httpx

logger = logging.getLogger("mychat.vision")

_VISION_PROMPT = (
    "请仔细、完整地描述这张图片。如果是截图，请逐字转录其中所有可见文字"
    "（包括标题、正文、按钮、菜单、聊天消息、代码、数字、状态栏），"
    "并简要说明界面布局与各区域含义；如果是照片，请描述画面中的物体、人物、"
    "场景和任何出现的文字。按从上到下、从左到右的顺序，用中文输出。"
    "保留原文中的关键数字、术语与专有名词，不要添加推测或解释。"
)


class VisionProvider:
    """Describes one image via a Qwen-VL OpenAI-compatible chat endpoint."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1",
        model: str = "qwen-vl-plus",
        timeout_seconds: float = 30.0,
        max_image_bytes: int = 8_000_000,
    ) -> None:
        self.api_key = api_key
        self.base_url = (base_url or "").rstrip("/")
        self.model = (model or "").strip()
        self._timeout = httpx.Timeout(timeout_seconds)
        self.max_image_bytes = max_image_bytes

    @property
    def available(self) -> bool:
        return bool(self.base_url) and bool(self.model)

    async def describe_image(self, *, data: bytes, mime_type: str) -> str:
        """Return a Chinese text description of one image."""
        if not self.available:
            raise RuntimeError("vision provider is not configured")
        if not data:
            raise ValueError("image data is empty")
        if len(data) > self.max_image_bytes:
            raise ValueError("image is too large")
        if not mime_type.startswith("image/"):
            raise ValueError("unsupported image type")
        data_url = (
            f"data:{mime_type};base64,"
            + base64.b64encode(data).decode("ascii")
        )
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": _VISION_PROMPT},
                        {
                            "type": "image_url",
                            "image_url": {"url": data_url},
                        },
                    ],
                }
            ],
            "max_tokens": 1024,
            "temperature": 0.2,
        }
        headers: dict[str, str] = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        try:
            async with httpx.AsyncClient(
                trust_env=False,
                follow_redirects=False,
                timeout=self._timeout,
            ) as client:
                response = await client.post(
                    f"{self.base_url}/chat/completions",
                    json=payload,
                    headers=headers,
                )
                response.raise_for_status()
                body = response.json()
        except Exception as exc:
            logger.warning("vision request failed: %s", exc)
            raise RuntimeError("vision request failed") from exc
        text = self._extract_content(body)
        text = (text or "").strip()
        if not text:
            raise RuntimeError("vision model returned no description")
        return text

    @staticmethod
    def _extract_content(body: object) -> str:
        if not isinstance(body, dict):
            return ""
        choices = body.get("choices")
        if not isinstance(choices, list) or not choices:
            return ""
        first = choices[0]
        if not isinstance(first, dict):
            return ""
        message = first.get("message")
        if not isinstance(message, dict):
            return ""
        content = message.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: list[str] = []
            for item in content:
                if isinstance(item, dict) and isinstance(item.get("text"), str):
                    parts.append(item["text"])
            return "".join(parts)
        return ""
