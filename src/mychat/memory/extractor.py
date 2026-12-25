"""Dedicated memory extraction via a single post-turn model call.

Unlike the inline [memory_proposals] block, this makes one focused call to a
configured model (default deepseek-v4-flash) after the assistant reply to
distill durable facts about the user, so extraction does not depend on the
chat model remembering to emit a structured block.
"""

from __future__ import annotations

import json
import logging
import uuid

from mychat.memory.schemas import MemoryCreate
from mychat.providers.base import ProviderPort
from mychat.providers.types import ProviderMessage, ProviderRequest

logger = logging.getLogger("mychat.memory.extractor")

EXTRACTION_MAX_OUTPUT_TOKENS = 300
EXTRACTION_TEMPERATURE = 0.2

_KINDS = frozenset({"fact", "preference", "experience", "relationship", "boundary"})
_TIERS = frozenset({"long", "medium", "short"})

_SYSTEM_PROMPT = (
    "你是 MyChat 的记忆提炼助手。从用户消息和 AI 回复中提炼关于用户的持久"
    "事实、偏好、关系和边界。只输出一个 JSON 数组，每项形如 "
    '{"kind": "fact", "content": "...", "confidence": 0.9, "tier": "long"}。'
    "kind 取值：fact（事实）、preference（偏好）、experience（经历）、"
    "relationship（关系）、boundary（边界）。"
    "content 必须写成完整、自足的句子（如「用户的绩点是3.88」），不要用「我」。"
    "tier：long=稳定身份/偏好/边界，medium=数周有效，short=当天临时。"
    "重点类别：成绩/绩点/排名、学校/专业/年级、目标计划（保研/考研/求职）、"
    "兴趣爱好、饮食作息、关系称呼、边界禁忌。"
    "不要提炼「本次聊天/这次对话」本身的元评论；不要编造；没有可提炼的就输出 []。"
)


def _parse_array(text: str) -> list:
    """Pull the first JSON array out of a model reply, tolerating fences."""
    cleaned = text.strip()
    start = cleaned.find("[")
    end = cleaned.rfind("]")
    if start == -1 or end <= start:
        return []
    try:
        parsed = json.loads(cleaned[start : end + 1])
    except (TypeError, ValueError):
        return []
    return parsed if isinstance(parsed, list) else []


class MemoryExtractor:
    """Runs one bounded extraction call and returns validated MemoryCreate."""

    def __init__(self, *, provider: ProviderPort | None, model: str) -> None:
        self.provider = provider
        self.model = model

    @property
    def available(self) -> bool:
        return self.provider is not None and bool(self.model)

    async def extract(
        self,
        *,
        user_message: str,
        assistant_text: str | None,
        conversation_id: str | None = None,
        source_message_id: str | None = None,
    ) -> list[MemoryCreate]:
        if not self.available:
            return []
        request = ProviderRequest(
            request_id=f"memory-extract-{uuid.uuid4().hex}",
            model=self.model,
            messages=(
                ProviderMessage(role="system", content=_SYSTEM_PROMPT),
                ProviderMessage(
                    role="user",
                    content=(
                        f"用户消息：{user_message}\n"
                        f"AI 回复：{(assistant_text or '').strip()[:500]}\n"
                        "请提炼上面出现的、关于用户的持久信息。"
                    ),
                ),
            ),
            max_output_tokens=EXTRACTION_MAX_OUTPUT_TOKENS,
            temperature=EXTRACTION_TEMPERATURE,
        )
        parts: list[str] = []
        try:
            async for event in self.provider.stream(request):
                if event.kind == "text_delta":
                    parts.append(event.text or "")
        except Exception as exc:
            logger.warning("memory extraction failed: %s", exc)
            return []
        return self._validate("".join(parts), conversation_id, source_message_id)

    def _validate(
        self,
        text: str,
        conversation_id: str | None,
        source_message_id: str | None,
    ) -> list[MemoryCreate]:
        results: list[MemoryCreate] = []
        for raw in _parse_array(text)[:6]:
            if not isinstance(raw, dict):
                continue
            kind = raw.get("kind")
            content = raw.get("content")
            if kind not in _KINDS or not isinstance(content, str) or not content.strip():
                continue
            content = content.strip()[:1000]
            confidence = raw.get("confidence", 0.8)
            if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
                confidence = 0.8
            confidence = max(0.0, min(1.0, float(confidence)))
            tier = raw.get("tier", "long")
            if tier not in _TIERS:
                tier = "long"
            results.append(
                MemoryCreate(
                    kind=kind,
                    tier=tier,
                    content=content,
                    confidence=confidence,
                    conversation_id=conversation_id,
                    source_message_id=source_message_id,
                )
            )
        return results
