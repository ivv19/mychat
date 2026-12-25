"""Early-conversation compression into durable memory summaries.

When a conversation grows long, the oldest exchanges are compacted into a
bounded rule-based summary that is stored as a private local memory and
injected into the local prompt. Recent exchanges stay in the context window;
nothing is ever fully lost because the summary lives in the memory system.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime

from mychat.chat.models import ChatMessage

COMPRESS_AT_MESSAGES = 40
KEEP_RECENT_MESSAGES = 20
COMPRESS_BATCH = 20
SUMMARY_CHARS_PER_MESSAGE = 80
MAX_SUMMARY_CHARS = 900
ROLE_LABELS = {"user": "用户", "assistant": "AI", "system": "系统", "tool": "工具"}

# Roleplay stage directions such as （听到...）carry no durable information;
# stripping them keeps the summary focused on what was actually said.
_STAGE_DIRECTION_RE = re.compile(r"[（(][^（）()]*[）)]")


def should_compress(
    history: list[ChatMessage],
    *,
    threshold: int = COMPRESS_AT_MESSAGES,
    keep_recent: int = KEEP_RECENT_MESSAGES,
) -> bool:
    """True when the history is long enough to warrant compaction."""
    if isinstance(threshold, bool) or not isinstance(threshold, int):
        raise ValueError("threshold must be an integer")
    if isinstance(keep_recent, bool) or not isinstance(keep_recent, int):
        raise ValueError("keep_recent must be an integer")
    if threshold < 1 or keep_recent < 1:
        raise ValueError("threshold and keep_recent must be positive")
    return len(history) > threshold and len(history) - keep_recent > 0


def messages_to_compress(
    history: list[ChatMessage],
    *,
    keep_recent: int = KEEP_RECENT_MESSAGES,
) -> list[ChatMessage]:
    """Return the oldest messages eligible for compaction."""
    if isinstance(keep_recent, bool) or not isinstance(keep_recent, int):
        raise ValueError("keep_recent must be an integer")
    if keep_recent < 1:
        raise ValueError("keep_recent must be positive")
    if len(history) <= keep_recent:
        return []
    return list(history[: -keep_recent])


def summarize_messages(messages: list[ChatMessage]) -> str:
    """Rule-based bounded summary: one compacted line per message.

    Roleplay stage directions are stripped first so the summary captures
    what was said rather than pasting verbatim roleplay prose into memory.
    """
    lines: list[str] = []
    for message in messages:
        content = _STAGE_DIRECTION_RE.sub(
            " ", (message.content or "").replace("\n", " ")
        )
        content = re.sub(r"\s+", " ", content).strip()
        if not content:
            continue
        if len(content) > SUMMARY_CHARS_PER_MESSAGE:
            content = content[:SUMMARY_CHARS_PER_MESSAGE].rstrip() + "…"
        role = ROLE_LABELS.get(message.role, message.role)
        lines.append(f"{role}: {content}")
    summary = "\n".join(lines)
    if len(summary) > MAX_SUMMARY_CHARS:
        summary = summary[:MAX_SUMMARY_CHARS].rstrip() + "…"
    return summary


def _aware(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is None or value.utcoffset() is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def uncompressed_messages(
    history: list[ChatMessage],
    compressed_until_at: datetime | None,
    *,
    keep_recent: int = KEEP_RECENT_MESSAGES,
) -> list[ChatMessage]:
    """Eligible messages that have not been compacted before."""
    eligible = messages_to_compress(history, keep_recent=keep_recent)
    if compressed_until_at is None:
        return eligible
    marker = _aware(compressed_until_at)
    assert marker is not None
    return [
        message
        for message in eligible
        if _aware(message.client_at) is not None
        and _aware(message.client_at) > marker
    ]
