"""Deterministic no-key provider used for local fallback and tests."""

from __future__ import annotations

from collections.abc import AsyncIterator

from .types import ProviderEvent, ProviderRequest, ProviderUsage


class OfflineProvider:
    name = "offline"
    _RESPONSE = "（离线模式）消息已收到。"

    async def stream(self, request: ProviderRequest) -> AsyncIterator[ProviderEvent]:
        input_characters = sum(len(message.content or "") for message in request.messages)
        input_tokens = max(1, (input_characters + 3) // 4)
        completion_tokens = max(1, (len(self._RESPONSE) + 1) // 2)
        usage = ProviderUsage(
            cache_hit_input_tokens=0,
            cache_miss_input_tokens=input_tokens,
            completion_tokens=completion_tokens,
            reasoning_tokens=0,
            total_tokens=input_tokens + completion_tokens,
        )
        yield ProviderEvent(
            kind="text_delta", text=self._RESPONSE, resolved_model="offline"
        )
        yield ProviderEvent(kind="usage", usage=usage, resolved_model="offline")
        yield ProviderEvent(
            kind="done", finish_reason="stop", resolved_model="offline"
        )
