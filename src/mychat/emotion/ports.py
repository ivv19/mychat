"""Narrow projection port for optional emotion-memory integrations."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from typing import Protocol, runtime_checkable


@runtime_checkable
class EmotionMemoryPort(Protocol):
    """Receives only opaque event references and bounded emotion state."""

    async def record_emotion(
        self,
        *,
        event_ref: str,
        coordinates: Mapping[str, float],
        occurred_at: datetime,
    ) -> None: ...

