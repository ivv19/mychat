"""Provider port consumed by chat orchestration."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Protocol, runtime_checkable

from .types import ProviderEvent, ProviderRequest


@runtime_checkable
class ProviderPort(Protocol):
    name: str

    def stream(self, request: ProviderRequest) -> AsyncIterator[ProviderEvent]: ...
