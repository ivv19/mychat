"""Narrow structured-output adapter; it can propose but cannot persist truth."""

from __future__ import annotations

from typing import Generic, Protocol, TypeVar

from pydantic import TypeAdapter


OutputT = TypeVar("OutputT")


class _StructuredResult(Protocol):
    output: object


class _StructuredAgent(Protocol):
    async def run(self, prompt: str) -> _StructuredResult: ...


class PydanticAIStructuredAdapter(Generic[OutputT]):
    def __init__(self, *, agent: _StructuredAgent, output_type: type[OutputT]) -> None:
        self._agent = agent
        self._validator = TypeAdapter(output_type)

    async def propose(self, prompt: str) -> OutputT:
        result = await self._agent.run(prompt)
        return self._validator.validate_python(result.output)
