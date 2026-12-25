from __future__ import annotations

from dataclasses import dataclass

import pytest
from pydantic import BaseModel, ConfigDict

from mychat.providers.pydantic_ai import PydanticAIStructuredAdapter


class Proposal(BaseModel):
    model_config = ConfigDict(extra="forbid")

    value: str
    confidence: float


@dataclass
class FakeResult:
    output: object


class FakeAgent:
    def __init__(self, output: object) -> None:
        self.output = output
        self.prompts: list[str] = []

    async def run(self, prompt: str) -> FakeResult:
        self.prompts.append(prompt)
        return FakeResult(output=self.output)


@pytest.mark.asyncio
async def test_structured_adapter_returns_only_a_validated_proposal() -> None:
    fake = FakeAgent({"value": "likes tea", "confidence": 0.8})
    adapter = PydanticAIStructuredAdapter(agent=fake, output_type=Proposal)

    proposal = await adapter.propose("Suggest a memory, do not confirm it")

    assert proposal == Proposal(value="likes tea", confidence=0.8)
    assert fake.prompts == ["Suggest a memory, do not confirm it"]
    assert not hasattr(adapter, "confirm")
    assert not hasattr(adapter, "commit")


@pytest.mark.asyncio
async def test_structured_adapter_revalidates_fake_model_output() -> None:
    fake = FakeAgent({"value": "bad", "confidence": 0.2, "confirmed": True})
    adapter = PydanticAIStructuredAdapter(agent=fake, output_type=Proposal)

    with pytest.raises(ValueError):
        await adapter.propose("proposal")
