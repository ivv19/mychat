"""Trust-conditional memory-proposal prompt guidance tests."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from mychat.chat.prompt import PromptAssembler


def assemble_system(*, trust: str, memory_proposals_enabled: bool) -> str:
    assembler = PromptAssembler()
    messages = assembler.assemble(
        current_message="hello",
        history=[],
        persona={},
        emotion={},
        memories=[],
        now_utc=datetime(2026, 7, 1, tzinfo=UTC),
        local_timezone="UTC",
        trust=trust,  # type: ignore[arg-type]
        memory_proposals_enabled=memory_proposals_enabled,
    )
    return messages[0].content


def test_local_route_with_enabled_flag_contains_instruction() -> None:
    system = assemble_system(
        trust="local",
        memory_proposals_enabled=True,
    )
    assert "[memory_proposals]" in system
    assert "Never invent facts" in system


def test_local_route_without_flag_has_no_instruction() -> None:
    system = assemble_system(
        trust="local",
        memory_proposals_enabled=False,
    )
    assert "[memory_proposals]" not in system


def test_cloud_route_gets_instruction_when_enabled() -> None:
    system = assemble_system(
        trust="cloud",
        memory_proposals_enabled=True,
    )
    assert "[memory_proposals]" in system
    assert "Never invent facts" in system


def test_assemble_rejects_non_boolean_flag() -> None:
    assembler = PromptAssembler()
    with pytest.raises(ValueError):
        assembler.assemble(
            current_message="hello",
            history=[],
            persona={},
            emotion={},
            memories=[],
            now_utc=datetime(2026, 7, 1, tzinfo=UTC),
            local_timezone="UTC",
            trust="local",
            memory_proposals_enabled="yes",  # type: ignore[arg-type]
        )
