from __future__ import annotations

import pytest
from fastapi import HTTPException

from mychat.memory.schemas import MemoryCreate
from mychat.memory.service import MemoryService, ProfileService


@pytest.mark.asyncio
async def test_confirming_profile_memory_creates_incrementing_versions(session) -> None:
    memories = MemoryService(session)
    profile = ProfileService(session)
    first = await memories.create(MemoryCreate(kind="preference", content="dark mode", profile_key="theme", profile_value="dark"))
    await memories.confirm(first.id)
    second = await memories.create(MemoryCreate(kind="preference", content="light mode", profile_key="theme", profile_value="light"))
    await memories.confirm(second.id)

    history = await profile.history("theme")
    assert [(item.version, item.is_current, item.value) for item in history] == [(1, False, "dark"), (2, True, "light")]


@pytest.mark.asyncio
async def test_locked_profile_rejects_automatic_projection_and_user_can_override(session) -> None:
    memories = MemoryService(session)
    profile = ProfileService(session)
    await profile.set_item("theme", "dark", confidence=1, locked=True, actor="user")
    candidate = await memories.create(MemoryCreate(kind="preference", content="light", profile_key="theme", profile_value="light"))

    with pytest.raises(HTTPException, match="locked") as error:
        await memories.confirm(candidate.id)
    assert error.value.status_code == 409
    assert (await profile.current())[0].value == "dark"

    changed = await profile.set_item("theme", "light", confidence=0.8, locked=False, actor="user")
    assert changed.value == "light"
    assert changed.locked is False


@pytest.mark.asyncio
async def test_lock_creates_a_new_profile_version_without_losing_current_data(session) -> None:
    profile = ProfileService(session)
    original = await profile.set_item(
        "theme", "dark", confidence=0.7, locked=False, actor="user"
    )

    locked = await profile.set_item(
        "theme", original.value, confidence=original.confidence, locked=True, actor="user",
        source_memory_id=original.source_memory_id,
    )

    history = await profile.history("theme")
    assert [(item.version, item.is_current, item.locked) for item in history] == [
        (1, False, False),
        (2, True, True),
    ]
    assert history[0].valid_to is not None
    assert locked.value == original.value
    assert locked.confidence == original.confidence
