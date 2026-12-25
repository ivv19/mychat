from __future__ import annotations

from datetime import UTC, datetime

import pytest

from mychat.memory.schemas import MemoryCreate
from mychat.memory.service import MemoryService


@pytest.mark.asyncio
async def test_automated_extraction_cannot_approve_a_pending_revision(session):
    service = MemoryService(session)
    original = await service.create(MemoryCreate(kind="fact", content="tea"), auto_confirm=True)
    pending = await service.revise(original.id, content="coffee")
    await service.delete(original.id)
    await session.refresh(pending)
    assert pending.is_revision and pending.supersedes_id is None
    repeated = await service.store_auto(MemoryCreate(kind="fact", content="coffee"), timezone="UTC")
    assert repeated.id == pending.id
    assert repeated.status == "proposed"
    assert not await service.recall("coffee")


@pytest.mark.asyncio
async def test_create_deduplicates_unicode_and_collapsed_whitespace(session) -> None:
    service = MemoryService(session)
    first = await service.create(MemoryCreate(kind="fact", content="  CAF\u00c9\u3000is\topen "))
    second = await service.create(MemoryCreate(kind="fact", content="caf\u00e9 is open"))

    assert first.id == second.id
    assert first.normalized_content == "caf\u00e9 is open"


@pytest.mark.asyncio
async def test_recall_is_cross_conversation_capped_and_cloud_safe(session) -> None:
    service = MemoryService(session)
    for number in range(10):
        item = await service.create(MemoryCreate(kind="fact", content=f"Tea preference {number}", conversation_id=str(number), confidence=number / 10))
        await service.confirm(item.id)
    local = await service.create(MemoryCreate(kind="preference", content="tea private", privacy="private_local"))
    boundary = await service.create(MemoryCreate(kind="boundary", content="tea boundary", privacy="cloud"))
    await service.confirm(local.id)
    await service.confirm(boundary.id)

    found = await service.recall("tea", limit=99)

    assert len(found) == 8
    assert all(item.privacy == "cloud" and item.kind != "boundary" for item in found)
    assert found[0].confidence >= found[-1].confidence


@pytest.mark.asyncio
async def test_recall_only_returns_confirmed_current_memories(session) -> None:
    service = MemoryService(session)
    proposed = await service.create(MemoryCreate(kind="fact", content="target proposed"))
    current = await service.create(MemoryCreate(kind="fact", content="target current"))
    await service.confirm(current.id)
    replacement = await service.revise(current.id, content="target replacement")
    await service.confirm(replacement.id)

    found = await service.recall("target", cloud_safe=False)

    assert [item.id for item in found] == [replacement.id]
    assert proposed.id not in [item.id for item in found]


@pytest.mark.asyncio
async def test_revise_archive_delete_and_export_retain_or_remove_expected_history(session) -> None:
    service = MemoryService(session)
    original = await service.create(MemoryCreate(kind="experience", content="started", evidence=[{"source": "message"}]))
    await service.confirm(original.id)
    revised = await service.revise(original.id, content="finished")
    await service.archive(revised.id)

    exported = await service.export()
    assert original.status == "superseded"
    assert original.valid_to is not None
    assert revised.supersedes_id == original.id
    assert original.evidence == [{"source": "message"}]
    assert revised.evidence == [{"source": "message"}, {"kind": "user_revision"}]
    assert {item.id for item in exported} == {original.id, revised.id}

    await service.delete(revised.id)
    assert [item.id for item in await service.export()] == [original.id]


@pytest.mark.asyncio
async def test_list_excludes_private_and_boundary_memories_when_cloud_safe(session) -> None:
    service = MemoryService(session)
    cloud = await service.create(MemoryCreate(kind="fact", content="cloud item"))
    local = await service.create(MemoryCreate(kind="fact", content="local item", privacy="private_local"))
    boundary = await service.create(MemoryCreate(kind="boundary", content="boundary item"))
    for item in (cloud, local, boundary):
        await service.confirm(item.id)

    assert [item.id for item in await service.list()] == [cloud.id]
    assert {item.id for item in await service.list(cloud_safe=False)} == {
        cloud.id, local.id, boundary.id,
    }


@pytest.mark.asyncio
async def test_recall_prefers_newer_created_at_after_lexical_and_confidence_ties(session) -> None:
    service = MemoryService(session)
    older = await service.create(MemoryCreate(kind="fact", content="tea preference", confidence=0.5))
    newer = await service.create(MemoryCreate(kind="fact", content="tea preference newer", confidence=0.5))
    await service.confirm(older.id)
    await service.confirm(newer.id)
    older.created_at = datetime(2026, 1, 1, tzinfo=UTC)
    newer.created_at = datetime(2026, 1, 2, tzinfo=UTC)
    await session.flush()

    assert [item.id for item in await service.recall("tea preference", cloud_safe=False)] == [
        newer.id, older.id
    ]

@pytest.mark.asyncio
async def test_recall_matches_chinese_content_without_spaces(session) -> None:
    service = MemoryService(session)
    relevant = await service.create(
        MemoryCreate(
            kind="fact",
            content="\u7528\u6237\u559c\u6b22\u559d\u8336\uff0c\u8ba8\u538c\u5496\u5561",
            confidence=0.5,
        )
    )
    irrelevant = await service.create(
        MemoryCreate(
            kind="fact",
            content="\u7528\u6237\u662f\u8f6f\u4ef6\u5de5\u7a0b\u5e08",
            confidence=0.9,
            tier="long",
        )
    )
    for item in (relevant, irrelevant):
        await service.confirm(item.id)

    found = await service.recall("\u559d\u8336", cloud_safe=False)
    assert found[0].id == relevant.id

    single = await service.recall("\u8336", cloud_safe=False)
    assert single[0].id == relevant.id


@pytest.mark.asyncio
async def test_recall_ranks_relevant_older_memory_over_unrelated_newer(session) -> None:
    service = MemoryService(session)
    relevant = await service.create(
        MemoryCreate(
            kind="preference",
            content="\u7528\u6237\u559c\u6b22\u559d\u8336",
            confidence=0.4,
        )
    )
    unrelated = await service.create(
        MemoryCreate(
            kind="episode",
            content="\u4eca\u5929\u4e0b\u5348\u53bb\u4e86\u56fe\u4e66\u9986",
            confidence=0.9,
        )
    )
    await service.confirm(relevant.id)
    await service.confirm(unrelated.id)
    unrelated.created_at = datetime(2030, 1, 1, tzinfo=UTC)
    await session.flush()

    found = await service.recall("\u559d\u8336", cloud_safe=False)
    assert found[0].id == relevant.id

