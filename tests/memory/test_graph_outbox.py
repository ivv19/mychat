from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import select
from sqlalchemy.dialects import postgresql

from mychat.memory.graph import GraphOutbox
from mychat.memory.graph import GraphOutboxService
from mychat.memory.schemas import MemoryCreate
from mychat.memory.service import MemoryService

@pytest.mark.asyncio
async def test_confirm_enqueues_one_sanitized_outbox_row(session):
    memory = await MemoryService(session).create(MemoryCreate(kind="fact", content="private text"))
    await MemoryService(session).confirm(memory.id)
    await MemoryService(session).confirm(memory.id)
    row = await GraphOutboxService(session).enqueue(memory.id)
    assert (await GraphOutboxService(session).claim_pending(limit=1))[0].id == row.id
    await GraphOutboxService(session).fail(row, RuntimeError("secret private text"))
    assert row.state == "failed" and row.last_error == "graph projection failed"


@pytest.mark.asyncio
async def test_outbox_claim_success_failure_and_memory_deletion_semantics(session):
    memory = await MemoryService(session).create(MemoryCreate(kind="fact", content="survives worker failure"))
    await MemoryService(session).confirm(memory.id)
    service = GraphOutboxService(session)
    claimed = await service.claim_pending(limit=1)
    assert [row.id for row in claimed]
    await service.mark_success(claimed[0])
    assert claimed[0].state == "completed"
    assert await MemoryService(session).get(memory.id)

    delete_row = await service.enqueue(memory.id, operation="delete_episode")
    assert (await service.claim_pending(limit=1))[0].id == delete_row.id
    await service.fail(delete_row, RuntimeError("content and token must not leak"))
    assert "token" not in (delete_row.last_error or "")
    await MemoryService(session).delete(memory.id)
    assert not list((await session.scalars(select(GraphOutbox))).all())


def test_outbox_validates_contract_and_compiles_skip_locked():
    with pytest.raises(ValueError):
        GraphOutboxService.validate_operation("bad")
    with pytest.raises(ValueError):
        GraphOutboxService.validate_state("bad")
    with pytest.raises(ValueError):
        GraphOutboxService.claim_statement(limit=0)
    with pytest.raises(ValueError):
        GraphOutboxService.claim_statement(limit=1, at=datetime(2026, 1, 1))
    statement = GraphOutboxService.claim_statement(limit=2)
    compiled = str(statement.compile(dialect=postgresql.dialect()))
    assert "FOR UPDATE SKIP LOCKED" in compiled


@pytest.mark.asyncio
async def test_listing_pending_work_does_not_lock_worker_rows(session):
    memory = await MemoryService(session).create(MemoryCreate(kind="episode", content="list only"))
    await MemoryService(session).confirm(memory.id)
    service = GraphOutboxService(session)

    rows = await service.list_pending()

    assert len(rows) == 1
    statement = GraphOutboxService.pending_statement(limit=1)
    assert "FOR UPDATE" not in str(statement.compile(dialect=postgresql.dialect()))


@pytest.mark.asyncio
async def test_outbox_respects_availability_and_transition_state(session):
    memory = await MemoryService(session).create(MemoryCreate(kind="episode", content="later"))
    await MemoryService(session).confirm(memory.id)
    service = GraphOutboxService(session)
    row = await service.enqueue(memory.id)
    future = datetime.now(UTC) + timedelta(hours=1)
    row.available_at = future
    await session.flush()

    assert await service.claim_pending(at=datetime.now(UTC)) == []
    with pytest.raises(ValueError, match="processing"):
        await service.mark_success(row)

    claimed = await service.claim_pending(at=future + timedelta(seconds=1))
    assert claimed == [row]
    await service.fail(row, RuntimeError("never persisted"))
    await service.requeue(row, available_at=future + timedelta(hours=1))
    assert row.state == "pending" and row.last_error is None
