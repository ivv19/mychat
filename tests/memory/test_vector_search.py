"""Coverage, cache coherency and provenance of hybrid recall."""

from datetime import UTC, datetime, timedelta
from uuid import UUID

import pytest
from sqlalchemy import text, update

from mychat.db import Base, Database
from mychat.memory import vector_search
from mychat.memory.models import Memory, MemoryEmbedding
from mychat.memory.service import MemoryService


class Probe:
    model = "probe"
    enabled = True

    async def embed_with_model(self, texts):
        return self.model, [[1.0, 0.0] for _ in texts]


async def seed(session, *, number=1, vector=(1.0, 0.0), days=1):
    row = Memory(
        id=UUID(int=number), kind="fact", tier="long", content=f"tea {number}",
        normalized_content=f"tea {number}", status="confirmed", privacy="cloud",
        valid_from=datetime.now(UTC) - timedelta(days=days),
    )
    session.add(row)
    await session.flush()
    session.add(MemoryEmbedding(memory_id=row.id, embedding=list(vector), model="probe", dim=2))
    await session.flush()
    return row


async def test_trace_records_only_selected_evidence_and_clears_on_miss(session):
    row = await seed(session)
    await seed(session, number=2, vector=(0.0, 1.0))
    trace = {}
    service = MemoryService(session, embedding_provider=Probe())
    for query, reason in (("coffee", "semantic"), ("tea", "hybrid")):
        assert await service.recall(query, limit=1, trace=trace) == [row]
        assert trace == {row.id: reason}
    assert await service.recall("tea 1", cloud_safe=False, trace=trace) == [row]
    assert trace == {row.id: "lexical"}
    assert await service.recall("", trace=trace) == []
    assert trace == {}


@pytest.mark.parametrize("cache_rows", [4, 4096])
async def test_chronological_middle_has_no_semantic_blind_spot(session, monkeypatch, cache_rows):
    monkeypatch.setattr(vector_search, "_MAX_ROWS", cache_rows)
    now = datetime.now(UTC)
    # 1,024 on each end hid the middle row in the former scan.
    records = [
        dict(
            id=UUID(int=i), kind="fact", tier="long", content=f"entry {i}",
            normalized_content=f"entry {i}", status="confirmed", privacy="cloud",
            valid_from=now - timedelta(minutes=i),
        ) for i in range(1, 2050)
    ]
    await session.execute(Memory.__table__.insert(), records)
    await session.execute(MemoryEmbedding.__table__.insert(), [
        dict(memory_id=row["id"], model="probe", dim=2,
             embedding=[1.0, 0.0] if i == 1025 else [0.0, 1.0])
        for i, row in enumerate(records, start=1)
    ])
    for _ in range(2):
        trace = {}
        service = MemoryService(session, embedding_provider=Probe())
        result = await service.recall("coffee", trace=trace)
        assert [r.id for r in result] == [UUID(int=1025)]
        assert trace == {UUID(int=1025): "semantic"}


async def test_cache_reuses_decoded_vectors_but_rechecks_filters(session, monkeypatch):
    row = await seed(session, days=100)
    other = await seed(session, number=2, vector=(0.0, 1.0))
    service = MemoryService(session, embedding_provider=Probe())
    assert await service.recall("coffee") == [row]
    with monkeypatch.context() as patch:
        def unexpected_decode(*args):
            raise AssertionError("expected an existing vector index")
        patch.setattr(vector_search._Vectors, "extend", unexpected_decode)
        await service.record_usage([row.id])
        assert await service.recall("coffee") == [row]
    assert await service.recall("coffee", heat_tier="hot") == [row]
    assert await service.recall("coffee", heat_tier="warm") == []
    for name, value in (
        ("privacy", "private_local"), ("kind", "boundary"), ("status", "archived"),
        ("valid_to", datetime.now(UTC)), ("valid_from", datetime.now(UTC) + timedelta(days=1))
    ):
        old = getattr(row, name)
        setattr(row, name, value)
        assert await service.recall("coffee") == []
        setattr(row, name, old)
        assert await service.recall("coffee") == [row]
    pending = await service.revise(row.id, content="new recipe")
    assert await service.recall("coffee") == []
    await service.confirm(pending.id)
    assert await service.recall("coffee") == [pending]
    await service.delete(pending.id)
    assert await service.recall("coffee") == []
    assert await service.recall("tea") == [other]


async def test_embedding_change_rollback_and_repeated_update_are_visible(session):
    await seed(session)
    await session.commit()
    service = MemoryService(session, embedding_provider=Probe())
    assert len(await service.recall("coffee")) == 1
    for vector, found in (([0.0, 1.0], 0), ([1.0, 0.0], 1), ([0.0, 1.0], 0)):
        # Keep row identity and timestamps fixed, including inside a savepoint.
        await session.execute(
            update(MemoryEmbedding).values(embedding=vector, updated_at=MemoryEmbedding.updated_at)
        )
        assert len(await service.recall("coffee")) == found
        async with session.begin_nested() as savepoint:
            await session.execute(update(MemoryEmbedding).values(embedding=[0.0, 1.0]))
            assert await service.recall("coffee") == []
            await savepoint.rollback()
        assert len(await service.recall("coffee")) == found
        await session.rollback()
        assert len(await service.recall("coffee")) == 1


async def test_cache_isolated_between_databases_and_external_writer(tmp_path):
    url = f"sqlite+aiosqlite:///{(tmp_path / 'one.db').as_posix()}"
    db1, db2, writer = Database(url), Database("sqlite+aiosqlite:///:memory:"), Database(url)
    try:
        for db, vector in ((db1, [1.0, 0.0]), (db2, [0.0, 1.0])):
            async with db.engine.begin() as conn:
                await conn.run_sync(Base.metadata.create_all)
            async with db.session() as session:
                await seed(session, vector=vector)
                await session.commit()
        for db, expected in ((db1, 1), (db2, 0), (db1, 1)):
            async with db.session() as session:
                result = await MemoryService(session, embedding_provider=Probe()).recall("coffee")
                assert len(result) == expected
        async with writer.engine.begin() as conn:
            await conn.execute(update(MemoryEmbedding).values(embedding=[0.0, 1.0]))
        async with db1.session() as session:
            assert not await MemoryService(session, embedding_provider=Probe()).recall("coffee")
    finally:
        for db in (db1, db2, writer):
            await db.dispose()


async def test_read_only_connection_can_still_search(session):
    row = await seed(session)
    await session.commit()
    await session.execute(text("PRAGMA query_only=ON"))
    try:
        assert await MemoryService(session, embedding_provider=Probe()).recall("coffee") == [row]
    finally:
        await session.execute(text("PRAGMA query_only=OFF"))
