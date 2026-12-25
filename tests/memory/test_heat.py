from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import select

from mychat.db import Base, Database
from mychat.memory.embedding import EmbeddingProvider
from mychat.memory.heat import heat_tier
from mychat.memory.models import Memory, MemoryEmbedding
from mychat.memory.retrieval import MAX_CANDIDATES, RecallQuery
from mychat.memory.schemas import MemoryCreate
from mychat.memory.service import MemoryService
from mychat.temporal.service import as_utc


@pytest.mark.asyncio
async def test_heat_decays_independently_of_retention_and_read_only_queries(session, monkeypatch):
    now = datetime.now(UTC)
    monkeypatch.setattr("mychat.memory.service._now", lambda: now)
    service = MemoryService(session)
    item = await service.create(MemoryCreate(kind="fact", content="tea ceremony", tier="long"), auto_confirm=True)
    assert await service.recall("tea") == [item]
    assert item.recall_count == 0
    assert item.last_recalled_at is None
    assert heat_tier(item, now) == "warm"

    await service.record_usage([item.id, str(item.id)], now=now)
    assert item.recall_count == 1
    assert as_utc(item.last_recalled_at) == now
    assert heat_tier(item, now) == "hot"
    assert await service.list(heat_tier="hot") == [item]
    now += timedelta(days=7)
    assert heat_tier(item, now) == "warm"
    assert await service.list(heat_tier="warm") == [item]
    await service.record_usage([item.id], now=now)
    await service.record_usage([item.id], now=now - timedelta(days=1))
    assert item.recall_count == 3
    assert as_utc(item.last_recalled_at) == now
    now += timedelta(days=13)
    assert heat_tier(item, now) == "hot"
    assert await service.list(heat_tier="hot") == [item]
    now += timedelta(days=17)
    assert heat_tier(item, now) == "cold"
    assert await service.recall("tea", heat_tier="cold") == [item]
    assert await service.list(heat_tier="cold") == [item]
    assert item.tier == "long"
    await service.record_usage([item.id], now=now)
    assert heat_tier(item, now) == "hot"
    assert item.recall_count == 4


@pytest.mark.asyncio
async def test_usage_rejects_replaced_pending_future_and_archived_records(session):
    service = MemoryService(session)
    old = await service.create(MemoryCreate(kind="fact", content="tea"), auto_confirm=True)
    pending = await service.revise(old.id, content="coffee")
    archived = await service.create(MemoryCreate(kind="fact", content="tea break"), auto_confirm=True)
    future = await service.create(
        MemoryCreate(kind="fact", content="tea garden", valid_from=datetime.now(UTC) + timedelta(days=1)),
        auto_confirm=True,
    )
    await service.archive(archived.id)
    items = [old, pending, archived, future]
    await service.record_usage([item.id for item in items])
    assert all(item.recall_count == 0 for item in items)
    assert await service.recall("tea") == []
    await service.confirm(pending.id)
    assert await service.recall("coffee") == [pending]
    await service.delete(pending.id)
    assert await service.recall("coffee") == []


@pytest.mark.asyncio
async def test_cold_requires_stronger_evidence_and_unrelated_queries_can_abstain(session):
    service = MemoryService(session)
    old = datetime.now(UTC) - timedelta(days=42)
    memory = await service.create(
        MemoryCreate(kind="fact", tier="long", valid_from=old, content="用户的专业是海洋工程"),
        auto_confirm=True,
    )
    assert await service.recall("南极考察站海拔多少？") == []
    assert await service.recall("哪些海洋动物会发光？") == []
    assert await service.recall("你还记得我的专业吗？") == [memory]
    assert await service.recall("海洋工程") == [memory]
    assert await service.recall("   ") == []
    assert await service.recall("你还记得吗？") == []


@pytest.mark.asyncio
async def test_bounded_candidates_retain_old_exact_match(session):
    now = datetime.now(UTC)
    rows = [
        Memory(
            kind="fact", tier="long", content=f"tea history {i}", normalized_content=f"tea history {i}",
            status="confirmed", valid_from=now,
        )
        for i in range(MAX_CANDIDATES + 10)
    ]
    session.add_all(rows)
    old = await MemoryService(session).create(
        MemoryCreate(kind="fact", tier="long", valid_from=now - timedelta(days=45), content="tea garden"),
        auto_confirm=True,
    )
    parsed = RecallQuery.parse("tea garden")
    candidates = (await session.scalars(parsed.candidates([]))).all()
    assert len(candidates) == MAX_CANDIDATES
    assert candidates[0] == old
    assert await MemoryService(session).recall("tea garden") == [old]


@pytest.mark.asyncio
async def test_generic_preference_phrases_and_partial_words_do_not_match_unrelated_topics(session):
    service = MemoryService(session)
    music = await service.create(
        MemoryCreate(kind="preference", content="我喜欢在下雨天听钢琴曲"), auto_confirm=True
    )
    await service.create(MemoryCreate(kind="preference", content="我喜欢抹茶蛋糕"), auto_confirm=True)
    await service.create(MemoryCreate(kind="fact", content="明日是周一"), auto_confirm=True)
    await service.create(MemoryCreate(kind="fact", content="team captain"), auto_confirm=True)
    assert await service.recall("我喜欢下雨天听什么？") == [music]
    assert len(await service.recall("我喜欢什么？")) == 2
    assert await service.recall("我的生日是什么？") == []
    assert await service.recall("tea") == []


@pytest.mark.asyncio
async def test_preference_outweighs_recent_logs_but_general_questions_can_abstain(session):
    service = MemoryService(session)
    preference = await service.create(
        MemoryCreate(
            kind="preference", tier="long", content="我喜欢在周末看喜剧片",
            valid_from=datetime.now(UTC) - timedelta(days=120),
        ), auto_confirm=True,
    )
    log = await service.create(MemoryCreate(kind="episode", content="周末散步一小时"), auto_confirm=True)
    await service.record_usage([log.id])
    assert await service.recall("周末的时候我喜欢看哪类电影？") == [preference]
    assert await service.recall("周末的公交票价是多少？") == []


@pytest.mark.asyncio
async def test_long_message_never_becomes_an_unbounded_sql_pattern(session):
    service = MemoryService(session)
    old = await service.create(MemoryCreate(kind="fact", content="tea ceremony"), auto_confirm=True)
    assert await service.recall("a" * 75000) == []
    assert await service.recall("a" * 75000 + " tea ceremony?") == [old]
    assert await service.recall("日记" * 25000 + " tea ceremony?") == [old]


@pytest.mark.asyncio
async def test_embedding_boundaries_and_mismatched_models(session):
    class StubEmbedding(EmbeddingProvider):
        calls = []

        async def embed_with_model(self, texts):
            self.calls.extend(texts)
            return self.model, [[1.0, 0.0]]

    provider = StubEmbedding(model="embed-test")
    service = MemoryService(session, embedding_provider=provider)
    for data in (
        MemoryCreate(kind="fact", content="secret tea", privacy="private_local"),
        MemoryCreate(kind="boundary", content="sensitive tea"),
    ):
        await service.create(data, auto_confirm=True)
    assert await service.recall("tea") == []
    assert len(await service.recall("tea", cloud_safe=False)) == 2
    assert provider.calls == []
    item = await service.create(MemoryCreate(kind="fact", content="hot beverage"), auto_confirm=True)
    assert await service.recall("tea") == [item]
    assert provider.calls == ["hot beverage", "tea"]
    provider.model = "other-model"
    assert await service.recall("tea") == []
    assert await service.recall("beverage") == [item]
    row = await session.scalar(select(MemoryEmbedding))
    assert row.memory_id == item.id and row.model == "embed-test"


@pytest.mark.asyncio
async def test_delete_also_removes_embedding_on_desktop_sqlite():
    db = Database("sqlite+aiosqlite:///:memory:")
    try:
        async with db.engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)
            await connection.exec_driver_sql("PRAGMA foreign_keys=OFF")
        async with db.session() as session:
            service = MemoryService(session, embedding_provider=EmbeddingProvider())
            item = await service.create(MemoryCreate(kind="fact", content="tea"), auto_confirm=True)
            assert await session.scalar(select(MemoryEmbedding)) is not None
            await service.delete(item.id)
            assert await session.scalar(select(MemoryEmbedding)) is None
    finally:
        await db.dispose()


class SemanticProbe(EmbeddingProvider):
    def __init__(self):
        super().__init__(model="probe")

    async def embed_with_model(self, texts):
        return self.model, [[1.0, 0.0] for text in texts]


async def _synthetic_vector(session, text, vector, *, days=1, privacy="cloud", status="confirmed"):
    row = Memory(
        kind="fact", tier="long", content=text, normalized_content=text,
        status=status, privacy=privacy, valid_from=datetime.now(UTC) - timedelta(days=days),
    )
    session.add(row)
    await session.flush()
    session.add(MemoryEmbedding(memory_id=row.id, model="probe", embedding=vector, dim=len(vector)))
    return row


@pytest.mark.asyncio
async def test_semantic_candidates_are_independent_of_recent_lexical_window(session):
    old = await _synthetic_vector(session, "旧居在浦东", [1.0, 0.0], days=100)
    for i in range(MAX_CANDIDATES + 5):
        await _synthetic_vector(session, f"备忘录编号{i}", [0.0, 1.0])
    await _synthetic_vector(session, "敏感信息", [1.0, 0.0], privacy="private_local")
    await _synthetic_vector(session, "作废的旧地址", [1.0, 0.0], status="superseded")
    await _synthetic_vector(session, "损坏数据", ["invalid", "vector"])
    service = MemoryService(session, embedding_provider=SemanticProbe())
    assert await service.recall("最初住在哪里？") == [old]
    assert await service.recall("最初住在哪里？", cloud_safe=False) == []
    assert await service.recall("最初住在哪里？", heat_tier="warm") == []


@pytest.mark.asyncio
async def test_moderate_similarity_needs_clear_lead_over_another_candidate(session):
    target = await _synthetic_vector(session, "旧居在浦东", [0.64, 0.77], days=100)
    service = MemoryService(session, embedding_provider=SemanticProbe())
    assert await service.recall("最初住在哪里？") == []
    await _synthetic_vector(session, "喜欢背包旅行", [0.0, 1.0])
    assert await service.recall("最初住在哪里？") == [target]
    await _synthetic_vector(session, "出生地在南京", [0.62, 0.78])
    assert await service.recall("最初住在哪里？") == []


@pytest.mark.asyncio
async def test_semantic_scan_includes_middle_even_when_larger_than_cache(session, monkeypatch):
    monkeypatch.setattr("mychat.memory.vector_search._MAX_ROWS", 4)
    rows = [
        await _synthetic_vector(session, f"事例{i}", [1.0, 0.0], days=i)
        for i in range(1, 9)
    ]
    service = MemoryService(session, embedding_provider=SemanticProbe())
    found = await service.recall("最初住在哪里？")
    assert set(found) == set(rows)
