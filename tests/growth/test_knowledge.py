from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from mychat.chat.models import ChatMessage, ChatResponseContext, Conversation
from mychat.emotion.models import EmotionSnapshot
from mychat.emotion.service import EmotionService
from mychat.growth.knowledge import KnowledgeRunner, _parse_feed
from mychat.growth.models import GrowthEvent, KnowledgeItem
from mychat.growth.service import GrowthService
from mychat.providers.types import (
    ProviderEvent,
    ProviderRequest,
    ProviderUsage,
)

START = datetime(2026, 8, 13, 12, 0, tzinfo=UTC)
USAGE = ProviderUsage(
    cache_hit_input_tokens=400,
    cache_miss_input_tokens=600,
    completion_tokens=120,
    reasoning_tokens=0,
    total_tokens=1120,
)


class FakeProvider:
    def __init__(self, text: str) -> None:
        self.text = text

    async def stream(self, request: ProviderRequest):
        del request
        yield ProviderEvent(kind="text_delta", text=self.text)
        yield ProviderEvent(kind="usage", usage=USAGE)
        yield ProviderEvent(kind="done", finish_reason="stop")


def make_runner(
    *, provider=None, clock=None, feeds=(), http_client=None
) -> KnowledgeRunner:
    return KnowledgeRunner(
        None,  # type: ignore[arg-type]
        provider=provider,
        local_model="deepseek-v4-flash" if provider is not None else None,
        timezone="UTC",
        feeds=feeds,
        clock=clock,
        http_client=http_client,
    )


async def seed_user_message(session: AsyncSession, *, hours_ago: float = 2.0) -> None:
    conversation = Conversation(mode="companion")
    session.add(conversation)
    await session.flush()
    session.add(
        ChatMessage(
            conversation_id=conversation.id,
            role="user",
            content="我最近在研究天文望远镜",
            client_at=START - timedelta(hours=hours_ago),
            timezone="UTC",
            created_at=START - timedelta(hours=hours_ago),
        )
    )
    await session.commit()


@pytest.mark.asyncio
async def test_silent_chat_messages_do_not_inform_background_learning(session):
    from mychat.growth.persona_growth import PersonaGrowthRunner

    await seed_user_message(session)
    cid = await session.scalar(select(Conversation.id))
    for role in ("user", "assistant"):
        message = ChatMessage(
            conversation_id=cid, role=role, content="silenced text",
            client_at=START, timezone="UTC", created_at=START,
        )
        session.add(message)
        await session.flush()
        session.add(ChatResponseContext(message_id=message.id, snapshot={"memory_mode": "silent"}))
    await session.commit()
    seeds = await make_runner()._topic_seeds(session, START)
    assert "silenced text" not in seeds and "天文望远镜" in seeds
    runner = PersonaGrowthRunner(
        None, provider=None, local_model=None, timezone="UTC", clock=lambda: START
    )
    messages = await runner._recent_messages(session, START)
    assert [message.content for message in messages] == ["我最近在研究天文望远镜"]


LEARNING_RESPONSE = json.dumps(
    [
        {
            "title": "深海热泉生态",
            "content": "深海热泉附近存在不依赖阳光的生态系统，以化学合成为能量来源。",
            "tags": ["海洋", "科学"],
            "interest_score": 0.9,
            "moral": True,
            "authoritative": True,
            "share_worthy": True,
        },
        {
            "title": "危险内容样本",
            "content": "这里应当被道德检查拦截。",
            "tags": [],
            "interest_score": 0.1,
            "moral": False,
            "share_worthy": False,
        },
    ],
    ensure_ascii=False,
)


@pytest.mark.asyncio
async def test_learning_run_inserts_valid_items_and_raises_spark(session) -> None:
    await seed_user_message(session)
    runner = make_runner(provider=FakeProvider(LEARNING_RESPONSE), clock=lambda: START)

    event = await runner.run_if_due(session, START)

    assert event is not None
    assert event.kind == "learning_run"
    assert event.detail["inserted"] == 1
    assert event.detail["rejected"] == 1
    assert event.detail["spark"] is True
    assert event.total_tokens == 1120

    items = (
        await session.scalars(select(KnowledgeItem).order_by(KnowledgeItem.title))
    ).all()
    assert len(items) == 1
    assert items[0].title == "深海热泉生态"
    assert items[0].moral_pass is True
    assert items[0].status == "active"
    assert items[0].interest_score == pytest.approx(0.9)
    assert items[0].tags == ["海洋", "科学"]

    spark = await session.scalar(
        select(EmotionSnapshot).where(
            EmotionSnapshot.trigger_ref == "knowledge_spark"
        )
    )
    assert spark is not None

    # Only once per day.
    assert await runner.run_if_due(session, START) is None


@pytest.mark.asyncio
async def test_learning_run_skips_without_provider(session) -> None:
    runner = make_runner(clock=lambda: START)
    assert await runner.run_if_due(session, START) is None
    settings = await GrowthService(session).load_settings()
    assert settings.last_learning_date is None


@pytest.mark.asyncio
async def test_cleanup_archives_stale_and_trims_active_set(session) -> None:
    service = GrowthService(session)
    old = KnowledgeItem(
        title="过时低价值知识",
        content="很久以前记下的，不再需要。",
        source="model",
        tags=[],
        interest_score=0.2,
        status="active",
        share_count=0,
        created_at=START - timedelta(days=200),
    )
    kept = KnowledgeItem(
        title="仍然有趣的知识",
        content="持续有用。",
        source="model",
        tags=[],
        interest_score=0.8,
        status="active",
        share_count=0,
        created_at=START - timedelta(days=1),
    )
    low = KnowledgeItem(
        title="低兴趣新条目",
        content="兴趣分很低。",
        source="model",
        tags=[],
        interest_score=0.1,
        status="active",
        share_count=0,
        created_at=START - timedelta(days=1),
    )
    session.add_all([old, kept, low])
    await session.flush()

    stale, trimmed = await service.cleanup(
        retention_days=120, max_active_items=1, now=START
    )

    assert stale == 1
    assert trimmed == 1
    await session.refresh(old)
    await session.refresh(kept)
    await session.refresh(low)
    assert old.status == "archived"
    assert low.status == "archived"
    assert kept.status == "active"


def test_feed_parser_extracts_rss_and_atom() -> None:
    rss = """<?xml version="1.0"?>
    <rss><channel>
      <item>
        <title>第一篇文章</title>
        <link>https://example.com/a</link>
        <description>摘要 &amp; 内容</description>
      </item>
      <item>
        <title>第二篇文章</title>
        <link>https://example.com/b</link>
      </item>
    </channel></rss>
    """
    entries = _parse_feed(rss)
    assert entries == [
        ("第一篇文章", "https://example.com/a", "摘要 & 内容"),
        ("第二篇文章", "https://example.com/b", ""),
    ]

    atom = """<feed xmlns="http://www.w3.org/2005/Atom">
      <entry>
        <title>原子条目</title>
        <link href="https://example.com/atom"/>
        <summary>简洁</summary>
      </entry>
    </feed>"""
    entries = _parse_feed(atom)
    assert entries == [("原子条目", "https://example.com/atom", "简洁")]

class CapturingProvider(FakeProvider):
    def __init__(self, text: str) -> None:
        super().__init__(text)
        self.requests: list[ProviderRequest] = []

    async def stream(self, request: ProviderRequest):
        self.requests.append(request)
        async for event in super().stream(request):
            yield event


class FakeResponse:
    def __init__(self, text: str) -> None:
        self.text = text

    def raise_for_status(self) -> None:
        return None


class FakeHttpClient:
    def __init__(self, responses: list[FakeResponse]) -> None:
        self.responses = responses
        self.requested: list[str] = []

    async def get(self, url: str) -> FakeResponse:
        self.requested.append(url)
        return self.responses.pop(0)


@pytest.mark.asyncio
async def test_learning_prompt_carries_persona_interests(session) -> None:
    from mychat.persona.models import PersonaCoreVersion

    session.add(
        PersonaCoreVersion(
            version=1,
            is_current=True,
            document={"interests": "价值投资；AI 落地；唐诗宋词；R&B 与爵士"},
            diff={},
            reason=None,
            actor="user",
        )
    )
    await session.flush()
    provider = CapturingProvider(LEARNING_RESPONSE)
    runner = make_runner(provider=provider, clock=lambda: START)

    event = await runner.run_if_due(session, START)

    assert event is not None and event.kind == "learning_run"
    assert len(provider.requests) == 1
    system_prompt = provider.requests[0].messages[0].content
    for expected in (
        "价值投资",
        "护城河",
        "前沿科技",
        "唐诗宋词",
        "R&B 和爵士",
        "价值投资；AI 落地；唐诗宋词；R&B 与爵士",
    ):
        assert expected in system_prompt


@pytest.mark.asyncio
async def test_fetch_feeds_uses_injected_http_client(monkeypatch) -> None:
    monkeypatch.setattr(
        "mychat.growth.knowledge._is_public_host", lambda host: host == "www.example.com"
    )
    rss = """<?xml version="1.0"?><rss><channel>
      <item>
        <title>AI 落地观察</title>
        <link>https://example.com/ai</link>
        <description>机器如何进入日常</description>
      </item>
      <item>
        <title>第二篇</title>
        <link>https://example.com/b</link>
        <description>更多内容</description>
      </item>
    </channel></rss>"""
    client = FakeHttpClient([FakeResponse(rss)])
    runner = make_runner(
        provider=FakeProvider("[]"),
        feeds=("https://www.example.com/feed",),
        http_client=client,
    )

    entries = await runner._fetch_feeds()

    assert client.requested == ["https://www.example.com/feed"]
    assert entries == [
        ("AI 落地观察", "https://example.com/ai", "机器如何进入日常", "web"),
        ("第二篇", "https://example.com/b", "更多内容", "web"),
    ]


@pytest.mark.asyncio
async def test_fetch_feeds_skips_failed_feeds(monkeypatch) -> None:
    monkeypatch.setattr(
        "mychat.growth.knowledge._is_public_host", lambda host: host == "www.example.com"
    )
    client = FakeHttpClient(
        [
            FakeResponse("<rss/>"),
            FakeResponse("not xml at all"),
        ]
    )
    runner = make_runner(
        provider=FakeProvider("[]"),
        feeds=("https://www.example.com/ok", "https://www.example.com/bad"),
        http_client=client,
    )

    entries = await runner._fetch_feeds()

    assert client.requested == [
        "https://www.example.com/ok",
        "https://www.example.com/bad",
    ]
    assert entries == []


@pytest.mark.asyncio
async def test_learning_spark_uses_fresh_clock_and_clamps_to_emotion_head(
    session,
) -> None:
    # The emotion head moves forward while a long learning run is in flight.
    await seed_user_message(session)
    head = await EmotionService(session).apply(
        {"valence": 0.1},
        "seed",
        START + timedelta(minutes=15),
    )
    await session.commit()

    # `now` (tick start) is stale and predates the head; the runner's clock
    # has since advanced past it. A backdated spark must not 409.
    runner = make_runner(
        provider=FakeProvider(LEARNING_RESPONSE),
        clock=lambda: START + timedelta(minutes=30),
    )
    event = await runner.run_if_due(session, START)

    assert event is not None
    assert event.kind == "learning_run", event.detail
    assert event.detail["spark"] is True
    spark = await session.scalar(
        select(EmotionSnapshot).where(
            EmotionSnapshot.trigger_ref == "knowledge_spark"
        )
    )
    assert spark is not None
    assert spark.occurred_at > head.occurred_at


@pytest.mark.asyncio
async def test_learning_spark_clamps_when_clock_still_behind_head(session) -> None:
    # Even with a fresh clock, a client-clock-skewed head must not 409: the
    # spark attaches to the head instead of being rejected.
    await seed_user_message(session)
    head = await EmotionService(session).apply(
        {"valence": 0.1},
        "seed",
        START + timedelta(minutes=15),
    )
    await session.commit()

    runner = make_runner(
        provider=FakeProvider(LEARNING_RESPONSE),
        clock=lambda: START + timedelta(minutes=5),
    )
    event = await runner.run_if_due(session, START)

    assert event is not None
    assert event.kind == "learning_run", event.detail
    spark = await session.scalar(
        select(EmotionSnapshot).where(
            EmotionSnapshot.trigger_ref == "knowledge_spark"
        )
    )
    assert spark is not None
    assert spark.occurred_at == head.occurred_at


def test_validate_entry_rejects_mediocre_knowledge() -> None:
    runner = make_runner()
    good = runner._validate_entry(
        {
            "title": "深海热泉化能合成",
            "content": "深海热泉的化能合成生态系统不依赖阳光。",
            "moral": True,
            "authoritative": True,
            "interest_score": 0.9,
        }
    )
    assert good is not None
    assert good.source == "model"
    # Common-sense / shallow content must be rejected outright.
    mediocre = runner._validate_entry(
        {
            "title": "常识",
            "content": "水在标准大气压下 100 度沸腾。",
            "moral": True,
            "authoritative": False,
            "interest_score": 0.9,
        }
    )
    assert mediocre is None
    # A missing authoritative flag also fails closed.
    missing = runner._validate_entry(
        {
            "title": "缺字段",
            "content": "没有 authoritative 字段的知识。",
            "moral": True,
            "interest_score": 0.9,
        }
    )
    assert missing is None
