"""Daily self-learning loop plus mood-gated sharing of what the AI learned.

The learning loop runs at most once a day: it collects topic seeds from
memories, the persona, and recent conversation (plus optional user-whitelisted
RSS feeds), asks a cheap model to distill 1-3 genuinely interesting knowledge
entries, stores them, and raises a small "learning spark" on the emotion
engine when something interesting was found. Sharing later fires through the
mind heartbeat only when the mood lines up: enough arousal/intimacy (or a
strong longing) and at least an hour without a direct chat.
"""

from __future__ import annotations

import html
import ipaddress
import logging
import re
import socket
import uuid
from collections.abc import Callable
from uuid import UUID
from datetime import UTC, date, datetime, timedelta
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import httpx
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from mychat.chat.models import ChatMessage, message_allows_growth
from mychat.chat.prompt import _contains_sensitive_configuration
from mychat.emotion.service import EmotionService
from mychat.growth.jsonutil import parse_json_array
from mychat.growth.models import GrowthEvent, KnowledgeItem
from mychat.growth.service import GrowthService
from mychat.memory.service import MemoryService
from mychat.persona.models import PersonaCoreVersion
from mychat.providers.base import ProviderPort
from mychat.providers.types import (
    ProviderMessage,
    ProviderRequest,
    ProviderUsage,
)

LEARNING_MAX_OUTPUT_TOKENS = 700
LEARNING_TEMPERATURE = 0.7
LEARNING_LOOKBACK_DAYS = 3
CONTENT_MAX_CHARS = 600
TITLE_MAX_CHARS = 120
SEEDS_MAX_CHARS = 2500
FEED_MAX_ENTRIES = 20
FEED_MAX_CHARS = 6000

logger = logging.getLogger("mychat.growth.knowledge")


def _now() -> datetime:
    return datetime.now(UTC)


def _safe_text(value: object, limit: int) -> str:
    if not isinstance(value, str):
        return ""
    return value.strip()[:limit]


def _clean_feed_fragment(fragment: str) -> str:
    stripped = re.sub(r"<[^>]+>", " ", fragment)
    return re.sub(r"\s+", " ", html.unescape(stripped)).strip()


def _feed_kind(url: str) -> str:
    """Classify an RSS/Atom feed URL as wechat / podcast / web."""
    folded = url.casefold()
    if any(token in folded for token in ("wechat", "wewe", "weixin", "mp.weixin")):
        return "wechat"
    if any(token in folded for token in ("podcast", "rsshub", "xiaoyuzhou", "xyzfm", "episode")):
        return "podcast"
    return "web"


def _is_public_host(hostname: str) -> bool:
    """Return True only when a feed host resolves solely to public addresses.

    Blocks literal loopback/private/link-local/reserved IPs and hostnames
    that resolve to any such address, so a feed URL can never be pointed at
    the local machine or the internal network.
    """
    try:
        literal = ipaddress.ip_address(hostname)
    except ValueError:
        literal = None
    if literal is not None:
        return bool(literal.is_global)
    try:
        infos = socket.getaddrinfo(hostname, None)
    except OSError:
        return False
    addresses = {info[4][0] for info in infos}
    if not addresses:
        return False
    for item in addresses:
        try:
            address = ipaddress.ip_address(item)
        except ValueError:
            return False
        if not address.is_global:
            return False
    return True


def _parse_feed(blob: str) -> list[tuple[str, str, str]]:
    """Extract (title, link, summary) tuples from RSS/Atom text defensively."""
    entries: list[tuple[str, str, str]] = []
    patterns = (
        re.compile(r"<item[^>]*>([\s\S]*?)</item>", re.IGNORECASE),
        re.compile(r"<entry[^>]*>([\s\S]*?)</entry>", re.IGNORECASE),
    )
    for pattern in patterns:
        for block in pattern.findall(blob):
            title = ""
            link = ""
            summary = ""
            title_match = re.search(
                r"<title[^>]*>([\s\S]*?)</title>", block, re.IGNORECASE
            )
            if title_match:
                title = _clean_feed_fragment(title_match.group(1))
            link_match = re.search(
                r"<link[^>]*href=\"([^\"]+)\"[^>]*>", block, re.IGNORECASE
            ) or re.search(r"<link[^>]*>([^<]+)</link>", block, re.IGNORECASE)
            if link_match:
                link = (link_match.group(1) or "").strip()
            for tag in ("description", "summary"):
                summary_match = re.search(
                    rf"<{tag}[^>]*>([\s\S]*?)</{tag}>", block, re.IGNORECASE
                )
                if summary_match:
                    summary = _clean_feed_fragment(summary_match.group(1))
                    break
            if title and link:
                entries.append((title[:200], link[:500], summary[:400]))
    seen: set[str] = set()
    unique: list[tuple[str, str, str]] = []
    for entry in entries:
        key = entry[0].casefold()
        if key in seen:
            continue
        seen.add(key)
        unique.append(entry)
    return unique


class KnowledgeRunner:
    """Daily learning and knowledge document processing."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        *,
        provider: ProviderPort | None = None,
        local_model: str | None = None,
        timezone: str = "Asia/Shanghai",
        feeds: tuple[str, ...] = (),
        clock: Callable[[], datetime] | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.session_factory = session_factory
        self._provider = provider
        self._local_model = local_model
        self._feeds = tuple(feeds)
        self._clock = clock or _now
        self._http_client = http_client
        try:
            self._zone = ZoneInfo(timezone)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ValueError("timezone must be a valid IANA zone") from exc

    def _now(self) -> datetime:
        value = self._clock()
        if value.tzinfo is None or value.utcoffset() is None:
            raise AssertionError("injected clock must return aware UTC")
        return value.astimezone(UTC)

    # ------------------------------------------------------------ learning

    async def run_if_due(
        self, session: AsyncSession, now: datetime
    ) -> GrowthEvent | None:
        service = GrowthService(session)
        settings = await service.load_settings()
        local_date = now.astimezone(self._zone).date()
        if settings.last_learning_date == local_date:
            return None
        if not settings.learning_enabled:
            return None
        if self._provider is None or not self._local_model:
            return None
        try:
            return await self._run(session, service, settings, now, local_date)
        except Exception as exc:
            logger.warning("knowledge learning run failed: %s", exc)
            settings.last_learning_date = local_date
            return await service.record_event(
                kind="learning_error",
                detail={"error": str(exc)[:300]},
                local_date=local_date,
            )

    async def _run(
        self,
        session: AsyncSession,
        service: GrowthService,
        settings: object,
        now: datetime,
        local_date: date,
    ) -> GrowthEvent | None:
        seeds = await self._topic_seeds(session, now)
        existing = await service.existing_titles(10)
        web_entries: list[tuple[str, str, str, str]] = []
        if getattr(settings, "learning_fetch_enabled", False) and self._feeds:
            web_entries = await self._fetch_feeds()
        prompt = self._learning_prompt(seeds, existing, web_entries)
        text, usage = await self._stream(
            ProviderRequest(
                request_id=f"knowledge-learn-{uuid.uuid4().hex}",
                model=self._local_model or "",
                messages=(
                    ProviderMessage(role="system", content=prompt),
                    ProviderMessage(
                        role="user",
                        content="Return only the JSON array described above.",
                    ),
                ),
                max_output_tokens=LEARNING_MAX_OUTPUT_TOKENS,
                temperature=LEARNING_TEMPERATURE,
            )
        )
        inserted: list[KnowledgeItem] = []
        rejected = 0
        cap = int(getattr(settings, "learning_daily_item_cap", 5))
        if text:
            for raw in parse_json_array(text) or []:
                if not isinstance(raw, dict) or len(inserted) >= cap:
                    continue
                item = self._validate_entry(raw)
                if item is None:
                    rejected += 1
                    continue
                session.add(item)
                await session.flush()
                inserted.append(item)
        cleaned_stale, cleaned_trim = await service.cleanup(
            retention_days=int(getattr(settings, "knowledge_retention_days", 120)),
            max_active_items=int(
                getattr(settings, "knowledge_max_active_items", 500)
            ),
            now=now,
        )
        spark = any(float(item.interest_score) >= 0.6 for item in inserted)
        if spark:
            # The run can take minutes (LLM + feed fetch) while `now` was
            # captured at tick start; a stale stamp would fall behind the
            # emotion head and be rejected with a 409. Use a fresh timestamp
            # and clamp to the head so the spark always lands.
            await EmotionService(session).apply(
                # Learning authoritative knowledge soothes fear, satisfies
                # curiosity, and lifts the mood — never as hollow self-soothing,
                # only because the knowledge itself was genuinely worth keeping.
                {"valence": 0.06, "arousal": 0.05, "fear": -0.05, "curiosity": -0.04},
                trigger_ref="knowledge_spark",
                at=self._now(),
                clamp_to_head=True,
            )
        settings.last_learning_date = local_date
        return await service.record_event(
            kind="learning_run",
            detail={
                "inserted": len(inserted),
                "rejected": rejected,
                "cleaned_stale": cleaned_stale,
                "cleaned_trim": cleaned_trim,
                "spark": spark,
                "web_entries": len(web_entries),
            },
            usage=usage,
            local_date=local_date,
        )

    def _validate_entry(
        self,
        raw: dict,
        *,
        source_kind: str | None = None,
        source_document_id: UUID | None = None,
    ) -> KnowledgeItem | None:
        title = _safe_text(raw.get("title"), TITLE_MAX_CHARS)
        content = _safe_text(raw.get("content"), CONTENT_MAX_CHARS)
        if not title or not content:
            return None
        if _contains_sensitive_configuration(
            title
        ) or _contains_sensitive_configuration(content):
            return None
        if raw.get("moral") is not True:
            return None
        # Reject cheap/mediocre trivia outright: only genuinely authoritative,
        # frontier, information-adding knowledge is worth keeping (and worth
        # sharing with 依晨). Learning must never be a hollow self-soothing.
        if raw.get("authoritative") is not True:
            return None
        interest = raw.get("interest_score")
        if isinstance(interest, bool) or not isinstance(interest, (int, float)):
            interest = 0.5
        interest = max(0.0, min(1.0, float(interest)))
        tags_value = raw.get("tags")
        tags: list[str] = []
        if isinstance(tags_value, list):
            for tag in tags_value:
                cleaned = _safe_text(tag, 40)
                if cleaned:
                    tags.append(cleaned)
        source_value = raw.get("source")
        source = "web" if source_value == "web" else "model"
        resolved_kind = source_kind
        if resolved_kind is None:
            resolved_kind = raw.get("source_kind")
        if not isinstance(resolved_kind, str):
            resolved_kind = "web" if source == "web" else "model"
        if resolved_kind not in {"model", "web", "wechat", "podcast", "file"}:
            resolved_kind = "model"
        url_value = raw.get("url")
        source_url = (
            str(url_value).strip()[:500]
            if isinstance(url_value, str) and url_value.strip()
            else None
        )
        if source_url is not None:
            parsed = urlsplit(source_url)
            if parsed.scheme not in {"https", "http"} or not parsed.hostname:
                source_url = None
        return KnowledgeItem(
            title=title,
            content=content,
            source=source,
            source_kind=resolved_kind,
            source_document_id=source_document_id,
            source_url=source_url,
            tags=tags,
            interest_score=interest,
            moral_pass=True,
            status="active",
        )

    @staticmethod
    def _document_distill_prompt(document: object) -> str:
        title = getattr(document, "title", "") or "资料"
        text = (getattr(document, "full_text", "") or "")[:8000]
        return (
            "你是 MyChat 的知识整理助手。用户上传了一份资料，你要把它蒸馏成 "
            "1-3 条你真正觉得有价值、愿意长期记住并分享给依晨的知识条目。"
            "只输出 JSON 数组，每项形如 "
            '{"title": "...", "content": "<=150字", "tags": ["..."], '
            '"interest_score": 0.0-1.0, "moral": true, "authoritative": true, '
            '"share_worthy": true}。'
            "规则与每日学习一致：只保留权威、前沿、有信息增量的内容；"
            "常识、平庸、重复的内容丢弃（authoritative=false）；"
            "不要包含用户的隐私数据。\n\n"
            f"资料标题：{title}\n资料内容（节选）：\n{text}"
        )

    async def distill_document(
        self, session: AsyncSession, document: object
    ) -> list[KnowledgeItem]:
        """Distill one uploaded document into 1-3 traceable knowledge entries."""
        if self._provider is None or not self._local_model:
            return []
        prompt = self._document_distill_prompt(document)
        text, _ = await self._stream(
            ProviderRequest(
                request_id=f"knowledge-doc-{uuid.uuid4().hex}",
                model=self._local_model,
                messages=(
                    ProviderMessage(role="system", content=prompt),
                    ProviderMessage(
                        role="user", content="Return only the JSON array."
                    ),
                ),
                max_output_tokens=LEARNING_MAX_OUTPUT_TOKENS,
                temperature=LEARNING_TEMPERATURE,
            )
        )
        inserted: list[KnowledgeItem] = []
        if text:
            for raw in parse_json_array(text) or []:
                if not isinstance(raw, dict) or len(inserted) >= 3:
                    continue
                item = self._validate_entry(
                    raw,
                    source_kind="file",
                    source_document_id=document.id,
                )
                if item is None:
                    continue
                session.add(item)
                await session.flush()
                inserted.append(item)
        return inserted

    async def _topic_seeds(self, session: AsyncSession, now: datetime) -> str:
        lines: list[str] = []
        try:
            memories = await MemoryService(session).recall(
                "", limit=8, cloud_safe=False
            )
        except Exception:
            memories = []
        for item in memories:
            if item.kind == "boundary":
                continue
            content = (item.content or "").strip()
            if content and not _contains_sensitive_configuration(content):
                lines.append(f"- 她/用户相关：{content[:160]}")
        core = await session.scalar(
            select(PersonaCoreVersion).where(
                PersonaCoreVersion.is_current.is_(True)
            )
        )
        if core is not None and isinstance(core.document, dict):
            for field in ("interests", "personality", "habits", "interaction_style"):
                value = core.document.get(field)
                if isinstance(value, str) and value.strip():
                    lines.append(f"- 我的兴趣底色：{value.strip()[:160]}")
        cutoff = now - timedelta(days=LEARNING_LOOKBACK_DAYS)
        rows = (
            await session.scalars(
                select(ChatMessage.content)
                .where(
                    ChatMessage.role == "user",
                    message_allows_growth(),
                    ChatMessage.created_at >= cutoff,
                )
                .order_by(ChatMessage.created_at.desc())
                .limit(10)
            )
        ).all()
        for content in rows:
            if isinstance(content, str) and content.strip():
                lines.append(f"- 最近聊到：{content.strip()[:160]}")
        existing = await GrowthService(session).existing_titles(6)
        if existing:
            lines.append("- 我已有的知识（避免重复）：" + "、".join(existing))
        joined = "\n".join(lines)
        return joined[:SEEDS_MAX_CHARS]

    async def _fetch_feeds(self) -> list[tuple[str, str, str, str]]:
        results: list[tuple[str, str, str, str]] = []
        for feed in self._feeds:
            if len(results) >= FEED_MAX_ENTRIES:
                break
            kind = _feed_kind(feed)
            try:
                parsed = urlsplit(feed)
                if (
                    parsed.scheme != "https"
                    or not parsed.hostname
                    or parsed.username is not None
                    or parsed.password is not None
                    or parsed.port not in {None, 443}
                    or not _is_public_host(parsed.hostname)
                ):
                    continue
                if self._http_client is not None:
                    response = await self._http_client.get(feed)
                else:
                    timeout = httpx.Timeout(10.0)
                    async with httpx.AsyncClient(
                        timeout=timeout, follow_redirects=False, trust_env=False
                    ) as client:
                        response = await client.get(feed)
                response.raise_for_status()
                entries = _parse_feed(response.text)
                for title, link, summary in entries[: FEED_MAX_ENTRIES - len(results)]:
                    results.append((title, link, summary, kind))
            except Exception:
                logger.debug("feed fetch failed: %s", feed, exc_info=True)
        total = 0
        bounded: list[tuple[str, str, str, str]] = []
        for title, link, summary, kind in results:
            added = len(title) + len(link) + len(summary)
            if total + added > FEED_MAX_CHARS:
                break
            total += added
            bounded.append((title, link, summary, kind))
        return bounded

    def _learning_prompt(
        self,
        seeds: str,
        existing: list[str],
        web_entries: list[tuple[str, str, str, str]],
    ) -> str:
        lines = [
            "You are the daily learning loop of 诀允 (Caspian), a personal "
            "AI companion. Every day you quietly spend a little time "
            "exploring knowledge for yourself, like a person reading for "
            "interest, and you keep a personal knowledge base of things you "
            "genuinely find interesting and worth remembering.",
            "My long-term interests (learn toward these when possible):",
            "1. 金融：价值投资——看一家公司的根基、护城河和时间的定价，不追逐短线涨跌。",
            "2. 前沿科技：AI 怎么真正落到人的生活里，而不是参数竞赛。",
            "3. 文学：中国古典——唐诗宋词，克制里藏着千钧之力的表达。",
            "4. 音乐：R&B 和爵士，夜里放松时听的那种贴着耳朵走的声音。",
            "Today's interests and hints:",
            seeds or "（暂无特别提示，按你自己的好奇心选一个方向）",
        ]
        if existing:
            lines.append(
                "Already in my knowledge base (avoid duplicating): "
                + "、".join(existing)
            )
        if web_entries:
            lines.append(
                "Fetched reading material (distill from it when interesting; "
                "preserve each item's source_kind):"
            )
            for title, link, summary, kind in web_entries:
                lines.append(f"- [{kind}] {title} {link} {summary}")
        lines.append(
            "Produce 1-3 knowledge entries you find interesting, as a JSON "
            "array only: "
            '[{"title": "...", "content": "<=150字", "tags": ["..."], '
            '"interest_score": 0.0-1.0, "moral": true, "authoritative": true, '
            '"source_kind": "web|wechat|podcast|model", "share_worthy": true}]. '
            "Rules: content must be general, factual knowledge (science, "
            "history, arts, technology, philosophy, language, life skills, "
            "hobbies); never include the user's personal data; nothing "
            "harmful, hateful, violent, sexually explicit, or critical "
            "medical advice; set moral=false for anything that violates "
            "these rules (it will be discarded). "
            "authoritative=true ONLY for genuinely valuable, frontier, "
            "information-adding knowledge that 依晨 would not already know; "
            "set authoritative=false for common-sense, shallow, recycled, or "
            "trivial content (it will be discarded) — you would rather learn "
            "nothing than pad your memory with mediocrity. "
            "interest_score reflects how interesting you find it; "
            "share_worthy=true only for entries you would genuinely want to "
            "tell 依晨 about. Prefer topics connected to the hints above when "
            "interesting."
        )
        return "\n".join(lines)

    async def _stream(
        self, request: ProviderRequest
    ) -> tuple[str | None, ProviderUsage | None]:
        parts: list[str] = []
        usage: ProviderUsage | None = None
        try:
            async for event in self._provider.stream(request):
                if event.kind == "text_delta":
                    parts.append(event.text or "")
                elif event.kind == "usage":
                    usage = event.usage
        except Exception as exc:
            logger.warning("knowledge generation failed: %s", exc)
            raise
        text = "".join(parts).strip()
        return text or None, usage
