"""GrowthEngine: coordinates the daily persona reflection and learning loop."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from mychat.growth.knowledge import KnowledgeRunner
from mychat.growth.models import GrowthEvent
from mychat.growth.persona_growth import PersonaGrowthRunner
from mychat.growth.service import GrowthService
from mychat.growth.schemas import GrowthSettingsUpdate


def _now() -> datetime:
    return datetime.now(UTC)


class GrowthEngine:
    """Runs the persona-growth and knowledge-learning runners once per day."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        *,
        persona_runner: PersonaGrowthRunner,
        knowledge_runner: KnowledgeRunner,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.session_factory = session_factory
        self._persona_runner = persona_runner
        self._knowledge_runner = knowledge_runner
        self._clock = clock or _now

    def _now(self) -> datetime:
        value = self._clock()
        if value.tzinfo is None or value.utcoffset() is None:
            raise AssertionError("injected clock must return aware UTC")
        return value.astimezone(UTC)

    @property
    def knowledge_runner(self) -> KnowledgeRunner:
        return self._knowledge_runner

    async def load_settings(self):
        async with self.session_factory() as session:
            settings = await GrowthService(session).load_settings()
            await session.commit()
            return settings

    async def update_settings(self, data: GrowthSettingsUpdate):
        async with self.session_factory() as session:
            settings = await GrowthService(session).update_settings(data)
            await session.commit()
            return settings

    async def run_persona_now(self) -> GrowthEvent | None:
        now = self._now()
        async with self.session_factory() as session:
            event = await self._persona_runner.run_if_due(session, now)
            await session.commit()
            return event

    async def run_learning_now(self) -> GrowthEvent | None:
        now = self._now()
        async with self.session_factory() as session:
            event = await self._knowledge_runner.run_if_due(session, now)
            await session.commit()
            return event

    async def tick(self) -> list[GrowthEvent]:
        """Run whatever is due today; failures never crash the loop."""
        now = self._now()
        events: list[GrowthEvent] = []
        async with self.session_factory() as session:
            event = await self._persona_runner.run_if_due(session, now)
            if event is not None:
                events.append(event)
            event = await self._knowledge_runner.run_if_due(session, now)
            if event is not None:
                events.append(event)
            await session.commit()
            return events
