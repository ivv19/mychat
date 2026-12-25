"""Archive expired short- and medium-term memories."""

from datetime import datetime, timedelta

from sqlalchemy import and_, func, or_, update
from sqlalchemy.ext.asyncio import AsyncSession

from mychat.memory.models import Memory
from mychat.mind.models import MindSettings


async def archive_expired_memories(session: AsyncSession, *, now: datetime) -> None:
    # Read the pre-existing retention preferences when upgrading a database.
    settings = await session.get(MindSettings, 1)
    short_days = settings.short_tier_ttl_days if settings is not None else 7
    medium_days = settings.medium_tier_ttl_days if settings is not None else 90
    active_since = func.coalesce(Memory.valid_from, Memory.created_at)
    await session.execute(
        update(Memory)
        .where(
            Memory.status == "confirmed",
            or_(
                and_(
                    Memory.tier == "short",
                    active_since < now - timedelta(days=short_days),
                ),
                and_(
                    Memory.tier == "medium",
                    active_since < now - timedelta(days=medium_days),
                ),
            ),
        )
        .values(status="archived")
    )
