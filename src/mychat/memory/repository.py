"""Small SQLAlchemy query helpers used by memory services."""
from __future__ import annotations

from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from mychat.memory.models import Memory, ProfileItem


class MemoryRepository:
    def __init__(self, session: AsyncSession) -> None: self.session = session
    async def get(self, memory_id: UUID) -> Memory | None: return await self.session.get(Memory, memory_id)
    async def all(self) -> list[Memory]: return list((await self.session.scalars(select(Memory).order_by(Memory.created_at, Memory.id))).all())


class ProfileRepository:
    def __init__(self, session: AsyncSession) -> None: self.session = session
    async def current(self, key: str) -> ProfileItem | None:
        return await self.session.scalar(select(ProfileItem).where(ProfileItem.key == key, ProfileItem.is_current.is_(True)))
