"""Knowledge document upload, soft-delete, and keyword recall."""

from __future__ import annotations

from collections.abc import AsyncIterator

import pytest
from sqlalchemy import event
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from mychat.db import Base
from mychat.growth.service import GrowthService


@pytest.fixture
async def factory() -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")

    @event.listens_for(engine.sync_engine, "connect")
    def _foreign_keys(connection, _record) -> None:
        connection.execute("PRAGMA foreign_keys=ON")

    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    session_factory = async_sessionmaker(engine, expire_on_commit=False)
    yield session_factory
    await engine.dispose()


async def test_document_crud_and_keyword_recall(factory) -> None:
    async with factory() as session:
        service = GrowthService(session)
        document = await service.create_document(
            title="价值投资笔记",
            file_name="invest.pdf",
            full_text="护城河 现金流 折现 安全边际 内在价值",
            tags=["金融"],
        )
        assert document.id is not None
        await session.commit()

    async with factory() as session:
        service = GrowthService(session)
        documents = await service.list_documents()
        assert len(documents) == 1
        assert documents[0].title == "价值投资笔记"

        recalled = await service.recall_documents(query="讲讲护城河和安全边际")
        assert len(recalled) == 1
        assert recalled[0]["title"] == "价值投资笔记"
        assert "护城河" in recalled[0]["text"]

        deleted = await service.delete_document(document.id)
        assert deleted is not None
        await session.commit()

    async with factory() as session:
        service = GrowthService(session)
        assert await service.list_documents() == []
        assert await service.delete_document(document.id) is None
