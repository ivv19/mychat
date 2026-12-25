from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
from sqlalchemy import create_engine, inspect
from sqlalchemy.dialects import postgresql
from sqlalchemy.schema import CreateIndex

from mychat.memory.models import Memory
from mychat.memory.schemas import MemoryCreate
from mychat.memory.service import MemoryService, PROFILE_ADVISORY_LOCK, _current_profile_statement


def test_alembic_upgrade_creates_memory_schema(tmp_path: Path) -> None:
    database = tmp_path / "migration.db"
    env = os.environ | {"MYCHAT_ENV": "test", "MYCHAT_DATABASE_URL": f"sqlite+aiosqlite:///{database.as_posix()}"}
    result = subprocess.run([sys.executable, "-m", "alembic", "upgrade", "head"], cwd=Path.cwd(), env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    engine = create_engine(f"sqlite:///{database.as_posix()}")
    inspector = inspect(engine)
    assert {"memories", "profile_items"} <= set(inspector.get_table_names())
    assert any(item["name"] == "uq_profile_key_version" for item in inspector.get_unique_constraints("profile_items"))
    assert any(item["name"] == "uq_active_memory_kind_content" for item in inspector.get_indexes("memories"))
    engine.dispose()


def test_postgres_partial_index_and_foreign_key_contract() -> None:
    index = next(index for index in Memory.__table__.indexes if index.name == "uq_active_memory_kind_content")
    assert "WHERE status IN ('proposed', 'confirmed')" in str(CreateIndex(index).compile(dialect=postgresql.dialect()))
    assert next(iter(Memory.__table__.c.supersedes_id.foreign_keys)).ondelete == "SET NULL"


def test_postgres_profile_lock_and_current_query_contract() -> None:
    assert "pg_advisory_xact_lock" in PROFILE_ADVISORY_LOCK
    compiled = str(_current_profile_statement("theme", for_update=True).compile(dialect=postgresql.dialect()))
    assert "FOR UPDATE" in compiled


@pytest.mark.asyncio
async def test_create_recovers_from_stale_active_read_unique_conflict(session) -> None:
    original = await MemoryService(session).create(MemoryCreate(kind="fact", content="duplicate"))
    class StaleFirstReadService(MemoryService):
        def __init__(self, database_session):
            super().__init__(database_session); self.calls = 0
        async def _active(self, kind, normalized_content):
            self.calls += 1
            return None if self.calls == 1 else await super()._active(kind, normalized_content)
    recovered = await StaleFirstReadService(session).create(MemoryCreate(kind="fact", content="DUPLICATE"))
    assert recovered.id == original.id
    assert (await MemoryService(session).create(MemoryCreate(kind="fact", content="still usable"))).id


@pytest.mark.asyncio
async def test_deleting_referenced_memory_sets_foreign_keys_to_null(session) -> None:
    from mychat.memory.service import MemoryService, ProfileService
    memory = await MemoryService(session).create(MemoryCreate(kind="fact", content="one", profile_key="x"))
    await MemoryService(session).confirm(memory.id)
    replacement = await MemoryService(session).revise(memory.id, content="two")
    await MemoryService(session).delete(memory.id)
    await session.refresh(replacement)
    current = (await ProfileService(session).current())[0]
    assert replacement.supersedes_id is None and current.source_memory_id is None
