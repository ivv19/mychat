"""Read-time decay avoids a background job and keeps retention orthogonal."""

from datetime import datetime, timedelta

from sqlalchemy import Connection, and_, case, func, inspect, or_

from mychat.memory.models import Memory
from mychat.memory.schemas import HeatTier
from mychat.temporal.service import as_utc

HOT_WINDOW = timedelta(days=7)
FREQUENT_WINDOW = timedelta(days=14)
FREQUENT_USES = 3
COLD_AFTER = timedelta(days=30)


def heat_tier(item: Memory, now: datetime) -> HeatTier:
    used = as_utc(item.last_recalled_at)
    window = FREQUENT_WINDOW if item.recall_count >= FREQUENT_USES else HOT_WINDOW
    if used and used > now - window:
        return "hot"
    anchor = used or as_utc(item.valid_from) or as_utc(item.created_at)
    return "cold" if anchor and anchor <= now - COLD_AFTER else "warm"


def heat_expression(now: datetime):
    used = Memory.last_recalled_at
    hot = or_(
        used > now - HOT_WINDOW,
        and_(Memory.recall_count >= FREQUENT_USES, used > now - FREQUENT_WINDOW),
    )
    anchor = func.coalesce(used, Memory.valid_from, Memory.created_at)
    return case((hot, "hot"), (anchor <= now - COLD_AFTER, "cold"), else_="warm")


def ensure_sqlite_heat_columns(connection: Connection) -> None:
    """Upgrade unversioned desktop databases without rebuilding the table."""
    inspector = inspect(connection)
    if not inspector.has_table("memories"):
        return
    existing = {column["name"] for column in inspector.get_columns("memories")}
    if "recall_count" not in existing:
        connection.exec_driver_sql("ALTER TABLE memories ADD COLUMN recall_count INTEGER NOT NULL DEFAULT 0")
    if "last_recalled_at" not in existing:
        connection.exec_driver_sql("ALTER TABLE memories ADD COLUMN last_recalled_at DATETIME")
    connection.exec_driver_sql(
        "CREATE INDEX IF NOT EXISTS ix_memory_recall ON memories (status, last_recalled_at)"
    )
