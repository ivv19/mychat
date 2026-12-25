"""One-off cleanup for raw conversation-compression summaries.

Earlier compressor versions stored verbatim conversation transcripts under
the 早期对话摘要 (early-conversation summary) prefix as experience/medium
memories. They are now excluded from recall; this script archives them
(default) or deletes them (--delete) from the configured database so they
no longer clutter the memory list.

Usage (SQLite example)::

    MYCHAT_DATABASE_URL=sqlite+aiosqlite:///./mychat_local.db \
        python scripts/cleanup_memory_summaries.py
    MYCHAT_DATABASE_URL=... python scripts/cleanup_memory_summaries.py --delete
"""

from __future__ import annotations

import argparse
import asyncio
import sys

from sqlalchemy import delete, select, update

from mychat.config import Settings
from mychat.db import Database
from mychat.memory.models import Memory

SUMMARY_PREFIX = "早期对话摘要"


async def _run(*, database_url: str | None, delete: bool) -> int:
    settings = Settings() if database_url is None else Settings(
        database_url=database_url
    )
    database = Database(settings.database_url)
    predicate = Memory.content.like(f"{SUMMARY_PREFIX}%")
    async with database.session() as session:
        rows = list((await session.scalars(select(Memory).where(predicate))).all())
        if not rows:
            print("cleanup_memory_summaries: no summary memories found")
        elif delete:
            await session.execute(
                delete(Memory).where(predicate).execution_options(
                    synchronize_session=False
                )
            )
            await session.commit()
            print(
                "cleanup_memory_summaries: deleted "
                f"{len(rows)} summary memories"
            )
        else:
            await session.execute(
                update(Memory)
                .where(predicate)
                .values(status="archived")
                .execution_options(synchronize_session=False)
            )
            await session.commit()
            print(
                "cleanup_memory_summaries: archived "
                f"{len(rows)} summary memories (use --delete to remove)"
            )
    await database.dispose()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--database-url",
        default=None,
        help="override MYCHAT_DATABASE_URL",
    )
    parser.add_argument(
        "--delete",
        action="store_true",
        help="physically delete instead of archiving",
    )
    args = parser.parse_args()
    return asyncio.run(_run(database_url=args.database_url, delete=args.delete))


if __name__ == "__main__":
    sys.exit(main())
