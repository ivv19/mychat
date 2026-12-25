"""Exact cosine top-k over eligible vectors. Cache vectors, never results or queries."""

from __future__ import annotations

import asyncio
import heapq
import math
from array import array
from uuid import UUID

from pydantic import FiniteFloat, TypeAdapter, ValidationError
from sqlalchemy import String, Text, cast, select, type_coerce
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncSession

from mychat.memory.models import Memory, MemoryEmbedding
from mychat.memory.retrieval import MAX_SEMANTIC

_STORED_VECTOR = TypeAdapter(list[FiniteFloat])
_CACHE_KEY = "mychat.vectors"
_MAX_ROWS = 16_384
_MAX_VECTOR_BYTES = 64 * 1024 * 1024
_BATCH = 256


async def _sqlite_key(connection: AsyncConnection, filters, model: str, dimension: int):
    # PRAGMA data_version sees other connections' commits, not our own.
    # Temporary triggers rotate a transactional token on local vector writes.
    # A rollback restores the old token, including across savepoints. Chat
    # writes and usage increments on this connection don't rotate it.
    sql = connection.exec_driver_sql
    if (await sql("PRAGMA query_only")).scalar():
        return None
    await sql(
        "CREATE TEMP TABLE IF NOT EXISTS mychat_vector_stamp AS SELECT randomblob(16) AS epoch"
    )
    for action in ("INSERT", "UPDATE", "DELETE"):
        await sql(
            f"CREATE TEMP TRIGGER IF NOT EXISTS mychat_vectors_{action} "
            f"AFTER {action} ON main.memory_embeddings BEGIN "
            "UPDATE mychat_vector_stamp SET epoch=randomblob(16); END"
        )
    stamp = (await sql(
        "SELECT epoch, data_version FROM mychat_vector_stamp CROSS JOIN pragma_data_version"
    )).one()
    # Recheck privacy, status, expiry and heat against the database every
    # time. Use raw SQLite ID strings to avoid materialising thousands of UUIDs.
    limit = min(_MAX_ROWS, _MAX_VECTOR_BYTES // (8 * dimension))
    eligible = await connection.scalars(
        select(type_coerce(Memory.id, String)).where(*filters).limit(limit + 1)
    )
    ids = frozenset(eligible)
    if len(ids) > limit:
        return None
    return model, dimension, stamp, ids


class _Vectors:
    """Contiguous float64 rows shared by the native and optional NumPy paths."""

    def __init__(self, dimension: int):
        self.dimension = dimension
        self.ids: list[UUID] = []
        self.values = array("d")
        self.norms = array("d")

    def extend(self, rows) -> None:
        for memory_id, encoded in rows:
            try:
                values = _STORED_VECTOR.validate_json(encoded)
            except ValidationError:
                continue
            if len(values) != self.dimension:
                continue
            norm = math.hypot(*values)
            if norm and math.isfinite(norm):
                self.ids.append(memory_id)
                self.values.extend(values)
                self.norms.append(norm)

    def similarities(self, unit_query: list[float]) -> list[float]:
        if len(self.ids) >= _BATCH:
            try:
                import numpy as np
            except ImportError:
                pass
            else:
                matrix = np.frombuffer(self.values, dtype=np.float64).reshape(-1, self.dimension)
                dots = np.einsum("ij,j->i", matrix, unit_query)
                return (dots / np.frombuffer(self.norms, dtype=np.float64)).tolist()
        d = self.dimension
        return [
            math.sumprod(self.values[i * d : (i + 1) * d], unit_query) / norm
            for i, norm in enumerate(self.norms)
        ]

    def rank(self, unit_query: list[float]) -> list[tuple[float, UUID]]:
        return heapq.nlargest(MAX_SEMANTIC, zip(self.similarities(unit_query), self.ids, strict=True))


async def semantic_matches(
    session: AsyncSession, filters, model: str, query: list[float]
) -> list[tuple[float, UUID]]:
    norm = math.hypot(*query)
    if not norm or not math.isfinite(norm):
        return []
    unit_query = [value / norm for value in query]
    connection = await session.connection()
    key = None
    if connection.dialect.name == "sqlite":
        key = await _sqlite_key(connection, filters, model, len(query))
        cached = connection.info.get(_CACHE_KEY)
        if key is not None and cached and cached[0] == key:
            return await asyncio.to_thread(cached[1].rank, unit_query)
        connection.info.pop(_CACHE_KEY, None)

    # On a miss, or for a dataset too large to cache, scan every eligible
    # vector in bounded batches. No time-based window can hide middle rows.
    statement = (
        select(MemoryEmbedding.memory_id, cast(MemoryEmbedding.embedding, Text))
        .join(Memory, Memory.id == MemoryEmbedding.memory_id)
        .where(*filters, MemoryEmbedding.model == model, MemoryEmbedding.dim == len(query))
        .execution_options(yield_per=_BATCH)
    )
    result = await session.stream(statement)
    vectors = _Vectors(len(query))
    best = []
    try:
        async for rows in result.partitions(_BATCH):
            await asyncio.to_thread(vectors.extend, rows)
            if key is None:
                best.extend(await asyncio.to_thread(vectors.rank, unit_query))
                best = heapq.nlargest(MAX_SEMANTIC, best)
                vectors = _Vectors(len(query))
    finally:
        await result.close()
    if key is None:
        return best
    connection.info[_CACHE_KEY] = (key, vectors)
    return await asyncio.to_thread(vectors.rank, unit_query)
