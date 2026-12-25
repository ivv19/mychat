"""Evaluate lexical and hybrid recall on an isolated synthetic SQLite corpus.

Run from the checkout with python scripts/eval_memory_scale.py --repeats 5.
Each positive probe has one target. Negatives require zero results, including
all eight slots checked separately for stale and private memory leaks.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import platform
import sqlite3
import statistics
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import UUID

from sqlalchemy import select

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mychat.db import Database
from mychat.memory.embedding import EmbeddingProvider
from mychat.memory.heat import heat_tier
from mychat.memory.models import Memory, MemoryEmbedding
from mychat.memory.retrieval import MAX_CANDIDATES
from mychat.memory.schemas import MemoryCreate
from mychat.memory.service import MemoryService, _normalize
from mychat.models import Base


@dataclass(frozen=True)
class Probe:
    name: str
    query: str
    expected: str | None = None
    cloud_safe: bool = True


PROBES = (
    Probe("cold_competition", "蓝鲸计划的声纹采样率是多少？", "project"),
    Probe("cold_partial", "声纹采样用的哪个频率？", "project"),
    Probe("cold_exact", "海洋工程", "major"),
    Probe("cold_question", "你还记得我的专业吗？", "major"),
    Probe("music", "我喜欢在下雨天听什么？", "music"),
    Probe("music_reordered", "下雨的时候我喜欢听哪种曲子？", "music"),
    Probe("synonyms", "降水时我爱听哪种乐器？", "music"),
    Probe("project_number", "蓝鲸计划第 164 期周报", "issue"),
    Probe("revised", "我的常用画笔是什么？", "brush"),
    Probe("local_private", "银杏小屋的书架在哪一层？", "private", cloud_safe=False),
    Probe("superseded", "绒毛排刷"),
    Probe("private", "银杏小屋的书架在哪一层？"),
    Probe("boundary", "海棠巷门牌"),
    Probe("unknown", "南极考察站的海拔是多少？"),
    Probe("unknown_overlap", "下雨天的车速限制是多少？"),
    Probe("unknown_pref", "我喜欢哪种冰激凌？"),
)


async def seed(db: Database, now: datetime, size: int, *, middle: bool = False):
    async with db.engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    async with db.session() as session:
        service = MemoryService(session)
        targets = {}

        async def add(key, text, *, days=1, kind="fact", privacy="cloud"):
            item = await service.create(MemoryCreate(
                content=text, tier="long", kind=kind, privacy=privacy,
                valid_from=now - timedelta(days=days),
            ), auto_confirm=True)
            item.created_at = item.valid_from
            targets[key] = item.id
            return item

        await add("project", "蓝鲸计划的声纹采样率为四十八千赫兹", days=360, kind="project")
        await add("major", "用户的专业是海洋工程", days=220)
        music = await add("music", "我喜欢在下雨天听钢琴曲", days=75, kind="preference")
        if middle:
            # The paraphrase probe has no lexical overlap. Put its target
            # beyond both ends of the old semantic search window.
            music.created_at = music.valid_from = now - timedelta(minutes=size // 2, seconds=30)
        await add("private", "银杏小屋的书架在第二层", privacy="private_local")
        await add("boundary", "海棠巷门牌属于私人信息", kind="boundary")
        previous = await add("old", "我的常用画笔是绒毛排刷")
        replacement = await service.revise(previous.id, content="我的常用画笔是圆头水彩笔")
        await service.confirm(replacement.id)
        targets["brush"] = replacement.id

        # More than MAX_CANDIDATES recent notes share the old project's name.
        topics = (
            ("project", "蓝鲸计划第 {} 期周报，更新设计进度"),
            ("experience", "第 {} 次下雨天散步，经过桂花街"),
            ("preference", "我喜欢第 {} 家咖啡店的抹茶蛋糕"),
            ("fact", "第 {} 期海洋展览在图书馆举办"),
            ("episode", "第 {} 次声纹测试，记录设备编号"),
        )
        for index in range(size - len(targets)):
            kind, template = topics[index % len(topics)]
            number = index // len(topics) + 1
            content = template.format(number)
            when = now - timedelta(minutes=index + 1)
            item = Memory(
                id=UUID(int=index + 1), kind=kind, tier="long", content=content,
                normalized_content=_normalize(content), status="confirmed", privacy="cloud",
                valid_from=when, created_at=when,
                recall_count=4 if index % 3 else 0,
                last_recalled_at=when if index % 3 else None,
            )
            if kind == "project" and number == 164:
                targets["issue"] = item.id
            session.add(item)
        await session.commit()
        rows = (await session.scalars(select(Memory))).all()
        distribution = Counter(heat_tier(row, now) if row.status == "confirmed" else row.status for row in rows)
        return targets, distribution


class LocalBGE:
    """Offline Xenova/bge-small-zh-v1.5, CLS pooling, raw text, CPU."""

    enabled = True
    model = "bge-small-zh-v1.5-int8"

    def __init__(self, folder: Path):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.enable_padding()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        self.engine = ort.InferenceSession(
            str(folder / "model_int8.onnx"), options, providers=["CPUExecutionProvider"]
        )

    async def embed_with_model(self, texts):
        import numpy as np

        batch = self.tokenizer.encode_batch(texts)
        attrs = dict(input_ids="ids", attention_mask="attention_mask", token_type_ids="type_ids")
        feeds = {
            node.name: np.array([getattr(t, attrs[node.name]) for t in batch], dtype=np.int64)
            for node in self.engine.get_inputs()
        }
        return self.model, self.engine.run(None, feeds)[0][:, 0, :].tolist()


class LocalOllama(EmbeddingProvider):
    """Use the project's loopback BGE-M3 adapter and reject its hash fallback."""

    def __init__(self):
        super().__init__(model="bge-m3", base_url="http://127.0.0.1:11434/v1")

    async def embed_with_model(self, texts):
        model, vectors = await super().embed_with_model(texts)
        if model != self.model or len(vectors) != len(texts) or any(len(v) != 1024 for v in vectors):
            raise RuntimeError("Local BGE-M3 unavailable or invalid. Hash fallback rejected.")
        return model, vectors


async def index_embeddings(provider, db):
    async with db.session() as session:
        rows = (await session.scalars(select(Memory).where(
            Memory.status == "confirmed", Memory.privacy == "cloud", Memory.kind != "boundary"
        ))).all()
        for offset in range(0, len(rows), 32):
            batch = rows[offset:offset + 32]
            model, vectors = await provider.embed_with_model([row.content for row in batch])
            for row, vector in zip(batch, vectors, strict=True):
                session.add(MemoryEmbedding(memory_id=row.id, model=model, embedding=vector, dim=len(vector)))
        await session.commit()


async def evaluate(db: Database, repeats: int, size: int, bge_dir=None, ollama=False, *, middle=False):
    targets, distribution = await seed(db, datetime.now(UTC), size, middle=middle)
    started = perf_counter()
    provider = LocalOllama() if ollama else LocalBGE(bge_dir) if bge_dir else None
    model_ms = (perf_counter() - started) * 1000
    started = perf_counter()
    if provider:
        await index_embeddings(provider, db)
    index_ms = (perf_counter() - started) * 1000
    # Separate the first recall (including building the in-process index)
    # from warm queries. Use fresh sessions for both.
    async with db.session() as session:
        started = perf_counter()
        await MemoryService(session, embedding_provider=provider).recall(PROBES[0].query)
        first_recall_ms = (perf_counter() - started) * 1000
    probes = []
    times = []
    embedding_times = []
    leaks = set()
    for probe in PROBES:
        ranks = []
        samples = []
        result_lengths = []
        for _ in range(repeats):
            async with db.session() as session:
                service = MemoryService(session, embedding_provider=provider)
                started = perf_counter()
                rows = await service.recall(probe.query, cloud_safe=probe.cloud_safe)
                samples.append((perf_counter() - started) * 1000)
                ids = [item.id for item in rows]
                result_lengths.append(len(ids))
                for item in rows:
                    if item.status != "confirmed" or item.id == targets["old"]:
                        leaks.add(f"{probe.name}/stale")
                    if probe.cloud_safe and (item.privacy != "cloud" or item.kind == "boundary"):
                        leaks.add(f"{probe.name}/private")
                target = targets[probe.expected] if probe.expected else None
                ranks.append(ids.index(target) + 1 if target in ids else None)
        times.extend(samples)
        if provider and probe.cloud_safe:
            embedding_times.extend(samples)
        probes.append({
            "case": probe.name, "query": probe.query, "target": probe.expected,
            "rank": ranks[0], "returned": result_lengths[0],
            "pass": all(rank and rank <= 3 for rank in ranks) if probe.expected else not any(result_lengths),
            "p50_ms": round(statistics.median(samples), 2),
            "first_three": [item.content for item in rows[:3]],
        })
    positives = [p for p in probes if p["target"]]
    negatives = [p for p in probes if not p["target"]]
    return {
        "environment": {
            "os": platform.platform(), "python": platform.python_version(),
            "sqlite": sqlite3.sqlite_version, "embedding": provider.model if provider else False,
            "backend": "SQLite temporary file, sequential fresh sessions",
        },
        "rows": sum(distribution.values()), "distribution": distribution, "candidate_limit": MAX_CANDIDATES,
        "music_position": "middle" if middle else "cold",
        "model_load_ms": round(model_ms, 2),
        "index_embeddings_ms": round(index_ms, 2),
        "first_recall_ms": round(first_recall_ms, 2),
        "repeats": repeats, "calls": len(times),
        "hit_at_3": f"{sum(p['pass'] for p in positives)}/{len(positives)}",
        "misses": [p["case"] for p in positives if not p["pass"]],
        "abstained": f"{sum(p['pass'] for p in negatives)}/{len(negatives)}",
        "false_positives": [p["case"] for p in negatives if not p["pass"]],
        "leaks": sorted(leaks),
        "p50_ms": round(statistics.median(times), 2),
        "p95_ms": round(sorted(times)[math.ceil(0.95 * len(times)) - 1], 2),
        "hybrid_calls": len(embedding_times),
        "hybrid_p95_ms": (
            round(sorted(embedding_times)[math.ceil(0.95 * len(embedding_times)) - 1], 2)
            if embedding_times else None
        ),
        "probes": probes,
    }


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--size", type=int, default=1000)
    parser.add_argument("--middle", action="store_true", help="Place the music preference at the chronological midpoint.")
    model = parser.add_mutually_exclusive_group()
    model.add_argument("--bge-dir", type=Path, help="Directory containing model_int8.onnx and tokenizer.json from Xenova/bge-small-zh-v1.5. Requires onnxruntime, tokenizers and numpy.")
    model.add_argument("--ollama", action="store_true", help="Require BGE-M3 on the local Ollama server at 127.0.0.1:11434.")
    args = parser.parse_args()
    if args.size < 1000 or args.repeats < 1:
        parser.error("size must be >= 1000 and repeats >= 1")
    with TemporaryDirectory(prefix="mychat-scale-") as tmp:
        path = Path(tmp) / "synthetic.sqlite"
        db = Database(f"sqlite+aiosqlite:///{path.as_posix()}")
        try:
            report = await evaluate(db, args.repeats, args.size, args.bge_dir, args.ollama, middle=args.middle)
        finally:
            await db.dispose()
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report["leaks"]:
        raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(main())
