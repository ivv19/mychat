"""Replay memory writes and retrieval across independent ASGI app instances.

Run with python scripts/eval_memory_lifecycle.py. The JSON report checks the
actual model inputs and response traces, without judging generated prose.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import httpx

from eval_response_context import (
    CLOUD_MODEL,
    LOCAL_MODEL,
    RecordingProvider,
    Replay,
    ReplaySettings,
    Turn,
    wanted_status,
)
from mychat.app import create_app
from mychat.models import Base
from mychat.providers.registry import ProviderRegistry


@asynccontextmanager
async def open_app(db: Path, *, initialize: bool = False) -> AsyncIterator[Replay]:
    local = RecordingProvider("local_llama")
    cloud = RecordingProvider("deepseek")
    registry = ProviderRegistry()
    registry.register(local, models=(LOCAL_MODEL,))
    registry.register(cloud, models=(CLOUD_MODEL,))
    app = create_app(
        ReplaySettings(
            environment="test",
            database_url=f"sqlite+aiosqlite:///{db.as_posix()}",
            user_timezone="UTC",
            embedding_model="",
            memory_proposals_enabled=True,
            memory_extraction_enabled=False,
        ),
        provider_registry=registry,
    )
    # Exercise HTTP routes without starting background web feeds or scheduled jobs.
    try:
        if initialize:
            async with app.state.database.engine.begin() as connection:
                await connection.run_sync(Base.metadata.create_all)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://mychat-replay"
        ) as client:
            yield Replay(client, (local, cloud))
    finally:
        await app.state.embedding_provider.aclose()
        await app.state.geo_service.aclose()
        await app.state.database.dispose()


async def library(run: Replay) -> dict[str, dict[str, Any]]:
    response = await run.client.get("/v1/memories", params={"cloud_safe": False})
    return {item["id"]: item for item in wanted_status(response, 200).json()}


def omits(turn: Turn, memory: dict[str, Any], marker: str) -> bool:
    return turn.excludes(memory) and all(
        marker not in (message.content or "") for message in turn.request.messages
    )


async def lifecycle(db: Path) -> dict[str, bool]:
    checks: dict[str, bool] = {}
    statement = "请记住，我的专业是海洋工程。"
    question = "我的专业是什么？"
    private_question = "蓝鲸项目代号是什么？"
    async with open_app(db, initialize=True) as run:
        # The synthetic provider returns no memory proposals. The user message
        # passes through the normal deterministic extraction path.
        seed = await run.send(statement, local=False)
        rows = await library(run)
        if len(rows) != 1:
            raise RuntimeError(f"Expected one fact from the explicit statement, got {len(rows)}")
        original = next(iter(rows.values()))
        checks["explicit_fact_saved"] = (
            original["status"] == "confirmed"
            and original["tier"] == "long"
            and "海洋工程" in original["content"]
            and original["conversation_id"] == seed.conversation_id
        )
        response = await run.client.post(
            "/v1/memories",
            json={
                "kind": "project",
                "tier": "long",
                "privacy": "private_local",
                "content": "蓝鲸项目代号是松石七号",
                "valid_from": "2020-01-01T00:00:00Z",
            },
        )
        pending = wanted_status(response, 201).json()
        preview = await run.send(private_question)
        checks["pending_excluded"] = (
            pending["status"] == "proposed" and omits(preview, pending, "松石七号")
        )
        private = await run.memory_action(pending, "confirm")
        checks["distinct_retention_and_heat"] = (
            original["heat_tier"] == "warm"
            and private["heat_tier"] == "cold"
            and original["tier"] == private["tier"] == "long"
        )

    async with open_app(db) as run:
        recalled = await run.send(question, local=False)
        checks["cross_app_new_conversation"] = (
            recalled.conversation_id != seed.conversation_id
            and recalled.includes(original)
            and (await run.history_context(recalled))["memories"]
            == [{**item, "status": "confirmed"} for item in recalled.context["memories"]]
        )
        source_url = f"/v1/memories/{original['id']}/source"
        source = wanted_status(await run.client.get(source_url), 200).json()
        checks["source_matches_user_message"] = (
            source["message_id"] == original["source_message_id"]
            and source["content"] == statement
        )
        unknown = await run.send("南极考察站海拔多少？")
        checks["unrelated_query_no_memory"] = (
            not unknown.context["memories"]
            and omits(unknown, private, "松石七号")
            and omits(unknown, original, "海洋工程")
        )
        weak_match = await run.send("有哪些项目？")
        checks["cold_rejects_weak_match"] = omits(weak_match, private, "松石七号")
        local = await run.send(private_question)
        cloud = await run.send(private_question, local=False)
        checks["private_available_locally"] = local.context["trust"] == "local" and local.includes(private)
        checks["private_excluded_from_cloud"] = (
            cloud.context["trust"] == "cloud" and omits(cloud, private, "松石七号")
        )
        response = await run.client.post(
            f"/v1/memories/{original['id']}/revise",
            json={"content": "用户的专业是景观设计"},
        )
        revision = wanted_status(response, 201).json()
        interim = await run.send(question)
        checks["pending_correction_neither_version_used"] = (
            revision["status"] == "proposed"
            and revision["supersedes_id"] == original["id"]
            and omits(interim, original, "海洋工程")
            and omits(interim, revision, "景观设计")
        )
        revised = await run.memory_action(revision, "confirm")
        corrected = await run.send(question, local=False)
        checks["correction_replaces_old_fact"] = (
            corrected.includes(revised) and omits(corrected, original, "海洋工程")
        )
        history = await run.history_context(recalled)
        checks["old_trace_marked_superseded"] = any(
            item["id"] == original["id"] and item["status"] == "superseded"
            for item in history["memories"]
        )
        wanted_status(await run.client.delete(f"/v1/memories/{revised['id']}"), 204)

    async with open_app(db) as run:
        forgotten = await run.send(question)
        rows = await library(run)
        checks["deleted_after_reopen_no_resurrection"] = (
            revised["id"] not in rows
            and omits(forgotten, revised, "景观设计")
            and omits(forgotten, original, "海洋工程")
        )
        history = await run.history_context(corrected)
        checks["deleted_trace_has_no_content"] = any(
            item["id"] == revised["id"] and item["content"] is None
            and item["source_message_id"] is None and item["status"] is None
            for item in history["memories"]
        )
        stored = rows[private["id"]]
        checks["only_applied_recall_counted_across_reopen"] = (
            stored.get("recall_count") == 1
            and stored.get("heat_tier") == "hot"
            and bool(stored.get("last_recalled_at"))
        )
    return checks


async def evaluate() -> dict[str, Any]:
    with TemporaryDirectory(prefix="mychat-memory-") as directory:
        checks = await lifecycle(Path(directory) / "synthetic.sqlite")
    return {
        "version": 1,
        "scope": "synthetic_asgi_retrieval_and_prompt_contract",
        "app_instances": 3,
        "passed": sum(checks.values()),
        "total": len(checks),
        "checks": checks,
        "failures": [key for key, passed in checks.items() if not passed],
    }


if __name__ == "__main__":
    report = asyncio.run(evaluate())
    print(json.dumps(report, indent=2))
    raise SystemExit(bool(report["failures"]))
