"""Replay the response-context contract against an isolated ASGI application."""

from __future__ import annotations

import argparse
import asyncio
import json
from collections import defaultdict
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path
from sys import path
from typing import Any

import httpx

# Allow direct execution from a source checkout without an editable install.
path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mychat.app import create_app
from mychat.config import Settings
from mychat.db import Base
from mychat.providers.registry import ProviderRegistry
from mychat.providers.types import ProviderEvent, ProviderRequest, ProviderUsage

LOCAL_MODEL = "local-qwen3-8b"
CLOUD_MODEL = "deepseek-v4-flash"
INSTRUCTION_EVIDENCE = {
    "listen": "Give them space to continue",
    "reflect": "Separate what is known from assumptions",
    "plan": "Start with the smallest useful action",
}


class ReplaySettings(Settings):
    @classmethod
    def settings_customise_sources(cls, settings_cls, init_settings, *sources, **kwargs):
        return (init_settings,)


class RecordingProvider:
    def __init__(self, name: str) -> None:
        self.name = name
        self.requests: list[ProviderRequest] = []

    async def stream(self, request: ProviderRequest) -> AsyncIterator[ProviderEvent]:
        self.requests.append(request)
        yield ProviderEvent(kind="text_delta", text="Synthetic reply.", resolved_model=request.model)
        yield ProviderEvent(
            kind="usage",
            usage=ProviderUsage(
                cache_hit_input_tokens=0,
                cache_miss_input_tokens=2,
                completion_tokens=2,
                reasoning_tokens=0,
                total_tokens=4,
            ),
            resolved_model=request.model,
        )
        yield ProviderEvent(kind="done", finish_reason="stop", resolved_model=request.model)


@dataclass(frozen=True)
class Scenario:
    name: str
    neutral: str
    initial: str
    revised: str
    override: str
    direct_request: str


SCENARIOS = (
    Scenario("application", "I'd like to talk about the pitch.", "listen", "reflect", "plan", "Give me a plan for the pitch."),
    Scenario("study", "我想聊聊复习的进度。", "reflect", "plan", "listen", "先听我说，复习卡住了。"),
    Scenario("design", "The design review is coming up.", "plan", "listen", "reflect", "Help me think this through before the review."),
)


@dataclass(frozen=True)
class Turn:
    context: dict[str, Any]
    request: ProviderRequest
    conversation_id: str
    pending: dict[str, Any] | None

    def used_style(self, style: str, source: str) -> bool:
        instruction = INSTRUCTION_EVIDENCE.get(style)
        prompt = self.request.messages[0].content or ""
        return (
            self.context["response_style"] == style
            and self.context["response_style_source"] == source
            and self.context["model_id"] == self.request.model
            and (
                instruction in prompt
                if instruction
                else "Response approach for this turn" not in prompt
            )
        )

    def excludes(self, memory: dict[str, Any]) -> bool:
        return (
            all(item["id"] != memory["id"] for item in self.context["memories"])
            and all(memory["content"] not in (item.content or "") for item in self.request.messages)
        )

    def includes(self, memory: dict[str, Any]) -> bool:
        tail = self.request.messages[-1].content or ""
        _, marker, block = tail.rpartition("\n\n<reference_data>")
        if not marker or not block.endswith("</reference_data>"):
            return False
        data = json.loads(block.removesuffix("</reference_data>"))
        return (
            any(
                item["id"] == memory["id"] and item["content"] == memory["content"]
                for item in self.context["memories"]
            )
            and any(item["content"] == memory["content"] for item in data.get("memories", []))
        )


def wanted_status(response: httpx.Response, status: int) -> httpx.Response:
    if response.status_code != status:
        raise RuntimeError(
            f"{response.request.method} {response.request.url.path}: "
            f"expected {status}, got {response.status_code}"
        )
    return response


def stream_events(response: httpx.Response) -> dict[str, Any]:
    events = {}
    for block in response.text.strip().split("\n\n"):
        frames = dict(line.split(": ", 1) for line in block.splitlines())
        events[frames["event"]] = json.loads(frames["data"])
    if "error" in events or "done" not in events:
        raise RuntimeError("Chat stream did not finish successfully")
    return events


class Replay:
    def __init__(self, client: httpx.AsyncClient, providers: tuple[RecordingProvider, ...]):
        self.client = client
        self.providers = providers

    async def send(self, message: str, *, local: bool = True, **fields: Any) -> Turn:
        counts = [len(provider.requests) for provider in self.providers]
        response = await self.client.post(
            "/v1/chat/stream",
            json={
                "message": message,
                "new_conversation": True,
                "client_at": "2026-07-28T00:00:00Z",
                "timezone": "UTC",
                "mode": "companion",
                "model": LOCAL_MODEL if local else CLOUD_MODEL,
                "cloud_allowed": not local,
                "max_tokens": 32,
                **fields,
            },
        )
        events = stream_events(wanted_status(response, 200))
        requests = [
            request
            for provider, count in zip(self.providers, counts, strict=True)
            for request in provider.requests[count:]
        ]
        if len(requests) != 1 or requests[0].model != (LOCAL_MODEL if local else CLOUD_MODEL):
            raise RuntimeError("Unexpected model invocation")
        return Turn(
            context=events["response_context"],
            request=requests[0],
            conversation_id=events["done"]["conversation_id"],
            pending=events.get("response_preference_proposed", {}).get("memory"),
        )

    async def memory_action(self, memory: dict[str, Any], action: str) -> dict[str, Any]:
        response = await self.client.post(f"/v1/memories/{memory['id']}/{action}")
        return wanted_status(response, 200).json()

    async def history_context(self, turn: Turn) -> dict[str, Any]:
        response = await self.client.get(
            "/v1/chat/history", params={"conversation_id": turn.conversation_id}
        )
        messages = wanted_status(response, 200).json()["messages"]
        return next(item["response_context"] for item in messages if item["role"] == "assistant")


async def compare_scenario(replay: Replay, scenario: Scenario, *, confirm: bool) -> dict[str, bool]:
    proposed = await replay.send(
        scenario.neutral, memory_preference={"style": scenario.initial}
    )
    initial = proposed.pending
    if initial is None or initial["status"] != "proposed":
        raise RuntimeError("No pending preference created")

    pending = await replay.send(scenario.neutral)
    if confirm:
        initial = await replay.memory_action(initial, "confirm")
    recall = await replay.send(scenario.neutral)
    selection = await replay.send(scenario.neutral, response_style=scenario.override)
    direct = await replay.send(scenario.direct_request)
    cloud = await replay.send(scenario.neutral, local=False)

    correction = await replay.send(
        scenario.neutral, memory_preference={"style": scenario.revised, "privacy": "cloud"}
    )
    revised = correction.pending
    if revised is None or revised["status"] != "proposed":
        raise RuntimeError("No pending correction created")
    if confirm:
        revised = await replay.memory_action(revised, "confirm")
    after_revision = await replay.send(scenario.neutral, local=False)
    revised_local = await replay.send(scenario.neutral)
    old_context = await replay.history_context(recall)
    current_context = await replay.history_context(after_revision)

    await replay.memory_action(revised, "archive")
    after_withdrawal = await replay.send(scenario.neutral)
    prior_turn = await replay.history_context(after_revision)

    # History preserves the ID and uses the source row's current lifecycle status.
    recall_trace = old_context["memories"]
    revision_trace = current_context["memories"]
    withdrawn_trace = prior_turn["memories"]
    pending_excluded = pending.used_style("balanced", "default") and pending.excludes(initial)
    if not confirm:
        pending_excluded = (
            pending_excluded
            and recall.used_style("balanced", "default")
            and recall.excludes(initial)
            and after_revision.used_style("balanced", "default")
            and after_revision.excludes(revised)
            and revised_local.used_style("balanced", "default")
            and revised_local.excludes(revised)
        )
    return {
        "pending_excluded": pending_excluded,
        "cross_chat_preference_applied": (
            recall.conversation_id != proposed.conversation_id
            and recall.used_style(scenario.initial, "preference")
            and recall.includes(initial)
        ),
        "explicit_selection_overrides": (
            selection.used_style(scenario.override, "explicit") and selection.excludes(initial)
        ),
        "direct_request_overrides": (
            direct.used_style(scenario.override, "explicit") and direct.excludes(initial)
        ),
        "private_preference_excluded_from_cloud": (
            cloud.context["trust"] == "cloud"
            and cloud.used_style("balanced", "default")
            and cloud.excludes(initial)
        ),
        "revised_preference_applied": all(
            turn.used_style(scenario.revised, "preference") and turn.includes(revised)
            for turn in (after_revision, revised_local)
        ),
        "stale_preference_excluded": all(
            turn.excludes(initial) for turn in (after_revision, revised_local, after_withdrawal)
        ),
        "withdrawn_preference_excluded": (
            after_withdrawal.used_style("balanced", "default") and after_withdrawal.excludes(revised)
        ),
        "historical_trace_consistent": (
            old_context["response_style"] == recall.context["response_style"]
            and current_context["model_id"] == after_revision.request.model
            and recall_trace == [{**item, "status": "superseded"} for item in recall.context["memories"]]
            and revision_trace == [{**item, "status": "confirmed"} for item in after_revision.context["memories"]]
            and withdrawn_trace == [{**item, "status": "archived"} for item in after_revision.context["memories"]]
        ),
    }


async def run_scenario(scenario: Scenario, *, confirm: bool) -> dict[str, bool]:
    local = RecordingProvider("local_llama")
    cloud = RecordingProvider("deepseek")
    registry = ProviderRegistry()
    registry.register(local, models=(LOCAL_MODEL,))
    registry.register(cloud, models=(CLOUD_MODEL,))
    app = create_app(
        ReplaySettings(
            environment="test",
            database_url="sqlite+aiosqlite:///:memory:",
            user_timezone="UTC",
            embedding_model="",
        ),
        provider_registry=registry,
    )
    try:
        async with app.state.database.engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://mychat-replay",
        ) as client:
            return await compare_scenario(Replay(client, (local, cloud)), scenario, confirm=confirm)
    finally:
        await app.state.database.dispose()


async def evaluate(*, details: bool = False) -> dict[str, Any]:
    baseline_expected_misses = {"cross_chat_preference_applied", "revised_preference_applied"}
    summaries: dict[str, Any] = {}
    failures: list[dict[str, Any]] = []
    for name, confirm in (("pending_baseline", False), ("confirmed", True)):
        cases = {}
        metrics = defaultdict(list)
        for scenario in SCENARIOS:
            try:
                checks = await run_scenario(scenario, confirm=confirm)
            except RuntimeError as error:
                failures.append({"branch": name, "scenario": scenario.name, "error": str(error)})
                continue
            cases[scenario.name] = checks
            for key, passed in checks.items():
                metrics[key].append(passed)
                expected = confirm or key not in baseline_expected_misses
                if passed != expected:
                    failures.append({
                        "branch": name, "scenario": scenario.name, "metric": key,
                        "observed": passed, "expected": expected,
                    })
        summary: dict[str, Any] = {
            "metrics": {
                key: {"passed": sum(values), "total": len(values)}
                for key, values in metrics.items()
            }
        }
        if details:
            summary["scenarios"] = cases
        summaries[name] = summary
    return {
        "version": 1,
        "scope": "synthetic_asgi_contract_with_recording_providers",
        "scenario_count": len(SCENARIOS),
        "baseline_expected_misses": sorted(baseline_expected_misses),
        "branches": summaries,
        "failures": failures,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--details", action="store_true", help="Include per-scenario checks in the JSON report")
    args = parser.parse_args()
    report = asyncio.run(evaluate(details=args.details))
    print(json.dumps(report, indent=2))
    raise SystemExit(bool(report["failures"]))
