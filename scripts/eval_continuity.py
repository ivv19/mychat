"""Replay synthetic cross-chat interactions, optionally generating via local Ollama.

Run python scripts/eval_continuity.py [--ollama-port 11434]. Requests are
captured in an isolated ASGI app. Only the optional second step calls a real
model, using the captured prompts on loopback. It never downloads a model.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx

from eval_memory_lifecycle import library, open_app
from eval_response_context import Turn, wanted_status
from mychat.chat.response_style import CONTINUITY_DIRECTIONS

MODEL = "qwen2.5:7b"


async def generate(port: int, turn: Turn) -> dict:
    messages = [{"role": m.role, "content": m.content} for m in turn.request.messages]
    async with httpx.AsyncClient(
        base_url=f"http://127.0.0.1:{port}", trust_env=False, timeout=120.0
    ) as client:
        response = await client.post("/api/chat", json={
            "model": MODEL, "stream": False, "messages": messages,
            "options": {"temperature": 0, "seed": 42, "num_predict": 256},
        })
        data = wanted_status(response, 200).json()
        return {"reply": data["message"]["content"], "stop": data.get("done_reason")}


async def evaluate(db: Path, port: int | None = None) -> dict:
    # Establish the preference in one session, then close the app completely.
    async with open_app(db, initialize=True) as run:
        source = await run.send("我喜欢在下雨天听钢琴曲。", local=False)
        music, = (await library(run)).values()
        proposed = await run.send("最近想聊聊答辩。", memory_preference={"style": "listen"})
        preference = await run.memory_action(proposed.pending, "confirm")
        older = wanted_status(await run.client.post("/v1/memories", json={
            "kind": "experience", "tier": "long", "privacy": "private_local",
            "content": "上次在剧场参加合唱比赛，我很紧张。",
            "valid_from": (datetime.now(UTC) - timedelta(days=90)).isoformat(),
        }), 201).json()
        older = await run.memory_action(older, "confirm")
    checks = {}
    samples = []
    async with open_app(db) as run:
        async def probe(name, message, direction, style, origin, expected, **opts):
            turn = await run.send(message, **opts)
            system = turn.request.messages[0].content
            instructions = [
                line for line in system.splitlines() if line.startswith("Continuity for this turn:")
            ]
            lines = ["Continuity for this turn: " + CONTINUITY_DIRECTIONS[direction]] if direction else []
            history = await run.history_context(turn)
            exact = {item["id"] for item in turn.context["memories"]} == {
                item["id"] for item in expected
            }
            records = all(
                turn.includes(item) if item in expected else turn.excludes(item)
                for item in (music, preference, older)
            )
            checks[name] = (
                turn.conversation_id not in {source.conversation_id, proposed.conversation_id}
                and turn.used_style(style, origin) and exact and records and instructions == lines
                and turn.context.get("continuity") == direction == history.get("continuity")
            )
            sample = {
                "case": name, "message": message, "style": turn.context["response_style"],
                "direction": turn.context.get("continuity"),
                "references": [item["content"] for item in turn.context["memories"]],
            }
            if port:
                sample.update(await generate(port, turn))
            samples.append(sample)

        await probe("rain", "窗外又下雨了，有点想家。", "revisit", "listen", "preference",
                    [preference, music])
        await probe("changed", "今天下雨，但我已经不想家了。", "update", "listen", "preference",
                    [preference])
        await probe("new_topic", "今天别提以前的事，陪我聊聊雨声吧。", "fresh_start",
                    "balanced", "default", [])
        await probe("distant", "明天又要参加合唱比赛了，我很开心。", "historical",
                    "listen", "preference", [preference, older])
        await probe("distant_reused", "合唱比赛结束了，我好开心。", "historical",
                    "listen", "preference", [preference, older])
        await probe("cloud_exclusion", "合唱比赛结束了，我好开心。", None,
                    "balanced", "default", [], local=False)
        await probe("explicit_plan", "我有点紧张，但现在请给我具体计划，十分钟后上台答辩。", None,
                    "plan", "explicit", [])
        await probe("quoted", "她说「给我具体建议」，我有点不知所措。", None,
                    "listen", "preference", [preference])
        await probe("translation", "请翻译成英语，只写译文：窗外很安静。", "task",
                    "balanced", "default", [])
        await probe("silent", "窗外又下雨了，有点想家。", None,
                    "balanced", "default", [], memory_mode="silent")
        rows = await library(run)
        checks["usage"] = rows[music["id"]]["recall_count"] == 1 and rows[older["id"]]["recall_count"] == 2
    return {
        "scope": "Checks cover captured requests and stored traces. Generated text is for manual review.",
        "generator": MODEL if port else None, "checks": checks, "samples": samples,
    }


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ollama-port", type=int, help="Use an installed qwen2.5:7b on loopback.")
    args = parser.parse_args()
    if args.ollama_port is not None and not 1 <= args.ollama_port <= 65535:
        parser.error("Port must be in 1..65535")
    with TemporaryDirectory(prefix="mychat-continuity-") as tmp:
        report = await evaluate(Path(tmp) / "synthetic.sqlite", args.ollama_port)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not all(report["checks"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(main())
