"""Start the MyChat UI with scripted models and a fresh temporary database."""

from __future__ import annotations

import argparse
import asyncio
import json
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse

from eval_response_context import (
    CLOUD_MODEL,
    INSTRUCTION_EVIDENCE,
    LOCAL_MODEL,
    ReplaySettings,
    stream_events,
    wanted_status,
)
from mychat.app import create_app
from mychat.chat.response_style import CONTINUITY_DIRECTIONS
from mychat.models import Base
from mychat.providers.registry import ProviderRegistry
from mychat.providers.types import ProviderEvent, ProviderRequest, ProviderUsage
from mychat.web.router import SHELL_DIR

REPLIES = {
    "listen": (
        "我先听你说。你可以从最想讲的那部分开始，"
        "我会顺着你说的内容听下去。"
    ),
    "reflect": (
        "我们一起理一下。可以先分两列，写下已经发生的事，"
        "再写下还不确定的事。你想先从哪一列说起？"
    ),
    "plan": (
        "先选一件今天能推进的小事。写下完成标准，"
        "留十五分钟做第一步，再根据结果安排下一步。"
    ),
    "balanced": "我在。你可以说说现在最想聊的事情，我们从那里开始。",
}

SAMPLE_SOURCE = "我喜欢在下雨天听钢琴曲。"
SAMPLE_RAIN = "窗外又下雨了，有点想家。"
SAMPLE_MUSIC = "想听小时候妈妈弹的《月光》。"


def scripted_reply(request: ProviderRequest, style: str) -> str:
    tail = request.messages[-1].content or ""
    message = tail.partition("\n\n")[0].strip()
    system = (request.messages[0].content or "").splitlines()
    direction = next((
        key for key, value in CONTINUITY_DIRECTIONS.items()
        if "Continuity for this turn: " + value in system
    ), None)
    if direction == "fresh_start" and "雨声" in message:
        return "好，就听一会儿雨。你那边的雨声是细细的，还是噼里啪啦的？"
    if direction == "update" and "不想家" in message:
        return "嗯，今天的心情已经不同了。你想怎么过这个雨天？"
    if style != "balanced":
        return REPLIES[style]
    if message == SAMPLE_SOURCE:
        return "雨声刚好能给琴声伴奏。"
    if message == SAMPLE_MUSIC:
        return "嗯，窗外有雨，耳边有琴声。好像又坐在她身边了。"
    # Mention the preference only if retrieval supplied it in this turn.
    if "下雨" in message or "雨天" in message:
        _, marker, block = tail.rpartition("\n\n<reference_data>")
        if marker and block.endswith("</reference_data>"):
            references = json.loads(block.removesuffix("</reference_data>"))
            for item in references.get("memories", []):
                for music in ("钢琴曲", "小提琴曲", "吉他曲", "爵士乐"):
                    if item["content"].rstrip("。") in {
                        person + "喜欢在下雨天听" + music for person in ("用户", "我")
                    }:
                        return f"你说过喜欢在雨天听{music}。今天想听哪一首？"
        if "想家" in message:
            return "雨声一响，家好像也近了一点。你最想念家里的什么？"
    return REPLIES[style]


class ScriptedProvider:
    def __init__(self, name: str) -> None:
        self.name = name

    async def stream(self, request: ProviderRequest) -> AsyncIterator[ProviderEvent]:
        instructions = (request.messages[0].content or "").splitlines()
        line = next(
            (item for item in instructions if item.startswith("Response approach for this turn: ")),
            "",
        )
        style = next(
            (key for key, evidence in INSTRUCTION_EVIDENCE.items() if evidence in line),
            "balanced",
        )
        yield ProviderEvent(
            kind="text_delta", text=scripted_reply(request, style), resolved_model=request.model
        )
        yield ProviderEvent(
            kind="usage",
            usage=ProviderUsage(
                cache_hit_input_tokens=0,
                cache_miss_input_tokens=0,
                completion_tokens=0,
                reasoning_tokens=0,
                total_tokens=0,
            ),
            resolved_model=request.model,
        )
        yield ProviderEvent(kind="done", finish_reason="stop", resolved_model=request.model)


async def seed_sample(app: FastAPI) -> None:
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://mychat-demo"
    ) as client:
        async def send(message: str, conversation_id: str | None = None) -> dict:
            response = await client.post(
                "/v1/chat/stream",
                json={
                    "message": message,
                    "conversation_id": conversation_id,
                    "new_conversation": conversation_id is None,
                    "client_at": datetime.now(UTC).isoformat(),
                    "timezone": "Asia/Shanghai",
                    "mode": "companion",
                    "model": CLOUD_MODEL,
                    "cloud_allowed": True,
                },
            )
            return stream_events(wanted_status(response, 200))

        source = await send(SAMPLE_SOURCE)
        rain = await send(SAMPLE_RAIN)
        saved = source.get("memory_saved", {}).get("saved", [])
        recalled = rain["response_context"]["memories"]
        if not saved or not any(item["id"] == saved[0]["id"] for item in recalled):
            raise RuntimeError("Sample preference was not recalled in the new conversation")
        await send(SAMPLE_MUSIC, rain["done"]["conversation_id"])


async def demo_app(database_path: Path, *, sample: bool = False) -> FastAPI:
    registry = ProviderRegistry()
    registry.register(ScriptedProvider("local_llama"), models=(LOCAL_MODEL,))
    registry.register(ScriptedProvider("deepseek"), models=(CLOUD_MODEL,))
    app = create_app(
        ReplaySettings(
            environment="test",
            database_url=f"sqlite+aiosqlite:///{database_path.as_posix()}",
            embedding_model="",
            memory_proposals_enabled=True,
            memory_extraction_enabled=False,
        ),
        provider_registry=registry,
    )
    shell = (SHELL_DIR / "index.html").read_text(encoding="utf-8")
    demo_shell = shell.replace(
        "<h1>MyChat</h1>",
        '<h1>MyChat</h1><small title="演示回复由脚本生成">脚本演示</small>',
        1,
    )

    @app.middleware("http")
    async def demo_banner(request: Request, call_next):
        if request.method == "GET" and request.url.path == "/":
            return HTMLResponse(demo_shell, headers={"Cache-Control": "no-store"})
        return await call_next(request)

    try:
        async with app.state.database.engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)
        if sample:
            await seed_sample(app)
    finally:
        # Uvicorn will run the app in its own event loop.
        await app.state.database.dispose()
    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8018)
    parser.add_argument("--sample", action="store_true", help="Seed two linked chat sessions")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")

    with TemporaryDirectory(prefix="mychat-portfolio-") as directory:
        app = asyncio.run(demo_app(Path(directory) / "demo.db", sample=args.sample))
        print(f"MyChat scripted portfolio demo: http://127.0.0.1:{args.port}/", flush=True)
        print("Press Ctrl+C to stop. Relaunch to start from a clean demo database.", flush=True)
        try:
            uvicorn.run(app, host="127.0.0.1", port=args.port, proxy_headers=False)
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
