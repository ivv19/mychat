"""The demo should exercise real memory retrieval even with scripted replies."""

from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest


@pytest.fixture
def demo(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    import demo_portfolio

    return demo_portfolio


async def test_default_demo_is_empty_and_labelled(tmp_path, demo):
    app = await demo.demo_app(tmp_path / "demo.db")
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://demo"
        ) as client:
            assert "脚本演示" in (await client.get("/")).text
            assert (await client.get("/v1/chat/history/latest")).status_code == 404
            assert (await client.get("/v1/memories")).json() == []
    finally:
        await app.state.database.dispose()


async def test_sample_uses_cross_chat_memory_and_respects_deletion(tmp_path, demo):
    app = await demo.demo_app(tmp_path / "demo.db", sample=True)
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://demo"
        ) as client:
            history = (await client.get("/v1/chat/history/latest")).json()
            messages = history["messages"]
            assert [m["role"] for m in messages] == ["user", "assistant"] * 2
            assert sum(len(m["content"]) for m in messages) <= 100
            assert all("演示" not in m["content"] for m in messages)
            assert "钢琴曲" in messages[1]["content"]
            (memory,) = (await client.get("/v1/memories")).json()
            assert memory["tier"] == "long" and memory["heat_tier"] == "hot"
            assert memory["conversation_id"] != history["conversation"]["id"]
            (trace,) = messages[1]["response_context"]["memories"]
            assert trace["id"] == memory["id"]
            assert trace["reason"] == "lexical"
            assert trace["heat_before"] == "warm"
            assert trace["origin"] == "other_chat"
            assert messages[1]["response_context"]["continuity"] == "revisit"
            assert datetime.fromisoformat(trace["created_at"]) == datetime.fromisoformat(memory["created_at"])
            url = f"/v1/memories/{memory['id']}"
            source = (await client.get(url + "/source")).json()
            assert source["message_id"] == trace["source_message_id"]
            assert source["content"] == demo.SAMPLE_SOURCE

            assert (await client.delete(url)).status_code == 204
            reloaded = (await client.get("/v1/chat/history/latest")).json()
            assert reloaded["messages"][1]["response_context"]["memories"] == [{
                "id": memory["id"], "content": None, "source_message_id": None, "status": None,
            }]
            response = await client.post(
                "/v1/chat/stream",
                json={
                    "message": demo.SAMPLE_RAIN,
                    "new_conversation": True,
                    "client_at": datetime.now(UTC).isoformat(),
                    "timezone": "Asia/Shanghai",
                    "mode": "companion",
                    "model": demo.CLOUD_MODEL,
                    "cloud_allowed": True,
                },
            )
            assert demo.stream_events(response)["response_context"]["memories"] == []
            result = (await client.get("/v1/chat/history/latest")).json()
            assert "钢琴曲" not in result["messages"][-1]["content"]
    finally:
        await app.state.database.dispose()
