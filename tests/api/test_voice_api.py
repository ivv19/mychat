from __future__ import annotations

import asyncio
import io
import struct
import wave
from types import SimpleNamespace

import httpx
import pytest

from mychat import voice
from mychat.app import create_app


def wav(*, rate: int = 16_000, channels: int = 1) -> bytes:
    storage = io.BytesIO()
    with wave.open(storage, "wb") as stream:
        stream.setnchannels(channels)
        stream.setsampwidth(2)
        stream.setframerate(rate)
        stream.writeframes(bytes(320 * channels))
    return storage.getvalue()


@pytest.fixture
async def app(test_settings):
    application = create_app(test_settings)
    yield application
    await application.state.database.dispose()


def local_client(app, *, address="127.0.0.1", base_url="http://localhost:8000"):
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, client=(address, 41234)),
        base_url=base_url,
    )


@pytest.mark.asyncio
async def test_probe_is_lazy_and_cached(app, monkeypatch) -> None:
    calls = []

    async def run(command, body, *, timeout):
        calls.append((command, body, timeout))
        return 0, b""

    monkeypatch.setattr(app.state.local_voice, "_run", run)
    assert calls == []
    async with local_client(app) as client:
        for _ in range(2):
            response = await client.get("/v1/voice/capabilities")
            assert response.status_code == 200
            assert response.json() == {"local_transcription": True}
            assert response.headers["cache-control"] == "no-store"
    assert calls == [(voice._PROBE_COMMAND, b"", 5)]


@pytest.mark.parametrize(
    ("address", "headers"),
    [
        ("192.168.1.5", {}),
        ("127.0.0.1", {"Host": "outside.example:8000"}),
        ("127.0.0.1", {"Origin": "https://outside.example"}),
        ("127.0.0.1", {"Origin": "http://localhost"}),
        ("127.0.0.1", {"Origin": "http://localhost:8000/"}),
        ("127.0.0.1", {"Origin": "http://localhost:8000#"}),
        ("127.0.0.1", {"Origin": "http://name@localhost:8000"}),
        ("127.0.0.1", {"Origin": "null"}),
        ("127.0.0.1", {"Sec-Fetch-Site": "cross-site"}),
        ("127.0.0.1", {"X-Forwarded-For": "127.0.0.1"}),
    ],
)
@pytest.mark.asyncio
async def test_remote_and_cross_origin_never_reach_voice_process(app, monkeypatch, address, headers):
    async def unexpected(*args, **kwargs):
        pytest.fail("untrusted request reached the speech engine")

    monkeypatch.setattr(app.state.local_voice, "_run", unexpected)
    async with local_client(app, address=address) as client:
        cap = await client.get("/v1/voice/capabilities", headers=headers)
        post = await client.post(
            "/v1/voice/transcribe", content=wav(), headers={"Content-Type": "audio/wav", **headers}
        )
    assert cap.status_code == post.status_code == 403
    assert cap.headers["cache-control"] == post.headers["cache-control"] == "no-store"


@pytest.mark.parametrize(
    ("address", "url"), [("127.0.0.1", "http://localhost:8000"), ("::1", "http://[::1]:8000")]
)
@pytest.mark.asyncio
async def test_transcribes_both_supported_pcm_headers(app, monkeypatch, address, url):
    recording = wav()
    extended = bytearray(recording[:36] + b"\0\0" + recording[36:])
    struct.pack_into("<I", extended, 4, len(extended) - 8)
    struct.pack_into("<I", extended, 16, 18)
    received = []

    async def run(command, body, *, timeout):
        assert command == voice._TRANSCRIBE_COMMAND
        assert timeout == 26
        received.append(body)
        return 0, "合成测试句子".encode()

    monkeypatch.setattr(app.state.local_voice, "_run", run)
    async with local_client(app, address=address, base_url=url) as client:
        for data in [recording, bytes(extended)]:
            response = await client.post(
                "/v1/voice/transcribe", content=data,
                headers={"Content-Type": "audio/wav", "Origin": url, "Sec-Fetch-Site": "same-origin"},
            )
            assert response.status_code == 200
            assert response.json() == {"text": "合成测试句子"}
            assert response.headers["cache-control"] == "no-store"
    assert received == [recording, bytes(extended)]


@pytest.mark.asyncio
async def test_rejects_format_length_and_stream_size_before_transcribing(app, monkeypatch):
    async def unexpected(*args, **kwargs):
        pytest.fail("invalid audio reached the speech engine")

    async def oversize_body():
        yield b"\0" * voice.MAX_WAV_BYTES
        yield b"\0"

    monkeypatch.setattr(app.state.local_voice, "_run", unexpected)
    async with local_client(app) as client:
        for body, headers, status in [
            (wav(), {"Content-Type": "audio/webm"}, 415),
            (wav(), {"Content-Length": str(voice.MAX_WAV_BYTES + 1)}, 413),
            (wav(), {"Content-Length": "1"}, 400),
            (wav(rate=48_000), {}, 422),
            (wav(channels=2), {}, 422),
            (wav()[:-2], {}, 422),
            (oversize_body(), {}, 413),
        ]:
            response = await client.post("/v1/voice/transcribe", content=body,
                                         headers={"Content-Type": "audio/wav", **headers})
            assert response.status_code == status
            assert response.headers["cache-control"] == "no-store"


@pytest.mark.parametrize(("result", "code"), [(TimeoutError(), 504), ((2, b""), 503), ((0, b""), 422)])
@pytest.mark.asyncio
async def test_recognizer_failures_are_actionable(app, monkeypatch, result, code):
    async def run(*args, **kwargs):
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(app.state.local_voice, "_run", run)
    async with local_client(app) as client:
        response = await client.post("/v1/voice/transcribe", content=wav(),
                                     headers={"Content-Type": "audio/wav"})
    assert response.status_code == code
    assert response.json()["detail"]
    assert response.headers["cache-control"] == "no-store"


@pytest.mark.asyncio
async def test_busy_voice_rejects_request_without_reading_upload(app, monkeypatch):
    started = asyncio.Event()
    release = asyncio.Event()

    async def run(*args, **kwargs):
        started.set()
        await release.wait()
        return 0, b"first"

    async def unexpected_body():
        pytest.fail("voice API read a second upload while busy")
        yield b""

    monkeypatch.setattr(app.state.local_voice, "_run", run)
    async with local_client(app) as client:
        headers = {"Content-Type": "audio/wav"}
        first = asyncio.create_task(client.post("/v1/voice/transcribe", content=wav(), headers=headers))
        try:
            await asyncio.wait_for(started.wait(), timeout=1)
            second = await client.post("/v1/voice/transcribe", content=unexpected_body(), headers=headers)
            assert second.status_code == 429
        finally:
            release.set()
            assert (await first).json() == {"text": "first"}


@pytest.mark.asyncio
async def test_disconnect_after_upload_cancels_recognizer_and_releases_slot(app, monkeypatch):
    recording = wav()
    started = asyncio.Event()
    process_calls = []
    messages = asyncio.Queue()
    await messages.put({"type": "http.request", "body": recording, "more_body": False})

    class Process:
        returncode = 0

        def __init__(self, *, first):
            self.first = first

        async def communicate(self, *, input):
            assert input == recording
            if self.first:
                started.set()
                await asyncio.Future()
            return b"recovered", b""

        def kill(self):
            process_calls.append("kill")

        async def wait(self):
            process_calls.append("wait")

    async def spawn(*args, **kwargs):
        process = Process(first=not process_calls)
        process_calls.append("spawn")
        return process

    monkeypatch.setattr(voice, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    scope = {
        "type": "http", "http_version": "1.1", "method": "POST", "scheme": "http",
        "path": "/v1/voice/transcribe", "root_path": "", "query_string": b"",
        "client": ("127.0.0.1", 41234), "server": ("localhost", 8000),
        "headers": [(b"host", b"localhost:8000"), (b"content-type", b"audio/wav")],
    }

    async def send(message):
        assert message["type"] != "http.response.start" or message["status"] == 499

    request_task = asyncio.create_task(app(scope, messages.get, send))
    try:
        await asyncio.wait_for(started.wait(), timeout=1)
        assert app.state.local_voice.slot.locked()
        await messages.put({"type": "http.disconnect"})
        await asyncio.wait_for(request_task, timeout=1)
    finally:
        if not request_task.done():
            request_task.cancel()
            await asyncio.gather(request_task, return_exceptions=True)

    assert process_calls == ["spawn", "kill", "wait"]
    assert not app.state.local_voice.slot.locked()
    async with local_client(app) as client:
        response = await client.post("/v1/voice/transcribe", content=recording,
                                     headers={"Content-Type": "audio/wav"})
    assert response.status_code == 200
    assert response.json() == {"text": "recovered"}
    assert process_calls == ["spawn", "kill", "wait", "spawn"]


@pytest.mark.asyncio
async def test_timeout_kills_and_reaps_powershell(monkeypatch):
    calls = []

    class Process:
        async def communicate(self, *, input):
            calls.append(input)
            await asyncio.Future()

        def kill(self):
            calls.append("kill")

        async def wait(self):
            calls.append("wait")

    async def spawn(*args, **kwargs):
        assert args[-2:] == ("-EncodedCommand", voice._TRANSCRIBE_COMMAND)
        return Process()

    monkeypatch.setattr(voice, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    with pytest.raises(TimeoutError):
        await voice.LocalVoice._run(voice._TRANSCRIBE_COMMAND, b"audio bytes", timeout=0.01)
    assert calls == [b"audio bytes", "kill", "wait"]
