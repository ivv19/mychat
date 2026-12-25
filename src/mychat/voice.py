"""Loopback-only Windows dictation using the installed zh-CN recognizer."""

from __future__ import annotations

import asyncio
import base64
import os
import re
import struct
import sys
from contextlib import suppress
from ipaddress import ip_address
from pathlib import Path
from time import monotonic
from urllib.parse import urlsplit

from fastapi import APIRouter, HTTPException, Request, Response
from starlette.requests import ClientDisconnect


router = APIRouter(prefix="/v1/voice", tags=["voice"])

MAX_WAV_BYTES = 44 + 20 * 16_000 * 2
NO_CACHE = {"Cache-Control": "no-store"}
_HOST = re.compile(r"(localhost|[0-9.]+|\[[0-9a-f:.]+\])(?::([0-9]{1,5}))?", re.ASCII)
_PROXY_HEADERS = ("forwarded", "x-forwarded-for", "x-forwarded-host", "x-forwarded-proto", "x-real-ip")
_WAV_FORMAT = struct.Struct("<4sI4s4sIHHIIHH")
_COMMON_SCRIPT = r"""
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
Add-Type -AssemblyName System.Speech
$recognizer = [System.Speech.Recognition.SpeechRecognitionEngine]::InstalledRecognizers() |
    Where-Object { $_.Culture.Name -eq 'zh-CN' } | Select-Object -First 1
if ($null -eq $recognizer) { exit 2 }
"""
_TRANSCRIBE_SCRIPT = r"""
$audio = [System.IO.MemoryStream]::new()
$engine = $null
try {
    [Console]::OpenStandardInput().CopyTo($audio)
    $audio.Position = 0
    $engine = [System.Speech.Recognition.SpeechRecognitionEngine]::new($recognizer.Id)
    $engine.LoadGrammar([System.Speech.Recognition.DictationGrammar]::new())
    $engine.SetInputToWaveStream($audio)
    $engine.InitialSilenceTimeout = [TimeSpan]::FromSeconds(20)
    $engine.BabbleTimeout = [TimeSpan]::FromSeconds(20)
    $engine.EndSilenceTimeout = [TimeSpan]::FromMilliseconds(550)
    $phrases = [System.Collections.Generic.List[string]]::new()
    Register-ObjectEvent -InputObject $engine -EventName SpeechRecognized -SourceIdentifier voice-phrase
    Register-ObjectEvent -InputObject $engine -EventName RecognizeCompleted -SourceIdentifier voice-complete
    $engine.RecognizeAsync([System.Speech.Recognition.RecognizeMode]::Multiple)
    while ($true) {
        $event = Wait-Event -Timeout 24
        if ($null -eq $event) { exit 3 }
        Remove-Event -EventIdentifier $event.EventIdentifier
        if ($event.SourceIdentifier -eq 'voice-phrase') {
            $phrases.Add($event.SourceEventArgs.Result.Text)
        } elseif ($event.SourceIdentifier -eq 'voice-complete') {
            if ($null -ne $event.SourceEventArgs.Error) { throw $event.SourceEventArgs.Error }
            break
        }
    }
    [Console]::Write(($phrases -join ' '))
} finally {
    if ($null -ne $engine) { $engine.Dispose() }
    $audio.Dispose()
}
"""


def _encode_script(script: str) -> str:
    return base64.b64encode(script.encode("utf-16-le")).decode("ascii")


_PROBE_COMMAND = _encode_script(_COMMON_SCRIPT)
_TRANSCRIBE_COMMAND = _encode_script(_COMMON_SCRIPT + _TRANSCRIBE_SCRIPT)


def _error(status: int, detail: str) -> HTTPException:
    return HTTPException(status_code=status, detail=detail, headers=NO_CACHE)


def _loopback(address: str) -> bool:
    try:
        parsed = ip_address(address)
    except ValueError:
        return False
    return parsed.is_loopback or bool(getattr(parsed, "ipv4_mapped", None) and parsed.ipv4_mapped.is_loopback)


def _authority(value: str, scheme: str) -> tuple[str, int] | None:
    match = _HOST.fullmatch(value.lower())
    if match is None:
        return None
    host, port_text = match.groups()
    address = host.strip("[]")
    if host != "localhost" and not _loopback(address):
        return None
    port = int(port_text) if port_text else (443 if scheme == "https" else 80)
    if not 0 < port <= 65535:
        return None
    return host, port


def _require_local(request: Request) -> None:
    def forbidden() -> HTTPException:
        return _error(403, "语音转写仅向从本机打开的 MyChat 页面开放。")

    if request.client is None or not _loopback(request.client.host):
        raise forbidden()
    if any(header in request.headers for header in _PROXY_HEADERS):
        raise forbidden()
    hosts = request.headers.getlist("host")
    scheme = request.scope["scheme"]
    if len(hosts) != 1 or scheme not in {"http", "https"}:
        raise forbidden()
    actual = _authority(hosts[0], scheme)
    if actual is None:
        raise forbidden()

    fetch_sites = request.headers.getlist("sec-fetch-site")
    if fetch_sites and fetch_sites not in (["same-origin"], ["none"]):
        raise forbidden()
    origins = request.headers.getlist("origin")
    if not origins:
        return
    if len(origins) != 1 or any(ord(character) <= 32 for character in origins[0]):
        raise forbidden()
    try:
        origin = urlsplit(origins[0])
    except ValueError:
        raise forbidden() from None
    if (
        origin.scheme != scheme
        or _authority(origin.netloc, scheme) != actual
        or origin.path
        or origin.query
        or origin.fragment
        or "?" in origins[0]
        or "#" in origins[0]
    ):
        raise forbidden()


async def _read_wav(request: Request) -> bytes:
    content_types = request.headers.getlist("content-type")
    if len(content_types) != 1 or content_types[0].split(";", 1)[0].strip().lower() != "audio/wav":
        raise _error(415, "录音必须使用 WAV 格式。")
    lengths = request.headers.getlist("content-length")
    if len(lengths) > 1 or (lengths and not re.fullmatch(r"[0-9]{1,20}", lengths[0])):
        raise _error(400, "录音长度无效，请重新录制。")
    if lengths and int(lengths[0]) > MAX_WAV_BYTES:
        raise _error(413, "一段录音最多 20 秒，请分段录制。")
    body = bytearray()
    try:
        async with asyncio.timeout(10):
            async for chunk in request.stream():
                if len(body) + len(chunk) > MAX_WAV_BYTES:
                    raise _error(413, "一段录音最多 20 秒，请分段录制。")
                body.extend(chunk)
    except TimeoutError:
        raise _error(408, "接收录音超时，请重新录制。") from None
    except ClientDisconnect:
        raise _error(400, "录音传输中断，请重新录制。") from None
    if lengths and int(lengths[0]) != len(body):
        raise _error(400, "录音不完整，请重新录制。")
    if not _valid_wav(body):
        raise _error(422, "需要 16 kHz、单声道、16 位 PCM WAV 录音。")
    return bytes(body)


def _valid_wav(body: bytearray) -> bool:
    if len(body) <= 44 or len(body) % 2:
        return False
    riff, riff_size, wave, fmt, fmt_size, *format_fields = _WAV_FORMAT.unpack_from(body)
    if (riff, riff_size, wave, fmt) != (b"RIFF", len(body) - 8, b"WAVE", b"fmt "):
        return False
    if format_fields != [1, 1, 16_000, 32_000, 2, 16]:
        return False
    data_offset = 20 + fmt_size
    supported_fmt = fmt_size == 16 or (fmt_size == 18 and body[36:38] == b"\0\0")
    if not supported_fmt or len(body) <= data_offset + 8:
        return False
    data_id, data_size = struct.unpack_from("<4sI", body, data_offset)
    return data_id == b"data" and data_size == len(body) - data_offset - 8


class LocalVoice:
    def __init__(self) -> None:
        self.slot = asyncio.Semaphore(1)
        self._probe_lock = asyncio.Lock()
        self._checked_at: float | None = None
        self._installed = False

    async def available(self) -> bool:
        async with self._probe_lock:
            if self._checked_at is None or monotonic() - self._checked_at > 60:
                try:
                    status, _ = await self._run(_PROBE_COMMAND, b"", timeout=5)
                except (TimeoutError, OSError, NotImplementedError):
                    status = 1
                self._installed = status == 0
                self._checked_at = monotonic()
            return self._installed

    async def transcribe(self, body: bytes) -> str:
        try:
            status, output = await self._run(_TRANSCRIBE_COMMAND, body, timeout=26)
        except TimeoutError:
            raise _error(504, "本地语音识别超时，请试一段更短的录音。") from None
        except (OSError, NotImplementedError):
            raise _error(503, "无法启动 Windows 中文语音识别，请检查系统语音设置。") from None
        if status == 2:
            raise _error(503, "请先在 Windows 设置中安装中文（简体，中国）语音识别。")
        if status == 3:
            raise _error(504, "本地语音识别超时，请试一段更短的录音。")
        if status != 0:
            raise _error(503, "Windows 语音识别暂时不可用，请检查系统语音设置。")
        text = output.decode("utf-8", errors="replace").strip()
        if not text:
            raise _error(422, "没有听清语音，请靠近麦克风重试。")
        return text

    @staticmethod
    async def _run(command: str, body: bytes, *, timeout: float) -> tuple[int, bytes]:
        if sys.platform != "win32":
            return 2, b""
        system_root = Path(os.environ.get("SystemRoot", r"C:\Windows"))
        executable = system_root / "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe"
        process = await asyncio.create_subprocess_exec(
            str(executable), "-NoLogo", "-NoProfile", "-NonInteractive", "-EncodedCommand", command,
            cwd=executable.parent,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            creationflags=0x08000000,  # CREATE_NO_WINDOW
        )
        try:
            async with asyncio.timeout(timeout):
                output, _ = await process.communicate(input=body)
        except (TimeoutError, asyncio.CancelledError):
            with suppress(ProcessLookupError):
                process.kill()
            await process.wait()
            raise
        return process.returncode, output


@router.get("/capabilities")
async def voice_capabilities(request: Request, response: Response) -> dict[str, bool]:
    _require_local(request)
    response.headers.update(NO_CACHE)
    return {"local_transcription": await request.app.state.local_voice.available()}


@router.post("/transcribe")
async def voice_transcribe(request: Request, response: Response) -> dict[str, str]:
    _require_local(request)
    voice: LocalVoice = request.app.state.local_voice
    if voice.slot.locked():
        raise _error(429, "正在转写上一段录音，请稍后重试。")
    async with voice.slot:
        body = await _read_wav(request)
        transcription = asyncio.create_task(voice.transcribe(body))
        # The ASGI receive channel is free once the final upload chunk is read.
        connection = asyncio.create_task(request.receive())
        try:
            done, _ = await asyncio.wait((transcription, connection), return_when=asyncio.FIRST_COMPLETED)
            if connection in done and connection.result()["type"] == "http.disconnect":
                raise _error(499, "已停止语音转写。")
            text = await transcription
        finally:
            for task in (transcription, connection):
                if not task.done():
                    task.cancel()
            # Wait for process cleanup before releasing the transcription slot.
            await asyncio.gather(transcription, connection, return_exceptions=True)
    response.headers.update(NO_CACHE)
    return {"text": text}
