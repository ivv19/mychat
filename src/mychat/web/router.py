"""Explicit static delivery for the dependency-free management PWA."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import FileResponse

SHELL_DIR = Path(__file__).resolve().parent

router = APIRouter(tags=["web"])


def _shell_response(
    filename: str,
    media_type: str,
    *,
    no_cache: bool = True,
) -> FileResponse:
    headers = {"Cache-Control": "no-cache, no-store, must-revalidate"}
    return FileResponse(
        SHELL_DIR / filename,
        media_type=media_type,
        headers=headers,
    )


@router.get("/", include_in_schema=False)
async def index() -> FileResponse:
    return _shell_response("index.html", "text/html; charset=utf-8", no_cache=True)


@router.get("/app.js", include_in_schema=False)
async def app_script() -> FileResponse:
    return _shell_response("app.js", "text/javascript; charset=utf-8")


@router.get("/styles.css", include_in_schema=False)
async def styles() -> FileResponse:
    return _shell_response("styles.css", "text/css; charset=utf-8")


@router.get("/appearance.js", include_in_schema=False)
async def appearance_script() -> FileResponse:
    return _shell_response("appearance.js", "text/javascript; charset=utf-8")


@router.get("/voice.js", include_in_schema=False)
async def voice_script() -> FileResponse:
    return _shell_response("voice.js", "text/javascript; charset=utf-8")


@router.get("/voice-recorder.js", include_in_schema=False)
async def voice_recorder_script() -> FileResponse:
    return _shell_response("voice-recorder.js", "text/javascript; charset=utf-8")


@router.get("/rain-window.png", include_in_schema=False)
async def rain_window() -> FileResponse:
    return _shell_response("rain-window.png", "image/png")


@router.get("/dream-room.png", include_in_schema=False)
async def dream_room() -> FileResponse:
    return _shell_response("dream-room.png", "image/png")


@router.get("/portraits.png", include_in_schema=False)
async def portraits() -> FileResponse:
    return _shell_response("portraits.png", "image/png")


@router.get("/symbols.svg", include_in_schema=False)
async def symbols() -> FileResponse:
    return _shell_response("symbols.svg", "image/svg+xml")


@router.get("/manifest.webmanifest", include_in_schema=False)
async def manifest() -> FileResponse:
    return _shell_response(
        "manifest.webmanifest",
        "application/manifest+json; charset=utf-8",
    )


@router.get("/service-worker.js", include_in_schema=False)
async def service_worker() -> FileResponse:
    return _shell_response(
        "service-worker.js",
        "text/javascript; charset=utf-8",
        no_cache=True,
    )


@router.get("/icon.svg", include_in_schema=False)
async def icon() -> FileResponse:
    return _shell_response("icon.svg", "image/svg+xml")
