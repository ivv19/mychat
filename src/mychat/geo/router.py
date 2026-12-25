"""HTTP surface for geo location and weather."""

from __future__ import annotations

from datetime import UTC, datetime

from fastapi import APIRouter, Request

from mychat.geo.schemas import LocationUpdate
from mychat.geo.service import GeoService

router = APIRouter(prefix="/v1/geo", tags=["geo"])


def _iso(value: datetime | None) -> str | None:
    if value is None:
        return None
    if value.tzinfo is None or value.utcoffset() is None:
        return value.replace(tzinfo=UTC).isoformat()
    return value.astimezone(UTC).isoformat()


def _service(request: Request) -> GeoService:
    return request.app.state.geo_service


def _state_payload(item: object) -> dict[str, object]:
    return {
        "lat": getattr(item, "lat"),
        "lon": getattr(item, "lon"),
        "place_name": getattr(item, "place_name"),
        "source": getattr(item, "source"),
        "updated_at": _iso(getattr(item, "updated_at")),
    }


@router.get("/state")
async def get_state(request: Request) -> dict[str, object]:
    return _state_payload(await _service(request).get_state())


@router.put("/location")
async def put_location(
    data: LocationUpdate,
    request: Request,
) -> dict[str, object]:
    return _state_payload(await _service(request).set_location(data))


@router.delete("/location")
async def delete_location(request: Request) -> dict[str, object]:
    return _state_payload(await _service(request).clear())


@router.get("/weather")
async def get_weather(
    request: Request,
    force: bool = False,
) -> dict[str, object]:
    context = await _service(request).context(force=force)
    if context is None:
        return {
            "place": None,
            "summary": None,
            "weather": None,
            "fetched_at": None,
        }
    raw = context.get("raw_weather")
    return {
        "place": context.get("place"),
        "summary": context.get("weather"),
        "weather": raw,
        "fetched_at": (
            raw.get("fetched_at") if isinstance(raw, dict) else None
        ),
    }
