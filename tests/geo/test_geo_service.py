"""GeoService unit tests: persistence, weather caching, summaries."""

from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import UTC, datetime

import httpx
import pytest
from sqlalchemy import event
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from mychat.db import Base
from mychat.geo.schemas import LocationUpdate
from mychat.geo.service import GeoService, summarize_weather


@pytest.fixture
async def factory() -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")

    @event.listens_for(engine.sync_engine, "connect")
    def _foreign_keys(connection, _record) -> None:
        connection.execute("PRAGMA foreign_keys=ON")

    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    session_factory = async_sessionmaker(engine, expire_on_commit=False)
    yield session_factory
    await engine.dispose()


WEATHER_PAYLOAD = {
    "current": {
        "temperature_2m": 24.3,
        "apparent_temperature": 26.1,
        "relative_humidity_2m": 62,
        "precipitation": 0.0,
        "weather_code": 3,
        "wind_speed_10m": 12.4,
    },
    "daily": {
        "temperature_2m_max": [28.0],
        "temperature_2m_min": [20.0],
        "precipitation_probability_max": [30.0],
    },
}


class FakeClock:
    def __init__(self, start: datetime) -> None:
        self.now = start

    def __call__(self) -> datetime:
        return self.now


def make_client(payload: dict) -> tuple[httpx.AsyncClient, dict]:
    calls = {"n": 0}

    async def handler(request):
        calls["n"] += 1
        return httpx.Response(200, json=payload, request=request)

    return httpx.AsyncClient(transport=httpx.MockTransport(handler)), calls


async def test_set_location_persists(factory) -> None:
    service = GeoService(factory, http=None, reverse_geocode=False)
    state = await service.set_location(
        LocationUpdate(
            lat=31.23, lon=121.47, place_name="上海", source="manual"
        )
    )
    assert state.lat == 31.23
    assert state.lon == 121.47
    assert state.place_name == "上海"
    assert state.source == "manual"
    loaded = await service.get_state()
    assert loaded.lat == 31.23
    assert loaded.place_name == "上海"


async def test_weather_cached_within_ttl(factory) -> None:
    client, calls = make_client(WEATHER_PAYLOAD)
    clock = FakeClock(datetime(2026, 8, 13, 2, 0, tzinfo=UTC))
    service = GeoService(
        factory, http=client, reverse_geocode=False, clock=clock
    )
    await service.set_location(
        LocationUpdate(lat=31.23, lon=121.47, source="manual")
    )
    first = await service.weather()
    assert first is not None
    assert first["summary"] == "多云，24°C，体感 26°C，湿度 62%，和风，降水概率 30%"
    second = await service.weather()
    assert second is not None
    assert calls["n"] == 1  # cache hit, no second fetch
    await client.aclose()


async def test_weather_force_refetch(factory) -> None:
    client, calls = make_client(WEATHER_PAYLOAD)
    service = GeoService(factory, http=client, reverse_geocode=False)
    await service.set_location(
        LocationUpdate(lat=31.23, lon=121.47, source="manual")
    )
    await service.weather()
    await service.weather(force=True)
    assert calls["n"] == 2
    await client.aclose()


async def test_weather_fetch_failure_returns_none(factory) -> None:
    async def boom(request):
        raise httpx.ConnectError("no network", request=request)

    client = httpx.AsyncClient(transport=httpx.MockTransport(boom))
    service = GeoService(factory, http=client, reverse_geocode=False)
    await service.set_location(
        LocationUpdate(lat=31.23, lon=121.47, source="manual")
    )
    assert await service.weather() is None
    await client.aclose()


async def test_weather_requires_location(factory) -> None:
    service = GeoService(factory, http=None, reverse_geocode=False)
    assert await service.weather() is None
    assert await service.context() is None


async def test_context_returns_place_and_summary(factory) -> None:
    client, _ = make_client(WEATHER_PAYLOAD)
    service = GeoService(factory, http=client, reverse_geocode=False)
    await service.set_location(
        LocationUpdate(lat=31.23, lon=121.47, place_name="上海", source="manual")
    )
    context = await service.context()
    assert context is not None
    assert context["place"] == "上海"
    assert "多云" in context["weather"]
    await client.aclose()


async def test_location_change_clears_weather_cache(factory) -> None:
    client, calls = make_client(WEATHER_PAYLOAD)
    service = GeoService(factory, http=client, reverse_geocode=False)
    await service.set_location(
        LocationUpdate(lat=31.23, lon=121.47, source="manual")
    )
    await service.weather()
    await service.set_location(
        LocationUpdate(lat=39.9, lon=116.4, source="manual")
    )
    await service.weather()
    assert calls["n"] == 2
    await client.aclose()


async def test_lazy_internal_client_created(factory) -> None:
    service = GeoService(factory, http=None, reverse_geocode=False)
    client = await service._client()
    assert client is not None
    assert service._owns_http is True
    await service.aclose()
    assert service._http is None


def test_summarize_weather_mapping() -> None:
    assert (
        summarize_weather({"current": {"weather_code": 95}})
        == "雷阵雨"
    )
