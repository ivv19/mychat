"""GeoService AMap integration: detailed geocoding + weather, fallbacks."""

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
from mychat.geo.service import GeoService, summarize_amap_weather

AMAP_REGEO = {
    "status": "1",
    "regeocode": {
        "formatted_address": "上海市黄浦区外滩街道",
        "addressComponent": {
            "country": "中国",
            "province": "上海市",
            "city": "上海市",
            "citycode": "021",
            "district": "黄浦区",
            "adcode": "310101",
            "township": "外滩街道",
        },
    },
}

AMAP_WEATHER = {
    "status": "1",
    "lives": [
        {
            "province": "上海",
            "city": "上海市",
            "adcode": "310101",
            "weather": "多云",
            "temperature": "24",
            "winddirection": "东北",
            "windpower": "≤3",
            "humidity": "62",
            "reporttime": "2026-08-14 12:00:00",
        }
    ],
    "forecasts": [
        {
            "city": "上海市",
            "adcode": "310101",
            "casts": [
                {
                    "date": "2026-08-14",
                    "week": "5",
                    "dayweather": "多云",
                    "nightweather": "晴",
                    "daytemp": "28",
                    "nighttemp": "20",
                },
                {
                    "date": "2026-08-15",
                    "week": "6",
                    "dayweather": "晴",
                    "nightweather": "多云",
                    "daytemp": "29",
                    "nighttemp": "21",
                },
            ],
        }
    ],
}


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


def make_router_client(
    *,
    regeo_payload: object | None = AMAP_REGEO,
    weather_payload: object | None = AMAP_WEATHER,
    open_meteo_payload: object | None = None,
    fail_amap_weather: bool = False,
) -> tuple[httpx.AsyncClient, dict[str, int]]:
    calls = {"regeo": 0, "amap_weather": 0, "open_meteo": 0, "fallback": 0}

    async def handler(request):
        url = str(request.url)
        if "geocode/regeo" in url:
            calls["regeo"] += 1
            if regeo_payload is None:
                raise httpx.ConnectError("blocked", request=request)
            return httpx.Response(200, json=regeo_payload, request=request)
        if "weather/weatherInfo" in url:
            calls["amap_weather"] += 1
            if fail_amap_weather or weather_payload is None:
                raise httpx.ConnectError("blocked", request=request)
            return httpx.Response(200, json=weather_payload, request=request)
        if "open-meteo" in url:
            calls["open_meteo"] += 1
            if open_meteo_payload is None:
                raise httpx.ConnectError("blocked", request=request)
            return httpx.Response(200, json=open_meteo_payload, request=request)
        calls["fallback"] += 1
        raise httpx.ConnectError("blocked", request=request)

    return httpx.AsyncClient(transport=httpx.MockTransport(handler)), calls


async def test_amap_reverse_geocode_stores_place_and_adcode(factory) -> None:
    client, calls = make_router_client()
    service = GeoService(factory, http=client, reverse_geocode=True, amap_api_key="k")
    state = await service.set_location(
        LocationUpdate(lat=31.23, lon=121.47, source="browser")
    )
    assert state.place_name == "上海市黄浦区"
    assert state.adcode == "310101"
    assert calls["regeo"] == 1
    assert calls["fallback"] == 0  # AMap answered; no key-free fallback
    await client.aclose()


async def test_amap_weather_preferred_when_adcode_present(factory) -> None:
    client, calls = make_router_client()
    service = GeoService(factory, http=client, reverse_geocode=True, amap_api_key="k")
    await service.set_location(
        LocationUpdate(lat=31.23, lon=121.47, source="browser")
    )
    payload = await service.weather()
    assert payload is not None
    assert payload["provider"] == "amap"
    assert "多云" in payload["summary"]
    assert calls["amap_weather"] == 1
    assert calls["open_meteo"] == 0
    await client.aclose()


async def test_weather_falls_back_to_open_meteo(factory) -> None:
    open_meteo = {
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
    client, calls = make_router_client(
        weather_payload=None, fail_amap_weather=True, open_meteo_payload=open_meteo
    )
    service = GeoService(factory, http=client, reverse_geocode=True, amap_api_key="k")
    await service.set_location(
        LocationUpdate(lat=31.23, lon=121.47, source="browser")
    )
    payload = await service.weather()
    assert payload is not None
    assert "provider" not in payload  # open-meteo payload has no provider key
    assert "多云" in payload["summary"]
    assert calls["amap_weather"] == 1
    assert calls["open_meteo"] == 1
    await client.aclose()


def test_summarize_amap_weather_detail() -> None:
    text = summarize_amap_weather(AMAP_WEATHER)
    assert text.startswith("多云，24°C")
    assert "湿度 62%" in text
    assert "东北风≤3级" in text
    assert "今日 28/20°C" in text
    assert "多云转晴" in text
    assert "明日 29/21°C" in text
