# -*- coding: utf-8 -*-
"""GeoService reverse-geocode fallback and lazy place-name retry."""

from __future__ import annotations

from collections.abc import AsyncIterator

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
from mychat.geo.service import GeoService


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


def make_fallback_client(
    bigdatacloud_payload: object | None = None,
    nominatim_payload: object | None = None,
    *,
    fail_bigdatacloud_times: int = 0,
) -> tuple[httpx.AsyncClient, dict[str, int]]:
    calls = {"bigdatacloud": 0, "nominatim": 0}

    async def handler(request):
        if "bigdatacloud" in str(request.url):
            calls["bigdatacloud"] += 1
            if calls["bigdatacloud"] <= fail_bigdatacloud_times:
                raise httpx.ConnectError("blocked", request=request)
            if bigdatacloud_payload is None:
                raise httpx.ConnectError("blocked", request=request)
            return httpx.Response(200, json=bigdatacloud_payload, request=request)
        calls["nominatim"] += 1
        if nominatim_payload is None:
            raise httpx.ConnectError("blocked", request=request)
        return httpx.Response(200, json=nominatim_payload, request=request)

    return httpx.AsyncClient(transport=httpx.MockTransport(handler)), calls


async def test_reverse_geocode_falls_back_to_nominatim(factory) -> None:
    client, calls = make_fallback_client(
        bigdatacloud_payload=None,
        nominatim_payload={"address": {"city": "高邮市"}},
    )
    service = GeoService(factory, http=client, reverse_geocode=True)
    state = await service.set_location(
        LocationUpdate(lat=32.78, lon=119.44, source="browser")
    )
    assert state.place_name == "高邮市"
    assert calls["bigdatacloud"] == 1
    assert calls["nominatim"] == 1
    await client.aclose()


async def test_reverse_geocode_uses_bigdatacloud_first(factory) -> None:
    client, calls = make_fallback_client(
        bigdatacloud_payload={"city": "扬州市"},
        nominatim_payload={"address": {"city": "高邮市"}},
    )
    service = GeoService(factory, http=client, reverse_geocode=True)
    state = await service.set_location(
        LocationUpdate(lat=32.78, lon=119.44, source="browser")
    )
    assert state.place_name == "扬州市"
    assert calls["bigdatacloud"] == 1
    assert calls["nominatim"] == 0
    await client.aclose()


async def test_all_sources_fail_keeps_place_null(factory) -> None:
    client, calls = make_fallback_client()
    service = GeoService(factory, http=client, reverse_geocode=True)
    state = await service.set_location(
        LocationUpdate(lat=32.78, lon=119.44, source="browser")
    )
    assert state.place_name is None
    assert calls["bigdatacloud"] == 1
    assert calls["nominatim"] == 1
    await client.aclose()


async def test_context_lazily_fills_missing_place(factory) -> None:
    # Location set fails (transient outage), then a later context() read
    # retries and persists the place name.
    client, calls = make_fallback_client(
        bigdatacloud_payload={"city": "扬州市"},
        fail_bigdatacloud_times=1,
    )
    service = GeoService(factory, http=client, reverse_geocode=True)
    await service.set_location(
        LocationUpdate(lat=32.78, lon=119.44, source="browser")
    )
    state = await service.get_state()
    assert state.place_name is None
    assert calls["bigdatacloud"] == 1

    context = await service.context()
    assert context is not None
    assert context["place"] == "扬州市"
    state = await service.get_state()
    assert state.place_name == "扬州市"
    assert calls["bigdatacloud"] == 2

    # Second read uses the stored place; no extra geocode request.
    context = await service.context()
    assert context["place"] == "扬州市"
    assert calls["bigdatacloud"] == 2
    await client.aclose()