"""User location persistence plus cached Open-Meteo weather (zero API key)."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from datetime import UTC, datetime, timedelta

import httpx
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from mychat.geo.models import GeoState
from mychat.geo.schemas import LocationUpdate

logger = logging.getLogger("mychat.geo")

OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
REVERSE_GEOCODE_URL = "https://api.bigdatacloud.net/data/reverse-geocode-client"
NOMINATIM_REVERSE_URL = "https://nominatim.openstreetmap.org/reverse"
AMAP_REVERSE_URL = "https://restapi.amap.com/v3/geocode/regeo"
AMAP_WEATHER_URL = "https://restapi.amap.com/v3/weather/weatherInfo"

# Reverse-geocoding sources tried in order; each gets a short timeout so a
# slow or blocked provider never stalls location updates.
_REVERSE_GEOCODE_SOURCES: tuple[tuple[str, str, tuple[str, str], list[str]], ...] = (
    (
        "bigdatacloud",
        REVERSE_GEOCODE_URL,
        ("latitude", "longitude"),
        ("city", "locality", "principalSubdivision", "countryName"),
    ),
    (
        "nominatim",
        NOMINATIM_REVERSE_URL,
        ("lat", "lon"),
        ("city", "town", "county", "state", "country"),
    ),
)

_WMO_CODES = {
    0: "晴",
    1: "基本晴朗",
    2: "局部多云",
    3: "多云",
    45: "有雾",
    48: "雾凇",
    51: "毛毛雨",
    53: "毛毛雨",
    55: "浓毛毛雨",
    56: "冻毛毛雨",
    57: "冻毛毛雨",
    61: "小雨",
    63: "中雨",
    65: "大雨",
    66: "冻雨",
    67: "冻雨",
    71: "小雪",
    73: "中雪",
    75: "大雪",
    77: "雪粒",
    80: "阵雨",
    81: "阵雨",
    82: "强阵雨",
    85: "阵雪",
    86: "强阵雪",
    95: "雷阵雨",
    96: "雷阵雨伴冰雹",
    99: "雷阵雨伴冰雹",
}


def _as_utc(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is None or value.utcoffset() is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def _first(items: list[object]) -> str | None:
    for item in items:
        if isinstance(item, str) and item.strip():
            return item.strip()
    return None


def _wmo_text(code: object) -> str:
    try:
        return _WMO_CODES[int(code)]
    except (TypeError, ValueError):
        return "天气"


def _beaufort(speed_kmh: object) -> str:
    try:
        speed = float(speed_kmh)
    except (TypeError, ValueError):
        return "微风"
    if speed < 1.0:
        return "无风"
    if speed < 12.0:
        return "微风"
    if speed < 29.0:
        return "和风"
    if speed < 50.0:
        return "强风"
    return "大风"


def _amap_str(value: object) -> str:
    """AMap sometimes returns city/district as a list or an empty string."""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        for item in value:
            if isinstance(item, str) and item.strip():
                return item.strip()
    return ""


def _amap_place_name(component: dict) -> str:
    """Compose 省/市/区 without duplicating 直辖市 (省==市)."""
    segments: list[str] = []
    for part in (
        _amap_str(component.get("province")),
        _amap_str(component.get("city")),
        _amap_str(component.get("district")),
    ):
        if part and part not in segments:
            segments.append(part)
    return "".join(segments)


def summarize_amap_weather(data: dict) -> str:
    """Build a detailed Chinese weather line from AMap lives + forecasts."""
    lives = data.get("lives") or []
    forecasts = data.get("forecasts") or []
    live = lives[0] if lives and isinstance(lives[0], dict) else {}
    parts: list[str] = []
    weather = _amap_str(live.get("weather")) or "天气"
    parts.append(weather)
    temp = _amap_str(live.get("temperature"))
    if temp:
        parts.append(f"{temp}°C")
    humidity = _amap_str(live.get("humidity"))
    if humidity:
        parts.append(f"湿度 {humidity}%")
    wind = _amap_str(live.get("winddirection"))
    if wind:
        power = _amap_str(live.get("windpower"))
        parts.append(f"{wind}风{power}级" if power else f"{wind}风")
    if forecasts and isinstance(forecasts[0], dict):
        casts = forecasts[0].get("casts")
        if isinstance(casts, list) and casts:
            today = casts[0] if isinstance(casts[0], dict) else {}
            day_temp = _amap_str(today.get("daytemp"))
            night_temp = _amap_str(today.get("nighttemp"))
            if day_temp or night_temp:
                line = f"今日 {day_temp or '?'}/{night_temp or '?'}°C"
                day_weather = _amap_str(today.get("dayweather"))
                night_weather = _amap_str(today.get("nightweather"))
                if day_weather and night_weather and day_weather != night_weather:
                    line += f" {day_weather}转{night_weather}"
                elif day_weather:
                    line += f" {day_weather}"
                parts.append(line)
            if len(casts) > 1 and isinstance(casts[1], dict):
                tomorrow = casts[1]
                tomorrow_day = _amap_str(tomorrow.get("daytemp"))
                tomorrow_night = _amap_str(tomorrow.get("nighttemp"))
                if tomorrow_day or tomorrow_night:
                    parts.append(
                        f"明日 {tomorrow_day or '?'}/{tomorrow_night or '?'}°C"
                    )
    return "，".join(parts)


def summarize_weather(payload: dict) -> str:
    """Build a short Chinese human-readable weather line."""
    current = payload.get("current") or {}
    daily = payload.get("daily") or {}
    text = _wmo_text(current.get("weather_code"))
    parts = [text]
    temp = current.get("temperature_2m")
    if isinstance(temp, (int, float)):
        parts.append(f"{float(temp):.0f}°C")
    apparent = current.get("apparent_temperature")
    if isinstance(apparent, (int, float)):
        parts.append(f"体感 {float(apparent):.0f}°C")
    humidity = current.get("relative_humidity_2m")
    if isinstance(humidity, (int, float)):
        parts.append(f"湿度 {float(humidity):.0f}%")
    wind = current.get("wind_speed_10m")
    if isinstance(wind, (int, float)):
        parts.append(_beaufort(wind))
    pop_values = daily.get("precipitation_probability_max") or []
    pop = pop_values[0] if pop_values else None
    if pop is not None:
        try:
            parts.append(f"降水概率 {float(pop):.0f}%")
        except (TypeError, ValueError):
            pass
    return "，".join(parts)


class GeoService:
    """Owns the singleton geo_state row and the cached weather fetch."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        *,
        http: httpx.AsyncClient | None = None,
        cache_ttl_seconds: int = 1800,
        fetch_timeout_seconds: float = 8.0,
        reverse_geocode: bool = True,
        amap_api_key: str | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.session_factory = session_factory
        self._http = http
        self._owns_http = http is None
        self._cache_ttl = timedelta(seconds=max(60, int(cache_ttl_seconds)))
        self._fetch_timeout = max(1.0, min(30.0, float(fetch_timeout_seconds)))
        self._reverse_geocode_enabled = reverse_geocode
        self._amap_key = (amap_api_key or "").strip() or None
        self._clock = clock or (lambda: datetime.now(UTC))

    def _now(self) -> datetime:
        value = self._clock()
        if value.tzinfo is None or value.utcoffset() is None:
            raise AssertionError("injected clock must return aware UTC")
        return value.astimezone(UTC)

    async def _client(self) -> httpx.AsyncClient:
        """Lazily create the default network client (no proxy trust)."""
        if self._http is None:
            self._http = httpx.AsyncClient(
                trust_env=False,
                timeout=self._fetch_timeout,
            )
            self._owns_http = True
        return self._http

    async def aclose(self) -> None:
        if self._owns_http and self._http is not None:
            await self._http.aclose()
            self._http = None

    async def _load(self, session: AsyncSession) -> GeoState:
        state = await session.get(GeoState, 1)
        if state is None:
            state = GeoState(id=1)
            session.add(state)
            await session.flush()
        return state

    async def get_state(self) -> GeoState:
        async with self.session_factory() as session:
            state = await self._load(session)
            await session.commit()
            return state

    async def set_location(self, data: LocationUpdate) -> GeoState:
        async with self.session_factory() as session:
            state = await self._load(session)
            state.lat = data.lat
            state.lon = data.lon
            state.source = data.source
            state.place_name = data.place_name
            state.adcode = None
            # Geocode when the place name is missing, or always when an AMap
            # key is present (so the adcode is cached for the weather API).
            if self._reverse_geocode_enabled and (
                not state.place_name or self._amap_key
            ):
                try:
                    place, adcode = await self._reverse_geocode(
                        data.lat, data.lon
                    )
                    if place:
                        state.place_name = place
                    if adcode:
                        state.adcode = adcode
                except Exception:
                    logger.debug("reverse geocode failed", exc_info=True)
                    state.place_name = None
                    state.adcode = None
            # A location change invalidates any cached weather.
            state.weather_json = None
            state.weather_fetched_at = None
            await session.commit()
            return state

    async def clear(self) -> GeoState:
        async with self.session_factory() as session:
            state = await self._load(session)
            state.lat = None
            state.lon = None
            state.place_name = None
            state.adcode = None
            state.weather_json = None
            state.weather_fetched_at = None
            await session.commit()
            return state

    async def _reverse_geocode_amap(
        self,
        client: httpx.AsyncClient,
        lat: float,
        lon: float,
        timeout: float,
    ) -> tuple[str | None, str | None]:
        """Return (place_name, adcode) from AMap, or (None, None) on failure."""
        if not self._amap_key:
            return None, None
        try:
            response = await client.get(
                AMAP_REVERSE_URL,
                params={
                    "key": self._amap_key,
                    # AMap expects "longitude,latitude".
                    "location": f"{lon},{lat}",
                    "extensions": "base",
                },
                timeout=timeout,
            )
            response.raise_for_status()
            data = response.json()
        except Exception as exc:
            # Log only the exception type: the request URL carries the key in
            # its query string, so the full traceback would leak it into logs.
            logger.debug(
                "amap reverse geocode failed: %s", type(exc).__name__
            )
            return None, None
        if not isinstance(data, dict) or str(data.get("status")) != "1":
            return None, None
        regeocode = data.get("regeocode")
        if not isinstance(regeocode, dict):
            return None, None
        component = regeocode.get("addressComponent")
        adcode = (
            _amap_str(component.get("adcode"))
            if isinstance(component, dict)
            else ""
        )
        place = (
            _amap_place_name(component)
            if isinstance(component, dict)
            else ""
        )
        if not place:
            place = _amap_str(regeocode.get("formatted_address"))
        return (place or None), (adcode or None)

    async def _reverse_geocode(
        self, lat: float, lon: float
    ) -> tuple[str | None, str | None]:
        client = await self._client()
        timeout = min(5.0, self._fetch_timeout)
        # 1. AMap (fast + detailed in China) when a key is configured.
        if self._amap_key:
            place, adcode = await self._reverse_geocode_amap(
                client, lat, lon, timeout
            )
            if place:
                return place, adcode
        # 2. Key-free fallbacks (bigdatacloud, then Nominatim).
        for name, url, coord_keys, fields in _REVERSE_GEOCODE_SOURCES:
            try:
                if name == "bigdatacloud":
                    params = {
                        coord_keys[0]: lat,
                        coord_keys[1]: lon,
                        "localityLanguage": "zh",
                    }
                    response = await client.get(url, params=params, timeout=timeout)
                    response.raise_for_status()
                    data = response.json()
                    if not isinstance(data, dict):
                        continue
                    place = _first([data.get(field) for field in fields])
                    if place:
                        return place, None
                    continue
                # Nominatim nests place fields under "address".
                params = {
                    coord_keys[0]: lat,
                    coord_keys[1]: lon,
                    "format": "json",
                    "accept-language": "zh",
                }
                response = await client.get(
                    url,
                    params=params,
                    headers={"User-Agent": "MyChat/1.0 (local assistant)"},
                    timeout=timeout,
                )
                response.raise_for_status()
                data = response.json()
                if not isinstance(data, dict):
                    continue
                address = data.get("address")
                if isinstance(address, dict):
                    place = _first([address.get(field) for field in fields])
                else:
                    place = _first([data.get(field) for field in fields])
                if place:
                    return place, None
            except Exception:
                logger.debug("reverse geocode %s failed", name, exc_info=True)
                continue
        return None, None

    async def weather(self, *, force: bool = False) -> dict | None:
        """Return a normalized weather payload; never raises."""
        async with self.session_factory() as session:
            state = await self._load(session)
            await session.commit()
            if state.lat is None or state.lon is None:
                return None
            fetched_lat = state.lat
            fetched_lon = state.lon
            fetched_adcode = state.adcode
            cached_at = _as_utc(state.weather_fetched_at)
            cached: dict | None = None
            if state.weather_json:
                try:
                    parsed = json.loads(state.weather_json)
                    if isinstance(parsed, dict):
                        cached = parsed
                except (TypeError, ValueError):
                    cached = None
            if (
                not force
                and cached is not None
                and cached_at is not None
                and self._now() - cached_at < self._cache_ttl
            ):
                return cached
        # Prefer AMap's city-level weather when we have the adcode; fall
        # back to Open-Meteo (coordinates only, no key) otherwise.
        fetched = None
        if self._amap_key and fetched_adcode:
            fetched = await self._fetch_weather_amap(fetched_adcode)
        if fetched is None:
            fetched = await self._fetch_weather(fetched_lat, fetched_lon)
        if fetched is None:
            return cached  # stale cache is better than nothing
        async with self.session_factory() as session:
            state = await self._load(session)
            # Compare-and-set: a concurrent location change must not cache
            # weather fetched for the previous coordinates.
            if state.lat == fetched_lat and state.lon == fetched_lon:
                state.weather_json = json.dumps(fetched, ensure_ascii=False)
                state.weather_fetched_at = self._now()
            await session.commit()
        return fetched

    async def weather_at(self, lat: float, lon: float) -> dict | None:
        """One-shot weather for explicit coordinates; never cached."""
        return await self._fetch_weather(lat, lon)

    async def _fetch_weather(self, lat: float, lon: float) -> dict | None:
        client = await self._client()
        try:
            response = await client.get(
                OPEN_METEO_FORECAST_URL,
                params={
                    "latitude": lat,
                    "longitude": lon,
                    "current": (
                        "temperature_2m,apparent_temperature,"
                        "relative_humidity_2m,precipitation,"
                        "weather_code,wind_speed_10m"
                    ),
                    "daily": (
                        "temperature_2m_max,temperature_2m_min,"
                        "precipitation_probability_max"
                    ),
                    "timezone": "auto",
                    "forecast_days": 1,
                },
                timeout=self._fetch_timeout,
            )
            response.raise_for_status()
            data = response.json()
            if not isinstance(data, dict):
                return None
            payload = {
                "current": data.get("current") or {},
                "daily": data.get("daily") or {},
                "summary": summarize_weather(data),
                "fetched_at": self._now().isoformat(),
            }
            return payload
        except Exception:
            logger.debug("weather fetch failed", exc_info=True)
            return None

    async def _fetch_weather_amap(self, adcode: str) -> dict | None:
        """Fetch AMap real-time weather + 3-day forecast by adcode."""
        if not self._amap_key:
            return None
        client = await self._client()
        try:
            response = await client.get(
                AMAP_WEATHER_URL,
                params={
                    "key": self._amap_key,
                    "city": adcode,
                    "extensions": "all",
                },
                timeout=self._fetch_timeout,
            )
            response.raise_for_status()
            data = response.json()
        except Exception as exc:
            # Log only the exception type: the request URL carries the key in
            # its query string, so the full traceback would leak it into logs.
            logger.debug(
                "amap weather fetch failed: %s", type(exc).__name__
            )
            return None
        if not isinstance(data, dict) or str(data.get("status")) != "1":
            return None
        lives = data.get("lives") or []
        forecasts = data.get("forecasts") or []
        payload = {
            "provider": "amap",
            "current": lives[0] if lives and isinstance(lives[0], dict) else {},
            "daily": (
                forecasts[0] if forecasts and isinstance(forecasts[0], dict) else {}
            ),
            "summary": summarize_amap_weather(data),
            "fetched_at": self._now().isoformat(),
        }
        return payload

    async def context(self, *, force: bool = False) -> dict | None:
        """Lightweight prompt context: place name plus weather summary."""
        async with self.session_factory() as session:
            state = await self._load(session)
            if state.lat is None or state.lon is None:
                await session.commit()
                return None
            place = state.place_name
            adcode = state.adcode
            # A failed reverse geocode at location-set time must not leave the
            # place name (or the AMap adcode) missing forever; retry on read.
            need_geocode = self._reverse_geocode_enabled and (
                not place or (self._amap_key and not adcode)
            )
            if need_geocode:
                try:
                    place, adcode = await self._reverse_geocode(
                        state.lat, state.lon
                    )
                except Exception:
                    place, adcode = None, None
                if place:
                    state.place_name = place
                if adcode:
                    state.adcode = adcode
            await session.commit()
        weather = await self.weather(force=force)
        if weather is None and not place:
            return None
        summary = weather.get("summary") if isinstance(weather, dict) else None
        return {
            "place": place,
            "weather": summary,
            "raw_weather": weather,
        }
