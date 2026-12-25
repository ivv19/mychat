"""Weather and explicitly scheduled care reminders."""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict, Field

from mychat.tools.registry import ToolDefinition
from mychat.tools.types import ToolRisk


class WeatherArguments(BaseModel):
    model_config = ConfigDict(extra="forbid")

    lat: float | None = Field(default=None, ge=-90, le=90)
    lon: float | None = Field(default=None, ge=-180, le=180)


class CareMessageArguments(BaseModel):
    model_config = ConfigDict(extra="forbid")

    context: str | None = Field(default=None, min_length=1, max_length=500)


def build_weather_tool(geo_service) -> ToolDefinition:
    """Read-only weather tool; auto-executes for proactive and user flows."""

    async def handler(arguments: WeatherArguments) -> dict[str, object]:
        if (arguments.lat is None) != (arguments.lon is None):
            raise ValueError("lat and lon must be provided together")
        if arguments.lat is not None and arguments.lon is not None:
            payload = await geo_service.weather_at(
                arguments.lat, arguments.lon
            )
        else:
            payload = await geo_service.weather()
        if payload is None:
            return {"available": False, "summary": None}
        return {
            "available": True,
            "summary": payload.get("summary"),
        }

    return ToolDefinition(
        name="get_weather",
        description=(
            "Return the current local weather summary (temperature, "
            "feels-like, humidity, wind, precipitation odds) for the stored "
            "user location, or for explicit coordinates. Read-only and safe "
            "to auto-execute."
        ),
        risk=ToolRisk.READ,
        arguments_model=WeatherArguments,
        handler=handler,
    )


def build_care_message_tool(*, timezone: str) -> ToolDefinition:
    """Format a scheduled care reminder using the user's local time."""

    zone = ZoneInfo(timezone)

    async def handler(
        _arguments: CareMessageArguments,
    ) -> dict[str, object]:
        hour = datetime.now(zone).hour
        if 6 <= hour < 11:
            message = "早。今天也要记得好好吃早饭。"
        elif 11 <= hour < 14:
            message = "到饭点了，忙也要记得好好吃饭。"
        elif 14 <= hour < 18:
            message = "下午了，起来活动一下，别一直坐着。"
        elif 18 <= hour < 23:
            message = "忙了一天，记得歇一歇。"
        else:
            message = "夜深了，早点休息，别熬太晚。"
        return {"message": message}

    return ToolDefinition(
        name="generate_care_message",
        description=(
            "Return a short Chinese care reminder for the current time of day."
        ),
        risk=ToolRisk.READ,
        arguments_model=CareMessageArguments,
        handler=handler,
    )
