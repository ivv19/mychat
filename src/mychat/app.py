"""FastAPI application factory."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from datetime import UTC, datetime
from zoneinfo import ZoneInfo

import httpx
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from mychat.api.health import router as health_router
from mychat.chat.models import ChatResponseContext
from mychat.chat.router import router as chat_router
from mychat.chat.openai_router import router as openai_router
from mychat.emotion.router import router as emotion_router
from mychat.memory.embedding import EmbeddingProvider
from mychat.memory.extractor import MemoryExtractor
from mychat.memory.heat import ensure_sqlite_heat_columns
from mychat.memory.retention import archive_expired_memories
from mychat.memory.router import router as memory_router
from mychat.vision import VisionProvider
from mychat.voice import LocalVoice, router as voice_router
from mychat.persona.router import router as persona_router
from mychat.temporal.router import router as temporal_router
from mychat.config import Settings
from mychat.db import Database
from mychat.geo.router import router as geo_router
from mychat.geo.service import GeoService
from mychat.geo.tools import build_care_message_tool, build_weather_tool
from mychat.growth.engine import GrowthEngine
from mychat.growth.knowledge import KnowledgeRunner
from mychat.growth.persona_growth import PersonaGrowthRunner
from mychat.growth.router import knowledge_router, router as growth_router
from mychat.proactive.router import router as proactive_router
from mychat.proactive.scheduler import ProactiveScheduler
from mychat.proactive.service import ProactiveService
from mychat.tools.registry import ToolRegistry, default_registry
from mychat.tools.router import router as tools_router
from mychat.tools.service import ToolService
from mychat.web.router import router as web_router
from mychat.providers import DeepSeekProvider, ModelRouter, ProviderPort
from mychat.providers.kimi import KimiProvider
from mychat.providers.local_llama import LocalLlamaProvider
from mychat.providers.models_router import router as models_router
from mychat.providers.registry import ProviderRegistry


def create_app(
    settings: Settings | None = None,
    *,
    provider: ProviderPort | None = None,
    provider_registry: ProviderRegistry | None = None,
    tool_registry: ToolRegistry | None = None,
) -> FastAPI:
    """Build an application without connecting to external services."""

    if provider is not None and provider_registry is not None:
        raise ValueError("provider and provider_registry are mutually exclusive")
    if provider_registry is not None and not isinstance(
        provider_registry, ProviderRegistry
    ):
        raise ValueError("provider_registry must be a ProviderRegistry")
    if tool_registry is not None and not isinstance(tool_registry, ToolRegistry):
        raise ValueError("tool_registry must be a ToolRegistry")

    resolved_settings = settings or Settings()
    database = Database(resolved_settings.database_url)
    owned_clients: list[httpx.AsyncClient] = []
    owned_providers: list[LocalLlamaProvider | KimiProvider] = []

    if provider_registry is not None:
        registry = provider_registry
    elif provider is not None:
        registry = ProviderRegistry()
        registry.register(provider)
    else:
        registry = ProviderRegistry()
        deepseek_key = (
            resolved_settings.deepseek_api_key
            or resolved_settings.model_api_key
        )
        if deepseek_key is not None:
            deepseek_client = httpx.AsyncClient(
                trust_env=False,
                follow_redirects=False,
            )
            owned_clients.append(deepseek_client)
            registry.register(
                DeepSeekProvider(
                    api_key=deepseek_key,
                    client=deepseek_client,
                    base_url=resolved_settings.deepseek_base_url,
                ),
                # Flash is the everyday default; pro is enabled for complex
                # work so complex routing reaches the stronger tier first.
                models=("deepseek-v4-flash", "deepseek-v4-pro"),
            )
        if resolved_settings.kimi_api_key is not None:
            kimi_provider = KimiProvider(
                api_key=resolved_settings.kimi_api_key,
                base_url=resolved_settings.kimi_base_url,
                default_reasoning_effort=(
                    resolved_settings.kimi_reasoning_effort
                ),
            )
            registry.register(kimi_provider)
            owned_providers.append(kimi_provider)
        if resolved_settings.local_llama_enabled:
            local_provider = LocalLlamaProvider(
                stable_model=resolved_settings.local_llama_model_id,
                upstream_model=resolved_settings.local_llama_upstream_model,
                endpoint=resolved_settings.local_llama_base_url,
                allowed_private_hosts=(
                    resolved_settings.local_llama_allowed_hosts
                ),
            )
            registry.register(
                local_provider,
                models=(resolved_settings.local_llama_model_id,),
            )
            owned_providers.append(local_provider)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        if database.engine.dialect.name == "sqlite":
            async with database.engine.begin() as connection:
                await connection.run_sync(ensure_sqlite_heat_columns)
                await connection.run_sync(
                    ChatResponseContext.__table__.create, checkfirst=True
                )
        growth_task = asyncio.create_task(_growth_loop())
        try:
            yield
        finally:
            growth_task.cancel()
            with suppress(asyncio.CancelledError):
                await growth_task
            for owned_provider in owned_providers:
                await owned_provider.aclose()
            for client in owned_clients:
                await client.aclose()
            await geo_service.aclose()
            await embedding_provider.aclose()
            await database.dispose()

    application = FastAPI(
        title="MyChat Private AI",
        version="0.1.0",
        lifespan=lifespan,
    )
    application.state.settings = resolved_settings
    application.state.database = database
    application.state.local_voice = LocalVoice()
    geo_service = GeoService(
        database.session_factory,
        cache_ttl_seconds=resolved_settings.weather_cache_ttl_seconds,
        fetch_timeout_seconds=resolved_settings.weather_fetch_timeout_seconds,
        amap_api_key=(
            resolved_settings.amap_api_key.get_secret_value()
            if resolved_settings.amap_api_key is not None
            else None
        ),
    )
    application.state.geo_service = geo_service
    application.state.provider_registry = registry
    application.state.model_router = ModelRouter(registry=registry)
    application.state.provider_clients = tuple(owned_clients)
    resolved_tool_registry = tool_registry or default_registry()
    resolved_tool_registry.register(build_weather_tool(geo_service))
    tool_service = ToolService(database.session_factory, resolved_tool_registry)
    proactive_service = ProactiveService(database.session_factory)
    proactive_scheduler = ProactiveScheduler(
        database.session_factory, tool_service=tool_service
    )
    application.state.tool_registry = resolved_tool_registry
    application.state.tool_service = tool_service
    application.state.proactive_service = proactive_service
    application.state.proactive_scheduler = proactive_scheduler

    growth_resolution = None
    try:
        growth_resolution = registry.resolve_model("deepseek-v4-flash")
    except (KeyError, ValueError):
        growth_resolution = None
    growth_available = bool(
        growth_resolution is not None and growth_resolution.available
    )
    growth_provider = growth_resolution.provider if growth_available else None
    growth_model = "deepseek-v4-flash" if growth_available else None
    persona_runner = PersonaGrowthRunner(
        database.session_factory,
        provider=growth_provider,
        local_model=growth_model,
        timezone=resolved_settings.user_timezone,
    )
    knowledge_runner = KnowledgeRunner(
        database.session_factory,
        provider=growth_provider,
        local_model=growth_model,
        timezone=resolved_settings.user_timezone,
        feeds=tuple(resolved_settings.knowledge_web_feeds),
    )
    growth_engine = GrowthEngine(
        database.session_factory,
        persona_runner=persona_runner,
        knowledge_runner=knowledge_runner,
    )
    application.state.growth_engine = growth_engine

    embedding_provider = EmbeddingProvider(
        model=resolved_settings.embedding_model,
        base_url=resolved_settings.embedding_base_url,
        dim=resolved_settings.embedding_dim,
    )
    application.state.embedding_provider = embedding_provider

    if resolved_settings.vision_enabled:
        vision_provider = VisionProvider(
            api_key=(
                resolved_settings.vision_api_key.get_secret_value()
                if resolved_settings.vision_api_key is not None
                else None
            ),
            base_url=resolved_settings.vision_base_url,
            model=resolved_settings.vision_model,
            timeout_seconds=resolved_settings.vision_timeout_seconds,
            max_image_bytes=resolved_settings.attachment_max_bytes,
        )
    else:
        vision_provider = None
    application.state.vision_provider = vision_provider

    extractor_resolution = None
    try:
        extractor_resolution = registry.resolve_model(
            resolved_settings.memory_extraction_model
        )
    except (KeyError, ValueError):
        extractor_resolution = None
    extraction_available = bool(
        extractor_resolution is not None and extractor_resolution.available
    )
    memory_extractor = MemoryExtractor(
        provider=(
            extractor_resolution.provider if extraction_available else None
        ),
        model=(
            resolved_settings.memory_extraction_model
            if extraction_available
            else ""
        ),
    )
    application.state.memory_extractor = memory_extractor

    user_zone = ZoneInfo(resolved_settings.user_timezone)
    resolved_tool_registry.register(
        build_care_message_tool(
            timezone=resolved_settings.user_timezone,
        )
    )

    async def _growth_loop() -> None:
        """Run daily growth jobs and memory retention independently."""
        last_retention_date = None
        while True:
            now = datetime.now(UTC)
            local_date = now.astimezone(user_zone).date()
            if last_retention_date != local_date:
                try:
                    async with database.session() as session:
                        await archive_expired_memories(session, now=now)
                        await session.commit()
                    last_retention_date = local_date
                except Exception:
                    pass
            try:
                await growth_engine.tick()
            except Exception:
                pass
            await asyncio.sleep(120)

    @application.exception_handler(RequestValidationError)
    async def safe_validation_error(
        _: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        detail = [
            {
                "type": item.get("type", "value_error"),
                "loc": list(item.get("loc", ())),
                "msg": item.get("msg", "Invalid request"),
            }
            for item in exc.errors()
        ]
        return JSONResponse(status_code=422, content={"detail": detail})

    application.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    application.include_router(health_router)
    application.include_router(chat_router)
    application.include_router(openai_router)
    application.include_router(models_router)
    application.include_router(emotion_router)
    application.include_router(memory_router)
    application.include_router(persona_router)
    application.include_router(temporal_router)
    application.include_router(tools_router)
    application.include_router(proactive_router)
    application.include_router(geo_router)
    application.include_router(growth_router)
    application.include_router(knowledge_router)
    application.include_router(voice_router)
    application.include_router(web_router)
    return application
