"""Environment-backed application configuration."""

from __future__ import annotations

import ipaddress
from typing import Annotated, Literal
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import AliasChoices, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict
from sqlalchemy.engine import make_url


Environment = Literal["development", "test", "production"]


class Settings(BaseSettings):
    """Runtime settings loaded only from explicit arguments or the environment."""

    model_config = SettingsConfigDict(
        env_prefix="MYCHAT_",
        case_sensitive=False,
        extra="ignore",
        populate_by_name=True,
    )

    environment: Environment = Field(
        default="development",
        validation_alias=AliasChoices("MYCHAT_ENV", "MYCHAT_ENVIRONMENT"),
    )
    database_url: str = "postgresql+asyncpg://mychat@localhost:5432/mychat"
    model_api_key: SecretStr | None = Field(default=None, repr=False)
    deepseek_api_key: SecretStr | None = Field(default=None, repr=False)
    deepseek_base_url: str = "https://api.deepseek.com"
    kimi_api_key: SecretStr | None = Field(default=None, repr=False)
    kimi_base_url: str = "https://api.moonshot.ai/v1"
    kimi_reasoning_effort: Literal["low", "high", "max"] = "max"
    local_llama_enabled: bool = False
    local_llama_base_url: str = "http://127.0.0.1:8080/v1"
    local_llama_model_id: Literal[
        "local-qwen3-8b", "local-qwen3-4b"
    ] = "local-qwen3-8b"
    local_llama_upstream_model: str = "qwen3"
    local_llama_allowed_hosts: Annotated[list[str], NoDecode] = Field(
        default_factory=list
    )
    memory_proposals_enabled: bool = False
    user_timezone: str = "Asia/Shanghai"
    cors_origins: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["http://localhost:8000"]
    )
    weather_cache_ttl_seconds: int = Field(
        default=1800, ge=60, le=86400, strict=True
    )
    weather_fetch_timeout_seconds: float = Field(
        default=8.0, ge=1.0, le=30.0, strict=True
    )
    # AMap (高德) Web Service key. When set, reverse geocoding returns a
    # detailed province/city/district address plus the adcode, and weather
    # uses AMap's Chinese weather API (real-time + 3-day forecast) — both are
    # fast and reliable inside China. Leave empty to stay key-free on the
    # Open-Meteo weather + bigdatacloud/Nominatim geocoding fallbacks.
    amap_api_key: SecretStr | None = Field(default=None, repr=False)
    amap_base_url: str = "https://restapi.amap.com"
    chat_stream_deadline_seconds: float = Field(
        default=180.0, ge=30.0, le=600.0, strict=True
    )
    knowledge_web_feeds: Annotated[list[str], NoDecode] = Field(
        default_factory=list
    )
    memory_extraction_enabled: bool = False
    memory_extraction_model: str = "deepseek-v4-flash"
    # Local Ollama embedding model for semantic recall. bge-m3 is a strong
    # multilingual (incl. Chinese) option; nomic-embed-text is lighter. Set to
    # "" to disable embeddings and use the zero-dependency hashing fallback.
    embedding_model: str = "bge-m3"
    embedding_base_url: str = "http://127.0.0.1:11434/v1"
    embedding_dim: int = Field(default=384, ge=64, le=4096, strict=True)
    # Qwen-VL vision model for image understanding. Screenshots/photos are
    # described by Qwen-VL first, then the extracted text is handed to the
    # DeepSeek chat model (which is text-only). Defaults to the DashScope
    # OpenAI-compatible endpoint; point vision_base_url at any OpenAI-compatible
    # vision endpoint (e.g. vLLM/Ollama serving Qwen2.5-VL) to go local.
    vision_enabled: bool = False
    vision_api_key: SecretStr | None = Field(default=None, repr=False)
    vision_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    vision_model: str = "qwen-vl-plus"
    vision_timeout_seconds: float = Field(
        default=30.0, ge=5.0, le=120.0, strict=True
    )
    # Uploaded-attachment limits (decoded bytes, not base64 length).
    attachment_max_bytes: int = Field(
        default=8_000_000, ge=1024, le=20_000_000, strict=True
    )
    attachment_max_count: int = Field(default=4, ge=1, le=8, strict=True)
    attachment_max_text_chars: int = Field(
        default=24_000, ge=1000, le=200_000, strict=True
    )

    @field_validator(
        "cors_origins",
        "local_llama_allowed_hosts",
        "knowledge_web_feeds",
        mode="before",
    )
    @classmethod
    def parse_comma_separated_list(cls, value: object) -> object:
        if isinstance(value, str):
            return [item.strip() for item in value.split(",") if item.strip()]
        return value

    @field_validator("knowledge_web_feeds")
    @classmethod
    def safe_knowledge_feeds(cls, value: list[str]) -> list[str]:
        normalized: list[str] = []
        for item in value:
            try:
                parsed = urlsplit(item.strip())
            except (AttributeError, ValueError):
                raise ValueError(
                    "knowledge_web_feeds must contain absolute HTTPS URLs"
                ) from None
            if (
                parsed.scheme != "https"
                or not parsed.hostname
                or parsed.username is not None
                or parsed.password is not None
                or parsed.port not in {None, 443}
                or parsed.query
                or parsed.fragment
            ):
                raise ValueError(
                    "knowledge_web_feeds must contain absolute HTTPS feed URLs"
                )
            normalized.append(item.strip())
        return normalized

    @field_validator("deepseek_base_url")
    @classmethod
    def official_deepseek_url(cls, value: str) -> str:
        parsed = urlsplit(value)
        if (
            parsed.scheme != "https"
            or parsed.hostname != "api.deepseek.com"
            or parsed.username is not None
            or parsed.password is not None
            or parsed.port not in {None, 443}
            or parsed.query
            or parsed.fragment
            or parsed.path.rstrip("/")
        ):
            raise ValueError("DeepSeek base URL must be the official HTTPS endpoint")
        return "https://api.deepseek.com"

    @field_validator("kimi_base_url")
    @classmethod
    def official_kimi_url(cls, value: str) -> str:
        parsed = urlsplit(value)
        if (
            parsed.scheme != "https"
            or parsed.hostname != "api.moonshot.ai"
            or parsed.username is not None
            or parsed.password is not None
            or parsed.port not in {None, 443}
            or parsed.query
            or parsed.fragment
            or parsed.path.rstrip("/") != "/v1"
        ):
            raise ValueError("Kimi base URL must be the official HTTPS endpoint")
        return "https://api.moonshot.ai/v1"

    @field_validator("vision_base_url")
    @classmethod
    def safe_vision_url(cls, value: str) -> str:
        parsed = urlsplit(value)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError(
                "vision_base_url must be an absolute HTTP(S) URL "
                "without credentials"
            )
        return value.rstrip("/")

    @field_validator("vision_model")
    @classmethod
    def nonblank_vision_model(cls, value: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("vision_model must not be blank")
        return value.strip()

    @field_validator("amap_base_url")
    @classmethod
    def safe_amap_url(cls, value: str) -> str:
        parsed = urlsplit(value)
        if (
            parsed.scheme != "https"
            or parsed.hostname != "restapi.amap.com"
            or parsed.username is not None
            or parsed.password is not None
            or parsed.port not in {None, 443}
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError(
                "amap_base_url must be the official HTTPS endpoint"
            )
        return "https://restapi.amap.com"

    @field_validator("local_llama_upstream_model")
    @classmethod
    def nonblank_local_upstream_model(cls, value: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("local_llama_upstream_model must not be blank")
        return value.strip()

    @field_validator("local_llama_allowed_hosts")
    @classmethod
    def safe_local_host_allowlist(cls, value: list[str]) -> list[str]:
        normalized: list[str] = []
        for item in value:
            try:
                address = ipaddress.ip_address(item.strip())
            except (AttributeError, ValueError):
                raise ValueError(
                    "local_llama_allowed_hosts must contain private IP addresses"
                ) from None
            is_rfc1918 = isinstance(address, ipaddress.IPv4Address) and any(
                address in network
                for network in (
                    ipaddress.IPv4Network("10.0.0.0/8"),
                    ipaddress.IPv4Network("172.16.0.0/12"),
                    ipaddress.IPv4Network("192.168.0.0/16"),
                )
            )
            is_ula = (
                isinstance(address, ipaddress.IPv6Address)
                and address in ipaddress.IPv6Network("fc00::/7")
            )
            if not (is_rfc1918 or is_ula):
                raise ValueError(
                    "local_llama_allowed_hosts must contain private IP addresses"
                )
            canonical = str(address)
            if canonical not in normalized:
                normalized.append(canonical)
        return normalized

    @model_validator(mode="after")
    def require_trusted_local_llama_endpoint(self) -> "Settings":
        try:
            parsed = urlsplit(self.local_llama_base_url)
            if (
                parsed.scheme not in {"http", "https"}
                or parsed.hostname is None
                or parsed.username is not None
                or parsed.password is not None
                or parsed.query
                or parsed.fragment
                or parsed.path.rstrip("/") != "/v1"
            ):
                raise ValueError
            address = ipaddress.ip_address(parsed.hostname)
        except (AttributeError, TypeError, ValueError):
            raise ValueError(
                "local llama endpoint must be loopback or an allowed private IP"
            ) from None
        if not address.is_loopback and str(address) not in set(
            self.local_llama_allowed_hosts
        ):
            raise ValueError(
                "local llama endpoint must be loopback or an allowed private IP"
            )
        self.local_llama_base_url = self.local_llama_base_url.rstrip("/")
        return self

    @field_validator("user_timezone")
    @classmethod
    def valid_user_timezone(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ValueError("user_timezone must be a valid IANA zone") from exc
        return value

    @model_validator(mode="after")
    def require_production_postgresql(self) -> "Settings":
        if self.environment == "production":
            backend = make_url(self.database_url).get_backend_name()
            if backend != "postgresql":
                raise ValueError("Production requires a PostgreSQL database URL")
        return self

    def __repr__(self) -> str:
        safe_url = make_url(self.database_url).render_as_string(hide_password=True)
        return (
            "Settings("
            f"environment={self.environment!r}, "
            f"database_url={safe_url!r}, "
            f"deepseek_base_url={self.deepseek_base_url!r}, "
            f"user_timezone={self.user_timezone!r}, "
            f"cors_origins={self.cors_origins!r}"
            ")"
        )

    def __str__(self) -> str:
        """Mirror the redacting repr so str() never leaks secrets."""
        return self.__repr__()
