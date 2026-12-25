from __future__ import annotations

import tomllib

import pytest
from pydantic import ValidationError

from mychat.config import Settings


def test_settings_reads_environment_and_parses_cors_origins(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MYCHAT_ENV", "development")
    monkeypatch.setenv("MYCHAT_DATABASE_URL", "postgresql+asyncpg://app:secret@db/mychat")
    monkeypatch.setenv("MYCHAT_MODEL_API_KEY", "model-secret")
    monkeypatch.setenv(
        "MYCHAT_CORS_ORIGINS", "https://app.example, https://admin.example",
    )

    settings = Settings()

    assert settings.environment == "development"
    assert str(settings.database_url) == "postgresql+asyncpg://app:secret@db/mychat"
    assert settings.cors_origins == ["https://app.example", "https://admin.example"]


def test_production_requires_postgresql_database_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MYCHAT_ENV", "production")
    monkeypatch.setenv("MYCHAT_DATABASE_URL", "sqlite+aiosqlite:///./mychat.db")

    with pytest.raises(ValidationError, match="PostgreSQL"):
        Settings()


def test_test_environment_explicitly_allows_sqlite(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MYCHAT_ENV", "test")
    monkeypatch.setenv("MYCHAT_DATABASE_URL", "sqlite+aiosqlite:///:memory:")

    assert str(Settings().database_url) == "sqlite+aiosqlite:///:memory:"


def test_settings_representation_redacts_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MYCHAT_ENV", "development")
    monkeypatch.setenv("MYCHAT_DATABASE_URL", "postgresql+asyncpg://app:db-secret@db/mychat")
    monkeypatch.setenv("MYCHAT_MODEL_API_KEY", "model-secret")

    rendered = repr(Settings())

    assert "db-secret" not in rendered
    assert "model-secret" not in rendered


def test_settings_never_loads_secrets_from_a_dotenv_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    (tmp_path / ".env").write_text(
        "MYCHAT_DATABASE_URL=sqlite+aiosqlite:///dotenv-secret.db\n"
        "MYCHAT_MODEL_API_KEY=dotenv-model-secret\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("MYCHAT_DATABASE_URL", raising=False)
    monkeypatch.delenv("MYCHAT_MODEL_API_KEY", raising=False)

    default_settings = Settings()
    explicit_settings = Settings(_env_file=None)

    assert default_settings.database_url.startswith("postgresql+")
    assert explicit_settings.database_url.startswith("postgresql+")
    assert default_settings.model_api_key is None
    assert explicit_settings.model_api_key is None


def test_runtime_dependencies_include_asyncpg_without_a_postgres_extra() -> None:
    with open("pyproject.toml", "rb") as project_file:
        project = tomllib.load(project_file)

    assert any(dependency.startswith("asyncpg") for dependency in project["project"]["dependencies"])
    assert "postgres" not in project["project"].get("optional-dependencies", {})


def test_provider_settings_are_safe_and_validate_official_endpoint_and_timezone() -> None:
    settings = Settings(
        environment="test",
        database_url="sqlite+aiosqlite:///:memory:",
        deepseek_api_key="deepseek-secret",
        deepseek_base_url="https://api.deepseek.com",
        user_timezone="Asia/Shanghai",
        _env_file=None,
    )

    assert settings.deepseek_api_key is not None
    assert settings.deepseek_api_key.get_secret_value() == "deepseek-secret"
    assert "deepseek-secret" not in repr(settings)

    with pytest.raises(ValidationError):
        Settings(deepseek_base_url="http://api.deepseek.com", _env_file=None)
    with pytest.raises(ValidationError):
        Settings(deepseek_base_url="https://evil.example", _env_file=None)
    with pytest.raises(ValidationError):
        Settings(user_timezone="not/a-zone", _env_file=None)


def test_hybrid_provider_settings_are_closed_and_redacted() -> None:
    settings = Settings(
        environment="test",
        database_url="sqlite+aiosqlite:///:memory:",
        kimi_api_key="kimi-secret",
        kimi_base_url="https://api.moonshot.ai/v1/",
        kimi_reasoning_effort="low",
        local_llama_enabled=True,
        local_llama_base_url="http://127.0.0.1:8080/v1",
        local_llama_model_id="local-qwen3-8b",
        local_llama_upstream_model="private-qwen-file.gguf",
        local_llama_allowed_hosts=["172.20.0.8", "fd00::8"],
        _env_file=None,
    )

    assert settings.kimi_api_key is not None
    assert settings.kimi_api_key.get_secret_value() == "kimi-secret"
    assert settings.kimi_base_url == "https://api.moonshot.ai/v1"
    assert settings.kimi_reasoning_effort == "low"
    assert settings.local_llama_enabled is True
    assert settings.local_llama_model_id == "local-qwen3-8b"
    assert settings.local_llama_allowed_hosts == ["172.20.0.8", "fd00::8"]
    rendered = repr(settings)
    assert "kimi-secret" not in rendered
    assert "private-qwen-file.gguf" not in rendered
    assert "127.0.0.1:8080" not in rendered

    with pytest.raises(ValidationError, match="Kimi"):
        Settings(kimi_base_url="https://evil.example/v1", _env_file=None)
    with pytest.raises(ValidationError, match="local_llama_model_id"):
        Settings(local_llama_model_id="attacker-model", _env_file=None)
    with pytest.raises(ValidationError, match="local_llama_upstream_model"):
        Settings(
            local_llama_enabled=True,
            local_llama_upstream_model=" ",
            _env_file=None,
        )
    with pytest.raises(ValidationError, match="kimi_reasoning_effort"):
        Settings(kimi_reasoning_effort="medium", _env_file=None)
    with pytest.raises(ValidationError, match="local_llama_allowed_hosts"):
        Settings(local_llama_allowed_hosts=["llama-server"], _env_file=None)
    with pytest.raises(ValidationError, match="local_llama_allowed_hosts"):
        Settings(local_llama_allowed_hosts=["8.8.8.8"], _env_file=None)


def test_local_llama_allowed_hosts_parses_comma_separated_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(
        "MYCHAT_LOCAL_LLAMA_ALLOWED_HOSTS",
        "172.20.0.8, fd00::8",
    )

    assert Settings(_env_file=None).local_llama_allowed_hosts == [
        "172.20.0.8",
        "fd00::8",
    ]


@pytest.mark.parametrize(
    ("endpoint", "allowlist"),
    [
        ("http://llama-server:8080/v1", []),
        ("http://8.8.8.8:8080/v1", []),
        ("http://172.20.0.9:8080/v1", ["172.20.0.8"]),
        ("http://172.20.0.8:8080/not-v1", ["172.20.0.8"]),
        ("http://user:password@127.0.0.1:8080/v1", []),
    ],
)
def test_local_llama_endpoint_requires_loopback_or_exact_private_allowlist(
    endpoint: str,
    allowlist: list[str],
) -> None:
    with pytest.raises(ValidationError) as rejected:
        Settings(
            local_llama_enabled=True,
            local_llama_base_url=endpoint,
            local_llama_allowed_hosts=allowlist,
            _env_file=None,
        )

    assert endpoint not in str(rejected.value)
    assert "password" not in str(rejected.value)

    private = Settings(
        local_llama_enabled=True,
        local_llama_base_url="http://172.20.0.8:8080/v1",
        local_llama_allowed_hosts=["172.20.0.8"],
        _env_file=None,
    )
    assert private.local_llama_base_url == "http://172.20.0.8:8080/v1"


def test_kimi_reasoning_effort_defaults_to_official_max() -> None:
    assert Settings(_env_file=None).kimi_reasoning_effort == "max"


def test_httpx_is_a_runtime_dependency_for_the_provider_adapter() -> None:
    with open("pyproject.toml", "rb") as project_file:
        project = tomllib.load(project_file)

    assert any(
        dependency.startswith("httpx")
        for dependency in project["project"]["dependencies"]
    )
def test_settings_parses_knowledge_web_feeds_comma_separated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MYCHAT_ENV", "development")
    monkeypatch.setenv("MYCHAT_DATABASE_URL", "sqlite+aiosqlite:///:memory:")
    monkeypatch.setenv(
        "MYCHAT_KNOWLEDGE_WEB_FEEDS",
        "https://www.jiqizhixin.com/rss, https://www.ruanyifeng.com/blog/atom.xml",
    )

    settings = Settings()

    assert settings.knowledge_web_feeds == [
        "https://www.jiqizhixin.com/rss",
        "https://www.ruanyifeng.com/blog/atom.xml",
    ]
