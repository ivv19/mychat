"""Offline inspection of deployment artifacts: Dockerfile, compose, scripts, docs.

These tests never run Docker or require a daemon; they verify the shipped
configuration text satisfies the Task 7 security and topology invariants.
"""

from __future__ import annotations

import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def _read(relative: str) -> str:
    return (ROOT / relative).read_text(encoding="utf-8")


def test_dockerfile_is_non_root_factory_uvicorn_with_healthcheck() -> None:
    text = _read("Dockerfile")
    assert "FROM python:3.12-slim" in text
    assert re.search(r"^USER\s+\w+", text, re.MULTILINE), "Dockerfile must drop root"
    assert "mychat.app:create_app" in text
    assert "--factory" in text
    assert "HEALTHCHECK" in text
    assert "PASSWORD" not in text
    assert re.search(r"sk-[A-Za-z0-9]{8,}", text) is None


def test_compose_parses_and_matches_required_topology() -> None:
    data = yaml.safe_load(_read("compose.yaml"))
    services = data["services"]
    assert {"postgres", "api", "migrate"} <= set(services)

    postgres = services["postgres"]
    assert postgres["image"] == "postgres:16-alpine"
    assert "postgres_data" in data.get("volumes", {})
    assert postgres.get("healthcheck")
    assert "ports" not in postgres, "postgres must not be host-exposed"

    api = services["api"]
    assert api["build"] is not None
    assert api["ports"] == ["127.0.0.1:8000:8000"]
    assert api["depends_on"]["migrate"]["condition"] == "service_completed_successfully"
    assert api["depends_on"]["postgres"]["condition"] == "service_healthy"
    assert "graph" not in api["depends_on"]
    assert "restart" in api

    migrate = services["migrate"]
    assert migrate["command"] == ["alembic", "upgrade", "head"]
    assert migrate["depends_on"]["postgres"]["condition"] == "service_healthy"
    assert migrate.get("restart") == "no"

    graph = services.get("graph")
    assert graph is not None
    assert "graph" in graph.get("profiles", [])


def test_compose_injects_secrets_without_usable_defaults() -> None:
    text = _read("compose.yaml")
    assert "${MYCHAT_DB_PASSWORD:?" in text, "DB password must be required"
    assert not re.search(
        r"POSTGRES_PASSWORD:\s*['\"]?[^${\s]", text
    ), "no literal default password"
    assert "5432:5432" not in text


def test_backup_script_requires_explicit_destination_and_is_non_destructive() -> None:
    text = _read("scripts/backup.ps1")
    assert "param(" in text and "Destination" in text
    assert "pg_dump" in text and "-Fc" in text
    assert "Rename-Item" in text or "Move-Item" in text
    assert "Get-Date" in text and "ToUniversalTime" in text
    # Never deletes old backups: no recursive or wildcard removal.
    assert "-Recurse" not in text
    assert re.search(r"Get-ChildItem[^\n]*Remove-Item", text) is None
    # Never prints credentials.
    for line in re.findall(r"Write-Host[^\n]*", text):
        assert "PGPASSWORD" not in line and "Password" not in line


def test_restore_script_is_dry_run_by_default_and_requires_apply() -> None:
    text = _read("scripts/restore.ps1")
    assert "param(" in text and "Apply" in text
    assert "[switch]$Apply" in text
    assert "pg_restore" in text
    assert "--clean" in text and "--if-exists" in text and "--no-owner" in text
    assert "DRY-RUN" in text.upper() or "dry-run" in text
    assert "-Recurse" not in text
    assert "Remove-Item" not in text


def test_secret_scanner_script_uses_git_ls_files() -> None:
    text = _read("scripts/secret_scan.py")
    assert "git ls-files" in text
    assert ".env" in text
    assert "git" in text


def test_readme_documents_manual_and_compose_startup() -> None:
    text = _read("README.md")
    assert "uvicorn" in text
    assert "docker compose" in text
    assert "alembic" in text
    assert "8000" in text


def test_operations_documents_tailscale_and_big_agi_boundary() -> None:
    text = _read("docs/operations.md")
    for keyword in (
        "Tailscale",
        "tailnet",
        "Funnel",
        "Big-AGI",
        "/v1/chat/completions",
        "backup",
        "restore",
    ):
        assert keyword in text, f"operations.md must cover {keyword}"


def test_licenses_document_sources_without_inventing_a_project_license() -> None:
    text = _read("docs/licenses.md")
    assert "Big-AGI" in text
    assert "Ombre" in text or "Operit" in text
    assert "license" in text.lower()
