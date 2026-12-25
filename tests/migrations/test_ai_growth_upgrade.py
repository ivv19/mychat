from __future__ import annotations

from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory
from sqlalchemy import create_engine, inspect


GROWTH_TABLES = {
    "growth_settings",
    "growth_events",
    "knowledge_items",
    "knowledge_shares",
}


def test_growth_revision_extends_the_linear_chain() -> None:
    config = Config("alembic.ini")
    script = ScriptDirectory.from_config(config)
    revision = script.get_revision("0012_ai_growth_knowledge")
    assert revision is not None
    assert revision.down_revision == "0011_proactive_job_title"
    assert revision in tuple(script.iterate_revisions("head", "base"))


def test_upgrade_head_creates_growth_tables_and_constraints(
    tmp_path, monkeypatch
) -> None:
    database_path = tmp_path / "growth-migration.db"
    monkeypatch.setenv(
        "MYCHAT_DATABASE_URL",
        f"sqlite+aiosqlite:///{database_path.as_posix()}",
    )
    monkeypatch.setenv("MYCHAT_ENV", "test")

    config = Config("alembic.ini")
    command.upgrade(config, "head")

    engine = create_engine(f"sqlite:///{database_path.as_posix()}")
    inspector = inspect(engine)
    assert GROWTH_TABLES <= set(inspector.get_table_names())

    settings_checks = {
        constraint["name"]
        for constraint in inspector.get_check_constraints("growth_settings")
    }
    assert {
        "ck_growth_settings_singleton",
        "ck_growth_settings_item_cap",
        "ck_growth_settings_share_max",
        "ck_growth_settings_retention",
        "ck_growth_settings_max_items",
    } <= settings_checks

    event_checks = {
        constraint["name"]
        for constraint in inspector.get_check_constraints("growth_events")
    }
    assert "ck_growth_event_kind" in event_checks
    assert "ck_growth_event_tokens_nonnegative" in event_checks

    item_checks = {
        constraint["name"]
        for constraint in inspector.get_check_constraints("knowledge_items")
    }
    assert {
        "ck_knowledge_title_nonblank",
        "ck_knowledge_interest_score",
        "ck_knowledge_status",
        "ck_knowledge_source",
        "ck_knowledge_share_count",
    } <= item_checks
    indexes = {index["name"] for index in inspector.get_indexes("knowledge_items")}
    assert "ix_knowledge_status_interest" in indexes

    share_checks = {
        constraint["name"]
        for constraint in inspector.get_check_constraints("knowledge_shares")
    }
    assert "ck_knowledge_share_tokens_nonnegative" in share_checks
    assert inspector.get_foreign_keys("knowledge_shares")[0]["options"][
        "ondelete"
    ] == "CASCADE"
    engine.dispose()


def test_downgrade_removes_growth_tables(tmp_path, monkeypatch) -> None:
    database_path = tmp_path / "growth-migration-downgrade.db"
    monkeypatch.setenv(
        "MYCHAT_DATABASE_URL",
        f"sqlite+aiosqlite:///{database_path.as_posix()}",
    )
    monkeypatch.setenv("MYCHAT_ENV", "test")

    config = Config("alembic.ini")
    command.upgrade(config, "head")
    command.downgrade(config, "0011_proactive_job_title")

    engine = create_engine(f"sqlite:///{database_path.as_posix()}")
    inspector = inspect(engine)
    assert GROWTH_TABLES & set(inspector.get_table_names()) == set()
    engine.dispose()
