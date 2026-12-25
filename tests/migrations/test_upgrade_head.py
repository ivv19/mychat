from __future__ import annotations

from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, inspect


def test_alembic_upgrade_head_creates_temporal_and_outbox_contract(tmp_path, monkeypatch) -> None:
    database_path = tmp_path / "migration.db"
    monkeypatch.setenv("MYCHAT_DATABASE_URL", f"sqlite+aiosqlite:///{database_path.as_posix()}")
    monkeypatch.setenv("MYCHAT_ENV", "test")

    config = Config("alembic.ini")
    command.upgrade(config, "head")

    engine = create_engine(f"sqlite:///{database_path.as_posix()}")
    inspector = inspect(engine)
    assert {"temporal_events", "graph_outbox", "chat_response_contexts"} <= set(inspector.get_table_names())
    assert inspector.get_pk_constraint("chat_response_contexts")["constrained_columns"] == ["message_id"]
    assert inspector.get_foreign_keys("chat_response_contexts")[0]["options"].get("ondelete") == "CASCADE"
    assert "ix_current_temporal_event" in {index["name"] for index in inspector.get_indexes("temporal_events")}
    assert "uq_graph_outbox_memory_operation" in {index["name"] for index in inspector.get_indexes("graph_outbox")}
    assert {constraint["name"] for constraint in inspector.get_check_constraints("temporal_events")} == {
        "ck_temporal_event_canonical_key_nonblank",
        "ck_temporal_event_confidence",
        "ck_temporal_event_status",
    }
    assert {constraint["name"] for constraint in inspector.get_check_constraints("graph_outbox")} == {
        "ck_graph_outbox_attempts",
        "ck_graph_outbox_operation",
        "ck_graph_outbox_state",
    }
    temporal_columns = {
        column["name"]: column for column in inspector.get_columns("temporal_events")
    }
    assert temporal_columns["created_at"]["nullable"] is False
    assert temporal_columns["updated_at"]["nullable"] is False
    assert {foreign_key["options"].get("ondelete") for foreign_key in inspector.get_foreign_keys("temporal_events")} == {"SET NULL"}
    assert inspector.get_foreign_keys("graph_outbox")[0]["options"].get("ondelete") == "CASCADE"
    engine.dispose()
