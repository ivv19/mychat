from __future__ import annotations

from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.exc import IntegrityError


def _check_names(inspector, table: str) -> set[str]:
    return {
        constraint["name"]
        for constraint in inspector.get_check_constraints(table)
    }


def _unique_names(inspector, table: str) -> set[str]:
    return {
        constraint["name"]
        for constraint in inspector.get_unique_constraints(table)
    }


def _columns(inspector, table: str) -> dict[str, bool]:
    return {
        column["name"]: column["nullable"]
        for column in inspector.get_columns(table)
    }


def _upgrade(tmp_path, monkeypatch, revision: str) -> Config:
    database_path = tmp_path / "task5-migration.db"
    monkeypatch.setenv(
        "MYCHAT_DATABASE_URL",
        f"sqlite+aiosqlite:///{database_path.as_posix()}",
    )
    monkeypatch.setenv("MYCHAT_ENV", "test")
    config = Config("alembic.ini")
    command.upgrade(config, revision)
    return config


def test_task5_revision_extends_the_existing_linear_chain() -> None:
    config = Config("alembic.ini")
    script = ScriptDirectory.from_config(config)

    revision = script.get_revision("0005_tools_proactive")

    assert revision is not None
    assert revision.down_revision == "0004_chat_provider_usage"
    assert revision in tuple(script.iterate_revisions("head", "base"))


def test_upgrade_head_creates_tool_and_proactive_schema(
    tmp_path, monkeypatch
) -> None:
    _upgrade(tmp_path, monkeypatch, "head")

    engine = create_engine(
        f"sqlite:///{(tmp_path / 'task5-migration.db').as_posix()}"
    )
    inspector = inspect(engine)

    tables = set(inspector.get_table_names())
    assert {
        "tool_approvals",
        "proactive_settings",
        "proactive_jobs",
        "proactive_deliveries",
    } <= tables

    approval_columns = _columns(inspector, "tool_approvals")
    assert approval_columns["canonical_arguments_json"] is False
    assert approval_columns["claimed_at"] is True
    assert approval_columns["completed_at"] is True
    assert _check_names(inspector, "tool_approvals") == {
        "ck_tool_approval_risk",
        "ck_tool_approval_state",
        "ck_tool_approval_origin",
        "ck_tool_approval_expiry",
        "ck_tool_approval_argument_digest",
        "ck_tool_approval_definition_digest",
        "ck_tool_approval_pending_unclaimed",
        "ck_tool_approval_executing_claimed",
        "ck_tool_approval_terminal_completed",
    }
    assert "ix_tool_approvals_state_expiry" in {
        index["name"] for index in inspector.get_indexes("tool_approvals")
    }

    settings_columns = _columns(inspector, "proactive_settings")
    assert settings_columns["enabled"] is False
    assert _check_names(inspector, "proactive_settings") == {
        "ck_proactive_settings_singleton",
        "ck_proactive_settings_quiet_start",
        "ck_proactive_settings_quiet_end",
        "ck_proactive_settings_daily_max",
    }

    job_columns = _columns(inspector, "proactive_jobs")
    assert job_columns["content"] is False
    assert job_columns["confirmed_at"] is True
    assert job_columns["tool_request_name"] is True
    assert job_columns["tool_request_arguments_json"] is True
    assert "ck_proactive_job_tool_request_pair" in _check_names(
        inspector, "proactive_jobs"
    )
    assert "ix_proactive_jobs_next_run_enabled" in {
        index["name"] for index in inspector.get_indexes("proactive_jobs")
    }

    assert _unique_names(inspector, "proactive_deliveries") == {
        "uq_proactive_delivery_run_key",
        "uq_proactive_delivery_date_slot",
    }
    assert {
        foreign_key["options"].get("ondelete")
        for foreign_key in inspector.get_foreign_keys("proactive_deliveries")
    } == {"CASCADE"}

    message_columns = _columns(inspector, "chat_messages")
    assert message_columns["content"] is True
    assert message_columns["name"] is True
    assert message_columns["tool_call_id"] is True
    assert message_columns["tool_calls"] is True
    assert "ck_chat_message_role_content" in _check_names(
        inspector, "chat_messages"
    )

    with engine.connect() as connection:
        settings = connection.execute(
            text("SELECT id, enabled, timezone, quiet_start_minutes, "
                 "quiet_end_minutes, daily_max FROM proactive_settings")
        ).one()
    assert settings == (1, 0, "Asia/Shanghai", 23 * 60, 8 * 60, 3)

    engine.dispose()


def test_upgrade_from_0004_preserves_existing_chat_rows(
    tmp_path, monkeypatch
) -> None:
    _upgrade(tmp_path, monkeypatch, "0004_chat_provider_usage")

    engine = create_engine(
        f"sqlite:///{(tmp_path / 'task5-migration.db').as_posix()}"
    )
    with engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO conversations (id, title, mode, created_at, "
                "updated_at) VALUES (1, 'old', 'work', "
                "'2026-07-01 00:00:00', '2026-07-01 00:00:00')"
            )
        )
        connection.execute(
            text(
                "INSERT INTO chat_messages (id, conversation_id, role, "
                "content, client_at, timezone, provider_visible, created_at) "
                "VALUES (1, 1, 'user', 'old message', "
                "'2026-07-01 00:00:00', 'UTC', 1, '2026-07-01 00:00:00')"
            )
        )
    engine.dispose()

    config = Config("alembic.ini")
    command.upgrade(config, "head")

    engine = create_engine(
        f"sqlite:///{(tmp_path / 'task5-migration.db').as_posix()}"
    )
    with engine.connect() as connection:
        row = connection.execute(
            text("SELECT role, content FROM chat_messages WHERE id = 1")
        ).one()
        assert row == ("user", "old message")
        assistant_row = connection.execute(
            text(
                "INSERT INTO chat_messages (id, conversation_id, role, "
                "content, tool_calls, client_at, timezone, provider_visible, "
                "created_at) VALUES (2, 1, 'assistant', NULL, "
                "'[{\"id\":\"c1\",\"type\":\"function\",\"function\":"
                "{\"name\":\"x\",\"arguments\":\"{}\"}}]', "
                "'2026-07-01 00:00:00', 'UTC', 1, '2026-07-01 00:00:00')"
            )
        )
        assert assistant_row.rowcount == 1
    engine.dispose()


def test_role_aware_content_constraint_rejects_invalid_shapes(
    tmp_path, monkeypatch
) -> None:
    _upgrade(tmp_path, monkeypatch, "head")

    engine = create_engine(
        f"sqlite:///{(tmp_path / 'task5-migration.db').as_posix()}"
    )
    with engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO conversations (id, title, mode, created_at, "
                "updated_at) VALUES (1, 'c', 'work', "
                "'2026-07-01 00:00:00', '2026-07-01 00:00:00')"
            )
        )

    def insert(statement: str) -> None:
        with engine.begin() as connection:
            connection.execute(text(statement))

    # system role with NULL content is invalid.
    try:
        insert(
            "INSERT INTO chat_messages (id, conversation_id, role, content, "
            "client_at, timezone, provider_visible, created_at) "
            "VALUES (1, 1, 'system', NULL, '2026-07-01 00:00:00', "
            "'UTC', 1, '2026-07-01 00:00:00')"
        )
        raise AssertionError("system NULL content must fail")
    except IntegrityError:
        pass

    # tool role without tool_call_id is invalid.
    try:
        insert(
            "INSERT INTO chat_messages (id, conversation_id, role, content, "
            "tool_call_id, client_at, timezone, provider_visible, created_at) "
            "VALUES (2, 1, 'tool', 'result', NULL, "
            "'2026-07-01 00:00:00', 'UTC', 1, '2026-07-01 00:00:00')"
        )
        raise AssertionError("tool without call id must fail")
    except IntegrityError:
        pass

    engine.dispose()


def test_approval_and_delivery_constraints_reject_unsafe_rows(
    tmp_path, monkeypatch
) -> None:
    _upgrade(tmp_path, monkeypatch, "head")

    engine = create_engine(
        f"sqlite:///{(tmp_path / 'task5-migration.db').as_posix()}"
    )

    def insert(statement: str) -> None:
        with engine.begin() as connection:
            connection.execute(text(statement))

    # read risk is never allowed on the approval table.
    try:
        insert(
            "INSERT INTO tool_approvals (id, tool_name, declared_risk, "
            "canonical_arguments_json, argument_digest, definition_digest, "
            "request_origin, state, created_at, expires_at) "
            "VALUES ('00000000-0000-0000-0000-000000000001', 'x', 'read', "
            "'{}', 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa', "
            "'bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb', "
            "'user', 'pending', '2026-07-01 00:00:00', '2026-07-01 00:15:00')"
        )
        raise AssertionError("read approval must fail")
    except IntegrityError:
        pass

    # Duplicate run keys are rejected.
    with engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO proactive_jobs (id, type, content, enabled, "
                "user_confirmed, timezone, next_run_at, created_at, updated_at) "
                "VALUES ('00000000-0000-0000-0000-000000000002', 'reminder', "
                "'hello', 1, 1, 'UTC', '2026-07-01 00:00:00', "
                "'2026-07-01 00:00:00', '2026-07-01 00:00:00')"
            )
        )
        connection.execute(
            text(
                "INSERT INTO proactive_deliveries (id, job_id, run_key, "
                "local_date, daily_slot, state, claimed_at, created_at) "
                "VALUES ('00000000-0000-0000-0000-000000000003', "
                "'00000000-0000-0000-0000-000000000002', 'run-1', "
                "'2026-07-01', 1, 'claimed', '2026-07-01 00:00:00', "
                "'2026-07-01 00:00:00')"
            )
        )
    try:
        insert(
            "INSERT INTO proactive_deliveries (id, job_id, run_key, "
            "local_date, daily_slot, state, claimed_at, created_at) "
            "VALUES ('00000000-0000-0000-0000-000000000004', "
            "'00000000-0000-0000-0000-000000000002', 'run-1', "
            "'2026-07-01', 2, 'claimed', '2026-07-01 00:00:00', "
            "'2026-07-01 00:00:00')"
        )
        raise AssertionError("duplicate run key must fail")
    except IntegrityError:
        pass

    engine.dispose()


def test_downgrade_restores_previous_schema(tmp_path, monkeypatch) -> None:
    _upgrade(tmp_path, monkeypatch, "head")

    config = Config("alembic.ini")
    command.downgrade(config, "0004_chat_provider_usage")

    engine = create_engine(
        f"sqlite:///{(tmp_path / 'task5-migration.db').as_posix()}"
    )
    inspector = inspect(engine)
    tables = set(inspector.get_table_names())
    assert {"tool_approvals", "proactive_deliveries"} & tables == set()
    message_columns = _columns(inspector, "chat_messages")
    assert message_columns["content"] is False
    assert "name" not in message_columns
    assert "ck_chat_message_content_nonempty" in _check_names(
        inspector, "chat_messages"
    )
    engine.dispose()
