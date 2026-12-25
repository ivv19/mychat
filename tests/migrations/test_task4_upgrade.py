from __future__ import annotations

from decimal import Decimal

import pytest
from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.exc import IntegrityError


TASK4_TABLES = {
    "conversations",
    "chat_messages",
    "usage_records",
    "budget_policies",
}


def _constraint_names(inspector, table: str) -> set[str]:
    return {
        constraint["name"]
        for constraint in inspector.get_check_constraints(table)
    }


def _unique_constraint_names(inspector, table: str) -> set[str]:
    return {
        constraint["name"]
        for constraint in inspector.get_unique_constraints(table)
    }


def _column_nullability(inspector, table: str) -> dict[str, bool]:
    return {
        column["name"]: column["nullable"]
        for column in inspector.get_columns(table)
    }


def test_task4_revision_extends_the_existing_linear_chain() -> None:
    config = Config("alembic.ini")
    script = ScriptDirectory.from_config(config)

    revision = script.get_revision("0004_chat_provider_usage")

    assert revision is not None
    assert revision.down_revision == "0003_persona_emotion"
    assert revision in tuple(script.iterate_revisions("head", "base"))


def test_alembic_upgrade_head_creates_task4_schema_and_budget_seed(
    tmp_path, monkeypatch
) -> None:
    database_path = tmp_path / "task4-migration.db"
    monkeypatch.setenv(
        "MYCHAT_DATABASE_URL",
        f"sqlite+aiosqlite:///{database_path.as_posix()}",
    )
    monkeypatch.setenv("MYCHAT_ENV", "test")

    config = Config("alembic.ini")
    command.upgrade(config, "head")

    engine = create_engine(f"sqlite:///{database_path.as_posix()}")
    inspector = inspect(engine)
    assert TASK4_TABLES <= set(inspector.get_table_names())

    assert _constraint_names(inspector, "conversations") == {
        "ck_conversation_mode"
    }
    conversation_columns = _column_nullability(inspector, "conversations")
    assert set(conversation_columns) == {
        "id",
        "title",
        "mode",
        "created_at",
        "updated_at",
        "compressed_until_at",
    }
    assert conversation_columns["title"] is True
    assert conversation_columns["compressed_until_at"] is True
    assert all(
        conversation_columns[name] is False
        for name in ("id", "mode", "created_at", "updated_at")
    )

    assert _constraint_names(inspector, "chat_messages") == {
        "ck_chat_message_role",
        "ck_chat_message_role_content",
        "ck_chat_message_timezone_nonblank",
    }
    assert _unique_constraint_names(inspector, "chat_messages") == {
        "uq_chat_message_provider_request_id"
    }
    message_columns = _column_nullability(inspector, "chat_messages")
    assert set(message_columns) == {
        "id",
        "conversation_id",
        "provider_request_id",
        "role",
        "content",
        "name",
        "tool_call_id",
        "tool_calls",
        "client_at",
        "timezone",
        "provider_visible",
        "created_at",
    }
    assert message_columns["provider_request_id"] is True
    assert message_columns["content"] is True
    assert message_columns["name"] is True
    assert message_columns["tool_call_id"] is True
    assert message_columns["tool_calls"] is True
    assert all(
        message_columns[name] is False
        for name in set(message_columns)
        - {"provider_request_id", "content", "name", "tool_call_id", "tool_calls"}
    )
    message_foreign_key = inspector.get_foreign_keys("chat_messages")[0]
    assert message_foreign_key["referred_table"] == "conversations"
    assert message_foreign_key["options"].get("ondelete") == "CASCADE"
    message_indexes = {
        index["name"]: index
        for index in inspector.get_indexes("chat_messages")
    }
    assert message_indexes[
        "ix_chat_messages_conversation_client_at"
    ]["column_names"] == ["conversation_id", "client_at"]

    assert _constraint_names(inspector, "usage_records") == {
        "ck_usage_record_cost_nonnegative",
        "ck_usage_record_estimate_nonnegative",
        "ck_usage_record_model_nonblank",
        "ck_usage_record_mode",
        "ck_usage_record_price_table_version_nonblank",
        "ck_usage_record_provider_nonblank",
        "ck_usage_record_provider_request_id_nonblank",
        "ck_usage_record_reasoning_tokens",
        "ck_usage_record_status",
        "ck_usage_record_succeeded_known",
        "ck_usage_record_tokens_nonnegative",
        "ck_usage_record_total_tokens",
        "ck_usage_record_unknown_has_no_actual",
    }
    assert _unique_constraint_names(inspector, "usage_records") == {
        "uq_usage_provider_request_id"
    }
    usage_columns = _column_nullability(inspector, "usage_records")
    assert set(usage_columns) == {
        "id",
        "conversation_id",
        "provider_request_id",
        "provider",
        "model",
        "resolved_mode",
        "estimated_input_tokens",
        "requested_output_tokens",
        "cache_hit_input_tokens",
        "cache_miss_input_tokens",
        "completion_tokens",
        "reasoning_tokens",
        "total_tokens",
        "cost_cny",
        "reserved_cost_cny",
        "usage_known",
        "reservation_expires_at",
        "price_table_version",
        "price_effective_date",
        "status",
        "created_at",
        "updated_at",
    }
    assert usage_columns["conversation_id"] is True
    assert all(
        usage_columns[name] is False
        for name in set(usage_columns) - {"conversation_id"}
    )
    usage_foreign_key = inspector.get_foreign_keys("usage_records")[0]
    assert usage_foreign_key["referred_table"] == "conversations"
    assert usage_foreign_key["options"].get("ondelete") == "SET NULL"
    usage_indexes = {
        index["name"]: index
        for index in inspector.get_indexes("usage_records")
    }
    assert usage_indexes[
        "ix_usage_records_created_at_status"
    ]["column_names"] == ["created_at", "status"]

    assert _constraint_names(inspector, "budget_policies") == {
        "ck_budget_policy_limit_order",
        "ck_budget_policy_limits_nonnegative",
        "ck_budget_policy_singleton",
        "ck_budget_policy_updated_by_nonblank",
    }
    policy_columns = _column_nullability(inspector, "budget_policies")
    assert policy_columns["override_updated_at"] is True
    assert all(
        policy_columns[name] is False
        for name in set(policy_columns) - {"override_updated_at"}
    )

    with engine.connect() as connection:
        seed = connection.execute(
            text("SELECT * FROM budget_policies WHERE id = 1")
        ).mappings().one()
    assert Decimal(str(seed["soft_limit_cny"])) == Decimal("50")
    assert Decimal(str(seed["hard_limit_cny"])) == Decimal("100")
    assert bool(seed["enabled"]) is True
    assert bool(seed["hard_override"]) is False
    assert seed["updated_by"] == "migration"
    assert seed["override_updated_at"] is None
    engine.dispose()


def test_task4_foreign_key_lifetimes_and_message_request_id_uniqueness(
    tmp_path, monkeypatch
) -> None:
    database_path = tmp_path / "task4-foreign-keys.db"
    monkeypatch.setenv(
        "MYCHAT_DATABASE_URL",
        f"sqlite+aiosqlite:///{database_path.as_posix()}",
    )
    monkeypatch.setenv("MYCHAT_ENV", "test")
    command.upgrade(Config("alembic.ini"), "head")

    engine = create_engine(f"sqlite:///{database_path.as_posix()}")
    with engine.begin() as connection:
        connection.execute(text("PRAGMA foreign_keys=ON"))
        connection.execute(
            text(
                "INSERT INTO conversations "
                "(id, mode) VALUES "
                "('00000000000000000000000000000001', 'work')"
            )
        )
        message_values = {
            "conversation_id": "00000000000000000000000000000001",
            "role": "user",
            "content": "local",
            "client_at": "2026-07-23 00:00:00+00:00",
            "timezone": "UTC",
            "provider_visible": True,
        }
        connection.execute(
            text(
                "INSERT INTO chat_messages "
                "(id, conversation_id, provider_request_id, role, content, "
                "client_at, timezone, provider_visible) "
                "VALUES (:id, :conversation_id, NULL, :role, :content, "
                ":client_at, :timezone, :provider_visible)"
            ),
            message_values
            | {"id": "00000000000000000000000000000002"},
        )
        connection.execute(
            text(
                "INSERT INTO chat_messages "
                "(id, conversation_id, provider_request_id, role, content, "
                "client_at, timezone, provider_visible) "
                "VALUES (:id, :conversation_id, NULL, :role, :content, "
                ":client_at, :timezone, :provider_visible)"
            ),
            message_values
            | {"id": "00000000000000000000000000000003"},
        )
        connection.execute(
            text(
                "INSERT INTO chat_messages "
                "(id, conversation_id, provider_request_id, role, content, "
                "client_at, timezone, provider_visible) "
                "VALUES (:id, :conversation_id, :provider_request_id, "
                "'assistant', :content, :client_at, :timezone, "
                ":provider_visible)"
            ),
            message_values
            | {
                "id": "00000000000000000000000000000005",
                "provider_request_id": "assistant-request-1",
            },
        )
        with pytest.raises(IntegrityError):
            with connection.begin_nested():
                connection.execute(
                    text(
                        "INSERT INTO chat_messages "
                        "(id, conversation_id, provider_request_id, role, "
                        "content, client_at, timezone, provider_visible) "
                        "VALUES (:id, :conversation_id, "
                        ":provider_request_id, 'assistant', :content, "
                        ":client_at, :timezone, :provider_visible)"
                    ),
                    message_values
                    | {
                        "id": "00000000000000000000000000000006",
                        "provider_request_id": "assistant-request-1",
                    },
                )
        connection.execute(
            text(
                "INSERT INTO usage_records "
                "(id, conversation_id, provider_request_id, provider, model, "
                "resolved_mode, estimated_input_tokens, requested_output_tokens, "
                "cache_hit_input_tokens, cache_miss_input_tokens, "
                "completion_tokens, reasoning_tokens, total_tokens, cost_cny, "
                "reserved_cost_cny, reservation_expires_at, "
                "price_table_version, price_effective_date, "
                "status) VALUES "
                "('00000000000000000000000000000004', "
                "'00000000000000000000000000000001', 'request-1', "
                "'offline', 'offline', 'work', 1, 2, 0, 0, 0, 0, 0, "
                "0, 0, '2026-07-23 00:30:00+00:00', "
                "'offline-v1', '2026-07-23', 'reserved')"
            )
        )
        connection.execute(
            text(
                "DELETE FROM conversations "
                "WHERE id = '00000000000000000000000000000001'"
            )
        )
        assert connection.scalar(
            text("SELECT count(*) FROM chat_messages")
        ) == 0
        assert connection.scalar(
            text(
                "SELECT conversation_id FROM usage_records "
                "WHERE provider_request_id = 'request-1'"
            )
        ) is None
        assert connection.scalar(
            text(
                "SELECT usage_known FROM usage_records "
                "WHERE provider_request_id = 'request-1'"
            )
        ) in (False, 0)
    engine.dispose()
