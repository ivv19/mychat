from __future__ import annotations

from io import StringIO

from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory
from sqlalchemy import create_engine, inspect, text

from mychat.emotion.service import DEFAULT_BASELINE, DEFAULT_HALF_LIFE_SECONDS


TASK3_TABLES = {
    "persona_core_versions",
    "persona_overlay_versions",
    "persona_trait_policies",
    "persona_audit_events",
    "emotion_baselines",
    "emotion_snapshots",
}


def column_nullability(inspector, table: str) -> dict[str, bool]:
    return {
        column["name"]: column["nullable"]
        for column in inspector.get_columns(table)
    }


def constraint_names(inspector, table: str) -> set[str]:
    return {
        constraint["name"]
        for constraint in inspector.get_check_constraints(table)
    }


def test_task3_revision_extends_the_existing_linear_chain() -> None:
    config = Config("alembic.ini")
    script = ScriptDirectory.from_config(config)
    revision = script.get_revision("0003_persona_emotion")
    assert revision is not None
    assert revision.down_revision == "0002_temporal_graph_outbox"
    assert "0004_chat_provider_usage" in revision.nextrev


def test_task3_postgresql_offline_sql_contains_production_partial_indexes(
    monkeypatch,
) -> None:
    monkeypatch.setenv(
        "MYCHAT_DATABASE_URL",
        "postgresql+asyncpg://mychat:placeholder@localhost:5432/mychat",
    )
    monkeypatch.setenv("MYCHAT_ENV", "test")
    output = StringIO()
    config = Config("alembic.ini", output_buffer=output)

    command.upgrade(config, "0003_persona_emotion", sql=True)

    rendered = output.getvalue()
    assert "CREATE UNIQUE INDEX uq_current_persona_core" in rendered
    assert "WHERE is_current" in rendered
    assert "CREATE UNIQUE INDEX uq_current_persona_overlay_trait" in rendered
    assert "WHERE state = 'active' AND valid_to IS NULL" in rendered
    assert "ck_persona_overlay_adaptive_delta" in rendered
    assert "ck_persona_overlay_valid_interval" in rendered


def test_alembic_upgrade_head_creates_task3_contract_and_seed(
    tmp_path, monkeypatch
) -> None:
    database_path = tmp_path / "task3-migration.db"
    monkeypatch.setenv(
        "MYCHAT_DATABASE_URL",
        f"sqlite+aiosqlite:///{database_path.as_posix()}",
    )
    monkeypatch.setenv("MYCHAT_ENV", "test")

    config = Config("alembic.ini")
    command.upgrade(config, "head")

    engine = create_engine(f"sqlite:///{database_path.as_posix()}")
    inspector = inspect(engine)
    assert TASK3_TABLES <= set(inspector.get_table_names())

    core_indexes = {
        index["name"]: index for index in inspector.get_indexes("persona_core_versions")
    }
    assert core_indexes["uq_current_persona_core"]["unique"] == 1
    assert "is_current" in str(
        core_indexes["uq_current_persona_core"]["dialect_options"]["sqlite_where"]
    )
    assert {
        constraint["name"]
        for constraint in inspector.get_unique_constraints("persona_core_versions")
    } == {"uq_persona_core_version"}
    assert constraint_names(inspector, "persona_core_versions") == {
        "ck_persona_core_actor_user",
        "ck_persona_core_version_positive",
    }
    assert inspector.get_foreign_keys("persona_core_versions")[0]["options"][
        "ondelete"
    ] == "SET NULL"
    core_nullability = column_nullability(inspector, "persona_core_versions")
    assert all(
        core_nullability[name] is False
        for name in (
            "id",
            "version",
            "is_current",
            "document",
            "diff",
            "actor",
            "created_at",
        )
    )
    assert core_nullability["parent_id"] is True
    assert core_nullability["reason"] is True

    overlay_indexes = {
        index["name"]: index
        for index in inspector.get_indexes("persona_overlay_versions")
    }
    current_overlay = overlay_indexes["uq_current_persona_overlay_trait"]
    assert current_overlay["unique"] == 1
    current_overlay_where = str(
        current_overlay["dialect_options"]["sqlite_where"]
    )
    assert "state = 'active'" in current_overlay_where
    assert "valid_to IS NULL" in current_overlay_where
    assert {
        constraint["name"]
        for constraint in inspector.get_unique_constraints(
            "persona_overlay_versions"
        )
    } == {"uq_persona_overlay_trait_version"}
    assert constraint_names(inspector, "persona_overlay_versions") == {
        "ck_persona_overlay_adaptive_delta",
        "ck_persona_overlay_actor_nonblank",
        "ck_persona_overlay_state",
        "ck_persona_overlay_target",
        "ck_persona_overlay_trait_nonblank",
        "ck_persona_overlay_valid_interval",
        "ck_persona_overlay_version_positive",
    }
    assert inspector.get_foreign_keys("persona_overlay_versions")[0]["options"][
        "ondelete"
    ] == "SET NULL"
    overlay_nullability = column_nullability(
        inspector, "persona_overlay_versions"
    )
    assert all(
        overlay_nullability[name] is False
        for name in (
            "id",
            "trait",
            "version",
            "target",
            "delta",
            "state",
            "evidence_message_ids",
            "actor",
            "created_at",
            "updated_at",
        )
    )
    assert all(
        overlay_nullability[name] is True
        for name in ("parent_id", "reason", "valid_from", "valid_to")
    )

    assert constraint_names(inspector, "persona_trait_policies") == {
        "ck_persona_trait_policy_trait_nonblank"
    }
    assert all(
        nullable is False
        for nullable in column_nullability(
            inspector, "persona_trait_policies"
        ).values()
    )

    audit_columns = column_nullability(inspector, "persona_audit_events")
    assert set(audit_columns) == {
        "id",
        "action",
        "actor",
        "core_version_id",
        "overlay_version_id",
        "trait",
        "created_at",
    }
    assert all(
        audit_columns[name] is False
        for name in ("id", "action", "actor", "created_at")
    )
    assert all(
        audit_columns[name] is True
        for name in ("core_version_id", "overlay_version_id", "trait")
    )
    assert constraint_names(inspector, "persona_audit_events") == {
        "ck_persona_audit_action_nonblank",
        "ck_persona_audit_actor_nonblank",
    }
    assert {
        foreign_key["options"].get("ondelete")
        for foreign_key in inspector.get_foreign_keys("persona_audit_events")
    } == {"SET NULL"}

    baseline_constraints = constraint_names(inspector, "emotion_baselines")
    assert baseline_constraints == {
        "ck_emotion_baseline_arousal",
        "ck_emotion_baseline_arousal_half_life",
        "ck_emotion_baseline_concern",
        "ck_emotion_baseline_concern_half_life",
        "ck_emotion_baseline_intimacy",
        "ck_emotion_baseline_intimacy_half_life",
        "ck_emotion_baseline_singleton",
        "ck_emotion_baseline_trust",
        "ck_emotion_baseline_trust_half_life",
        "ck_emotion_baseline_valence",
        "ck_emotion_baseline_valence_half_life",
    }
    assert all(
        nullable is False
        for nullable in column_nullability(inspector, "emotion_baselines").values()
    )

    snapshot_constraints = constraint_names(inspector, "emotion_snapshots")
    assert snapshot_constraints == {
        "ck_emotion_snapshot_arousal",
        "ck_emotion_snapshot_concern",
        "ck_emotion_snapshot_intimacy",
        "ck_emotion_snapshot_trigger_ref",
        "ck_emotion_snapshot_trust",
        "ck_emotion_snapshot_valence",
    }
    assert all(
        nullable is False
        for nullable in column_nullability(inspector, "emotion_snapshots").values()
    )

    with engine.connect() as connection:
        seed = connection.execute(
            text("SELECT * FROM emotion_baselines WHERE id = 1")
        ).mappings().one()
    for name, expected in DEFAULT_BASELINE.items():
        assert seed[name] == expected
    for name, expected in DEFAULT_HALF_LIFE_SECONDS.items():
        assert seed[f"{name}_half_life_seconds"] == expected
        assert seed[f"{name}_half_life_seconds"] > 0
    engine.dispose()
