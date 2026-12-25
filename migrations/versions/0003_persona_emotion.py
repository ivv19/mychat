"""Create versioned persona and bounded emotion tables.

Revision ID: 0003_persona_emotion
Revises: 0002_temporal_graph_outbox
Create Date: 2026-07-23
"""

from alembic import op
import sqlalchemy as sa


revision = "0003_persona_emotion"
down_revision = "0002_temporal_graph_outbox"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "persona_core_versions",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("version", sa.Integer(), nullable=False),
        sa.Column("is_current", sa.Boolean(), nullable=False),
        sa.Column(
            "parent_id",
            sa.Uuid(),
            sa.ForeignKey("persona_core_versions.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("document", sa.JSON(), nullable=False),
        sa.Column("diff", sa.JSON(), nullable=False),
        sa.Column("reason", sa.String(length=500), nullable=True),
        sa.Column("actor", sa.String(length=64), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.CheckConstraint(
            "version > 0", name="ck_persona_core_version_positive"
        ),
        sa.CheckConstraint(
            "actor = 'user'", name="ck_persona_core_actor_user"
        ),
        sa.UniqueConstraint("version", name="uq_persona_core_version"),
    )
    op.create_index(
        "uq_current_persona_core",
        "persona_core_versions",
        ["is_current"],
        unique=True,
        sqlite_where=sa.text("is_current"),
        postgresql_where=sa.text("is_current"),
    )

    op.create_table(
        "persona_overlay_versions",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("trait", sa.String(length=100), nullable=False),
        sa.Column("version", sa.Integer(), nullable=False),
        sa.Column(
            "parent_id",
            sa.Uuid(),
            sa.ForeignKey("persona_overlay_versions.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("target", sa.Float(), nullable=False),
        sa.Column("delta", sa.Float(), nullable=False),
        sa.Column("state", sa.String(length=24), nullable=False),
        sa.Column("evidence_message_ids", sa.JSON(), nullable=False),
        sa.Column("reason", sa.String(length=500), nullable=True),
        sa.Column("actor", sa.String(length=64), nullable=False),
        sa.Column("valid_from", sa.DateTime(timezone=True), nullable=True),
        sa.Column("valid_to", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.CheckConstraint(
            "length(trim(trait)) > 0",
            name="ck_persona_overlay_trait_nonblank",
        ),
        sa.CheckConstraint(
            "target >= -1 AND target <= 1",
            name="ck_persona_overlay_target",
        ),
        sa.CheckConstraint(
            "actor = 'user' OR (delta >= -0.10 AND delta <= 0.10)",
            name="ck_persona_overlay_adaptive_delta",
        ),
        sa.CheckConstraint(
            "valid_to IS NULL OR (valid_from IS NOT NULL AND valid_to >= valid_from)",
            name="ck_persona_overlay_valid_interval",
        ),
        sa.CheckConstraint(
            "version > 0", name="ck_persona_overlay_version_positive"
        ),
        sa.CheckConstraint(
            "state IN ('proposed', 'active', 'rolled_back', 'rejected')",
            name="ck_persona_overlay_state",
        ),
        sa.CheckConstraint(
            "length(trim(actor)) > 0",
            name="ck_persona_overlay_actor_nonblank",
        ),
        sa.UniqueConstraint(
            "trait", "version", name="uq_persona_overlay_trait_version"
        ),
    )
    op.create_index(
        "uq_current_persona_overlay_trait",
        "persona_overlay_versions",
        ["trait"],
        unique=True,
        sqlite_where=sa.text("state = 'active' AND valid_to IS NULL"),
        postgresql_where=sa.text("state = 'active' AND valid_to IS NULL"),
    )

    op.create_table(
        "persona_trait_policies",
        sa.Column("trait", sa.String(length=100), primary_key=True),
        sa.Column("locked", sa.Boolean(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.CheckConstraint(
            "length(trim(trait)) > 0",
            name="ck_persona_trait_policy_trait_nonblank",
        ),
    )

    op.create_table(
        "persona_audit_events",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("action", sa.String(length=64), nullable=False),
        sa.Column("actor", sa.String(length=64), nullable=False),
        sa.Column(
            "core_version_id",
            sa.Uuid(),
            sa.ForeignKey("persona_core_versions.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column(
            "overlay_version_id",
            sa.Uuid(),
            sa.ForeignKey("persona_overlay_versions.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("trait", sa.String(length=100), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "length(trim(action)) > 0",
            name="ck_persona_audit_action_nonblank",
        ),
        sa.CheckConstraint(
            "length(trim(actor)) > 0",
            name="ck_persona_audit_actor_nonblank",
        ),
    )

    op.create_table(
        "emotion_baselines",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("valence", sa.Float(), nullable=False),
        sa.Column("arousal", sa.Float(), nullable=False),
        sa.Column("trust", sa.Float(), nullable=False),
        sa.Column("intimacy", sa.Float(), nullable=False),
        sa.Column("concern", sa.Float(), nullable=False),
        sa.Column("valence_half_life_seconds", sa.Float(), nullable=False),
        sa.Column("arousal_half_life_seconds", sa.Float(), nullable=False),
        sa.Column("trust_half_life_seconds", sa.Float(), nullable=False),
        sa.Column("intimacy_half_life_seconds", sa.Float(), nullable=False),
        sa.Column("concern_half_life_seconds", sa.Float(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.CheckConstraint(
            "id = 1", name="ck_emotion_baseline_singleton"
        ),
        sa.CheckConstraint(
            "valence >= -1 AND valence <= 1",
            name="ck_emotion_baseline_valence",
        ),
        sa.CheckConstraint(
            "arousal >= 0 AND arousal <= 1",
            name="ck_emotion_baseline_arousal",
        ),
        sa.CheckConstraint(
            "trust >= 0 AND trust <= 1",
            name="ck_emotion_baseline_trust",
        ),
        sa.CheckConstraint(
            "intimacy >= 0 AND intimacy <= 1",
            name="ck_emotion_baseline_intimacy",
        ),
        sa.CheckConstraint(
            "concern >= 0 AND concern <= 1",
            name="ck_emotion_baseline_concern",
        ),
        sa.CheckConstraint(
            "valence_half_life_seconds > 0",
            name="ck_emotion_baseline_valence_half_life",
        ),
        sa.CheckConstraint(
            "arousal_half_life_seconds > 0",
            name="ck_emotion_baseline_arousal_half_life",
        ),
        sa.CheckConstraint(
            "trust_half_life_seconds > 0",
            name="ck_emotion_baseline_trust_half_life",
        ),
        sa.CheckConstraint(
            "intimacy_half_life_seconds > 0",
            name="ck_emotion_baseline_intimacy_half_life",
        ),
        sa.CheckConstraint(
            "concern_half_life_seconds > 0",
            name="ck_emotion_baseline_concern_half_life",
        ),
    )
    baseline_table = sa.table(
        "emotion_baselines",
        sa.column("id", sa.Integer()),
        sa.column("valence", sa.Float()),
        sa.column("arousal", sa.Float()),
        sa.column("trust", sa.Float()),
        sa.column("intimacy", sa.Float()),
        sa.column("concern", sa.Float()),
        sa.column("valence_half_life_seconds", sa.Float()),
        sa.column("arousal_half_life_seconds", sa.Float()),
        sa.column("trust_half_life_seconds", sa.Float()),
        sa.column("intimacy_half_life_seconds", sa.Float()),
        sa.column("concern_half_life_seconds", sa.Float()),
    )
    op.bulk_insert(
        baseline_table,
        [
            {
                "id": 1,
                "valence": 0.0,
                "arousal": 0.2,
                "trust": 0.5,
                "intimacy": 0.1,
                "concern": 0.1,
                "valence_half_life_seconds": 21_600.0,
                "arousal_half_life_seconds": 3_600.0,
                "trust_half_life_seconds": 86_400.0,
                "intimacy_half_life_seconds": 172_800.0,
                "concern_half_life_seconds": 7_200.0,
            }
        ],
    )

    op.create_table(
        "emotion_snapshots",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("valence", sa.Float(), nullable=False),
        sa.Column("arousal", sa.Float(), nullable=False),
        sa.Column("trust", sa.Float(), nullable=False),
        sa.Column("intimacy", sa.Float(), nullable=False),
        sa.Column("concern", sa.Float(), nullable=False),
        sa.Column("trigger_ref", sa.String(length=255), nullable=False),
        sa.Column("occurred_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.CheckConstraint(
            "valence >= -1 AND valence <= 1",
            name="ck_emotion_snapshot_valence",
        ),
        sa.CheckConstraint(
            "arousal >= 0 AND arousal <= 1",
            name="ck_emotion_snapshot_arousal",
        ),
        sa.CheckConstraint(
            "trust >= 0 AND trust <= 1",
            name="ck_emotion_snapshot_trust",
        ),
        sa.CheckConstraint(
            "intimacy >= 0 AND intimacy <= 1",
            name="ck_emotion_snapshot_intimacy",
        ),
        sa.CheckConstraint(
            "concern >= 0 AND concern <= 1",
            name="ck_emotion_snapshot_concern",
        ),
        sa.CheckConstraint(
            "length(trim(trigger_ref)) > 0 AND length(trigger_ref) <= 255",
            name="ck_emotion_snapshot_trigger_ref",
        ),
    )


def downgrade() -> None:
    op.drop_table("emotion_snapshots")
    op.drop_table("emotion_baselines")
    op.drop_table("persona_audit_events")
    op.drop_table("persona_trait_policies")
    op.drop_index(
        "uq_current_persona_overlay_trait",
        table_name="persona_overlay_versions",
    )
    op.drop_table("persona_overlay_versions")
    op.drop_index(
        "uq_current_persona_core", table_name="persona_core_versions"
    )
    op.drop_table("persona_core_versions")
