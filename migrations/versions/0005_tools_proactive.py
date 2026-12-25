"""Create tool approvals and proactive tables; extend chat message metadata.

Revision ID: 0005_tools_proactive
Revises: 0004_chat_provider_usage
Create Date: 2026-08-11
"""

from alembic import op
import sqlalchemy as sa


revision = "0005_tools_proactive"
down_revision = "0004_chat_provider_usage"
branch_labels = None
depends_on = None

_ROLE_CONTENT_CHECK = (
    "role IN ('system', 'user') "
    "AND content IS NOT NULL "
    "AND tool_call_id IS NULL "
    "AND tool_calls IS NULL "
    "OR role = 'assistant' "
    "AND tool_call_id IS NULL "
    "AND (content IS NOT NULL OR tool_calls IS NOT NULL) "
    "OR role = 'tool' "
    "AND content IS NOT NULL "
    "AND tool_call_id IS NOT NULL "
    "AND tool_calls IS NULL"
)


def upgrade() -> None:
    op.create_table(
        "tool_approvals",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("tool_name", sa.String(length=64), nullable=False),
        sa.Column("declared_risk", sa.String(length=16), nullable=False),
        sa.Column("canonical_arguments_json", sa.Text(), nullable=False),
        sa.Column("argument_digest", sa.String(length=64), nullable=False),
        sa.Column("definition_digest", sa.String(length=64), nullable=False),
        sa.Column("request_origin", sa.String(length=24), nullable=False),
        sa.Column("state", sa.String(length=16), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("claimed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("result_code", sa.String(length=64), nullable=True),
        sa.Column("error_category", sa.String(length=32), nullable=True),
        sa.CheckConstraint(
            "declared_risk IN ('write', 'external', 'destructive')",
            name="ck_tool_approval_risk",
        ),
        sa.CheckConstraint(
            "state IN "
            "('pending', 'executing', 'consumed', 'rejected', 'expired', 'failed')",
            name="ck_tool_approval_state",
        ),
        sa.CheckConstraint(
            "request_origin IN ('user', 'proactive', 'internal')",
            name="ck_tool_approval_origin",
        ),
        sa.CheckConstraint(
            "expires_at > created_at",
            name="ck_tool_approval_expiry",
        ),
        sa.CheckConstraint(
            "length(argument_digest) = 64",
            name="ck_tool_approval_argument_digest",
        ),
        sa.CheckConstraint(
            "length(definition_digest) = 64",
            name="ck_tool_approval_definition_digest",
        ),
        sa.CheckConstraint(
            "state != 'pending' OR (claimed_at IS NULL AND completed_at IS NULL)",
            name="ck_tool_approval_pending_unclaimed",
        ),
        sa.CheckConstraint(
            "state != 'executing' "
            "OR (claimed_at IS NOT NULL AND completed_at IS NULL)",
            name="ck_tool_approval_executing_claimed",
        ),
        sa.CheckConstraint(
            "state NOT IN ('consumed', 'rejected', 'expired', 'failed') "
            "OR completed_at IS NOT NULL",
            name="ck_tool_approval_terminal_completed",
        ),
    )
    op.create_index(
        "ix_tool_approvals_state_expiry",
        "tool_approvals",
        ["state", "expires_at", "created_at"],
    )

    op.create_table(
        "proactive_settings",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("enabled", sa.Boolean(), server_default=sa.false(), nullable=False),
        sa.Column("timezone", sa.String(length=100), nullable=False),
        sa.Column("quiet_start_minutes", sa.Integer(), nullable=False),
        sa.Column("quiet_end_minutes", sa.Integer(), nullable=False),
        sa.Column("daily_max", sa.Integer(), nullable=False),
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
        sa.CheckConstraint("id = 1", name="ck_proactive_settings_singleton"),
        sa.CheckConstraint(
            "quiet_start_minutes >= 0 AND quiet_start_minutes <= 1439",
            name="ck_proactive_settings_quiet_start",
        ),
        sa.CheckConstraint(
            "quiet_end_minutes >= 0 AND quiet_end_minutes <= 1439",
            name="ck_proactive_settings_quiet_end",
        ),
        sa.CheckConstraint(
            "daily_max >= 1 AND daily_max <= 3",
            name="ck_proactive_settings_daily_max",
        ),
    )
    proactive_settings_table = sa.table(
        "proactive_settings",
        sa.column("id", sa.Integer()),
        sa.column("enabled", sa.Boolean()),
        sa.column("timezone", sa.String(length=100)),
        sa.column("quiet_start_minutes", sa.Integer()),
        sa.column("quiet_end_minutes", sa.Integer()),
        sa.column("daily_max", sa.Integer()),
    )
    op.bulk_insert(
        proactive_settings_table,
        [
            {
                "id": 1,
                "enabled": False,
                "timezone": "Asia/Shanghai",
                "quiet_start_minutes": 23 * 60,
                "quiet_end_minutes": 8 * 60,
                "daily_max": 3,
            }
        ],
    )

    op.create_table(
        "proactive_jobs",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("type", sa.String(length=24), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("enabled", sa.Boolean(), server_default=sa.false(), nullable=False),
        sa.Column(
            "user_confirmed",
            sa.Boolean(),
            server_default=sa.false(),
            nullable=False,
        ),
        sa.Column("confirmed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("timezone", sa.String(length=100), nullable=False),
        sa.Column("next_run_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("recurrence_seconds", sa.Integer(), nullable=True),
        sa.Column("tool_request_name", sa.String(length=64), nullable=True),
        sa.Column("tool_request_arguments_json", sa.Text(), nullable=True),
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
            "type IN ('reminder', 'project_followup')",
            name="ck_proactive_job_type",
        ),
        sa.CheckConstraint(
            "length(trim(content)) > 0",
            name="ck_proactive_job_content_nonblank",
        ),
        sa.CheckConstraint(
            "recurrence_seconds IS NULL OR recurrence_seconds > 0",
            name="ck_proactive_job_recurrence",
        ),
        sa.CheckConstraint(
            "user_confirmed OR confirmed_at IS NULL",
            name="ck_proactive_job_confirmation",
        ),
        sa.CheckConstraint(
            "tool_request_name IS NULL OR tool_request_arguments_json IS NOT NULL",
            name="ck_proactive_job_tool_request_pair",
        ),
    )
    op.create_index(
        "ix_proactive_jobs_next_run_enabled",
        "proactive_jobs",
        ["next_run_at", "enabled"],
    )

    op.create_table(
        "proactive_deliveries",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column(
            "job_id",
            sa.Uuid(),
            sa.ForeignKey("proactive_jobs.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("run_key", sa.String(length=128), nullable=False),
        sa.Column("local_date", sa.Date(), nullable=False),
        sa.Column("daily_slot", sa.Integer(), nullable=False),
        sa.Column("state", sa.String(length=16), nullable=False),
        sa.Column("claimed_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("delivered_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("error_category", sa.String(length=32), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.CheckConstraint(
            "state IN ('claimed', 'delivered', 'failed', 'skipped')",
            name="ck_proactive_delivery_state",
        ),
        sa.CheckConstraint(
            "daily_slot >= 1 AND daily_slot <= 3",
            name="ck_proactive_delivery_daily_slot",
        ),
        sa.CheckConstraint(
            "length(trim(run_key)) > 0",
            name="ck_proactive_delivery_run_key_nonblank",
        ),
        sa.CheckConstraint(
            "state != 'delivered' OR delivered_at IS NOT NULL",
            name="ck_proactive_delivery_delivered_timestamp",
        ),
        sa.UniqueConstraint("run_key", name="uq_proactive_delivery_run_key"),
        sa.UniqueConstraint(
            "local_date",
            "daily_slot",
            name="uq_proactive_delivery_date_slot",
        ),
    )

    with op.batch_alter_table("chat_messages", recreate="auto") as batch:
        batch.add_column(sa.Column("name", sa.String(length=64), nullable=True))
        batch.add_column(
            sa.Column("tool_call_id", sa.String(length=128), nullable=True)
        )
        batch.add_column(sa.Column("tool_calls", sa.JSON(), nullable=True))
        batch.alter_column("content", existing_type=sa.Text(), nullable=True)
        batch.drop_constraint("ck_chat_message_content_nonempty", type_="check")
        batch.create_check_constraint(
            "ck_chat_message_role_content",
            _ROLE_CONTENT_CHECK,
        )


def downgrade() -> None:
    with op.batch_alter_table("chat_messages", recreate="auto") as batch:
        batch.drop_constraint("ck_chat_message_role_content", type_="check")
        batch.alter_column("content", existing_type=sa.Text(), nullable=False)
        batch.drop_column("tool_calls")
        batch.drop_column("tool_call_id")
        batch.drop_column("name")
        batch.create_check_constraint(
            "ck_chat_message_content_nonempty",
            "length(content) > 0",
        )

    op.drop_table("proactive_deliveries")
    op.drop_index(
        "ix_proactive_jobs_next_run_enabled",
        table_name="proactive_jobs",
    )
    op.drop_table("proactive_jobs")
    op.drop_table("proactive_settings")
    op.drop_index(
        "ix_tool_approvals_state_expiry",
        table_name="tool_approvals",
    )
    op.drop_table("tool_approvals")
