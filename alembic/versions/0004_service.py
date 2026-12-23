"""Durable turns, case lifecycle and handoff receipts."""

import sqlalchemy as sa

from alembic import op

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "sessions", sa.Column("task_version", sa.Integer(), nullable=False, server_default="0")
    )
    for table in ("refunds", "returns"):
        for name, kind in [
            ("case_id", sa.String(64)),
            ("action_id", sa.String(64)),
            ("item_id", sa.Integer()),
            ("quantity", sa.Integer()),
        ]:
            op.add_column(table, sa.Column(name, kind))
        op.create_index("uq_" + table + "_action", table, ["action_id"], unique=True)
    for name, kind in [
        ("case_id", sa.String(64)),
        ("case_version", sa.Integer()),
        ("facts_hash", sa.String(64)),
    ]:
        op.add_column("pending_actions", sa.Column(name, kind))
    op.create_table(
        "turn_requests",
        sa.Column("user_id", sa.String(length=64), nullable=False, primary_key=True, unique=False),
        sa.Column(
            "request_key", sa.String(length=128), nullable=False, primary_key=True, unique=False
        ),
        sa.Column(
            "session_id", sa.String(length=64), nullable=False, primary_key=False, unique=False
        ),
        sa.Column(
            "fingerprint", sa.String(length=64), nullable=False, primary_key=False, unique=False
        ),
        sa.Column("owner", sa.String(length=64), nullable=False, primary_key=False, unique=False),
        sa.Column(
            "deadline", sa.DateTime(timezone=True), nullable=False, primary_key=False, unique=False
        ),
        sa.Column("status", sa.String(length=16), nullable=False, primary_key=False, unique=False),
        sa.Column("response_json", sa.Text(), nullable=True, primary_key=False, unique=False),
    )
    op.create_table(
        "service_cases",
        sa.Column("case_id", sa.String(length=64), nullable=False, primary_key=True, unique=False),
        sa.Column("user_id", sa.String(length=64), nullable=False, primary_key=False, unique=False),
        sa.Column(
            "session_id", sa.String(length=64), nullable=False, primary_key=False, unique=False
        ),
        sa.Column("order_id", sa.String(length=32), nullable=True, primary_key=False, unique=False),
        sa.Column("item_id", sa.Integer(), nullable=True, primary_key=False, unique=False),
        sa.Column("quantity", sa.Integer(), nullable=True, primary_key=False, unique=False),
        sa.Column("goal", sa.String(length=32), nullable=False, primary_key=False, unique=False),
        sa.Column("stage", sa.String(length=32), nullable=False, primary_key=False, unique=False),
        sa.Column("reason", sa.Text(), nullable=False, primary_key=False, unique=False),
        sa.Column(
            "proof_ref", sa.String(length=128), nullable=True, primary_key=False, unique=False
        ),
        sa.Column(
            "proof_at", sa.DateTime(timezone=True), nullable=True, primary_key=False, unique=False
        ),
        sa.Column(
            "rule_version", sa.String(length=64), nullable=False, primary_key=False, unique=False
        ),
        sa.Column("version", sa.Integer(), nullable=False, primary_key=False, unique=False),
        sa.Column("receipt", sa.Text(), nullable=True, primary_key=False, unique=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            primary_key=False,
            unique=False,
        ),
    )
    op.create_table(
        "handoff_tickets",
        sa.Column(
            "ticket_id", sa.String(length=64), nullable=False, primary_key=True, unique=False
        ),
        sa.Column("case_id", sa.String(length=64), nullable=False, primary_key=False, unique=False),
        sa.Column(
            "active_key", sa.String(length=64), nullable=True, primary_key=False, unique=True
        ),
        sa.Column("summary", sa.Text(), nullable=False, primary_key=False, unique=False),
        sa.Column("status", sa.String(length=16), nullable=False, primary_key=False, unique=False),
        sa.Column("assignee", sa.String(length=64), nullable=True, primary_key=False, unique=False),
        sa.Column("result", sa.Text(), nullable=True, primary_key=False, unique=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            primary_key=False,
            unique=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            primary_key=False,
            unique=False,
        ),
    )


def downgrade() -> None:
    for table in ("handoff_tickets", "service_cases", "turn_requests"):
        op.drop_table(table)
    for table in ("refunds", "returns"):
        op.drop_index("uq_" + table + "_action", table_name=table)
        for name in ["quantity", "item_id", "action_id", "case_id"]:
            op.drop_column(table, name)
    for name in ["facts_hash", "case_version", "case_id"]:
        op.drop_column("pending_actions", name)
    op.drop_column("sessions", "task_version")
