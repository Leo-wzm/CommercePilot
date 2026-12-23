"""Persisted context, confirmations, runs and immutable knowledge snapshots.

Revision ID: 0003
Revises: 0002
"""

import sqlalchemy as sa

from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "sessions", sa.Column("summary_through", sa.Integer(), nullable=False, server_default="0")
    )
    op.add_column(
        "sessions", sa.Column("summary_revision", sa.Integer(), nullable=False, server_default="0")
    )
    op.add_column(
        "sessions", sa.Column("task_json", sa.Text(), nullable=False, server_default="{}")
    )
    op.create_table(
        "pending_actions",
        sa.Column("action_id", sa.String(64), primary_key=True),
        sa.Column("session_id", sa.String(64), nullable=False, index=True),
        sa.Column("user_id", sa.String(64), nullable=False),
        sa.Column("tool_name", sa.String(128), nullable=False),
        sa.Column("arguments_json", sa.Text(), nullable=False),
        sa.Column("fingerprint", sa.String(64), nullable=False),
        sa.Column("summary", sa.Text(), nullable=False),
        sa.Column("risk", sa.String(32), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("result_json", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_table(
        "knowledge_heads",
        sa.Column("name", sa.String(128), primary_key=True),
        sa.Column("version_id", sa.String(64), nullable=True),
    )
    op.create_table(
        "knowledge_revisions",
        sa.Column("revision_id", sa.String(64), primary_key=True),
        sa.Column("document_id", sa.String(128), nullable=False, index=True),
        sa.Column("relative_path", sa.Text(), nullable=False),
        sa.Column("chunks_json", sa.Text(), nullable=False),
        sa.Column("embeddings_json", sa.Text(), nullable=False),
    )
    op.create_table(
        "knowledge_versions",
        sa.Column("version_id", sa.String(64), primary_key=True),
        sa.Column("namespace", sa.String(128), nullable=False, index=True),
        sa.Column("manifest_json", sa.Text(), nullable=False),
        sa.Column("collection_name", sa.String(192), nullable=False),
        sa.Column("embedding_fingerprint", sa.Text(), nullable=False),
        sa.Column("chunk_count", sa.Integer(), nullable=False),
        sa.Column("published", sa.Boolean(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_table(
        "agent_runs",
        sa.Column("run_id", sa.String(64), primary_key=True),
        sa.Column("trace_id", sa.String(64), nullable=False, index=True),
        sa.Column("session_id", sa.String(64), nullable=False, index=True),
        sa.Column("knowledge_version", sa.String(64), nullable=True),
        sa.Column("details_json", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )


def downgrade() -> None:
    for table in (
        "agent_runs",
        "knowledge_versions",
        "knowledge_revisions",
        "knowledge_heads",
        "pending_actions",
    ):
        op.drop_table(table)
    for column in ("task_json", "summary_revision", "summary_through"):
        op.drop_column("sessions", column)
