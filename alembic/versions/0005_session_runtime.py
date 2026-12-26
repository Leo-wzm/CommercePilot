"""Fence session writers and index verified case resume."""

import sqlalchemy as sa

from alembic import op

revision = "0005"
down_revision = "0004"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("turn_requests", sa.Column("bound_revision", sa.Integer(), nullable=True))
    op.add_column("turn_requests", sa.Column("predecessor", sa.String(64), nullable=True))
    # Unfinished pre-upgrade requests have no trustworthy object binding.
    op.execute("UPDATE turn_requests SET bound_revision=-1 WHERE response_json IS NULL")
    op.create_table(
        "session_leases",
        sa.Column("session_id", sa.String(64), primary_key=True),
        sa.Column("owner", sa.String(64), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index(
        "ix_case_resume", "service_cases", ["session_id", "user_id", "stage", "goal", "order_id"]
    )
    op.create_index("ix_history_window", "messages", ["session_id", "id"])


def downgrade() -> None:
    op.drop_index("ix_history_window", table_name="messages")
    op.drop_index("ix_case_resume", table_name="service_cases")
    op.drop_table("session_leases")
    op.drop_column("turn_requests", "predecessor")
    op.drop_column("turn_requests", "bound_revision")
