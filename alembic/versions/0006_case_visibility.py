"""Bind re-entered handoff receipts to the specific receiving session."""

import sqlalchemy as sa

from alembic import op

revision = "0006"
down_revision = "0005"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # Neither free text nor the last conversation focus proves a historic grant.
    op.create_table(
        "handoff_sessions",
        sa.Column(
            "case_id",
            sa.String(64),
            sa.ForeignKey("service_cases.case_id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column(
            "session_id",
            sa.String(64),
            sa.ForeignKey("sessions.session_id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column(
            "ticket_id",
            sa.String(64),
            sa.ForeignKey("handoff_tickets.ticket_id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("user_id", sa.String(64), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("handoff_sessions")
