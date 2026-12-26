"""Keep the external editorial ticket and approval file digest with a snapshot."""

import sqlalchemy as sa

from alembic import op

revision = "0007"
down_revision = "0006"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("knowledge_versions", sa.Column("review_ticket", sa.String(40), nullable=True))
    op.add_column("knowledge_versions", sa.Column("review_digest", sa.String(64), nullable=True))


def downgrade() -> None:
    op.drop_column("knowledge_versions", "review_digest")
    op.drop_column("knowledge_versions", "review_ticket")
