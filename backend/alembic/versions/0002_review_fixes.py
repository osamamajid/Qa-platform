"""session revocation after password reset; exact reputation deltas per vote

Revision ID: 0002
Revises: 0001
"""
from alembic import op
import sqlalchemy as sa

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("users", sa.Column("tokens_valid_after", sa.DateTime(timezone=True), nullable=True))
    op.add_column("votes", sa.Column("rep_delta", sa.Integer(), server_default="0", nullable=False))


def downgrade() -> None:
    op.drop_column("votes", "rep_delta")
    op.drop_column("users", "tokens_valid_after")
