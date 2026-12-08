"""app-generated secrets shared between instances (JWT signing key on serverless hosts)

Revision ID: 0004
Revises: 0003
"""
from alembic import op
import sqlalchemy as sa

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table("app_secrets", sa.Column("key", sa.String(64), primary_key=True),
                    sa.Column("value", sa.String(255), nullable=False))


def downgrade() -> None:
    op.drop_table("app_secrets")
