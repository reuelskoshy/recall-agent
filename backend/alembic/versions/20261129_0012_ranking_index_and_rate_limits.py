"""Index for ranking jobs by score; shared rate-limit buckets

Revision ID: 0012
Revises: 0011
Create Date: 2026-11-29 21:45:00

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0012"
down_revision: str | None = "0011"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_index(
        "ix_job_analyses_score_ranked",
        "job_analyses",
        [sa.text("score DESC")],
        postgresql_where=sa.text("score IS NOT NULL"),
    )
    op.create_table(
        "rate_limit_buckets",
        sa.Column("key", sa.String(length=100), primary_key=True),
        sa.Column("tokens", sa.Float(), nullable=False),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
    )
    op.create_index("ix_rate_limit_buckets_updated_at", "rate_limit_buckets", ["updated_at"])


def downgrade() -> None:
    op.drop_index("ix_rate_limit_buckets_updated_at", table_name="rate_limit_buckets")
    op.drop_table("rate_limit_buckets")
    op.drop_index("ix_job_analyses_score_ranked", table_name="job_analyses")
