"""Защита от восстановления беседы запоздалым запросом BFF."""

import sqlalchemy as sa

from alembic import op

revision = "dc94f731cfe1"
down_revision = "a184c6d2f903"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "emo_removed_conversations",
        sa.Column(
            "user_id",
            sa.Uuid(),
            sa.ForeignKey("emo_user_settings.user_id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("conversation_id", sa.Uuid(), primary_key=True),
    )


def downgrade():
    op.drop_table("emo_removed_conversations")
