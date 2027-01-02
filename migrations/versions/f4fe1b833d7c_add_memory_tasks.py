"""add memory tasks

Revision ID: f4fe1b833d7c
Revises: c7f665be3f74
Create Date: 2027-01-02 14:09:36.514668

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

# revision identifiers, used by Alembic.
revision: str = "f4fe1b833d7c"
down_revision: Union[str, Sequence[str], None] = "c7f665be3f74"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "memory_tasks",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("conversation_id", sa.Integer(), nullable=False),
        sa.Column(
            "status",
            sa.String(length=32),
            server_default="check_pending",
            nullable=False,
        ),
        sa.Column("message_text", sa.Text(), nullable=False),
        sa.Column("context", sa.JSON(), nullable=True),
        sa.Column("proposed_fact", sa.Text(), nullable=True),
        sa.Column("target_filename", sa.String(length=255), nullable=True),
        sa.Column("original_content", sa.Text(), nullable=True),
        sa.Column("last_error", sa.Text(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "status IN ("
            "'check_pending', "
            "'awaiting_confirmation', "
            "'approved', "
            "'index_pending', "
            "'done', "
            "'rejected', "
            "'conflict'"
            ")",
            name="memory_task_status_valid",
        ),
        sa.ForeignKeyConstraint(
            ["conversation_id"],
            ["conversations.id"],
        ),
        sa.PrimaryKeyConstraint("id"),
    )


def downgrade() -> None:
    op.drop_table("memory_tasks")
