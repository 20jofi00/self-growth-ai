import uuid
from datetime import datetime
from enum import StrEnum

from sqlalchemy import (
    JSON,
    CheckConstraint,
    DateTime,
    ForeignKey,
    String,
    Text,
    Uuid,
    func,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class Roles(StrEnum):
    USER = "user"
    ASSISTANT = "assistant"


class Conversation(Base):
    __tablename__ = "conversations"

    id: Mapped[int] = mapped_column(primary_key=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
    )


class Message(Base):
    __tablename__ = "messages"

    id: Mapped[int] = mapped_column(primary_key=True)
    conversation_id: Mapped[int] = mapped_column(
        ForeignKey("conversations.id")
    )
    role: Mapped[Roles]
    content: Mapped[str]
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
    )


class MemoryTask(Base):
    __tablename__ = "memory_tasks"

    __table_args__ = (
        CheckConstraint(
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
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )

    conversation_id: Mapped[int] = mapped_column(
        ForeignKey("conversations.id"),
        nullable=False,
    )

    status: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default="check_pending",
        server_default="check_pending",
    )

    # Original message that needs to be checked.
    message_text: Mapped[str] = mapped_column(
        Text,
        nullable=False,
    )

    # Recent context and possible keyboard-layout conversions.
    context: Mapped[dict | None] = mapped_column(
        JSON,
        nullable=True,
    )

    # Proposed fact, filled after extraction.
    proposed_fact: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
    )

    # Target file for a new or existing memory.
    target_filename: Mapped[str | None] = mapped_column(
        String(255),
        nullable=True,
    )

    # Original content is needed to detect conflicting updates.
    original_content: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
    )

    last_error: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )
