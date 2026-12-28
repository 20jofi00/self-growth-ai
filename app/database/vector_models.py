from uuid import UUID

from sqlalchemy import JSON
from sqlalchemy.dialects.postgresql import UUID as PostgresUUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class VectorBase(DeclarativeBase):
    pass


class PersonalDocument(VectorBase):
    __tablename__ = "personal_documents"

    id: Mapped[UUID] = mapped_column(
        "langchain_id",
        PostgresUUID(as_uuid=True),
        primary_key=True,
    )

    document_metadata: Mapped[dict | None] = mapped_column(
        "langchain_metadata",
        JSON,
        nullable=True,
    )
