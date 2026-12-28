from sqlalchemy import select

from app.database.db import async_session
from app.database.vector_models import PersonalDocument


async def get_document_metadata() -> list[dict | None]:
    async with async_session() as session:
        result = await session.scalars(
            select(PersonalDocument.document_metadata)
        )

        return list(result.all())


async def get_personal_documents(limit: int = 21) -> list[dict]:
    async with async_session() as session:
        result = await session.scalars(
            select(PersonalDocument.document_metadata)
            .order_by(PersonalDocument.id)
            .limit(limit)
        )

        return [metadata for metadata in result.all() if metadata is not None]
