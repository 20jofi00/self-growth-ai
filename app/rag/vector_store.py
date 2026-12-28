from langchain_postgres import PGEngine, PGVectorStore

from app.ai.embeddings import PersonalEmbeddings
from app.database.db import engine


async def create_vector_store() -> PGVectorStore:
    pg_engine = PGEngine.from_engine(engine)

    return await PGVectorStore.create(
        engine=pg_engine,
        table_name="personal_documents",
        embedding_service=PersonalEmbeddings(),
    )
