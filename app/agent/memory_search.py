from langchain_core.vectorstores import VectorStore

from app.rag.search import rag_data


async def find_related_memories(
    fact: str,
    vector_store: VectorStore,
) -> list[dict[str, str]]:
    return await rag_data(
        vector_store=vector_store,
        question=fact,
        limit=3,
    )
