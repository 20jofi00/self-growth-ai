from langchain_core.vectorstores import VectorStore

from app.rag.model_check import check_embedding_model


async def rag_data(
    vector_store: VectorStore,
    question: str,
    limit: int = 3,
) -> list[dict[str, str]]:
    await check_embedding_model()

    results = await vector_store.asimilarity_search(
        question,
        k=limit,
    )

    return [
        {
            "name": document.metadata["name"],
            "content": document.metadata["content"],
        }
        for document in results
    ]
