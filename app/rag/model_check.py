from app.ai.embeddings import get_embedding_model
from app.database.vector_repository import get_document_metadata


async def check_embedding_model() -> None:
    current_model = get_embedding_model()
    rows = await get_document_metadata()

    stored_models = {
        metadata.get("embedding_model") if metadata else None
        for metadata in rows
    }

    if stored_models and stored_models != {current_model}:
        raise ValueError(
            "The vector database contains embeddings from another "
            "or unknown model. Run document indexing before searching."
        )
