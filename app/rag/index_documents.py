import asyncio
import selectors
import sys
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from langchain_core.documents import Document
from app.database.vector_repository import get_document_metadata

from app.database.db import engine
from app.rag.loader import load_documents
from app.rag.vector_store import create_vector_store
from app.ai.embeddings import get_embedding_model


async def index_documents() -> None:
    if not Path("data").is_dir():
        raise ValueError("The data/ directory is missing.")

    docs = load_documents("data")

    rows = await get_document_metadata()

    saved = {
        metadata["name"]: metadata
        for metadata in rows
        if metadata and "name" in metadata
    }

    documents = []
    ids = []
    unchanged = 0
    embedding_model = get_embedding_model()

    for doc in docs:
        name = doc["name"]
        previous = saved.get(name)

        if (
            previous
            and previous.get("content") == doc["content"]
            and previous.get("embedding_model") == embedding_model
        ):
            unchanged += 1
            print(f"UNCHANGED: {name}")
            continue

        if previous:
            print(f"CHANGED: {name}")
        else:
            print(f"NEW: {name}")

        documents.append(
            Document(
                page_content=(f"title: {name} | text: {doc['content']}"),
                metadata={
                    "name": name,
                    "content": doc["content"],
                    "embedding_model": embedding_model,
                },
            )
        )

        document_id = uuid5(
            NAMESPACE_URL,
            f"self-growth-ai:personal-document:{name}",
        )
        ids.append(str(document_id))

    current_names = {doc["name"] for doc in docs}
    missing_names = set(saved) - current_names

    if documents or missing_names:
        vector_store = await create_vector_store()

        if documents:
            await vector_store.aadd_documents(
                documents=documents,
                ids=ids,
            )

        if missing_names:
            missing_ids = [
                str(
                    uuid5(
                        NAMESPACE_URL,
                        f"self-growth-ai:personal-document:{name}",
                    )
                )
                for name in sorted(missing_names)
            ]

            deleted = await vector_store.adelete(ids=missing_ids)

            if deleted is False:
                raise RuntimeError("Failed to delete missing documents.")

            for name in sorted(missing_names):
                print(f"DELETED: {name}")

    print(f"Indexed: {len(documents)}")
    print(f"Unchanged: {unchanged}")


async def main() -> None:
    try:
        await index_documents()
    finally:
        await engine.dispose()


if __name__ == "__main__":
    if sys.platform == "win32":
        asyncio.run(
            main(),
            loop_factory=lambda: asyncio.SelectorEventLoop(
                selectors.SelectSelector()
            ),
        )
    else:
        asyncio.run(main())
