import asyncio
import hashlib
import selectors
import sys

from app.database.vector_repository import get_document_metadata

from app.database.db import engine
from app.rag.loader import load_documents


def content_hash(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


async def check_documents() -> None:
    docs = load_documents("data")

    rows = await get_document_metadata()

    saved = {
        metadata["name"]: metadata
        for metadata in rows
        if metadata and "name" in metadata
    }

    current_names = set()

    for doc in docs:
        name = doc["name"]
        current_names.add(name)

        if name not in saved:
            print(f"NEW: {name}")
            continue

        old_content = saved[name].get("content", "")
        old_hash = content_hash(old_content)
        new_hash = content_hash(doc["content"])

        if old_hash == new_hash:
            print(f"UNCHANGED: {name}")
        else:
            print(f"CHANGED: {name}")

    for name in saved.keys() - current_names:
        print(f"MISSING FROM DATA: {name}")


async def main() -> None:
    try:
        await check_documents()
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
