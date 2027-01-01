import os
import re
import tempfile
from pathlib import Path
from uuid import NAMESPACE_URL, uuid4, uuid5

from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStore

from app.ai.embeddings import get_embedding_model
from app.rag.model_check import check_embedding_model


class MemoryIndexError(Exception):
    def __init__(self, filename: str):
        self.filename = filename
        super().__init__(f"Failed to index {filename}")


async def save_memory(
    fact: str,
    vector_store: VectorStore,
) -> str:
    await check_embedding_model()

    filename = f"memory_{uuid4().hex}.md"
    file_path = Path("data") / filename
    content = f"# Personal fact\n\n{fact}\n"

    # "x" creates a new file and refuses to overwrite an existing one.
    with file_path.open("x", encoding="utf-8") as file:
        file.write(content)

    document_id = str(
        uuid5(
            NAMESPACE_URL,
            f"self-growth-ai:personal-document:{filename}",
        )
    )

    document = Document(
        page_content=f"title: {filename} | text: {content}",
        metadata={
            "name": filename,
            "content": content,
            "embedding_model": get_embedding_model(),
        },
    )

    try:
        await vector_store.aadd_documents(
            documents=[document],
            ids=[document_id],
        )
    except Exception as exc:
        raise MemoryIndexError(filename) from exc

    return filename


class MemoryChangedError(Exception):
    pass


def read_updatable_memory(filename: str) -> str:
    if not re.fullmatch(r"memory_[0-9a-f]{32}\.md", filename):
        raise ValueError("Only individually created memory files can be updated.")
    path = Path("data") / filename
    if path.is_symlink() or not path.is_file():
        raise ValueError("Memory file is missing or is a symlink.")
    content = path.read_text(encoding="utf-8")
    if not content.startswith("# Personal fact\n\n"):
        raise ValueError("The file is not a supported personal memory.")
    return content


async def update_memory(
    filename: str,
    original_content: str,
    updated_fact: str,
    vector_store: VectorStore,
) -> str:
    await check_embedding_model()
    try:
        current = read_updatable_memory(filename)
    except (OSError, ValueError) as exc:
        raise MemoryChangedError("Memory file is missing or cannot be updated.") from exc
    if current != original_content:
        raise MemoryChangedError("Memory changed after the proposal. Try again.")

    content = f"# Personal fact\n\n{updated_fact}\n"
    file_path = Path("data") / filename
    temp_name = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n",
            dir=file_path.parent, prefix=".memory-update-", suffix=".tmp",
            delete=False,
        ) as temp_file:
            temp_name = temp_file.name
            temp_file.write(content)
        # Recheck before replacing; concurrent writers still require locking.
        if read_updatable_memory(filename) != original_content:
            raise MemoryChangedError("Memory changed after the proposal. Try again.")
        os.replace(temp_name, file_path)
        temp_name = None
    finally:
        if temp_name is not None:
            Path(temp_name).unlink(missing_ok=True)

    document_id = str(uuid5(NAMESPACE_URL, f"self-growth-ai:personal-document:{filename}"))
    document = Document(
        page_content=f"title: {filename} | text: {content}",
        metadata={"name": filename, "content": content, "embedding_model": get_embedding_model()},
    )
    try:
        await vector_store.aadd_documents(documents=[document], ids=[document_id])
    except Exception as exc:
        raise MemoryIndexError(filename) from exc
    return filename
