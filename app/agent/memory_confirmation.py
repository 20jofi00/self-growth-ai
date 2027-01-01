from langchain_core.vectorstores import VectorStore

from app.database.models import Roles
from app.database.repository import save_message
from app.rag.memory_writer import (
    MemoryChangedError, MemoryIndexError, save_memory, update_memory,
)


async def confirm_memory(
    fact: str,
    confirmation: str,
    conversation_id: int,
    vector_store: VectorStore,
    source: str | None = None,
    original_content: str | None = None,
) -> str:
    if confirmation.strip().lower() != "yes":
        message = "Not saved."
        event = (
            f"Application event: the user did not approve "
            f"the proposed fact: {fact}"
        )
    else:
        try:
            if source is not None:
                if original_content is None:
                    raise MemoryChangedError("Original content is missing.")
                filename = await update_memory(
                    source, original_content, fact, vector_store
                )
            else:
                filename = await save_memory(fact, vector_store)
        except MemoryChangedError as exc:
            message = str(exc)
            event = (
                "Application event: the memory was not updated because "
                "the original file changed or was unavailable."
            )
        except MemoryIndexError as exc:
            message = (
                f"File {exc.filename} was written, but indexing failed. "
                "Run document indexing again."
            )
            event = (
                f"Application event: the user approved the proposed "
                f"fact: {fact}. A local file was written, but indexing "
                f"did not complete successfully."
            )
        else:
            message = f"{'Updated' if source else 'Saved'} and indexed: {filename}"
            event = (
                f"Application event: the user approved the proposed "
                f"fact: {fact}. It was saved and indexed."
            )

    await save_message(
        conversation_id=conversation_id,
        role=Roles.USER,
        content=event,
    )

    return message
