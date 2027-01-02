import hashlib
import os
import re
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import NAMESPACE_URL, UUID, uuid5

from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStore
from sqlalchemy import text

from app.agent.memory_compare import compare_memory
from app.agent.retry import retry_service_call
from app.ai.embeddings import get_embedding_model
from app.database.db import engine
from app.database.memory_tasks import (
    get_memory_task,
    get_unfinished_memory_tasks,
    transition_memory_task,
)
from app.rag.memory_writer import read_updatable_memory
from app.rag.model_check import check_embedding_model


class MemoryConflict(Exception):
    pass


@asynccontextmanager
async def memory_file_lock(filename: str):
    """Coordinate memory writes across queue workers."""
    digest = hashlib.blake2b(filename.encode("utf-8"), digest_size=8).digest()
    key = int.from_bytes(digest, "big", signed=True)
    async with engine.connect() as connection:
        acquired = await connection.scalar(
            text("SELECT pg_try_advisory_lock(:key)"), {"key": key}
        )
        try:
            yield bool(acquired)
        finally:
            if acquired:
                await connection.execute(
                    text("SELECT pg_advisory_unlock(:key)"), {"key": key}
                )


def prepare_memory_file(task) -> str:
    """Write the approved content or recognize a previous identical write."""
    filename = task.target_filename
    if not filename or not re.fullmatch(r"memory_[0-9a-f]{32}\.md", filename):
        raise MemoryConflict("Invalid target memory filename.")
    if not task.proposed_fact:
        raise MemoryConflict("The approved fact is missing.")
    if (
        task.original_content is None
        and filename != f"memory_{task.id.hex}.md"
    ):
        raise MemoryConflict(
            "The new memory filename does not match its task."
        )

    path = Path("data") / filename
    desired = f"# Personal fact\n\n{task.proposed_fact}\n"

    if path.is_symlink():
        raise MemoryConflict("The target is a symbolic link.")
    if path.exists():
        try:
            current = read_updatable_memory(filename)
        except (OSError, ValueError) as exc:
            raise MemoryConflict(
                "The target memory cannot be read safely."
            ) from exc
        if current == desired:
            return desired
        if task.original_content is None or current != task.original_content:
            raise MemoryConflict(
                "The target memory changed; review it before retrying."
            )
    elif task.original_content is not None:
        raise MemoryConflict("The original memory file is missing.")

    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=path.parent,
            prefix=".memory-task-",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            stream.write(desired)
            stream.flush()
            os.fsync(stream.fileno())

        if task.original_content is None:
            try:
                if os.name == "nt":
                    # Windows rename refuses to replace an existing target.
                    os.rename(temporary, path)
                    temporary = None
                else:
                    # A hard link creates the target only if it does not exist.
                    os.link(temporary, path)
            except FileExistsError as exc:
                raise MemoryConflict(
                    "The target memory appeared during saving."
                ) from exc
        else:
            try:
                current = read_updatable_memory(filename)
            except (OSError, ValueError) as exc:
                raise MemoryConflict(
                    "The original memory is unavailable."
                ) from exc
            if current != task.original_content:
                raise MemoryConflict(
                    "The original memory changed during saving."
                )
            os.replace(temporary, path)
            temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return desired


async def process_memory_task(task_id: UUID, vector_store: VectorStore) -> str:
    task = await get_memory_task(task_id)
    if task is None:
        return "Memory task not found."
    if task.status not in {"approved", "index_pending"}:
        return f"Task is not ready to save. Current status: {task.status}"
    filename = task.target_filename
    if not filename:
        changed = await transition_memory_task(
            task_id,
            task.status,
            "conflict",
            last_error="Task has no target filename.",
        )
        return (
            "Task has no target filename; review the conflict."
            if changed
            else "Task changed. Review the queue."
        )

    try:
        async with memory_file_lock("memory-write") as acquired:
            if not acquired:
                return "This memory is being processed. Try again later."
            task = await get_memory_task(task_id)
            if task is None or task.status not in {
                "approved",
                "index_pending",
            }:
                return "Task changed during processing."
            if task.target_filename != filename:
                return "Task target changed during processing. Retry from the queue."

            await check_embedding_model()

            if (
                task.status == "approved"
                and task.original_content is None
                and not (Path("data") / filename).exists()
            ):
                if not task.proposed_fact:
                    raise MemoryConflict("Missing approved fact.")

                for other in await get_unfinished_memory_tasks():
                    if other.id == task.id:
                        continue
                    if other.status == "index_pending" or (
                        other.status == "approved"
                        and other.target_filename
                        and (Path("data") / other.target_filename).exists()
                    ):
                        return "Finish pending memory indexing first."

                decision = await retry_service_call(
                    operation=lambda: compare_memory(task.proposed_fact, vector_store),
                    stage="Rechecking memory",
                )

                if decision.verdict == "duplicate":
                    changed = await transition_memory_task(
                        task_id, "approved", "done", last_error=None
                    )
                    return (
                        "This fact is already saved."
                        if changed else "Task changed. Review the queue."
                    )

                if decision.verdict != "new":
                    changed = await transition_memory_task(
                        task_id,
                        "approved",
                        "check_pending",
                        proposed_fact=None,
                        target_filename=None,
                        original_content=None,
                        last_error=None,
                    )
                    return (
                        "Memory changed. Use /memory-retry to review again."
                        if changed else "Task changed. Review the queue."
                    )

            if task.status == "approved":
                content = prepare_memory_file(task)
                changed = await transition_memory_task(
                    task_id,
                    "approved",
                    "index_pending",
                    last_error=None,
                )
                if not changed:
                    return "Task changed after the file was prepared. Review the queue."
            else:
                try:
                    content = read_updatable_memory(filename)
                except (OSError, ValueError) as exc:
                    raise MemoryConflict(
                        "The saved memory file is unavailable."
                    ) from exc
                expected = f"# Personal fact\n\n{task.proposed_fact}\n"
                if content != expected:
                    raise MemoryConflict(
                        "The memory file changed before indexing."
                    )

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
            await vector_store.aadd_documents(
                documents=[document], ids=[document_id]
            )
            changed = await transition_memory_task(
                task_id,
                "index_pending",
                "done",
                last_error=None,
            )
            if not changed:
                return (
                    "Memory indexed, but the task changed. Review the queue."
                )
            return f"Saved and indexed: {filename}"
    except MemoryConflict as exc:
        current = await get_memory_task(task_id)
        if current and current.status in {"approved", "index_pending"}:
            changed = await transition_memory_task(
                task_id,
                current.status,
                "conflict",
                last_error=str(exc),
            )
            if not changed:
                return (
                    "Task changed during conflict handling. Review the queue."
                )
        return f"Memory needs review: {exc}"
    except Exception as exc:
        try:
            current = await get_memory_task(task_id)
            if current and current.status in {"approved", "index_pending"}:
                await transition_memory_task(
                    task_id,
                    current.status,
                    current.status,
                    last_error=f"Processing failed: {type(exc).__name__}",
                )
        except Exception:
            # The database may itself be unavailable; the original state remains.
            pass
        return (
            "Memory processing failed; the task remains in the queue. "
            f"Error type: {type(exc).__name__}"
        )
