import uuid

from sqlalchemy import select, update

from app.database.db import async_session
from app.database.models import MemoryTask


async def create_memory_task(
    conversation_id: int,
    message_text: str,
    context: dict | None = None,
) -> uuid.UUID:
    async with async_session.begin() as session:
        task = MemoryTask(
            conversation_id=conversation_id,
            message_text=message_text,
            context=context,
            status="check_pending",
        )

        session.add(task)
        await session.flush()

        return task.id


async def get_unfinished_memory_tasks() -> list[MemoryTask]:
    unfinished_statuses = (
        "check_pending",
        "awaiting_confirmation",
        "approved",
        "index_pending",
        "conflict",
    )

    async with async_session() as session:
        result = await session.scalars(
            select(MemoryTask)
            .where(MemoryTask.status.in_(unfinished_statuses))
            .order_by(MemoryTask.created_at, MemoryTask.id)
        )

        return list(result.all())


async def transition_memory_task(
    task_id: uuid.UUID,
    expected_status: str,
    new_status: str,
    **fields,
) -> bool:
    allowed_fields = {
        "proposed_fact",
        "target_filename",
        "original_content",
        "last_error",
    }

    unknown_fields = set(fields) - allowed_fields

    if unknown_fields:
        raise ValueError(
            f"Unsupported fields: {', '.join(sorted(unknown_fields))}"
        )

    async with async_session.begin() as session:
        result = await session.execute(
            update(MemoryTask)
            .where(
                MemoryTask.id == task_id,
                MemoryTask.status == expected_status,
            )
            .values(
                status=new_status,
                **fields,
            )
            .returning(MemoryTask.id)
        )

        return result.scalar_one_or_none() is not None


async def get_memory_task(
    task_id: uuid.UUID,
) -> MemoryTask | None:
    async with async_session() as session:
        return await session.get(MemoryTask, task_id)
