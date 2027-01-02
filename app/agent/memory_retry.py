import uuid

from langchain_core.vectorstores import VectorStore

from app.agent.memory import PendingMemory, create_memory_tool
from app.agent.memory_extractor import extract_memory
from app.agent.retry import retry_service_call
from app.database.memory_tasks import (
    get_memory_task,
    get_unfinished_memory_tasks,
    transition_memory_task,
)
from app.database.models import Roles
from app.database.repository import save_message


async def record_confirmation(task, approved: bool) -> None:
    action = "approved" if approved else "rejected"
    try:
        await save_message(
            conversation_id=task.conversation_id,
            role=Roles.USER,
            content=f"Application event: the user {action} the proposed fact: {task.proposed_fact}",
        )
    except Exception:
        print(
            "The task was updated, but the conversation event could not be saved."
        )


async def show_memory_queue() -> None:
    tasks = await get_unfinished_memory_tasks()

    if not tasks:
        print("There are no unfinished memory tasks.")
        return

    print("\nUnfinished memory tasks:")

    for task in tasks:
        print(f"- {task.id}: {task.status}")

        if task.proposed_fact:
            print(f"  Proposed fact: {task.proposed_fact}")
        if task.status in {"approved", "index_pending"}:
            print("  Use /memory-retry to continue saving.")
            if task.last_error:
                print(f"  Last error: {task.last_error}")
        if task.status == "conflict":
            print(f"  Target: {task.target_filename or 'not assigned'}")
            print(f"  Reason: {task.last_error or 'Review required'}")
            print(
                "  Review the file and proposed fact; the task will not overwrite it."
            )


async def record_memory_proposal(
    task_id: uuid.UUID,
    pending: PendingMemory,
) -> bool:
    if not pending.fact:
        raise ValueError("Cannot record an empty memory proposal.")
    return await transition_memory_task(
        task_id,
        "check_pending",
        "awaiting_confirmation",
        proposed_fact=pending.fact,
        target_filename=pending.source,
        original_content=pending.original_content,
    )


async def retry_failed_memory_checks(
    vector_store: VectorStore,
) -> None:
    tasks = await get_unfinished_memory_tasks()

    pending_checks = [task for task in tasks if task.status == "check_pending"]

    if not pending_checks:
        print("There are no memory checks to retry.")
        return

    for task in pending_checks:
        print(f"\nChecking task: {task.id}")

        context = task.context or {}

        try:
            candidate = await retry_service_call(
                operation=lambda: extract_memory(
                    question=task.message_text,
                    history=context.get("history", []),
                    layout_conversions=context.get(
                        "layout_conversions",
                        [],
                    ),
                ),
                stage="Extracting memory",
            )

            if not candidate:
                changed = await transition_memory_task(
                    task_id=task.id,
                    expected_status="check_pending",
                    new_status="done",
                    last_error=None,
                )

                if changed:
                    print("No memory was found. Task completed.")
                else:
                    print("Task changed during processing. Skipped.")

                continue

            pending = PendingMemory(allowed=True)

            memory_tool = create_memory_tool(
                pending=pending,
                vector_store=vector_store,
            )

            result = await memory_tool.ainvoke({"fact": candidate})

            if pending.fact is not None:
                changed = await transition_memory_task(
                    task_id=task.id,
                    expected_status="check_pending",
                    new_status="awaiting_confirmation",
                    proposed_fact=pending.fact,
                    target_filename=pending.source,
                    original_content=pending.original_content,
                    last_error=None,
                )

                if changed:
                    print(f"Proposed fact: {pending.fact}")
                    print(
                        "Task is awaiting confirmation. "
                        "Nothing has been saved."
                    )
                else:
                    print("Task changed during processing. Skipped.")

            elif result.startswith("This fact is already present"):
                changed = await transition_memory_task(
                    task_id=task.id,
                    expected_status="check_pending",
                    new_status="done",
                    last_error=None,
                )

                if changed:
                    print("This fact is already in memory.")
                else:
                    print("Task changed during processing. Skipped.")

            elif result.startswith("Memory check failed."):
                print(
                    "Memory check failed again. "
                    "The task remains in the queue."
                )

            else:
                changed = await transition_memory_task(
                    task_id=task.id,
                    expected_status="check_pending",
                    new_status="conflict",
                    last_error=result,
                )

                if changed:
                    print(f"Task needs review: {result}")
                else:
                    print("Task changed during processing. Skipped.")

        except Exception as exc:
            print(
                "Could not process this task. It remains in the queue. "
                f"Error type: {type(exc).__name__}"
            )


async def confirm_queued_memory(
    task_id_text: str,
    vector_store: VectorStore,
) -> None:
    try:
        task_id = uuid.UUID(task_id_text)
    except ValueError:
        print("Invalid task ID.")
        return

    task = await get_memory_task(task_id)

    if task is None:
        print("Memory task not found.")
        return

    if task.status != "awaiting_confirmation":
        print(
            "This task is not awaiting confirmation. "
            f"Current status: {task.status}"
        )
        return

    if not task.proposed_fact:
        print("The task has no proposed fact.")
        return

    if task.target_filename:
        print(f"\nCurrent memory ({task.target_filename}):")
        print(task.original_content or "")
        print(f"Proposed replacement:\n{task.proposed_fact}")
    else:
        print(f"\nProposed fact: {task.proposed_fact}")

    confirmation = input("Approve this memory? [yes/no]: ")

    if confirmation.strip().lower() != "yes":
        changed = await transition_memory_task(
            task_id=task.id,
            expected_status="awaiting_confirmation",
            new_status="rejected",
        )

        if changed:
            print("Rejected. Nothing was saved.")
            await record_confirmation(task, approved=False)
        else:
            print("The task changed before confirmation. Nothing changed.")

        return

    # A new memory gets a stable filename based on the task ID.
    # An update keeps the existing filename.
    filename = task.target_filename or f"memory_{task.id.hex}.md"

    changed = await transition_memory_task(
        task_id=task.id,
        expected_status="awaiting_confirmation",
        new_status="approved",
        target_filename=filename,
        last_error=None,
    )

    if changed:
        print("Approval saved. Processing the memory...")
        await record_confirmation(task, approved=True)
        from app.agent.memory_processing import process_memory_task

        print(await process_memory_task(task.id, vector_store))
    else:
        print("The task changed before confirmation. Nothing changed.")


async def retry_approved_memory_tasks(vector_store: VectorStore) -> None:
    from app.agent.memory_processing import process_memory_task

    tasks = await get_unfinished_memory_tasks()
    ready = [
        task for task in tasks if task.status in {"approved", "index_pending"}
    ]
    if not ready:
        print("There are no approved memory tasks to retry.")
        return
    for task in ready:
        print(f"\nProcessing task: {task.id}")
        print(await process_memory_task(task.id, vector_store))


async def dismiss_conflicting_memory(task_id_text: str) -> None:
    try:
        task_id = uuid.UUID(task_id_text)
    except ValueError:
        print("Invalid task ID.")
        return
    task = await get_memory_task(task_id)
    if task is None or task.status != "conflict":
        print("No conflicting task found for this ID.")
        return
    print(f"Proposed fact: {task.proposed_fact or '(not available)'}")
    print(f"Target: {task.target_filename or '(not assigned)'}")
    print(f"Reason: {task.last_error or 'Review required'}")
    if (
        input("Dismiss this task without changing files? [yes/no]: ")
        .strip()
        .lower()
        != "yes"
    ):
        print("Task left unchanged.")
        return
    changed = await transition_memory_task(task.id, "conflict", "rejected")
    print(
        "Task dismissed. No file was changed."
        if changed
        else "Task changed. Nothing was dismissed."
    )


async def recheck_uncertain_memory(task_id_text: str) -> None:
    try:
        task_id = uuid.UUID(task_id_text)
    except ValueError:
        print("Invalid task ID.")
        return

    task = await get_memory_task(task_id)

    if task is None:
        print("Memory task not found.")
        return

    uncertain_message = (
        "It is unclear whether this fact is already stored. "
        "Nothing was proposed or saved."
    )

    if (
        task.status != "conflict"
        or task.target_filename is not None
        or task.original_content is not None
        or task.last_error != uncertain_message
    ):
        print(
            "This task is not an uncertain comparison. "
            "It cannot be requeued with this command."
        )
        return

    changed = await transition_memory_task(
        task_id=task.id,
        expected_status="conflict",
        new_status="check_pending",
        last_error=None,
    )

    if changed:
        print(f"Queued for another check: {task.id}")
        print("Use /memory-retry to run the check.")
    else:
        print("The task changed. Nothing was requeued.")
