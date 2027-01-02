import asyncio
import selectors

from app.ai.chat import chat
from app.database.repository import create_conversation, get_messages
from app.rag.vector_store import create_vector_store
from app.agent.agent import build_agent
from app.agent.memory import PendingMemory
from app.agent.memory import create_memory_tool
from app.agent.memory_extractor import extract_memory
from app.agent.retry import retry_service_call
from app.database.memory_tasks import (
    create_memory_task,
    transition_memory_task,
)
from app.agent.memory_retry import (
    confirm_queued_memory,
    dismiss_conflicting_memory,
    record_memory_proposal,
    retry_approved_memory_tasks,
    retry_failed_memory_checks,
    show_memory_queue,
    recheck_uncertain_memory,
)


async def main():
    conversation_id = await create_conversation()
    vector_store = await create_vector_store()
    pending = PendingMemory()
    agent = build_agent(vector_store, pending)
    while True:
        try:
            question = input("Your question: ")
        except EOFError:
            break
        if question == "exit":
            break

        if question == "/memory-queue":
            try:
                await show_memory_queue()
            except Exception as exc:
                print(
                    "Could not load memory tasks. "
                    f"Error type: {type(exc).__name__}"
                )
            continue

        if question == "/memory-retry":
            try:
                await retry_failed_memory_checks(vector_store)
                await retry_approved_memory_tasks(vector_store)
            except Exception as exc:
                print(
                    "Could not retry memory tasks. "
                    f"Error type: {type(exc).__name__}"
                )
            continue

        if question.startswith("/memory-confirm"):
            parts = question.split(maxsplit=1)

            if len(parts) != 2:
                print("Usage: /memory-confirm <task-id>")
                continue

            try:
                await confirm_queued_memory(parts[1].strip(), vector_store)
            except Exception as exc:
                print(
                    "Could not confirm the memory task. "
                    f"Error type: {type(exc).__name__}"
                )

            continue

        if question.startswith("/memory-dismiss"):
            parts = question.split(maxsplit=1)
            if len(parts) != 2:
                print("Usage: /memory-dismiss <task-id>")
                continue
            try:
                await dismiss_conflicting_memory(parts[1].strip())
            except Exception as exc:
                print(
                    f"Could not dismiss the memory task. Error type: {type(exc).__name__}"
                )
            continue

        if question.startswith("/memory-recheck"):
            parts = question.split(maxsplit=1)

            if len(parts) != 2:
                print("Usage: /memory-recheck <task-id>")
                continue

            try:
                await recheck_uncertain_memory(parts[1].strip())
            except Exception as exc:
                print(
                    "Could not requeue the memory task. "
                    f"Error type: {type(exc).__name__}"
                )

            continue

        pending.fact = None
        pending.source = None
        pending.original_content = None
        pending.allowed = False

        try:
            messages = await get_messages(conversation_id)
            history = [
                {"role": message.role.value, "content": message.content}
                for message in messages
            ]
            response, layout_conversions = await chat(
                agent=agent,
                history=history,
                question=question,
                conversation_id=conversation_id,
            )
        except Exception as exc:
            print(f"Chat failed: {type(exc).__name__}. Please try again.")
            continue

        print(response)
        print("\nChecking for useful memories...", flush=True)

        try:
            task_id = await create_memory_task(
                conversation_id=conversation_id,
                message_text=question,
                context={
                    "history": history[-10:],
                    "layout_conversions": layout_conversions,
                },
            )
        except Exception as exc:
            print(
                "Could not create a memory task. Memory was not checked; "
                f"please try again later. Error type: {type(exc).__name__}"
            )
            continue

        ready_for_confirmation = False
        try:
            candidate = await retry_service_call(
                operation=lambda: extract_memory(
                    question=question,
                    history=history,
                    layout_conversions=layout_conversions,
                ),
                stage="Extracting memory",
            )
            if not candidate:
                await transition_memory_task(task_id, "check_pending", "done")
            else:
                pending.allowed = True

                memory_tool = create_memory_tool(pending, vector_store)

                memory_result = await memory_tool.ainvoke({"fact": candidate})

                if pending.fact is not None:
                    ready_for_confirmation = await record_memory_proposal(
                        task_id, pending
                    )
                    if not ready_for_confirmation:
                        print("Memory task changed. Check /memory-queue.")
                else:
                    print(f"\nMemory check: {memory_result}")
                    if memory_result.startswith("Memory check failed."):
                        print(f"Memory check queued for later: {task_id}")
                    elif memory_result.startswith(
                        "This fact is already present"
                    ):
                        await transition_memory_task(
                            task_id, "check_pending", "done"
                        )
                    else:
                        await transition_memory_task(
                            task_id,
                            "check_pending",
                            "conflict",
                            last_error=memory_result,
                        )

        except Exception as exc:
            pending.fact = None
            pending.source = None
            pending.original_content = None

            print(
                "\nMemory check failed. Nothing was proposed or saved. "
                f"Error type: {type(exc).__name__}"
            )

            print(f"Check /memory-queue for task {task_id}.")
        finally:
            pending.allowed = False

        if ready_for_confirmation:
            try:
                await confirm_queued_memory(str(task_id), vector_store)
            except Exception as exc:
                print(
                    "Could not complete the memory proposal. "
                    "Check /memory-queue before retrying. "
                    f"Error type: {type(exc).__name__}"
                )


if __name__ == "__main__":
    try:
        asyncio.run(
            main(),
            loop_factory=lambda: asyncio.SelectorEventLoop(
                selectors.SelectSelector()
            ),
        )
    except KeyboardInterrupt:
        pass

    print("\nGoodbye!")
