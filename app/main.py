import asyncio
import selectors

from litellm.exceptions import ServiceUnavailableError

from app.ai.chat import chat
from app.database.repository import create_conversation, get_messages
from app.rag.vector_store import create_vector_store
from app.agent.agent import build_agent
from app.agent.memory import PendingMemory
from app.agent.memory_confirmation import confirm_memory
from app.agent.memory import create_memory_tool
from app.agent.memory_extractor import extract_memory
from app.agent.retry import retry_service_call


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

        messages = await get_messages(conversation_id)
        history = [
            {"role": message.role.value, "content": message.content}
            for message in messages
        ]

        pending.fact = None
        pending.source = None
        pending.original_content = None
        pending.allowed = False

        try:
            response, layout_conversions = await chat(
                agent=agent,
                history=history,
                question=question,
                conversation_id=conversation_id,
            )
        except ServiceUnavailableError:
            print(
                "The AI service is temporarily unavailable. Please try again."
            )
            continue

        print(response)
        print("\nChecking for useful memories...", flush=True)

        try:
            candidate = await retry_service_call(
                operation=lambda: extract_memory(
                    question=question,
                    history=history,
                    layout_conversions=layout_conversions,
                ),
                stage="Extracting memory",
            )
            if candidate:
                pending.allowed = True

                memory_tool = create_memory_tool(pending, vector_store)

                memory_result = await memory_tool.ainvoke({"fact": candidate})

                if pending.fact is None:
                    print(f"\nMemory check: {memory_result}")

        except Exception as exc:
            pending.fact = None
            pending.source = None
            pending.original_content = None

            print(
                "\nMemory check failed. Nothing was proposed or saved. "
                f"Error type: {type(exc).__name__}"
            )
        finally:
            pending.allowed = False

        if pending.fact is not None:
            fact = pending.fact
            source = pending.source
            original_content = pending.original_content
            pending.fact = None
            pending.source = None
            pending.original_content = None

            if source:
                print(f"\nCurrent memory ({source}):\n{original_content}")
                print(f"Proposed replacement:\n# Personal fact\n\n{fact}\n")
                confirmation = input("Update this fact? [yes/no]: ")
            else:
                print(f"\nProposed fact: {fact}")
                confirmation = input("Save this fact? [yes/no]: ")

            message = await confirm_memory(
                fact=fact,
                confirmation=confirmation,
                conversation_id=conversation_id,
                vector_store=vector_store,
                source=source,
                original_content=original_content,
            )

            print(message)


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
