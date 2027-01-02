from langchain_core.messages import AIMessage, ToolMessage

from app.agent.retry import retry_service_call
from app.database.repository import save_exchange


async def chat(
    agent,
    history: list[dict],
    question: str,
    conversation_id: int,
) -> tuple[str, list[dict[str, str]]]:
    result = await retry_service_call(
        operation=lambda: agent.ainvoke(
            {
                "messages": [
                    *history,
                    {"role": "user", "content": question},
                ],
            }
        ),
        stage="Generating answer",
    )

    new_messages = result["messages"][len(history) + 1 :]
    memory_result = None

    layout_calls = {}
    layout_conversions = []

    for message in new_messages:
        if isinstance(message, AIMessage):
            for tool_call in message.tool_calls:
                print(f"Tool called: {tool_call['name']}")

                if tool_call["name"] == "convert_keyboard_layout":
                    layout_calls[tool_call["id"]] = tool_call["args"]

        if (
            isinstance(message, ToolMessage)
            and message.name == "propose_memory"
        ):
            memory_result = message.content
        if (
            isinstance(message, ToolMessage)
            and message.name == "convert_keyboard_layout"
            and message.tool_call_id in layout_calls
            and message.status != "error"
            and isinstance(message.content, str)
        ):
            arguments = layout_calls[message.tool_call_id]

            layout_conversions.append(
                {
                    "original": arguments.get("text", ""),
                    "direction": arguments.get("direction", ""),
                    "converted": message.content,
                }
            )

    content = result["messages"][-1].content

    if not isinstance(content, str):
        raise ValueError("Expected a text response from the agent.")

    if isinstance(memory_result, str):
        if memory_result.startswith("This fact is already present"):
            content = "I already have this fact in memory."
        else:
            content = memory_result

    await save_exchange(conversation_id, question, content)

    return content, layout_conversions
