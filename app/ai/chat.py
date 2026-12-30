from langchain_core.messages import AIMessage, ToolMessage

from app.database.repository import save_exchange


async def chat(
    agent,
    history: list[dict],
    question: str,
    conversation_id: int,
) -> tuple[str, list[dict[str, str]]]:
    result = await agent.ainvoke(
        {
            "messages": [
                *history,
                {"role": "user", "content": question},
            ],
        }
    )

    new_messages = result["messages"][len(history) + 1 :]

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

    await save_exchange(conversation_id, question, content)

    return content, layout_conversions
