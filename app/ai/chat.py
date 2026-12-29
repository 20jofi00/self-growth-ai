from app.database.repository import save_exchange

async def chat(agent, history: list[dict], question: str, conversation_id: int) -> str:
    result = await agent.ainvoke({"messages": [*history, {"role": "user", "content": question}]})
    content = result["messages"][-1].content
    if not isinstance(content, str):
        raise ValueError("Expected a text response from the agent.")
    await save_exchange(conversation_id, question, content)
    return content
