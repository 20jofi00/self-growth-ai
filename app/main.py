import asyncio
import selectors
from litellm.exceptions import ServiceUnavailableError
from app.ai.chat import chat
from app.agent.agent import build_agent
from app.database.repository import create_conversation, get_messages
from app.rag.vector_store import create_vector_store

async def main():
    conversation_id = await create_conversation()
    agent = build_agent(await create_vector_store())
    while True:
        try:
            question = input("Your question: ")
        except EOFError:
            break
        if question == "exit":
            break
        messages = await get_messages(conversation_id)
        history = [{"role": m.role.value, "content": m.content} for m in messages]
        try:
            response, _ = await chat(agent, history, question, conversation_id)
            print(response)
        except ServiceUnavailableError:
            print("The AI service is temporarily unavailable. Please try again.")

if __name__ == "__main__":
    asyncio.run(main(), loop_factory=lambda: asyncio.SelectorEventLoop(selectors.SelectSelector()))
