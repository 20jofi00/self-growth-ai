import asyncio
import selectors
from litellm import acompletion
from app.config import settings
from app.database.repository import create_conversation, get_messages, save_exchange
from app.rag.search import rag_data
from app.rag.vector_store import create_vector_store
from app.prompts.prompts import SYSTEM_PROMPT

async def main():
    conversation_id = await create_conversation()
    store = await create_vector_store()
    while True:
        try:
            question = input("Your question: ")
        except EOFError:
            break
        if question == "exit":
            break
        docs = await rag_data(store, question)
        history = [{"role": m.role.value, "content": m.content} for m in await get_messages(conversation_id)]
        result = await acompletion(model=settings.model, messages=[{"role": "system", "content": SYSTEM_PROMPT}, *history, {"role": "user", "content": f"Context: {docs}\nQuestion: {question}"}])
        answer = result.choices[0].message.content
        await save_exchange(conversation_id, question, answer)
        print(answer)

if __name__ == "__main__":
    asyncio.run(main(), loop_factory=lambda: asyncio.SelectorEventLoop(selectors.SelectSelector()))
