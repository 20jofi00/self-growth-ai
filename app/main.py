import asyncio
import os
import math
import selectors

from dotenv import load_dotenv
from litellm import acompletion

from app.ai.embeddings import embed
from app.rag.loader import load_documents
from app.database.repository import create_conversation, get_messages, save_message
from app.database.db import async_session
from app.database.models import Message, Roles
from app.prompts.prompts import SYSTEM_PROMPT

load_dotenv()

model = os.getenv("LLM_MODEL")


async def main():
    conversation_id = await create_conversation()
    docs = await start()
    while True:
        try:
            question = input("Your question: ")
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break
        if question == "exit":
            break
        rag = await rag_data(docs, question=question)

        messages = await get_messages(conversation_id)
        history = [
            {"role": message.role.value, "content": message.content}
            for message in messages
        ]

        response = await acompletion(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": (SYSTEM_PROMPT),
                },
                *history,
                {
                    "role": "user",
                    "content": (
                        f"Context:\n{rag['content']}\n\nQuestion: {question}"
                    ),
                },
            ],
        )
        content = response.choices[0].message.content
        await save_exchange(conversation_id, question, content)

        print(content)


async def save_exchange(
    conversation_id: int,
    question: str,
    answer: str,
) -> None:
    async with async_session.begin() as session:
        session.add_all(
            [
                Message(
                    conversation_id=conversation_id,
                    role=Roles.USER,
                    content=question,
                ),
                Message(
                    conversation_id=conversation_id,
                    role=Roles.ASSISTANT,
                    content=answer,
                ),
            ]
        )


async def start() -> list[dict]:
    docs = load_documents("data")
    if not docs:
        raise ValueError(
            "No Markdown documents found in data/. "
            "Add your own files or copy the example from data.example/."
        )
    embedded_docs = []

    for doc in docs:
        content = f"title: {doc["name"]} | text: {doc["content"]}"
        vector = await embed(content)

        embedded_docs.append(
            {
                "name": doc["name"],
                "content": doc["content"],
                "vector": vector,
            }
        )
    return embedded_docs


def cosine_similarity(first: list[float], second: list[float]) -> float:
    if len(first) != len(second):
        raise ValueError("Vectors must have the same length")

    dot_product = sum(a * b for a, b in zip(first, second))

    first_length = math.sqrt(sum(value * value for value in first))
    second_length = math.sqrt(sum(value * value for value in second))

    if first_length == 0 or second_length == 0:
        raise ValueError("Vectors must not be zero")

    return dot_product / (first_length * second_length)


async def rag_data(docs: list[dict], question: str) -> dict:
    embed_txt = await embed(f"task: question answering | query: {question}")
    first = docs[0]
    for doc in docs:
        similarity = cosine_similarity(embed_txt, doc["vector"])
        doc["similarity"] = similarity

        if first["similarity"] < similarity:
            first = doc

    return {
        "name": first["name"],
        "content": first["content"],
    }


if __name__ == "__main__":
    result = asyncio.run(
        main(),
        loop_factory=lambda: asyncio.SelectorEventLoop(
            selectors.SelectSelector()
        ),
    )
