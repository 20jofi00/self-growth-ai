import os
import math


from dotenv import load_dotenv
from litellm import completion

from embeddings import embed
from loader import load_documents

load_dotenv()

model = os.getenv("LLM_MODEL")


def main():
    response = completion(
        model=model,
        messages=[
            {
                "role": "user",
                "content": "Write today date and time now in Kyiv",
            }
        ],
    )

    print(response.choices[0].message.content)


def start() -> list[dict]:
    docs = load_documents("data")
    embedded_docs = []

    for doc in docs:
        content = f"title: {doc["name"]} | text: {doc["content"]}"
        vector = embed(content)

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


if __name__ == "__main__":
    txt = input("")
    embed_txt = embed(f"task: question answering | query: {txt}")
    docs = start()
    first = docs[0]
    for doc in docs:
        similarity = cosine_similarity(embed_txt, doc["vector"])
        doc["similarity"] = similarity

        if first["similarity"] < similarity:
            first = doc

    print(
        {
            "name": first["name"],
            "content": first["content"],
        }
    )
