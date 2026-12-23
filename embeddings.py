import os

from dotenv import load_dotenv
from litellm import embedding

load_dotenv()


def embed(text: str) -> list[float]:
    model = os.getenv("EMBEDDING_MODEL")

    if not model:
        raise ValueError("EMBEDDING_MODEL is not set in .env")

    response = embedding(
        model=model,
        input=[text],
    )

    return response.data[0]["embedding"]


if __name__ == "__main__":
    vector = embed("Я изучаю Python и хочу стать AI-инженером.")

    print(f"Длина вектора: {len(vector)}")
    print(f"Первые 5 чисел: {vector[:5]}")
