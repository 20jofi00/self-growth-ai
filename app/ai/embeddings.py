import os

from dotenv import load_dotenv
from litellm import aembedding

load_dotenv()


async def embed(text: str) -> list[float]:
    model = os.getenv("EMBEDDING_MODEL")

    if not model:
        raise ValueError("EMBEDDING_MODEL is not set in .env")

    response = await aembedding(
        model=model,
        input=[text],
    )

    return response.data[0]["embedding"]
