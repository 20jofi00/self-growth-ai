import os

from dotenv import load_dotenv
from litellm import aembedding
from langchain_core.embeddings import Embeddings

load_dotenv()


async def embed(text: str) -> list[float]:
    model = get_embedding_model()

    response = await aembedding(
        model=model,
        input=[text],
    )

    return response.data[0]["embedding"]


class PersonalEmbeddings(Embeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError("Use aembed_documents instead")

    def embed_query(self, text: str) -> list[float]:
        raise NotImplementedError("Use aembed_query instead")

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = []

        for text in texts:
            vectors.append(await embed(text))

        return vectors

    async def aembed_query(self, text: str) -> list[float]:
        formatted = f"task: question answering | query: {text}"
        return await embed(formatted)


def get_embedding_model() -> str:
    model = os.getenv("EMBEDDING_MODEL")

    if not model:
        raise ValueError("EMBEDDING_MODEL is not set in .env")

    return model
