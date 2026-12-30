from typing import Literal

from langchain.tools import tool
from langchain_core.vectorstores import VectorStore

from app.database.vector_repository import get_personal_documents
from app.rag.search import rag_data


def create_search_tool(vector_store: VectorStore):
    @tool
    async def search_personal_info(question: str) -> str:
        """Search personal documents for a specific fact about the user."""
        results = await rag_data(
            vector_store=vector_store,
            question=question,
        )

        if not results:
            return "No personal documents found."

        return "\n\n".join(
            f"Source: {item['name']}\nContent: {item['content']}"
            for item in results
        )

    return search_personal_info


@tool
async def get_personal_overview() -> str:
    """Get an overview of stored personal documents about the user."""
    documents = await get_personal_documents(limit=21)

    if not documents:
        return "No personal documents found."

    parts = []

    for document in documents[:20]:
        name = document.get("name", "unknown")
        content = document.get("content", "")

        if len(content) > 2000:
            content = content[:2000] + "\n[Document truncated]"

        parts.append(f"Source: {name}\nContent: {content}")

    if len(documents) > 20:
        parts.append("Only the first 20 documents were included.")

    return "\n\n".join(parts)


@tool
def convert_keyboard_layout(
    text: str,
    direction: Literal["uk_to_en", "en_to_uk"],
) -> str:
    """Convert text between Ukrainian and English keyboard layouts.

    Use uk_to_en for English text typed using a Ukrainian layout.
    Use en_to_uk for Ukrainian text typed using an English layout.
    This converts key positions, not the meaning of the text.
    """
    ukrainian = "йцукенгшщзхї" "фівапролджє" "ячсмитьбю"

    english = "qwertyuiop[]" "asdfghjkl;'" "zxcvbnm,."

    if direction == "uk_to_en":
        source = ukrainian
        target = english
    else:
        source = english
        target = ukrainian

    translation = str.maketrans(
        source + source.upper(),
        target + target.upper(),
    )

    return text.translate(translation)
