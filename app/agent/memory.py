from dataclasses import dataclass

from langchain.tools import tool
from langchain_core.vectorstores import VectorStore

from app.agent.memory_compare import compare_memory
from app.database.vector_repository import get_document_metadata
from app.rag.memory_writer import read_updatable_memory
from app.agent.retry import retry_service_call


def is_memory_request(text: str) -> bool:
    words = text.strip().casefold().split(maxsplit=1)

    if not words:
        return False

    first_word = words[0].rstrip(":,")
    return first_word in {
        "remember",
        "запомни",
        "запам'ятай",
        "запам’ятай",
        "запамʼятай",
    }


@dataclass
class PendingMemory:
    fact: str | None = None
    allowed: bool = False
    source: str | None = None
    original_content: str | None = None


def create_memory_tool(
    pending: PendingMemory,
    vector_store: VectorStore,
):
    @tool
    async def propose_memory(fact: str) -> str:
        """Propose a personal fact for the user to confirm before saving."""

        if not pending.allowed:
            return (
                "Memory proposals are disabled for this message. "
                "The user must explicitly ask to remember the fact."
            )

        if pending.fact is not None:
            return "A fact has already been proposed for confirmation."

        fact = fact.strip()

        if not fact:
            return "The fact is empty. Nothing was proposed."
        placeholders = (
            "[incomplete",
            "[unknown",
            "[missing",
            "[unspecified",
        )

        if any(placeholder in fact.casefold() for placeholder in placeholders):
            return (
                "The fact is incomplete. Ask the user to clarify it. "
                "Nothing was proposed or saved."
            )

        if len(fact) > 1000:
            return "The fact is too long. Keep it under 1000 characters."

        try:
            decision = await retry_service_call(
                operation=lambda: compare_memory(fact, vector_store),
                stage="Comparing memories",
            )
        except Exception as exc:
            print(f"Memory check error type: {type(exc).__name__}")

            return (
                "Memory check failed. The memory service is unavailable "
                "or an error occurred. Nothing was proposed or saved. "
                "Please try again."
            )

        if decision.verdict == "duplicate":
            return (
                f"This fact is already present in {decision.source}. "
                "Do not ask to save it again."
            )

        if decision.verdict in {"extension", "update"}:
            source = decision.source
            update = (decision.proposed_update or "").strip()
            update = update.removeprefix("# Personal fact").strip()
            if not source or not update or len(update) > 1000:
                return "Could not prepare the update. Nothing was changed."
            try:
                rows = await get_document_metadata()
                matches = [
                    row for row in rows if row and row.get("name") == source
                ]
                if len(matches) != 1:
                    raise ValueError("Memory source is ambiguous or missing.")
                original = read_updatable_memory(source)
                if original != matches[0].get("content"):
                    raise ValueError("Memory file and index differ.")
            except (OSError, ValueError):
                return (
                    "Cannot safely update this document. Only matching, "
                    "unchanged memory files can be updated. Nothing changed."
                )
            pending.fact = update
            pending.source = source
            pending.original_content = original
            return (
                "An update was proposed, but nothing was changed. "
                "The application will show the old and new text for approval."
            )

        if decision.verdict == "uncertain":
            print(f"Memory comparison reason: {decision.reason}")
            return (
                "It is unclear whether this fact is already stored. "
                "Nothing was proposed or saved."
            )

        pending.fact = fact

        return (
            "The fact was proposed, but it has NOT been saved. "
            "The application will ask the user to confirm it."
        )

    return propose_memory
