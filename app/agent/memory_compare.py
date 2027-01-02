import json
from typing import Literal

from langchain_core.vectorstores import VectorStore
from langchain_litellm import ChatLiteLLM
from pydantic import BaseModel, Field

from app.agent.memory_search import find_related_memories
from app.config import settings
from app.prompts.memory_compare import MEMORY_COMPARE_PROMPT


class MemoryDecision(BaseModel):
    verdict: Literal["duplicate", "extension", "update", "new", "uncertain"]
    source: str | None = Field(default=None, description="Existing source filename.")
    proposed_update: str | None = Field(
        default=None, description="Complete replacement for an extension or update."
    )
    reason: str


async def compare_memory(
    fact: str,
    vector_store: VectorStore,
) -> MemoryDecision:
    related = await find_related_memories(fact, vector_store)

    if not related:
        return MemoryDecision(
            verdict="new",
            reason="No existing documents found.",
        )

    model = ChatLiteLLM(model=settings.model)
    classifier = model.with_structured_output(
        MemoryDecision,
        method="function_calling",
    )

    payload = {
        "role": "user",
        "content": json.dumps(
            {
                "proposed_fact": fact,
                "existing_documents": related,
            },
            ensure_ascii=False,
        ),
    }

    result = await classifier.ainvoke(
        [
            {"role": "system", "content": MEMORY_COMPARE_PROMPT},
            payload,
        ]
    )

    valid_sources = {item["name"] for item in related}

    if result.verdict in {"duplicate", "extension", "update"}:
        if result.source not in valid_sources:
            return MemoryDecision(
                verdict="uncertain",
                reason="Unknown source.",
            )

    if (
        result.verdict in {"extension", "update"}
        and not (result.proposed_update or "").strip()
    ):
        original_verdict = result.verdict
        original_source = result.source

        result = await classifier.ainvoke(
            [
                {
                    "role": "system",
                    "content": (
                        f"{MEMORY_COMPARE_PROMPT}\n\n"
                        f"Your previous verdict was {original_verdict}. "
                        "Return the same verdict and source with a complete "
                        "proposed_update. Do not invent facts."
                    ),
                },
                payload,
            ]
        )

        if (
            result.verdict != original_verdict
            or result.source != original_source
            or not (result.proposed_update or "").strip()
        ):
            return MemoryDecision(
                verdict="uncertain",
                reason="Invalid retry result.",
            )

    return result
