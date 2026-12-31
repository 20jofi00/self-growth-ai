import json
from typing import Literal

from langchain_litellm import ChatLiteLLM
from pydantic import BaseModel, Field

from app.agent.memory_search import find_related_memories
from app.config import settings
from langchain_core.vectorstores import VectorStore
from app.prompts.memory_compare import MEMORY_COMPARE_PROMPT


class MemoryDecision(BaseModel):
    verdict: Literal["duplicate", "extension", "new", "uncertain"]

    source: str | None = Field(
        default=None,
        description="Source filename for a duplicate or extension.",
    )

    proposed_update: str | None = Field(
        default=None,
        description="Combined fact for an extension, without inventing details.",
    )

    reason: str = Field(description="Short explanation of the decision.")


async def compare_memory(
    fact: str,
    vector_store: VectorStore,
) -> MemoryDecision:
    related = await find_related_memories(
        fact=fact,
        vector_store=vector_store,
    )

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

    result = await classifier.ainvoke(
        [
            {
                "role": "system",
                "content": MEMORY_COMPARE_PROMPT,
            },
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "proposed_fact": fact,
                        "existing_documents": related,
                    },
                    ensure_ascii=False,
                ),
            },
        ]
    )

    valid_sources = {item["name"] for item in related}

    if result.verdict in {"duplicate", "extension"}:
        if result.source not in valid_sources:
            return MemoryDecision(
                verdict="uncertain",
                reason="The model returned an unknown source.",
            )

    if result.verdict == "extension" and not result.proposed_update:
        return MemoryDecision(
            verdict="uncertain",
            reason="The model did not provide an updated fact.",
        )

    return result
