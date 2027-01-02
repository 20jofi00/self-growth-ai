import json

from langchain_litellm import ChatLiteLLM
from pydantic import BaseModel, Field

from app.config import settings
from app.prompts.memory_extractor import MEMORY_EXTRACTOR_PROMPT
from app.prompts.memory_validation import MEMORY_VALIDATION_PROMPT


class MemoryCandidate(BaseModel):
    fact: str | None = Field(
        default=None,
        description=(
            "One useful personal fact stated by the user, "
            "or null if there is no suitable fact."
        ),
    )


class MemoryValidation(BaseModel):
    supported: bool = Field(
        description="Whether the user clearly supports the proposed fact."
    )
    reason: str = Field(description="Brief explanation of the evidence or uncertainty.")


async def extract_memory(
    question: str,
    history: list[dict],
    layout_conversions: list[dict[str, str]],
) -> str | None:
    model = ChatLiteLLM(model=settings.model)

    extractor = model.with_structured_output(
        MemoryCandidate,
        method="function_calling",
    )

    result = await extractor.ainvoke(
        [
            {
                "role": "system",
                "content": MEMORY_EXTRACTOR_PROMPT,
            },
            *history[-10:],
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "original_message": question,
                        "possible_layout_conversions": layout_conversions,
                    },
                    ensure_ascii=False,
                ),
            },
        ]
    )

    if result.fact is None:
        return None

    fact = result.fact.strip()
    if not fact:
        return None

    validator = model.with_structured_output(
        MemoryValidation,
        method="function_calling",
    )
    validation = await validator.ainvoke(
        [
            {"role": "system", "content": MEMORY_VALIDATION_PROMPT},
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "original_message": question,
                        "possible_layout_conversions": layout_conversions,
                        "proposed_fact": fact,
                        "recent_history": history[-10:],
                    },
                    ensure_ascii=False,
                ),
            },
        ]
    )

    if not validation.supported:
        print("Memory candidate could not be verified. Nothing was proposed.")
        return None

    return fact
