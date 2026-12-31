import json

from langchain_litellm import ChatLiteLLM
from pydantic import BaseModel, Field

from app.config import settings
from app.prompts.memory_extractor import MEMORY_EXTRACTOR_PROMPT


class MemoryCandidate(BaseModel):
    fact: str | None = Field(
        default=None,
        description=(
            "One useful personal fact stated by the user, "
            "or null if there is no suitable fact."
        ),
    )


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
    return fact or None
