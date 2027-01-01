from langchain.agents import create_agent
from langchain_core.vectorstores import VectorStore
from langchain_litellm import ChatLiteLLM

from app.agent.tools import (
    convert_keyboard_layout,
    create_search_tool,
    get_personal_overview,
)
from app.agent.memory import PendingMemory, create_memory_tool
from app.config import settings
from app.prompts.prompts import SYSTEM_PROMPT
from app.prompts.agent import AGENT_PROMPT


def build_agent(
    vector_store: VectorStore,
    pending: PendingMemory,
):
    model = ChatLiteLLM(model=settings.model)

    agent = create_agent(
        model=model,
        tools=[
            create_search_tool(vector_store),
            get_personal_overview,
            convert_keyboard_layout,
        ],
        system_prompt=f"{SYSTEM_PROMPT}\n\n{AGENT_PROMPT}",
    )

    return agent
