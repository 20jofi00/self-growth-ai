import os
import importlib.util
import sys
import types
import unittest
import uuid
from unittest.mock import AsyncMock, MagicMock, patch

os.environ.setdefault(
    "DATABASE_URL", "postgresql+psycopg://postgres:test@localhost/test"
)
os.environ.setdefault("LLM_MODEL", "gemini/test")
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
if importlib.util.find_spec("app.prompts.prompts") is None:
    prompt = types.ModuleType("app.prompts.prompts")
    prompt.SYSTEM_PROMPT = "Test prompt"
    sys.modules["app.prompts.prompts"] = prompt

import app.main as chat_main


class ChatFlowTests(unittest.IsolatedAsyncioTestCase):
    async def run_chat(self, candidate, task_error=None, extract_error=None):
        task_id = uuid.uuid4()
        events = []

        async def create_task(**_kwargs):
            events.append("create")
            if task_error:
                raise task_error
            return task_id

        async def extract_fact(**_kwargs):
            events.append("extract")
            if extract_error:
                raise extract_error
            return candidate

        create = AsyncMock(side_effect=create_task)
        extract = AsyncMock(side_effect=extract_fact)
        transition = AsyncMock(return_value=True)
        proposal = AsyncMock(return_value=True)
        confirm = AsyncMock()

        def make_tool(pending, _store):
            async def invoke(_args):
                pending.fact = "A useful fact"
                return "Fact proposed"

            tool = MagicMock()
            tool.ainvoke = AsyncMock(side_effect=invoke)
            return tool

        with (
            patch("builtins.input", side_effect=["hello", "exit"]),
            patch.object(chat_main, "create_conversation", AsyncMock(return_value=1)),
            patch.object(
                chat_main, "create_vector_store", AsyncMock(return_value=object())
            ),
            patch.object(chat_main, "build_agent", return_value=object()),
            patch.object(chat_main, "get_messages", AsyncMock(return_value=[])),
            patch.object(chat_main, "chat", AsyncMock(return_value=("Hello", []))),
            patch.object(chat_main, "create_memory_task", create),
            patch.object(chat_main, "retry_service_call", extract),
            patch.object(chat_main, "transition_memory_task", transition),
            patch.object(chat_main, "record_memory_proposal", proposal),
            patch.object(chat_main, "confirm_queued_memory", confirm),
            patch.object(chat_main, "create_memory_tool", side_effect=make_tool),
        ):
            await chat_main.main()
        return task_id, create, extract, transition, proposal, confirm, events

    async def test_message_is_queued_before_extraction_and_confirmed_after_proposal(
        self,
    ):
        task_id, create, extract, _, proposal, confirm, events = await self.run_chat(
            "A useful fact"
        )
        create.assert_awaited_once()
        extract.assert_awaited_once()
        self.assertEqual(proposal.await_args.args[0], task_id)
        self.assertEqual(confirm.await_args.args[0], str(task_id))
        self.assertEqual(events, ["create", "extract"])

    async def test_no_candidate_completes_task_without_confirmation(self):
        task_id, _, _, transition, _, confirm, _ = await self.run_chat(None)
        transition.assert_awaited_once_with(task_id, "check_pending", "done")
        confirm.assert_not_awaited()

    async def test_database_failure_does_not_attempt_unrecoverable_save(self):
        _, _, extract, _, proposal, confirm, _ = await self.run_chat(
            "A fact", RuntimeError("db offline")
        )
        extract.assert_not_awaited()
        proposal.assert_not_awaited()
        confirm.assert_not_awaited()

    async def test_extraction_failure_leaves_existing_task_pending(self):
        _, create, extract, transition, proposal, confirm, events = await self.run_chat(
            None, extract_error=RuntimeError("model offline")
        )
        self.assertEqual(events, ["create", "extract"])
        create.assert_awaited_once()
        extract.assert_awaited_once()
        transition.assert_not_awaited()
        proposal.assert_not_awaited()
        confirm.assert_not_awaited()


if __name__ == "__main__":
    unittest.main()
