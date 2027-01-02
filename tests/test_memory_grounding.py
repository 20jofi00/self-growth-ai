import json
import os
import unittest
from unittest.mock import AsyncMock, patch

os.environ.setdefault(
    "DATABASE_URL", "postgresql+psycopg://postgres:test@localhost/test"
)
os.environ.setdefault("LLM_MODEL", "gemini/test")
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

from app.agent import memory_extractor
from app.agent.memory import PendingMemory, create_memory_tool
from app.agent.memory_compare import MemoryDecision


class MemoryGroundingTests(unittest.IsolatedAsyncioTestCase):
    async def run_extraction(self, candidate, validation=None, question="test"):
        extractor = AsyncMock()
        extractor.ainvoke.return_value = memory_extractor.MemoryCandidate(
            fact=candidate
        )
        validator = AsyncMock()
        if isinstance(validation, Exception):
            validator.ainvoke.side_effect = validation
        else:
            validator.ainvoke.return_value = validation
        with patch.object(memory_extractor, "ChatLiteLLM") as factory:
            factory.return_value.with_structured_output.side_effect = [
                extractor,
                validator,
            ]
            result = await memory_extractor.extract_memory(
                question=question,
                history=[{"role": "assistant", "content": "An earlier question"}],
                layout_conversions=[],
            )
        return result, extractor, validator

    async def test_unsupported_candidate_is_not_returned(self):
        result, _, validator = await self.run_extraction(
            "User dislikes skating",
            memory_extractor.MemoryValidation(
                supported=False, reason="Message unclear"
            ),
            question="\u0443\u0447\u0448\u0435",
        )
        self.assertIsNone(result)
        validator.ainvoke.assert_awaited_once()
        payload = json.loads(validator.ainvoke.await_args.args[0][1]["content"])
        self.assertEqual(payload["original_message"], "\u0443\u0447\u0448\u0435")
        self.assertEqual(payload["proposed_fact"], "User dislikes skating")
        self.assertEqual(payload["recent_history"][0]["role"], "assistant")

    async def test_supported_candidate_is_returned_without_rewriting(self):
        result, _, validator = await self.run_extraction(
            "User prefers chess",
            memory_extractor.MemoryValidation(
                supported=True, reason="Explicit statement"
            ),
            question="I prefer chess",
        )
        self.assertEqual(result, "User prefers chess")
        validator.ainvoke.assert_awaited_once()

    async def test_no_candidate_does_not_call_validator(self):
        result, _, validator = await self.run_extraction(None)
        self.assertIsNone(result)
        validator.ainvoke.assert_not_awaited()

    async def test_validation_failure_does_not_accept_candidate(self):
        with self.assertRaises(RuntimeError):
            await self.run_extraction("A fact", RuntimeError("service unavailable"))

    async def test_update_targets_existing_memory(self):
        pending = PendingMemory(allowed=True)
        source = "memory_" + "a" * 32 + ".md"
        original = "# Personal fact\n\nUser prefers tea.\n"
        decision = MemoryDecision(
            verdict="update", source=source,
            proposed_update="User prefers coffee.", reason="Explicit correction",
        )
        with (
            patch("app.agent.memory.compare_memory", AsyncMock(return_value=decision)),
            patch("app.agent.memory.get_document_metadata", AsyncMock(return_value=[
                {"name": source, "content": original}
            ])),
            patch("app.agent.memory.read_updatable_memory", return_value=original),
        ):
            await create_memory_tool(pending, object()).ainvoke(
                {"fact": "User now prefers coffee."}
            )
        self.assertEqual(pending.fact, "User prefers coffee.")
        self.assertEqual(pending.source, source)
        self.assertEqual(pending.original_content, original)

    async def test_uncertain_comparison_does_not_propose_memory(self):
        pending = PendingMemory(allowed=True)
        decision = MemoryDecision(verdict="uncertain", reason="Conflicting statements")
        with patch("app.agent.memory.compare_memory", AsyncMock(return_value=decision)):
            result = await create_memory_tool(pending, object()).ainvoke(
                {"fact": "User dislikes skating"}
            )
        self.assertIsNone(pending.fact)
        self.assertIn("Nothing was proposed or saved", result)


if __name__ == "__main__":
    unittest.main()
