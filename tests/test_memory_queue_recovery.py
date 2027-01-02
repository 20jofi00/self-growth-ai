import os
import tempfile
import unittest
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

os.environ.setdefault(
    "DATABASE_URL", "postgresql+psycopg://postgres:test@localhost/test"
)
os.environ.setdefault("LLM_MODEL", "gemini/test")
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

from app.agent import memory_processing as worker
from app.agent import memory_retry
from app.agent.memory_compare import MemoryDecision


@asynccontextmanager
async def available_lock(_filename):
    yield True


class RecoveryTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.previous_cwd = os.getcwd()
        self.temp = tempfile.TemporaryDirectory()
        os.chdir(self.temp.name)
        Path("data").mkdir()
        self.task_id = uuid.uuid4()
        self.task = SimpleNamespace(
            id=self.task_id,
            status="approved",
            proposed_fact="A test fact",
            target_filename=f"memory_{self.task_id.hex}.md",
            original_content=None,
            last_error=None,
        )
        self.get = AsyncMock(side_effect=lambda _id: self.task)

        async def transition(task_id, expected_status, new_status, **fields):
            if self.task.status != expected_status:
                return False
            self.task.status = new_status
            for name, value in fields.items():
                setattr(self.task, name, value)
            return True

        self.transition = AsyncMock(side_effect=transition)
        self.patches = [
            patch.object(worker, "get_memory_task", self.get),
            patch.object(worker, "transition_memory_task", self.transition),
            patch.object(worker, "memory_file_lock", available_lock),
            patch.object(worker, "check_embedding_model", AsyncMock()),
            patch.object(worker, "get_embedding_model", return_value="test-model"),
            patch.object(
                worker, "get_unfinished_memory_tasks",
                AsyncMock(return_value=[]),
            ),
            patch.object(
                worker, "compare_memory",
                AsyncMock(return_value=MemoryDecision(
                    verdict="new", reason="Test fact"
                )),
            ),
        ]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()
        os.chdir(self.previous_cwd)
        self.temp.cleanup()

    async def test_duplicate_is_not_written(self):
        store = SimpleNamespace(aadd_documents=AsyncMock())
        with patch.object(
            worker, "compare_memory",
            AsyncMock(return_value=MemoryDecision(
                verdict="duplicate", reason="Already stored"
            )),
        ):
            await worker.process_memory_task(self.task_id, store)

        self.assertEqual(self.task.status, "done")
        self.assertFalse(list(Path("data").iterdir()))
        store.aadd_documents.assert_not_awaited()

    async def test_changed_memory_requires_new_confirmation(self):
        store = SimpleNamespace(aadd_documents=AsyncMock())
        with patch.object(
            worker, "compare_memory",
            AsyncMock(return_value=MemoryDecision(
                verdict="update", reason="Changed since approval",
                source="memory_existing.md", proposed_update="New value",
            )),
        ):
            await worker.process_memory_task(self.task_id, store)

        self.assertEqual(self.task.status, "check_pending")
        self.assertIsNone(self.task.target_filename)
        self.assertFalse(list(Path("data").iterdir()))
        store.aadd_documents.assert_not_awaited()

    async def test_failure_after_file_write_retries_same_file_and_id(self):
        store = SimpleNamespace(
            aadd_documents=AsyncMock(side_effect=[RuntimeError("offline"), None])
        )
        first = await worker.process_memory_task(self.task_id, store)
        self.assertIn("remains in the queue", first)
        self.assertEqual(self.task.status, "index_pending")
        path = Path("data") / self.task.target_filename
        self.assertEqual(
            path.read_text(encoding="utf-8"), "# Personal fact\n\nA test fact\n"
        )
        second = await worker.process_memory_task(self.task_id, store)
        self.assertIn("Saved and indexed", second)
        self.assertEqual(self.task.status, "done")
        self.assertEqual(len(list(Path("data").glob("*.md"))), 1)
        calls = store.aadd_documents.await_args_list
        self.assertEqual(calls[0].kwargs["ids"], calls[1].kwargs["ids"])

    async def test_crash_after_file_write_before_status_update(self):
        original_transition = self.transition.side_effect
        calls = 0

        async def fail_once(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError("database unavailable")
            return await original_transition(*args, **kwargs)

        self.transition.side_effect = fail_once
        store = SimpleNamespace(aadd_documents=AsyncMock())
        self.assertIn(
            "remains in the queue",
            await worker.process_memory_task(self.task_id, store),
        )
        self.assertEqual(self.task.status, "approved")
        self.assertEqual(len(list(Path("data").glob("*.md"))), 1)
        self.assertIn(
            "Saved and indexed", await worker.process_memory_task(self.task_id, store)
        )
        self.assertEqual(len(list(Path("data").glob("*.md"))), 1)

    async def test_changed_existing_file_is_not_overwritten(self):
        self.task.target_filename = f"memory_{uuid.uuid4().hex}.md"
        self.task.original_content = "# Personal fact\n\nOriginal\n"
        path = Path("data") / self.task.target_filename
        path.write_text("# Personal fact\n\nChanged elsewhere\n", encoding="utf-8")
        store = SimpleNamespace(aadd_documents=AsyncMock())
        result = await worker.process_memory_task(self.task_id, store)
        self.assertIn("needs review", result)
        self.assertEqual(self.task.status, "conflict")
        self.assertEqual(
            path.read_text(encoding="utf-8"), "# Personal fact\n\nChanged elsewhere\n"
        )
        store.aadd_documents.assert_not_awaited()

    async def test_file_changed_after_write_is_not_reindexed(self):
        self.task.status = "index_pending"
        path = Path("data") / self.task.target_filename
        path.write_text("# Personal fact\n\nSomeone changed this\n", encoding="utf-8")
        store = SimpleNamespace(aadd_documents=AsyncMock())
        await worker.process_memory_task(self.task_id, store)
        self.assertEqual(self.task.status, "conflict")
        store.aadd_documents.assert_not_awaited()

    async def test_unapproved_task_never_writes(self):
        self.task.status = "awaiting_confirmation"
        store = SimpleNamespace(aadd_documents=AsyncMock())
        self.assertIn(
            "not ready", await worker.process_memory_task(self.task_id, store)
        )
        self.assertFalse(list(Path("data").iterdir()))
        store.aadd_documents.assert_not_awaited()

    async def test_failure_before_file_creation_keeps_approval(self):
        store = SimpleNamespace(aadd_documents=AsyncMock())
        with patch.object(
            worker,
            "check_embedding_model",
            AsyncMock(side_effect=RuntimeError("offline")),
        ):
            result = await worker.process_memory_task(self.task_id, store)
        self.assertIn("remains in the queue", result)
        self.assertEqual(self.task.status, "approved")
        self.assertFalse(list(Path("data").iterdir()))
        store.aadd_documents.assert_not_awaited()

    async def test_existing_memory_update_retries_without_losing_content(self):
        self.task.target_filename = f"memory_{uuid.uuid4().hex}.md"
        self.task.original_content = "# Personal fact\n\nOriginal\n"
        path = Path("data") / self.task.target_filename
        path.write_text(self.task.original_content, encoding="utf-8")
        store = SimpleNamespace(
            aadd_documents=AsyncMock(side_effect=[RuntimeError("offline"), None])
        )
        await worker.process_memory_task(self.task_id, store)
        self.assertEqual(self.task.status, "index_pending")
        self.assertEqual(
            path.read_text(encoding="utf-8"), "# Personal fact\n\nA test fact\n"
        )
        await worker.process_memory_task(self.task_id, store)
        self.assertEqual(self.task.status, "done")
        self.assertEqual(len(list(Path("data").glob("*.md"))), 1)

    async def test_updated_file_recovers_if_status_write_failed(self):
        self.task.target_filename = f"memory_{uuid.uuid4().hex}.md"
        self.task.original_content = "# Personal fact\n\nOriginal\n"
        path = Path("data") / self.task.target_filename
        path.write_text(self.task.original_content, encoding="utf-8")
        original_transition = self.transition.side_effect
        failed = False

        async def fail_once(task_id, expected_status, new_status, **fields):
            nonlocal failed
            if (
                expected_status == "approved"
                and new_status == "index_pending"
                and not failed
            ):
                failed = True
                raise RuntimeError("database unavailable")
            return await original_transition(
                task_id, expected_status, new_status, **fields
            )

        self.transition.side_effect = fail_once
        store = SimpleNamespace(aadd_documents=AsyncMock())
        await worker.process_memory_task(self.task_id, store)
        self.assertEqual(self.task.status, "approved")
        self.assertEqual(
            path.read_text(encoding="utf-8"), "# Personal fact\n\nA test fact\n"
        )
        await worker.process_memory_task(self.task_id, store)
        self.assertEqual(self.task.status, "done")
        self.assertEqual(len(list(Path("data").glob("*.md"))), 1)

    async def test_database_failure_after_indexing_retries_same_document_id(self):
        original_transition = self.transition.side_effect
        failed = False

        async def fail_final_once(task_id, expected_status, new_status, **fields):
            nonlocal failed
            if (
                expected_status == "index_pending"
                and new_status == "done"
                and not failed
            ):
                failed = True
                raise RuntimeError("database offline")
            return await original_transition(
                task_id, expected_status, new_status, **fields
            )

        self.transition.side_effect = fail_final_once
        store = SimpleNamespace(aadd_documents=AsyncMock())
        await worker.process_memory_task(self.task_id, store)
        self.assertEqual(self.task.status, "index_pending")
        await worker.process_memory_task(self.task_id, store)
        self.assertEqual(self.task.status, "done")
        calls = store.aadd_documents.await_args_list
        self.assertEqual(calls[0].kwargs["ids"], calls[1].kwargs["ids"])
        self.assertEqual(len(list(Path("data").glob("*.md"))), 1)

    async def test_busy_file_lock_does_not_write(self):
        @asynccontextmanager
        async def busy(_filename):
            yield False

        store = SimpleNamespace(aadd_documents=AsyncMock())
        with patch.object(worker, "memory_file_lock", busy):
            result = await worker.process_memory_task(self.task_id, store)
        self.assertIn("being processed", result)
        self.assertEqual(self.task.status, "approved")
        self.assertFalse(list(Path("data").iterdir()))
        store.aadd_documents.assert_not_awaited()

    async def test_approval_is_recorded_before_processing(self):
        self.task.status = "awaiting_confirmation"
        self.task.conversation_id = 1
        self.task.target_filename = None
        store = object()

        async def process(_id, _store):
            self.assertEqual(self.task.status, "approved")
            self.assertEqual(self.task.target_filename, f"memory_{self.task_id.hex}.md")
            return "Test processing"

        with (
            patch.object(memory_retry, "get_memory_task", self.get),
            patch.object(memory_retry, "transition_memory_task", self.transition),
            patch.object(memory_retry, "record_confirmation", AsyncMock()),
            patch.object(
                worker, "process_memory_task", AsyncMock(side_effect=process)
            ) as processing,
            patch("builtins.input", return_value="yes"),
        ):
            await memory_retry.confirm_queued_memory(str(self.task_id), store)
        processing.assert_awaited_once()

    async def test_rejection_never_processes(self):
        self.task.status = "awaiting_confirmation"
        self.task.conversation_id = 1
        self.task.target_filename = None
        with (
            patch.object(memory_retry, "get_memory_task", self.get),
            patch.object(memory_retry, "transition_memory_task", self.transition),
            patch.object(memory_retry, "record_confirmation", AsyncMock()),
            patch.object(worker, "process_memory_task", AsyncMock()) as processing,
            patch("builtins.input", return_value="no"),
        ):
            await memory_retry.confirm_queued_memory(str(self.task_id), object())
        self.assertEqual(self.task.status, "rejected")
        processing.assert_not_awaited()

    async def test_conflict_dismissal_requires_confirmation(self):
        self.task.status = "conflict"
        self.task.last_error = "Changed elsewhere"
        with (
            patch.object(memory_retry, "get_memory_task", self.get),
            patch.object(memory_retry, "transition_memory_task", self.transition),
            patch("builtins.input", return_value="no"),
        ):
            await memory_retry.dismiss_conflicting_memory(str(self.task_id))
        self.assertEqual(self.task.status, "conflict")
        with (
            patch.object(memory_retry, "get_memory_task", self.get),
            patch.object(memory_retry, "transition_memory_task", self.transition),
            patch("builtins.input", return_value="yes"),
        ):
            await memory_retry.dismiss_conflicting_memory(str(self.task_id))
        self.assertEqual(self.task.status, "rejected")
        self.assertFalse(list(Path("data").iterdir()))

    async def test_failed_check_retry_prepares_but_never_saves_without_approval(self):
        self.task.status = "check_pending"
        self.task.context = {"history": [], "layout_conversions": []}
        self.task.message_text = "Test user message"
        self.task.proposed_fact = None
        self.task.target_filename = None

        def create_tool(pending, vector_store):
            async def propose(_arguments):
                pending.fact = "A recovered fact"
                return "Proposed"

            return SimpleNamespace(ainvoke=AsyncMock(side_effect=propose))

        with (
            patch.object(
                memory_retry,
                "get_unfinished_memory_tasks",
                AsyncMock(return_value=[self.task]),
            ),
            patch.object(
                memory_retry,
                "retry_service_call",
                AsyncMock(return_value="A recovered fact"),
            ),
            patch.object(memory_retry, "create_memory_tool", side_effect=create_tool),
            patch.object(memory_retry, "transition_memory_task", self.transition),
        ):
            await memory_retry.retry_failed_memory_checks(object())
        self.assertEqual(self.task.status, "awaiting_confirmation")
        self.assertEqual(self.task.proposed_fact, "A recovered fact")
        self.assertFalse(list(Path("data").iterdir()))


if __name__ == "__main__":
    unittest.main()
