import os
import unittest
from unittest.mock import AsyncMock, patch

os.environ.setdefault(
    "DATABASE_URL", "postgresql+psycopg://postgres:test@localhost/test"
)
os.environ.setdefault("LLM_MODEL", "gemini/test")
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

from app.agent.retry import retry_service_call
from app.rag import index_documents


class IndexAndRetryTests(unittest.IsolatedAsyncioTestCase):
    async def test_empty_directory_deletes_last_indexed_document(self):
        store = AsyncMock()
        store.adelete.return_value = True
        with (
            patch.object(index_documents.Path, "is_dir", return_value=True),
            patch.object(index_documents, "load_documents", return_value=[]),
            patch.object(index_documents, "get_document_metadata", AsyncMock(
                return_value=[{"name": "last.md", "content": "Old fact"}]
            )),
            patch.object(index_documents, "get_embedding_model", return_value="test"),
            patch.object(index_documents, "create_vector_store", AsyncMock(return_value=store)),
        ):
            await index_documents.index_documents()
        store.adelete.assert_awaited_once()
        self.assertEqual(len(store.adelete.await_args.kwargs["ids"]), 1)

    async def test_missing_directory_does_not_touch_index(self):
        with (
            patch.object(index_documents.Path, "is_dir", return_value=False),
            patch.object(index_documents, "get_document_metadata", AsyncMock()) as metadata,
        ):
            with self.assertRaises(ValueError):
                await index_documents.index_documents()
        metadata.assert_not_awaited()

    async def test_timeout_retries(self):
        operation = AsyncMock(side_effect=[TimeoutError(), "ok"])
        with patch("app.agent.retry.asyncio.sleep", AsyncMock()):
            result = await retry_service_call(operation, "test")
        self.assertEqual(result, "ok")
        self.assertEqual(operation.await_count, 2)

    async def test_non_transient_error_does_not_retry(self):
        operation = AsyncMock(side_effect=ValueError("invalid"))
        with self.assertRaises(ValueError):
            await retry_service_call(operation, "test")
        operation.assert_awaited_once()
