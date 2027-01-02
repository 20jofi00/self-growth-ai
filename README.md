# Self Growth AI

A command-line personal assistant with LangChain tools, retrieval-augmented generation (RAG), LiteLLM, PostgreSQL/pgvector, and asynchronous SQLAlchemy. It retrieves personal Markdown documents, keeps the current conversation in PostgreSQL, and proposes memories for user confirmation.

## Requirements

- Python 3.13, uv, Docker Desktop and Docker Compose
- An API key and access to the configured chat and embedding models
- The commands below target PowerShell on Windows

## Setup

1. Install dependencies and create a local configuration:

   ```powershell
   uv sync
   Copy-Item .env.sample .env
   ```

2. Edit `.env`: supply the API key, set the same database password in both `POSTGRES_PASSWORD` and `DATABASE_URL`, and choose model names. Set `VECTOR_DB_VOLUME=self_growth_ai_data` for a fresh installation. Keep `.env` private.

3. Create the external volume and start PostgreSQL:

   ```powershell
   docker volume create self_growth_ai_data
   docker compose up -d vector_db
   ```

   If using an existing database, set `VECTOR_DB_VOLUME` to its existing volume name instead; do not create or replace it blindly.

4. Enable pgvector and create the conversation tables. The command below uses the database/user names from `.env.sample`; adjust them if yours differ:

   ```powershell
   docker compose exec vector_db psql -U postgres -d self_growth_ai -c "CREATE EXTENSION IF NOT EXISTS vector;"
   uv run python -m alembic upgrade head
   ```

5. On a **new database only**, create the vector table once:

   ```powershell
   uv run python -m app.rag.init_store
   ```

   The table has 3072 dimensions; using a model with a different dimension requires a compatible table and reindexing. Do not rerun initialization on an existing table.

6. Create your private `data/` directory and optionally copy the fictional example:

   ```powershell
   New-Item -ItemType Directory -Force data
   Copy-Item data.example/example.md data/example.md
   ```

   Put your own Markdown files in `data/`. The directory is ignored by Git. Do not put personal facts in `data.example/`.

7. Create the private `app/prompts/prompts.py` file:

   ```python
   SYSTEM_PROMPT = (
       "Use the conversation history and supplied context. "
       "Do not invent facts."
   )
   ```

   This file is ignored by Git. You can customize it locally.

8. Index documents, then start the chat:

   ```powershell
   uv run python -m app.rag.index_documents
   uv run python -m app.main
   ```

   Type `exit` to quit. When a fact is proposed, only an explicit `yes` approves saving or updating it.

## Memory queue

- `/memory-queue` lists unfinished memory tasks and any conflicts.
- `/memory-retry` retries failed checks and continues approved or partially
  indexed tasks. It does not approve a proposed memory.
- `/memory-confirm <task-id>` reviews a proposed fact; only `yes` approves it.
- `/memory-dismiss <task-id>` dismisses a conflicting task after confirmation
  without modifying the memory file. Review the file before proposing a new fact.

Each chat message creates a database task before memory extraction. The task
stores the original message and recent context. Approval is recorded before
writing; retries use a stable filename and document ID. If the database is
unavailable, a new task cannot be recorded and the user is notified.

Queue workers serialize memory writes using a shared PostgreSQL advisory lock.
New memories are checked again before saving to avoid duplicate queued tasks.
If a new fact changes an existing memory, the replacement requires confirmation.
External editors and other programs do not take these locks; do not edit a
memory file while a task is processing it.

## Memory and limitations

- `uv run python -m app.rag.check_documents` reports file differences without changing the database. Run `uv run python -m app.rag.index_documents` to synchronize; it also deletes indexed entries for missing files.
- Each chat run starts a new conversation. Previous messages are stored in PostgreSQL but are not automatically reopened.
- Embeddings are stored in pgvector and recomputed for new or changed files, or when the configured model changes. Search verifies the configured model; changing dimension requires a compatible table.
- The agent uses model-based duplicate/extension classification, which can be wrong. It displays changes and requires confirmation. Existing file updates are limited to individually generated `memory_<id>.md` files; other documents are not overwritten.
- Each extracted candidate is checked by a second model call before comparison. This adds latency and cost and can still miss or incorrectly reject facts. Contradictions found in retrieved documents are treated as uncertain; retrieval can miss relevant documents.
- Documents, messages, and context sent to models are processed by the selected provider. API use can incur costs.
- The database uses an external Docker volume. Back it up separately; the private `data/` files are a separate source of truth and must also be backed up.

## Tests

```powershell
uv run python -m unittest discover -s tests -v
```

The recovery tests use temporary files and mocked services. They do not test a
real PostgreSQL connection or live model provider.
