# Self Growth AI

A CLI assistant with PostgreSQL/pgvector document retrieval.

Configure `.env` from `.env.sample` and set `VECTOR_DB_VOLUME`. Create the external volume and start `vector_db` with Docker Compose. Enable the vector extension and run `uv run python -m alembic upgrade head`. On a new database run `uv run python -m app.rag.init_store`. Add Markdown documents under `data/`, run `uv run python -m app.rag.index_documents`, then `uv run python -m app.main`. Create `app/prompts/prompts.py` with a `SYSTEM_PROMPT` string before starting.
