# Self Growth AI

A command-line AI assistant that answers questions using personal Markdown documents and the current conversation history. The project uses retrieval-augmented generation (RAG), LiteLLM, asynchronous SQLAlchemy, PostgreSQL, and Alembic.

## Requirements

- Python 3.13 and [uv](https://docs.astral.sh/uv/)
- Docker Desktop with Docker Compose
- An API key for the selected provider and access to the configured chat and embedding models

The commands below use PowerShell on Windows. The current application entry point uses a Windows-specific asyncio event loop.

## Setup

1. Install the dependencies:

   ```powershell
   uv sync
   ```

2. Copy the example configuration and edit `.env`:

   ```powershell
   Copy-Item .env.sample .env
   ```

   Set `GEMINI_API_KEY` and choose a password. Put the same password in `POSTGRES_PASSWORD` and `DATABASE_URL`. Update the model names if necessary. Do not commit `.env`.

3. Create a `data` folder and copy the fictional example into it. Skip the copy if you already have your own files and do not want an extra document:

   ```powershell
   New-Item -ItemType Directory -Force data
   Copy-Item data.example/example.md data/example.md
   ```

   Add your own `.md` files to `data/`. This folder is ignored by Git. Do not put personal facts in `data.example/`.

4. The application requires `prompts.py` with a `SYSTEM_PROMPT` string. Until that file is included in the repository, create it in the project root with a general instruction such as:

   ```python
   SYSTEM_PROMPT = "Use the conversation history and supplied context. Do not invent facts."
   ```

5. Start PostgreSQL and apply the migrations:

   ```powershell
   docker compose up -d
   uv run alembic upgrade head
   ```

6. Start the assistant:

   ```powershell
   uv run python -m app.main
   ```

   Ask questions in the terminal; type `exit` to quit.

## Current limitations

- Each run starts a new conversation. Earlier conversations remain in PostgreSQL but are not loaded automatically.
- Document embeddings are generated again when the application starts. Questions also generate embeddings, so API usage and costs may apply.
- The application currently retrieves one document per question. An irrelevant document may be returned when the knowledge base does not contain an answer.
- Documents, questions, and conversation history sent to the configured models are processed by the selected provider. Do not send information you do not want to share.
- PostgreSQL uses no explicitly configured volume. Docker may still create an anonymous volume; `docker compose down -v` removes the container and its anonymous volumes and deletes the database data.
