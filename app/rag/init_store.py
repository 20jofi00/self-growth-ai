import asyncio
import selectors
import sys

from langchain_postgres import PGEngine

from app.database.db import engine


async def init_store() -> None:
    pg_engine = PGEngine.from_engine(engine)

    try:
        await pg_engine.ainit_vectorstore_table(
            table_name="personal_documents",
            vector_size=3072,
        )
        print("Vector table created.")
    finally:
        await engine.dispose()


if __name__ == "__main__":
    if sys.platform == "win32":
        asyncio.run(
            init_store(),
            loop_factory=lambda: asyncio.SelectorEventLoop(
                selectors.SelectSelector()
            ),
        )
    else:
        asyncio.run(init_store())
