import os

from dotenv import load_dotenv
from sqlalchemy.ext.asyncio import (
    async_sessionmaker,
    create_async_engine,
)

load_dotenv()

database_url = os.getenv("DATABASE_URL")

if not database_url:
    raise ValueError("DATABASE_URL is not set in .env")


engine = create_async_engine(database_url)

async_session = async_sessionmaker(
    bind=engine,
    expire_on_commit=False,
)
