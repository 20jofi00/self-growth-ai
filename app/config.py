import os

from pydantic_settings import BaseSettings
from dotenv import load_dotenv

load_dotenv()


class Settings(BaseSettings):
    model: str = os.getenv("LLM_MODEL")


settings = Settings()
