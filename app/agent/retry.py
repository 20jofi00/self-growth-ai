import asyncio
from collections.abc import Awaitable, Callable
from typing import TypeVar

from litellm.exceptions import (
    APIConnectionError,
    RateLimitError,
    ServiceUnavailableError,
    Timeout,
)

T = TypeVar("T")

RETRY_ERRORS = (
    APIConnectionError,
    RateLimitError,
    ServiceUnavailableError,
    Timeout,
    TimeoutError,
)


async def retry_service_call(
    operation: Callable[[], Awaitable[T]],
    stage: str,
    attempts: int = 3,
) -> T:
    if attempts < 1:
        raise ValueError("Attempts must be positive.")

    for attempt in range(1, attempts + 1):
        try:
            return await asyncio.wait_for(operation(), timeout=60)
        except RETRY_ERRORS:
            if attempt == attempts:
                raise

            delay = 2 ** attempt
            print(f"{stage}: retrying in {delay} seconds.")
            await asyncio.sleep(delay)

    raise RuntimeError("Retry loop ended unexpectedly.")
