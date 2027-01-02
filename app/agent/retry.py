import asyncio
from collections.abc import Awaitable, Callable
from typing import TypeVar

from litellm.exceptions import ServiceUnavailableError

T = TypeVar("T")


async def retry_service_call(
    operation: Callable[[], Awaitable[T]],
    stage: str,
    attempts: int = 3,
) -> T:
    for attempt in range(1, attempts + 1):
        try:
            return await operation()

        except ServiceUnavailableError:
            if attempt == attempts:
                print(f"{stage}: all {attempts} attempts failed.")
                raise

            delay = attempt * 2

            print(
                f"{stage}: service temporarily unavailable. "
                f"Attempt {attempt}/{attempts}; "
                f"retrying in {delay} seconds."
            )

            await asyncio.sleep(delay)

    raise RuntimeError("Retry loop ended unexpectedly.")
