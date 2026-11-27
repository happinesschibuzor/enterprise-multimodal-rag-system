from contextvars import ContextVar
from typing import Callable


stream_callback: ContextVar[Callable[[str], None] | None] = ContextVar(
    "stream_callback",
    default=None,
)
