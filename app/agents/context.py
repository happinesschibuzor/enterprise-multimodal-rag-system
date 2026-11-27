"""Token-bounded conversation context helpers."""

from functools import lru_cache
from typing import Any

import tiktoken

from app.config import settings


@lru_cache(maxsize=1)
def _encoding() -> tiktoken.Encoding:
    return tiktoken.get_encoding("o200k_base")


def count_tokens(text: str) -> int:
    return len(_encoding().encode(text, disallowed_special=()))


def truncate_to_tokens(text: str, token_limit: int) -> str:
    if token_limit <= 0:
        return ""
    encoding = _encoding()
    tokens = encoding.encode(text, disallowed_special=())
    if len(tokens) <= token_limit:
        return text
    return encoding.decode(tokens[:token_limit])


def select_recent_messages(
    messages: list[dict[str, Any]],
    token_limit: int | None = None,
) -> list[dict[str, str]]:
    """Keep the newest message window within the configured token budget."""
    message_limit = settings.MAX_CONTEXT_MESSAGES
    token_limit = min(
        settings.MAX_CONTEXT_TOKENS,
        token_limit if token_limit is not None else settings.MAX_CONTEXT_TOKENS,
    )
    if message_limit <= 0 or token_limit <= 0:
        raise ValueError("Context message and token limits must be positive.")

    selected: list[dict[str, str]] = []

    for message in reversed(messages[-message_limit:]):
        role = str(message.get("role", "user"))
        raw_content = message.get("content", "")
        content = raw_content if isinstance(raw_content, str) else str(raw_content)
        candidate = [{"role": role, "content": content}, *reversed(selected)]

        if count_tokens(format_messages(candidate)) <= token_limit:
            selected.append(candidate[0])
            continue

        if not selected:
            label = "User" if role == "user" else "Assistant"
            available_tokens = max(0, token_limit - count_tokens(f"{label}: "))
            content_tokens = _encoding().encode(content, disallowed_special=())
            shortened = _encoding().decode(content_tokens[:available_tokens])
            while (
                shortened
                and count_tokens(format_messages([{"role": role, "content": shortened}]))
                > token_limit
            ):
                available_tokens -= 1
                shortened = _encoding().decode(content_tokens[:available_tokens])
            if shortened:
                selected.append({"role": role, "content": shortened})
        break

    selected.reverse()
    return selected


def format_messages(messages: list[dict[str, str]]) -> str:
    return "\n".join(
        f"{'User' if message['role'] == 'user' else 'Assistant'}: "
        f"{message['content']}"
        for message in messages
    )
