"""🔍 LangSmith tracing status logging."""

import logfire

from app.config import settings as config


def check_langsmith_tracing() -> None:
    """Log whether LangSmith tracing is enabled for this run."""
    tracing_on = config.LANGSMITH_TRACING.strip().lower() == "true"

    if tracing_on and config.LANGSMITH_API_KEY:
        logfire.info(
            "✅ LangSmith tracing ENABLED - project '{project}', traces at {url}",
            project=config.LANGSMITH_PROJECT,
            url="https://smith.langchain.com",
        )
    else:
        logfire.info(
            "⚠️ LangSmith tracing is OFF "
            "(set LANGSMITH_TRACING=true in .env to enable)"
        )
