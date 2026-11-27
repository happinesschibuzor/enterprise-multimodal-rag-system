
import os
from pathlib import Path
from dotenv import load_dotenv


load_dotenv(override=True)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class Settings:

    # API KEYS
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
    JINA_API_KEY = os.getenv("JINA_API_KEY")
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")

    # VECTOR DATABASE
    QUADRANT_API_KEY = os.getenv("QUADRANT_API_KEY")
    QUADRANT_URL = os.getenv("QUADRANT_CLUSTER")
    QUADRANT_COLLECTION = "enterprise_rag"

    # LLM MODELS
    OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    GROQ_MODEL = os.getenv(
        "GROQ_MODEL",
        "llama-3.3-70b-versatile"
    )

    # LLM ROUTING
    LLM_ROUTING_STRATEGY = os.getenv(
        "LLM_ROUTING_STRATEGY",
        "latency-based-routing"
    )

    # LANGSMITH
    LANGSMITH_TRACING = os.getenv("LANGSMITH_TRACING", "false")
    LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY")
    LANGSMITH_PROJECT = os.getenv("LANGSMITH_PROJECT", "default")

    # MEMORY
    SQLITE_DB_PATH = Path(
        os.getenv(
            "SQLITE_DB_PATH",
            str(PROJECT_ROOT / "data" / "enterprise_rag.sqlite3"),
        )
    )

    MAX_CONTEXT_MESSAGES = int(os.getenv("MAX_CONTEXT_MESSAGES", "10"))
    MAX_CONTEXT_TOKENS = int(os.getenv("MAX_CONTEXT_TOKENS", "4000"))
    MAX_LLM_INPUT_TOKENS = int(os.getenv("MAX_LLM_INPUT_TOKENS", "12000"))
    MAX_LLM_OUTPUT_TOKENS = int(os.getenv("MAX_LLM_OUTPUT_TOKENS", "1024"))

    # Logfire
    LOGFIRE_TOKEN =os.getenv("LOGFIRE_TOKEN")


settings = Settings()


if __name__ == "__main__":

    print("Settings:")

    print("OpenAI API key exists:", bool(settings.OPENAI_API_KEY))
    print("Groq API key exists:", bool(settings.GROQ_API_KEY))

    print("Routing strategy:", settings.LLM_ROUTING_STRATEGY)

    print("OpenAI model:", settings.OPENAI_MODEL)
    print("Groq model:", settings.GROQ_MODEL)
