"""OpenAI-compatible client for the LiteLLM proxy."""

from __future__ import annotations

import os
from typing import Any

import logfire
from langchain_openai import ChatOpenAI

from app.config import settings


PRIMARY_MODEL = "rag-primary"
JUDGE_MODEL = "rag-judge"
DEFAULT_LITELLM_API_BASE = "http://127.0.0.1:4000"


class ModelRouter:
    """Create LangChain clients that send requests through LiteLLM."""

    def __init__(self) -> None:
        self.api_key = self._get_api_key("LITELLM_MASTER_KEY")
        self.base_url = os.getenv(
            "LITELLM_API_BASE",
            DEFAULT_LITELLM_API_BASE,
        )

    @staticmethod
    def _get_api_key(name: str) -> str:
        value = os.getenv(name)

        if not value:
            raise EnvironmentError(
                f"Missing environment variable: {name}"
            )

        return value

    def _create_chat_model(
        self,
        model_name: str,
        **model_options: Any,
    ) -> ChatOpenAI:
        return ChatOpenAI(
            model=model_name,
            base_url=self.base_url,
            api_key=self.api_key,
            **model_options,
        )

    def get_llm(
        self,
        max_tokens: int = settings.MAX_LLM_OUTPUT_TOKENS,
        temperature: float = 0.2,
    ) -> ChatOpenAI:
        """Return the primary RAG model through the LiteLLM proxy."""

        with logfire.span("Getting RAG model"):
            model = self._create_chat_model(
                PRIMARY_MODEL,
                max_tokens=max_tokens,
                temperature=temperature,
            )

            logfire.info(
                "RAG model initialized through LiteLLM proxy",
                model=PRIMARY_MODEL,
                max_tokens=max_tokens,
                temperature=temperature,
            )

            return model

    def get_judge_llm(self) -> ChatOpenAI:
        """Return the evaluation judge through the LiteLLM proxy."""

        with logfire.span("Getting evaluation judge"):
            model = self._create_chat_model(
                JUDGE_MODEL,
                temperature=0,
            )

            logfire.info(
                "Evaluation judge initialized through LiteLLM proxy",
                model=JUDGE_MODEL,
            )

            return model
