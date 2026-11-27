
"""Central LiteLLM router for RAG and evaluation."""

from __future__ import annotations

import os
from typing import Any

import logfire
from litellm import Router
from langchain_litellm import ChatLiteLLMRouter

from app.config import settings


PRIMARY_MODEL = "rag-primary"
RAG_FALLBACK_MINI = "rag-openai-mini"
RAG_FALLBACK_GPT4O = "rag-openai-gpt4o"

JUDGE_MODEL = "rag-judge"
JUDGE_FALLBACK_MODEL = "rag-judge-openai"


class ModelRouter:
    """Manage RAG routing, rate-limit cooldowns, and evaluation."""

    def __init__(self) -> None:
        self.groq_api_key = self._get_api_key("GROQ_API_KEY")
        self.openai_api_key = self._get_api_key("OPENAI_API_KEY")

        self.model_list = self._build_model_list()
        self.router = self._build_router()

    @staticmethod
    def _get_api_key(name: str) -> str:
        value = os.getenv(name)

        if not value:
            raise EnvironmentError(
                f"Missing environment variable: {name}"
            )

        return value

    @staticmethod
    def _rate_limit_policy() -> dict[str, int]:
        """Cool down a deployment after its first rate-limit failure."""

        return {
            "RateLimitErrorAllowedFails": 0,
        }

    def _build_model_list(self) -> list[dict[str, Any]]:
        """Define RAG and evaluation deployments."""

        return [
            # =========================================
            # RAG MODEL GROUP
            # =========================================

            # Primary: Groq GPT-OSS-120B
            {
                "model_name": PRIMARY_MODEL,
                "litellm_params": {
                    "model": "groq/openai/gpt-oss-120b",
                    "api_key": self.groq_api_key,
                    "order": 1,
                },
                "model_info": {
                    "id": "rag-groq-primary",
                    "allowed_fails_policy": self._rate_limit_policy(),
                },
            },

            # Fallback 1: OpenAI GPT-4o-mini
            {
                "model_name": RAG_FALLBACK_MINI,
                "litellm_params": {
                    "model": "openai/gpt-4o-mini",
                    "api_key": self.openai_api_key,
                },
                "model_info": {
                    "id": "rag-openai-mini-fallback",
                },
            },

            # Fallback 2: OpenAI GPT-4o
            {
                "model_name": RAG_FALLBACK_GPT4O,
                "litellm_params": {
                    "model": "openai/gpt-4o",
                    "api_key": self.openai_api_key,
                },
                "model_info": {
                    "id": "rag-openai-gpt4o-last-fallback",
                },
            },

            # =========================================
            # EVALUATION JUDGE MODEL GROUP
            # =========================================

            # Primary: Groq GPT-OSS-20B
            {
                "model_name": JUDGE_MODEL,
                "litellm_params": {
                    "model": "openai/gpt-4o-mini",
                    "api_key": self.openai_api_key,
                },
                "model_info": {
                    "id": "rag-groq-evaluation-judge",
                    "allowed_fails_policy": self._rate_limit_policy(),
                },
            },

            # Separate fallback group: OpenAI GPT-4o-mini
            {
                "model_name": JUDGE_FALLBACK_MODEL,
                "litellm_params": {
                    "model": "openai/gpt-4o",
                    "api_key": self.openai_api_key,
                },
                "model_info": {
                    "id": "rag-openai-evaluation-judge",
                },
            },
        ]

    def _build_router(self) -> Router:
        """Initialize the shared LiteLLM router."""

        with logfire.span("Building LiteLLM router"):

            router = Router(
                model_list=self.model_list,

                routing_strategy="simple-shuffle",

                num_retries=1,

                timeout=60,

                cooldown_time=60,

                max_fallbacks=5,

                # Explicit cross-model-group fallback.
                fallbacks=[
                    {
                        PRIMARY_MODEL: [
                            RAG_FALLBACK_MINI,
                            RAG_FALLBACK_GPT4O,
                        ]
                    },
                    {
                        JUDGE_MODEL: [JUDGE_FALLBACK_MODEL]
                    }
                ],
            )

            logfire.info(
                "LiteLLM router initialized",
                routing_strategy="simple-shuffle",
                primary_model=PRIMARY_MODEL,
                judge_model=JUDGE_MODEL,
                judge_fallback=JUDGE_FALLBACK_MODEL,
                deployment_count=len(self.model_list),
                num_retries=1,
                cooldown_time=60,
            )

            return router

    def get_llm(
        self,
        max_tokens: int = settings.MAX_LLM_OUTPUT_TOKENS,
        temperature: float = 0.2,
    ) -> ChatLiteLLMRouter:
        """Return the RAG model with configurable generation settings."""

        with logfire.span("Getting RAG model"):

            model = ChatLiteLLMRouter(
                router=self.router,
                model_name=PRIMARY_MODEL,
                temperature=temperature,
                max_tokens=max_tokens,
            )

            logfire.info(
                "RAG model initialized",
                model=PRIMARY_MODEL,
                max_tokens=max_tokens,
                temperature=temperature,
            )

            return model

    def get_judge_llm(self) -> ChatLiteLLMRouter:
        """Return the evaluation judge with OpenAI fallback."""

        with logfire.span("Getting evaluation judge"):

            model = ChatLiteLLMRouter(
                router=self.router,
                model_name=JUDGE_MODEL,
                temperature=0,
            )

            logfire.info(
                "Evaluation judge initialized",
                model=JUDGE_MODEL,
                fallback=JUDGE_FALLBACK_MODEL,
            )

            return model

    def get_model_list(self) -> list[dict[str, Any]]:
        """Expose configured deployments."""

        return self.model_list
