
"""LangChain-LiteLLM gateway with routing, fallback, and FAQ caching."""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Iterator
from typing import Any, Sequence

import logfire
from langchain_litellm import ChatLiteLLMRouter
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.tools import BaseTool

from app.config import settings
from app.evaluation.tracing import check_langsmith_tracing
from app.gateway.model_router import ModelRouter
from app.gateway.response_cache import SQLiteResponseCache


PRIMARY_DEPLOYMENT_ID = "rag-groq-primary"


def get_gateway_llm() -> ChatLiteLLMRouter:
    """Return the shared in-process LiteLLM router model."""

    with logfire.span("🔌 Getting gateway LLM"):
        model = gateway.router.get_llm()

        logfire.info(
            "🤖 Gateway LLM initialized",
            model=model.model_name,
        )

        return model


class LiteLLMGateway:
    """Coordinate the shared LiteLLM model router and safe FAQ caching."""

    def __init__(self) -> None:
        self._router: ModelRouter | None = None
        self._router_lock = threading.Lock()

        self._cache_ttl_seconds = int(
            os.getenv("LLM_CACHE_TTL_SECONDS", "3600")
        )
        self._cache_version = os.getenv(
            "LLM_CACHE_VERSION",
            "enterprise-rag-v1",
        )
        self._cache_key_prefix = os.getenv(
            "LLM_CACHE_KEY_PREFIX",
            "enterprise-rag:llm-cache",
        )

        self._cache: SQLiteResponseCache | None = None
        self._cache_lock = threading.Lock()
        self._latency_seconds: float | None = None

    @property
    def router(self) -> ModelRouter:
        """Create the LiteLLM router lazily."""

        if self._router is None:
            with self._router_lock:
                if self._router is None:
                    with logfire.span("🚀 Initializing LiteLLM router"):
                        logfire.info("🔍 Checking LangSmith tracing")

                        check_langsmith_tracing()

                        self._router = ModelRouter()

                        logfire.info(
                            "✅ LiteLLM router initialized successfully"
                        )

        return self._router

    @router.setter
    def router(self, value: ModelRouter) -> None:
        self._router = value

    @property
    def cache(self) -> SQLiteResponseCache:
        """Create the SQLite cache only when caching is requested."""

        if self._cache is None:
            with self._cache_lock:
                if self._cache is None:
                    with logfire.span("🗄️ Initializing SQLite response cache"):
                        self._cache = SQLiteResponseCache(
                            db_path=settings.SQLITE_DB_PATH,
                            ttl_seconds=self._cache_ttl_seconds,
                            cache_version=self._cache_version,
                            key_prefix=self._cache_key_prefix,
                        )

                        logfire.info(
                            "✅ SQLite response cache initialized",
                            ttl_seconds=self._cache_ttl_seconds,
                            cache_version=self._cache_version,
                        )

        return self._cache

    @cache.setter
    def cache(self, value: SQLiteResponseCache) -> None:
        self._cache = value

    @staticmethod
    def _get_response_metadata(result: AIMessage) -> dict[str, Any]:
        """Safely retrieve routing metadata from an AIMessage."""

        metadata = result.response_metadata or {}

        additional_kwargs = result.additional_kwargs or {}

        hidden_params = (
            metadata.get("hidden_params")
            or additional_kwargs.get("hidden_params")
            or {}
        )

        model_info = metadata.get("model_info") or {}

        if not isinstance(hidden_params, dict):
            hidden_params = {}

        if not isinstance(model_info, dict):
            model_info = {}

        # Newer and older langchain-litellm versions expose
        # routing metadata in different locations.
        deployment_id = (
            metadata.get("model_id")
            or model_info.get("id")
            or hidden_params.get("model_id")
        )

        provider_model = (
            metadata.get("model")
            or metadata.get("deployment")
            or metadata.get("deployment_model_name")
            or metadata.get("model_name")
        )

        model_group = (
            metadata.get("model_group")
            or metadata.get("model_group_alias")
        )

        response_cost = (
            metadata.get("response_cost")
            if metadata.get("response_cost") is not None
            else hidden_params.get("response_cost")
        )

        return {
            "deployment_id": deployment_id,
            "provider_model": provider_model,
            "model_group": model_group,
            "response_cost": response_cost,
            "metadata_keys": sorted(metadata.keys()),
        }

    def _resolve_deployment_id(
        self,
        routing_metadata: dict[str, Any],
    ) -> str | None:
        """Resolve the configured deployment ID when metadata exposes a model."""

        deployment_id = routing_metadata.get("deployment_id")

        if deployment_id:
            return str(deployment_id)

        provider_model = routing_metadata.get("provider_model")

        if not provider_model:
            return None

        # Use the configured deployment list as a fallback.
        # This handles versions that expose the provider model
        # but omit the configured deployment ID.
        for deployment in self.router.get_model_list():
            params = deployment.get("litellm_params", {})
            configured_model = params.get("model")

            if not configured_model:
                continue

            possible_names = {
                configured_model,
                configured_model.split("/")[-1],
            }

            if provider_model in possible_names:
                return deployment.get("model_info", {}).get("id")

        return None

    def invoke(
        self,
        prompt: str | Sequence[BaseMessage],
        *,
        tools: Sequence[BaseTool | Any] | None = None,
        cacheable: bool = False,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> AIMessage:
        """Invoke the configured LiteLLM model router."""

        with logfire.span("🧠 LiteLLM gateway invocation"):

            # -----------------------------------------
            # 1. Validate request
            # -----------------------------------------

            if isinstance(prompt, str):
                if not prompt.strip():
                    raise ValueError(
                        "prompt must be a non-empty string."
                    )

                cache_prompt: str | None = prompt

            elif (
                isinstance(prompt, Sequence)
                and prompt
                and all(
                    isinstance(message, BaseMessage)
                    for message in prompt
                )
            ):
                if cacheable:
                    raise ValueError(
                        "Message-list requests must not use response caching."
                    )

                cache_prompt = None

            else:
                raise TypeError(
                    "prompt must be non-empty text or a sequence "
                    "of LangChain messages."
                )

            if cacheable and tools:
                raise ValueError(
                    "Tool-enabled requests must not use response caching."
                )

            logfire.info(
                "📥 Gateway request received",
                prompt_type=type(prompt).__name__,
                cacheable=cacheable,
                tools_enabled=bool(tools),
                max_tokens=max_tokens,
                temperature=temperature,
            )

            # -----------------------------------------
            # 2. Check response cache
            # -----------------------------------------

            if cacheable:
                assert cache_prompt is not None

                with logfire.span("🔎 Checking response cache"):
                    cached = self.cache.get(
                        self._cache_prompt(cache_prompt)
                    )

                    if cached is not None:
                        logfire.info(
                            "FAQ response served from cache",
                            cache_hit=True,
                            cache_type="faq",
                            cache_backend="sqlite",
                        )

                        return AIMessage(content=cached)

                    logfire.info(
                        "🕳️ LLM response cache miss",
                        cache_hit=False,
                    )

            # -----------------------------------------
            # 3. Get routed model
            # -----------------------------------------

            model = self.router.get_llm(
                max_tokens=(
                    max_tokens
                    if max_tokens is not None
                    else settings.MAX_LLM_OUTPUT_TOKENS
                ),
                temperature=(
                    temperature if temperature is not None else 0.2
                ),
            )

            model_name = model.model_name

            logfire.info(
                "🔀 Selecting routed LLM deployment",
                model=model_name,
            )

            # -----------------------------------------
            # 4. Invoke model
            # -----------------------------------------

            started_at = time.perf_counter()

            try:
                with logfire.span("📡 Sending request to LLM"):
                    model_to_invoke = (
                        model.bind_tools(list(tools))
                        if tools
                        else model
                    )

                    result = model_to_invoke.invoke(prompt)

            except Exception as exc:
                elapsed = time.perf_counter() - started_at
                self._latency_seconds = elapsed

                logfire.error(
                    "❌ LiteLLM request failed",
                    model=model_name,
                    latency_seconds=round(elapsed, 3),
                    error_type=type(exc).__name__,
                    error=str(exc),
                )

                raise

            # -----------------------------------------
            # 5. Validate model response
            # -----------------------------------------

            if not isinstance(result, AIMessage):
                logfire.error(
                    "⚠️ Unexpected LLM response type",
                    model=model_name,
                    response_type=type(result).__name__,
                )

                raise TypeError(
                    f"LiteLLM router returned {type(result).__name__}, "
                    "expected AIMessage."
                )

            # -----------------------------------------
            # 6. Extract actual routing information
            # -----------------------------------------

            routing_metadata = self._get_response_metadata(result)

            deployment_id = self._resolve_deployment_id(
                routing_metadata
            )

            provider_model = routing_metadata.get("provider_model")

            if deployment_id:
                fallback_used = (
                    deployment_id != PRIMARY_DEPLOYMENT_ID
                )
            else:
                fallback_used = None

            if fallback_used is True:
                logfire.warning(
                    "🔄 RAG fallback deployment used",
                    deployment_id=deployment_id,
                    provider_model=provider_model,
                    model_group=model_name,
                )

            elif fallback_used is False:
                logfire.info(
                    "🟢 Primary RAG deployment used",
                    deployment_id=deployment_id,
                    provider_model=provider_model,
                    model_group=model_name,
                )

            else:
                logfire.warning(
                    "⚠️ Could not identify actual deployment",
                    model_group=model_name,
                    provider_model=provider_model,
                    available_metadata_keys=(
                        routing_metadata["metadata_keys"]
                    ),
                )

            # -----------------------------------------
            # 7. Record latency and deployment details
            # -----------------------------------------

            elapsed = time.perf_counter() - started_at
            self._latency_seconds = elapsed

            logfire.info(
                "⏱️ LLM request completed",
                model=model_name,
                deployment_id=deployment_id,
                provider_model=provider_model,
                fallback_used=fallback_used,
                latency_seconds=round(elapsed, 3),
                response_cost=routing_metadata.get("response_cost"),
                tool_calls=len(result.tool_calls),
            )

            # -----------------------------------------
            # 8. Save cacheable response
            # -----------------------------------------

            if cacheable:
                if result.tool_calls:
                    raise RuntimeError(
                        "A cacheable FAQ response unexpectedly "
                        "contained tool calls."
                    )

                if (
                    isinstance(result.content, str)
                    and result.content.strip()
                ):
                    assert cache_prompt is not None

                    self.cache.set(
                        self._cache_prompt(cache_prompt),
                        result.content,
                    )

                    logfire.info(
                        "💾 Approved public answer saved to SQLite cache"
                    )

            logfire.info(
                "✅ Gateway invocation completed",
                model=model_name,
                deployment_id=deployment_id,
                fallback_used=fallback_used,
            )

            return result

    def complete(
        self,
        prompt: str,
        *,
        cacheable: bool = False,
    ) -> str:
        """Return plain text from the gateway."""

        with logfire.span("📝 Generating plain-text response"):
            response = self.invoke(
                prompt,
                cacheable=cacheable,
            )

            if not isinstance(response.content, str):
                raise RuntimeError(
                    "The model returned non-text content; use invoke() "
                    "when handling multimodal responses."
                )

            if not response.content.strip():
                raise RuntimeError(
                    "The model returned empty text content."
                )

            logfire.info("✅ Plain-text response generated")

            return response.content

    def stream(
        self,
        prompt: str,
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> Iterator[Any]:
        """Yield model response chunks for a non-cacheable text prompt."""

        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string.")

        model = self.router.get_llm(
            max_tokens=(
                max_tokens
                if max_tokens is not None
                else settings.MAX_LLM_OUTPUT_TOKENS
            ),
            temperature=(
                temperature if temperature is not None else 0.2
            ),
        )
        started_at = time.perf_counter()

        try:
            with logfire.span("📡 Streaming response from LLM"):
                yield from model.stream(prompt)
        except Exception as exc:
            logfire.error(
                "❌ LiteLLM streaming request failed",
                model=model.model_name,
                latency_seconds=round(time.perf_counter() - started_at, 3),
                error_type=type(exc).__name__,
                error=str(exc),
            )
            raise
        finally:
            self._latency_seconds = time.perf_counter() - started_at

    def _cache_prompt(self, prompt: str) -> str:
        """Include the routed model alias in the cache identity."""

        return f"{self.router.get_llm().model_name}\n{prompt}"

    def get_model_with_tools(
        self,
        tools: Sequence[BaseTool | Any],
    ) -> list[Any]:
        """Return the routed model with the provided tools bound."""

        with logfire.span("🛠️ Binding tools to routed LLM"):
            model = self.router.get_llm()

            logfire.info(
                "🔧 Binding tools",
                model=model.model_name,
                tool_count=len(tools),
            )

            return [
                model.bind_tools(list(tools))
            ]

    def get_latency_stats(self) -> dict[str, float | None]:
        """Return the most recently recorded model latency."""

        model_name = self.router.get_llm().model_name

        return {
            model_name: self._latency_seconds
        }

    def close(self) -> None:
        """Close the cache connection if it was initialized."""

        if self._cache is not None:
            with logfire.span("🔒 Closing gateway cache"):
                self._cache.close()

                logfire.info("✅ Gateway cache closed")


# Create one gateway instance per application process.
gateway = LiteLLMGateway()
