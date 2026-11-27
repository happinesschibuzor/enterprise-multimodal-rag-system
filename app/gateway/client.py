"""Compatibility exports for the shared LiteLLM gateway."""

from app.gateway.llm_gateway import LiteLLMGateway, gateway, get_gateway_llm

__all__ = ["LiteLLMGateway", "gateway", "get_gateway_llm"]