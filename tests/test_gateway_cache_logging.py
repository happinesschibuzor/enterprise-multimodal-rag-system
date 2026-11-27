from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

from app.gateway.llm_gateway import LiteLLMGateway


def test_faq_cache_hit_is_logged_without_invoking_the_model():
    gateway = LiteLLMGateway()
    router = Mock()
    router.get_llm.return_value = SimpleNamespace(model_name="rag-primary")
    cache = Mock()
    cache.get.return_value = "Cached answer."
    gateway.router = router
    gateway.cache = cache

    with (
        patch(
            "app.gateway.llm_gateway.logfire.span",
            return_value=nullcontext(),
        ),
        patch("app.gateway.llm_gateway.logfire.info") as log_info,
    ):
        response = gateway.invoke("Approved FAQ", cacheable=True)

    assert response.content == "Cached answer."
    router.get_llm.assert_called_once()
    log_info.assert_any_call(
        "FAQ response served from cache",
        cache_hit=True,
        cache_type="faq",
        cache_backend="sqlite",
    )
