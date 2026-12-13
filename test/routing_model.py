"""Integration smoke test for the LiteLLM proxy's primary model."""

from app.gateway.model_router import ModelRouter, PRIMARY_MODEL


def test_routing() -> None:
    """Send one request through the proxy and require a non-empty response."""

    response = ModelRouter().get_llm().invoke(
        "Reply with exactly one word: SUCCESS"
    )

    if not isinstance(response.content, str) or not response.content.strip():
        raise AssertionError("LiteLLM proxy returned an empty response.")

    print(f"Proxy model: {PRIMARY_MODEL}")
    print(f"Response: {response.content}")
    print(f"Proxy response metadata: {response.response_metadata}")


if __name__ == "__main__":
    test_routing()
