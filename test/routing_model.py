
"""
Integration tests for LiteLLM ordered failover.

Scenarios:
    healthy             -> Groq should respond
    groq_down           -> GPT-4o-mini should respond
    mini_down           -> Groq should respond
    first_two_down      -> GPT-4o should respond
    all_down            -> All providers should fail

Run from the project root.
"""

import argparse
from copy import deepcopy

from dotenv import load_dotenv
from litellm import Router

from app.gateway.model_router import (
    ModelRouter,
    PRIMARY_MODEL,
    RAG_FALLBACK_GPT4O,
    RAG_FALLBACK_MINI,
)


load_dotenv(override=True)


# -------------------------------------------------
# EXPECTED DEPLOYMENT IDS
# -------------------------------------------------

EXPECTED_DEPLOYMENTS = {
    "healthy": "rag-groq-primary",
    "groq_down": "rag-openai-mini-fallback",
    "mini_down": "rag-groq-primary",
    "first_two_down": "rag-openai-gpt4o-last-fallback",
}


# -------------------------------------------------
# FAILURE SCENARIOS
# -------------------------------------------------

FAILED_DEPLOYMENTS = {
    "healthy": [],
    "groq_down": [
        "rag-groq-primary",
    ],
    "mini_down": [
        "rag-openai-mini-fallback",
    ],
    "first_two_down": [
        "rag-groq-primary",
        "rag-openai-mini-fallback",
    ],
    "all_down": [
        "rag-groq-primary",
        "rag-openai-mini-fallback",
        "rag-openai-gpt4o-last-fallback",
    ],
}


def build_test_router(scenario: str) -> Router:
    """
    Build an isolated router for testing.

    Unavailable deployments are assigned an invalid local
    API endpoint to simulate connection failures.

    The application's shared router is not modified.
    """

    model_manager = ModelRouter()

    # Copy the deployment configuration.
    model_list = deepcopy(
        model_manager.get_model_list()
    )

    failed_ids = FAILED_DEPLOYMENTS[scenario]

    print("\n🔧 Configuring test scenario...")
    print(f"Scenario: {scenario}")

    for deployment in model_list:

        deployment_id = deployment["model_info"]["id"]

        if deployment_id in failed_ids:

            print(f"❌ Simulating failure: {deployment_id}")

            deployment["litellm_params"]["api_base"] = (
                "http://127.0.0.1:9"
            )

    # Create an isolated test router.
    test_router = Router(
        model_list=model_list,
        routing_strategy="simple-shuffle",
        num_retries=1,
        timeout=8,
        cooldown_time=5,
        max_fallbacks=5,
        fallbacks=[
            {
                PRIMARY_MODEL: [
                    RAG_FALLBACK_MINI,
                    RAG_FALLBACK_GPT4O,
                ]
            }
        ],
    )

    return test_router


def test_routing(scenario: str) -> None:
    """Execute one routing scenario and validate the result."""

    print("\n" + "=" * 55)
    print(f"🧪 TESTING ROUTING: {scenario.upper()}")
    print("=" * 55)

    router = build_test_router(scenario)

    try:

        print("\n📡 Sending request through LiteLLM...")

        response = router.completion(
            model=PRIMARY_MODEL,
            messages=[
                {
                    "role": "user",
                    "content": (
                        "Reply with exactly one word: SUCCESS"
                    ),
                }
            ],
            temperature=0,
            max_tokens=20,
            timeout=8,
        )

        # Identify the deployment that generated the response.
        hidden_params = (
            getattr(response, "_hidden_params", {}) or {}
        )

        selected_deployment = hidden_params.get("model_id")

        print("\n✅ Request completed successfully.")

        print(
            f"Selected deployment: {selected_deployment}"
        )

        print(
            f"Model returned: {response.model}"
        )

        if scenario == "all_down":

            raise AssertionError(
                "Expected all deployments to fail, "
                "but a request succeeded."
            )

        expected = EXPECTED_DEPLOYMENTS[scenario]

        if selected_deployment != expected:

            raise AssertionError(
                f"Wrong deployment selected!\n"
                f"Expected: {expected}\n"
                f"Received: {selected_deployment}"
            )

        print("\n🎉 TEST PASSED")
        print(f"Expected deployment: {expected}")
        print(f"Actual deployment:   {selected_deployment}")

    except Exception as exc:

        if scenario == "all_down":

            print("\n✅ TEST PASSED")
            print("All three deployments failed as expected.")
            print(
                f"Final exception: {type(exc).__name__}: {exc}"
            )

        else:

            print("\n❌ TEST FAILED")
            print(
                f"Error: {type(exc).__name__}: {exc}"
            )

            raise


# -------------------------------------------------
# MAIN
# -------------------------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Test LiteLLM simple-shuffle failover."
    )

    parser.add_argument(
        "--scenario",
        choices=list(FAILED_DEPLOYMENTS.keys()),
        default="healthy",
        help="Choose which deployment failures to simulate.",
    )

    args = parser.parse_args()

    test_routing(args.scenario)
