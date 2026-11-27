from types import SimpleNamespace
from unittest.mock import patch

from app.agents.nodes import responder
from app.agents.streaming import stream_callback
from app.guardrails.rails import REFUSAL_MESSAGE


def test_output_safety_checks_only_the_user_visible_answer():
    state = {
        "current_query": "How do I troubleshoot a failed Job?",
        "document": ["Retrieved internal source text."],
        "messages": [
            {
                "role": "user",
                "content": "How do I troubleshoot a failed Job?",
            }
        ],
        "plan": ["Internal intent: troubleshoot Job"],
    }

    with (
        patch.object(
            responder.gateway,
            "complete",
            return_value="Inspect the Job and its Pod logs.",
        ),
        patch.object(
            responder,
            "check_output",
            return_value=(True, ""),
        ) as check_output,
    ):
        result = responder.generate_node(state)

    check_output.assert_called_once_with(
        "Inspect the Job and its Pod logs."
    )
    assert result["final_answer"] == "Inspect the Job and its Pod logs."


def test_extract_stream_text_supports_content_and_delta_chunks():
    assert responder._extract_stream_text(
        SimpleNamespace(content="plain text")
    ) == "plain text"
    assert responder._extract_stream_text(
        {"content": [{"delta": {"content": "delta text"}}]}
    ) == "delta text"
    assert responder._extract_stream_text(
        {"choices": [{"delta": {"content": "choice text"}}]}
    ) == "choice text"


def test_streamed_response_checks_prefixes_before_displaying_them():
    state = {
        "current_query": "How do I troubleshoot a failed Job?",
        "document": ["Retrieved internal source text."],
        "messages": [
            {
                "role": "user",
                "content": "How do I troubleshoot a failed Job?",
            }
        ],
        "plan": ["Internal intent: troubleshoot Job"],
    }
    displayed = []
    callback_token = stream_callback.set(displayed.append)

    try:
        with (
            patch.object(
                responder.gateway,
                "stream",
                return_value=iter(
                    [
                        SimpleNamespace(content="First sentence. "),
                        SimpleNamespace(content="Final sentence. "),
                    ]
                ),
            ),
            patch.object(
                responder,
                "check_output",
                return_value=(True, ""),
            ) as check_output,
        ):
            result = responder.generate_node(state)
    finally:
        stream_callback.reset(callback_token)

    assert displayed == [
        "First sentence. ",
        "First sentence. Final sentence. ",
    ]
    assert check_output.call_args_list[0].args == ("First sentence. ",)
    assert check_output.call_args_list[-1].args == (
        "First sentence. Final sentence. ",
    )
    assert check_output.call_count == 2
    assert result["final_answer"] == "First sentence. Final sentence. "


def test_unsafe_streamed_prefix_clears_the_preview():
    state = {
        "current_query": "How do I troubleshoot a failed Job?",
        "document": ["Retrieved internal source text."],
        "messages": [
            {
                "role": "user",
                "content": "How do I troubleshoot a failed Job?",
            }
        ],
        "plan": ["Internal intent: troubleshoot Job"],
    }
    displayed = []
    callback_token = stream_callback.set(displayed.append)

    try:
        with (
            patch.object(
                responder.gateway,
                "stream",
                return_value=iter(
                    [
                        SimpleNamespace(content="Safe sentence. "),
                        SimpleNamespace(content="Unsafe sentence. "),
                    ]
                ),
            ),
            patch.object(
                responder,
                "check_output",
                side_effect=[(True, ""), (False, "")],
            ),
        ):
            result = responder.generate_node(state)
    finally:
        stream_callback.reset(callback_token)

    assert displayed == ["Safe sentence. ", ""]
    assert result["final_answer"] == REFUSAL_MESSAGE
    assert result["document"] == []
