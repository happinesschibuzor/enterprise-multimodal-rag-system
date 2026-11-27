import pytest

from app.UI.static_responses import (
    ASSISTANT_INTRO,
    SMALL_TALK_RESPONSE,
    get_static_response,
)


@pytest.mark.parametrize(
    "question",
    [
        "Who are you?",
        "  WHAT CAN YOU DO?! ",
        "Goodbye.",
        "thanks bye",
    ],
)
def test_static_response_matches_identity_and_goodbye_phrases(question):
    assert get_static_response(question) == ASSISTANT_INTRO


@pytest.mark.parametrize(
    "question",
    [
        "How are you?",
        "  HOW ARE YOU DOING?! ",
        "How's it going.",
    ],
)
def test_small_talk_uses_a_static_reply(question):
    assert get_static_response(question) == SMALL_TALK_RESPONSE


@pytest.mark.parametrize(
    "question",
    [
        "Who are you and how do you check Kubernetes jobs?",
        "How do I troubleshoot a Kubernetes Job?",
        "Hello there",
        "How are you? Also, how do I check Kubernetes Jobs?",
    ],
)
def test_other_questions_continue_to_rag(question):
    assert get_static_response(question) is None
