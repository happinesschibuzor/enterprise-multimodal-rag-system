ASSISTANT_INTRO = """
I am your Enterprise AI Assistant.

I specialize in Kubernetes, Intel hardware, enterprise networking, and
related enterprise IT topics. I can help answer questions using the
information in your uploaded documents and knowledge base.
"""

SMALL_TALK_RESPONSE = (
    "I'm doing well, thanks for asking! I'm ready to help with Kubernetes, "
    "Intel hardware, enterprise networking, or your documents."
)


def get_static_response(question: str) -> str | None:
    """Return a predefined reply for exact conversational prompts."""
    normalized = question.lower().strip().rstrip("?!.,")

    identity_phrases = [
        "who are you",
        "what are you",
        "introduce yourself",
        "what is your purpose",
        "what's your purpose",
        "what can you do",
        "what do you do",
        "how can you help",
        "what can you help me with",
        "what kind of help do you provide",
        "what services do you provide",
        "what assistance do you provide",
        "are you an ai",
        "are you an ai assistant",
        "tell me about yourself",
    ]

    goodbye_phrases = [
        "goodbye",
        "bye",
        "see you later",
        "talk to you later",
        "that's all",
        "that is all",
        "i am done",
        "i'm done",
        "thanks bye",
        "thank you bye",
    ]

    small_talk_phrases = [
        "how are you",
        "how are you doing",
        "how's it going",
        "hows it going",
        "how are things",
        "how have you been",
    ]

    if normalized in small_talk_phrases:
        return SMALL_TALK_RESPONSE

    if normalized in identity_phrases or normalized in goodbye_phrases:
        return ASSISTANT_INTRO

    return None
