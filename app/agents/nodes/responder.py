import re
from collections.abc import Callable, Mapping
from typing import Any

import logfire
from app.agents.context import (
    count_tokens,
    format_messages,
    select_recent_messages,
    truncate_to_tokens,
)
from app.agents.state import AgentState
from app.agents.streaming import stream_callback
from app.config import settings
from app.guardrails.rails import REFUSAL_MESSAGE, check_output
from app.gateway.client import gateway


STREAM_PREFIX_CHECK_CHARS = 320
_SENTENCE_BOUNDARY = re.compile(r"[.!?](?:[\"')\]]*)\s+")
_PARAGRAPH_BOUNDARY = re.compile(r"\n[ \t]*\n")


def _extract_stream_text(chunk: Any) -> str:
    """Extract text from LangChain and OpenAI-compatible stream chunks."""
    if isinstance(chunk, str):
        return chunk

    if isinstance(chunk, Mapping):
        if "choices" in chunk:
            choices = chunk["choices"]
            return _extract_stream_text(choices[0]) if choices else ""
        if "delta" in chunk:
            return _extract_stream_text(chunk["delta"])
        if "content" in chunk:
            return _extract_stream_text(chunk["content"])
        if "text" in chunk:
            return _extract_stream_text(chunk["text"])
        return ""

    if isinstance(chunk, (list, tuple)):
        return "".join(_extract_stream_text(item) for item in chunk)

    choices = getattr(chunk, "choices", None)
    if choices is not None:
        return _extract_stream_text(choices[0]) if choices else ""
    delta = getattr(chunk, "delta", None)
    if delta is not None:
        return _extract_stream_text(delta)
    content = getattr(chunk, "content", None)
    if content is not None:
        return _extract_stream_text(content)
    text = getattr(chunk, "text", None)
    return text if isinstance(text, str) else ""


def _ready_prefix_length(text: str, has_displayed_prefix: bool) -> int | None:
    """Choose a safety-check boundary without flushing every short sentence."""
    paragraph = _PARAGRAPH_BOUNDARY.search(text)
    if paragraph is not None:
        return paragraph.end()

    sentence_boundaries = list(_SENTENCE_BOUNDARY.finditer(text))
    if not has_displayed_prefix and sentence_boundaries:
        return sentence_boundaries[0].end()

    if len(text) < STREAM_PREFIX_CHECK_CHARS:
        return None

    eligible_boundaries = [
        boundary
        for boundary in sentence_boundaries
        if boundary.end() <= STREAM_PREFIX_CHECK_CHARS
    ]
    if eligible_boundaries:
        return eligible_boundaries[-1].end()

    whitespace = text.rfind(" ", 0, STREAM_PREFIX_CHECK_CHARS)
    return whitespace + 1 if whitespace > 0 else STREAM_PREFIX_CHECK_CHARS


def _stream_response(
    prompt: str,
    on_token: Callable[[str], None],
) -> tuple[str, bool]:
    """Stream safety-approved prefixes and validate the final answer."""
    content = ""
    displayed_content = ""
    pending_content = ""
    blocked = False

    for chunk in gateway.stream(prompt):
        text = _extract_stream_text(chunk)
        if not text:
            continue

        content += text
        pending_content += text

        while True:
            ready_length = _ready_prefix_length(
                pending_content,
                has_displayed_prefix=bool(displayed_content),
            )
            if ready_length is None:
                break

            candidate = displayed_content + pending_content[:ready_length]
            is_safe, _ = check_output(candidate)
            if not is_safe:
                blocked = True
                break

            displayed_content = candidate
            pending_content = pending_content[ready_length:]
            on_token(displayed_content)

        if blocked:
            break

    if blocked:
        on_token("")
        return REFUSAL_MESSAGE, False

    if not content.strip():
        raise RuntimeError("The model returned an empty streamed response.")

    output_is_safe, _ = check_output(content)
    if not output_is_safe:
        on_token("")
        return REFUSAL_MESSAGE, False

    if content != displayed_content:
        on_token(content)

    return content, True


def generate_node(state: AgentState) -> AgentState:
    """
      Synthesizes a response using both Documentation Context AND Conversation History.
    """
    # Prepare the conversation history

    query = state["current_query"]

    if query == "CONVERSATIONAL":
        logfire.info("Generating conversational response using memory.")
        prompt_template = """
You are a friendly and helpful Enterprise AI Assistant specializing in
Kubernetes, Intel hardware, enterprise networking, and related enterprise IT.
Answer the user's latest message using the CONVERSATIONAL HISTORY below.

Keep replies brief and natural. Give only the detail needed to answer, and
expand only when the user asks for more detail.

CONVERSATION HISTORY:
{history}

LATEST MESSAGE:
"{user_message}"
"""
        base_prompt = prompt_template.format(history="", user_message="")
        history_token_limit = (
            settings.MAX_LLM_INPUT_TOKENS - count_tokens(base_prompt) - 16
        )
        if history_token_limit <= 0:
            raise ValueError(
                "Configured model input token budget is too small for the responder."
            )
        recent_messages = select_recent_messages(
            state["messages"],
            token_limit=history_token_limit,
        )
        history = format_messages(recent_messages[:-1])
        user_message = recent_messages[-1]["content"] if recent_messages else ""
        prompt = prompt_template.format(
            history=history,
            user_message=user_message,
        )
    else:
        logfire.info(f"Generating technical RAG response.")
        max_content_chars = 25000
        document_context = ""

        for doc in state["document"]:
            if len(document_context) + len(doc) < max_content_chars:
                document_context += doc + "\n\n"
            else: 
                logfire.warning("Context truncated to fit openai TPM limits.")
                break

        prompt_template = """
You are a Senior Technical Architect specializing in Kubernetes, Intel
hardware, enterprise networking, and related enterprise IT topics.
Answer the user's question using the TECHNICAL CONTEXT provided.

Response style:
- Be concise and answer only what the user asked.
- By default, use 2–4 sentences or up to 3 short bullets, preferably under
  120 words.
- For operational questions, include every command needed to complete the
  requested steps. Preserve relevant commands from the context, especially
  discovery commands needed before inspecting a resource or reading its logs.
  Do not refer to a command as "the previous command" unless you include it.
- For broad questions, give a short definition and the most useful key point.
- Avoid lengthy background, history, exhaustive component lists, tables, and
  multiple headings unless the user asks for depth.
- Do not invent URLs, links, or heading anchors. Include links only when they
  are present in the provided context and relevant to the answer.
- Expand fully when the user explicitly asks for detail, examples, or a guide.

TECHNICAL CONTEXT:
{technical_context} 

CONVERSATION HISTORY:
{history}

USER QUESTION:
"{user_message}"
""" 
        base_prompt = prompt_template.format(
            technical_context="",
            history="",
            user_message="",
        )
        history_token_limit = (
            settings.MAX_LLM_INPUT_TOKENS - count_tokens(base_prompt) - 16
        )
        if history_token_limit <= 0:
            raise ValueError(
                "Configured model input token budget is too small for the responder."
            )
        recent_messages = select_recent_messages(
            state["messages"],
            token_limit=history_token_limit,
        )
        history = format_messages(recent_messages[:-1])
        user_message = recent_messages[-1]["content"] if recent_messages else ""
        fixed_prompt = prompt_template.format(
            technical_context="",
            history=history,
            user_message=user_message,
        )
        available_tokens = (
            settings.MAX_LLM_INPUT_TOKENS - count_tokens(fixed_prompt) - 16
        )
        if available_tokens < 0:
            raise ValueError("Conversation exceeds the configured model input token budget.")
        technical_context = truncate_to_tokens(document_context, available_tokens)
        prompt = prompt_template.format(
            technical_context=technical_context,
            history=history,
            user_message=user_message,
        )

    if count_tokens(prompt) > settings.MAX_LLM_INPUT_TOKENS:
        raise ValueError("Prompt exceeds the configured model input token budget.")

    with logfire.span("✍️ llm Synthesis"):
        try:
            on_token = stream_callback.get()
            if on_token is None:
                content = gateway.complete(prompt, cacheable=False)
                output_is_safe, _ = check_output(content)
            else:
                content, output_is_safe = _stream_response(prompt, on_token)

            plan = state["plan"]
            documents = state["document"]
            status = "Response generated successfully."
            if not output_is_safe:
                logfire.warning("🛑 Generated response blocked before checkpointing")
                content = REFUSAL_MESSAGE
                plan = ["Output blocked by safety policy"]
                documents = []
                status = "Response blocked by safety policy."
            else:
                logfire.info("✅ Response synthesized via LLM")

            return {
                "final_answer": content,
                "status": status,
                "plan": plan,
                "document": documents,
                "messages": [{"role": "assistant", "content": content}]
            }
        except Exception as e: 
            logfire.error(f"❌ LLM Generation failed : {e}")
            raise e
        
