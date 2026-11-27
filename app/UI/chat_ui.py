
from html import escape
import os
from pathlib import Path
import sys
import time
import uuid
from contextlib import nullcontext
from typing import Any

# ============================================================
# PROJECT ROOT / PYTHON IMPORT PATH
# ============================================================

# chat_ui.py, UI, app, RAG Project
PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================
# IMPORTS
# ============================================================

import streamlit as st
import logfire
import requests
from dotenv import load_dotenv

load_dotenv(PROJECT_ROOT / ".env")

st.set_page_config(
    page_title="Enterprise Agentic RAG",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

from app.UI.static_responses import get_static_response


# ============================================================
# LOGFIRE CONFIGURATION
# ============================================================

try:
    secret_token = st.secrets.get("LOGFIRE_TOKEN")
except Exception:
    secret_token = None

token = secret_token or os.getenv("LOGFIRE_TOKEN")


@st.cache_resource
def initialize_logfire(
    logfire_token: str | None,
) -> tuple[bool, str]:

    try:
        logfire.configure(token=logfire_token)

        status = (
            "Connected & Tracing"
            if logfire_token
            else "Local tracing only (no token)"
        )

        try:
            logfire.instrument_requests()

        except Exception as error:
            status += (
                f"; HTTP instrumentation unavailable "
                f"({type(error).__name__})"
            )

        return True, status

    except Exception as error:
        return (
            False,
            f"Standby (Logfire init failed: {type(error).__name__})",
        )


LOGFIRE_CONFIGURED, LOGFIRE_STATUS = initialize_logfire(token)


def trace_span(name: str, **attributes: Any):
    if LOGFIRE_CONFIGURED:
        return logfire.span(name, **attributes)

    return nullcontext()


def log_info(message: str, **attributes: Any) -> None:
    if LOGFIRE_CONFIGURED:
        logfire.info(message, **attributes)


def log_warning(message: str, **attributes: Any) -> None:
    if LOGFIRE_CONFIGURED:
        logfire.warning(message, **attributes)


def log_error(message: str, **attributes: Any) -> None:
    if LOGFIRE_CONFIGURED:
        logfire.error(message, **attributes)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>
        :root {
            --bg: #08090d;
            --panel: #151a24;
            --panel-2: #171821;
            --border: #354052;
            --border-soft: #26313e;
            --text: #f1f1f1;
            --text-strong: #f8fafc;
            --text-muted: #9aa6b8;
            --accent: #2dd4bf;
            --accent-soft: #5eead4;
            --accent-btn: #0f766e;
            --accent-btn-hover: #0d9488;
            --shadow-accent: #073b3b;
        }

        .stApp {
            background-color: var(--bg);
            color: var(--text);
        }

        [data-testid="stAppViewContainer"],
        [data-testid="stMain"] {
            background: var(--bg);
        }

        .block-container {
            max-width: 720px;
            padding: 1rem 1rem 6rem;
        }

        header[data-testid="stHeader"] {
            background: transparent;
        }

        /* ---------- Bottom bar that holds the chat input ---------- */

        [data-testid="stBottom"],
        [data-testid="stBottom"] > div,
        [data-testid="stBottomBlockContainer"] {
            background: var(--bg) !important;
        }

        [data-testid="stBottom"] {
            border-top: 1px solid rgba(148, 163, 184, 0.12);
        }

        [data-testid="stSidebar"] {
            background: #10131b;
            border-right: 1px solid rgba(148, 163, 184, 0.14);
        }

        /* ---------- Brand and welcome card ---------- */

        .brand {
            display: flex;
            align-items: center;
            gap: 1rem;
            margin: 0.5rem 0 1.5rem;
        }

        .brand-mark {
            display: grid;
            width: 3rem;
            height: 3rem;
            place-items: center;
            border: 1px solid rgba(45, 212, 191, 0.32);
            border-radius: 14px;
            background: linear-gradient(145deg, #123b3b, #17212b);
            font-size: 1.45rem;
        }

        .brand h1 {
            margin: 0;
            padding: 0;
            color: var(--text-strong);
            font-size: 1.15rem;
            font-weight: 650;
            letter-spacing: -0.02em;
        }

        .brand p {
            margin: 0.25rem 0 0;
            color: #94a3b8;
            font-size: 0.86rem;
        }

        .welcome {
            max-width: 640px;
            margin: 10vh auto 2rem;
            padding: clamp(1.5rem, 5vw, 2.5rem);
            border: 1px solid rgba(148, 163, 184, 0.17);
            border-radius: 24px;
            background:
                radial-gradient(ellipse at 85% 0%, rgba(13, 148, 136, 0.15), transparent 45%),
                #10131b;
            box-shadow: 0 24px 80px rgba(0, 0, 0, 0.22);
            text-align: center;
        }

        .welcome-kicker {
            color: var(--accent-soft);
            font-size: 0.75rem;
            font-weight: 700;
            letter-spacing: 0.14em;
            text-transform: uppercase;
        }

        .welcome h2 {
            margin: 0.8rem 0 0.65rem;
            padding: 0;
            color: var(--text-strong);
            font-size: clamp(1.8rem, 4vw, 2.6rem);
            letter-spacing: -0.04em;
        }

        .welcome p {
            max-width: 560px;
            margin: 0 auto;
            color: #aab4c3;
            font-size: 1rem;
            line-height: 1.7;
        }

        /* ---------- Chat messages ---------- */

        div[data-testid="stChatMessage"] {
            padding: 0.55rem 0.7rem;
            margin-bottom: 0.9rem;
            border-radius: 9px;
        }

        div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]),
        div[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
            background-color: var(--panel-2) !important;
            border: 1px solid var(--border-soft);
            box-shadow: 4px 4px 0 var(--shadow-accent);
        }

        div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]),
        div[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) {
            background-color: transparent !important;
            border: none;
        }

        div[data-testid="stChatMessage"] p,
        div[data-testid="stChatMessage"] li,
        div[data-testid="stChatMessage"] span {
            color: #eeeeee;
        }

        div[data-testid="stChatMessage"] p {
            font-size: 15px;
            line-height: 1.65;
        }

        /* ---------- Source chunks expander ---------- */

        div[data-testid="stExpander"] {
            background-color: #0c0d12;
            border: 1px solid var(--border-soft);
            border-radius: 9px;
            box-shadow: 3px 3px 0px var(--shadow-accent);
        }

        div[data-testid="stExpander"] summary {
            background-color: var(--panel-2);
            color: var(--text);
            font-size: 13px;
        }

        .source-heading {
            color: #b5b5c2;
            font-size: 13px;
            margin-bottom: 15px;
        }

        .source-content {
            color: #eeeeee;
            font-size: 14px;
            line-height: 1.7;
            white-space: pre-wrap;
            overflow-wrap: anywhere;
        }

        /* ---------- Chat input ---------- */

        [data-testid="stChatInput"],
        [data-testid="stChatInput"] > div,
        [data-testid="stChatInput"] [data-baseweb="textarea"],
        [data-testid="stChatInput"] [data-baseweb="base-input"] {
            background: var(--panel) !important;
            border-color: var(--border) !important;
        }

        [data-testid="stChatInput"] {
            max-width: 700px;
            margin: 0 auto 0.5rem;
            border: 1px solid var(--border) !important;
            border-radius: 16px !important;
            box-shadow: 0 8px 30px rgba(0, 0, 0, 0.28);
        }

        [data-testid="stChatInput"] textarea {
            color: var(--text-strong) !important;
            -webkit-text-fill-color: var(--text-strong) !important;
            caret-color: var(--accent-soft) !important;
            background: transparent !important;
            outline: none !important;
            box-shadow: none !important;
        }

        [data-testid="stChatInput"] textarea::placeholder {
            color: var(--text-muted) !important;
            -webkit-text-fill-color: var(--text-muted) !important;
            opacity: 1 !important;
        }

        [data-testid="stChatInput"]:focus-within {
            border-color: var(--accent) !important;
            box-shadow: 0 0 0 3px rgba(45, 212, 191, 0.13);
        }

        [data-testid="stChatInput"] button {
            border: 0 !important;
            border-radius: 10px !important;
            background: var(--accent-btn) !important;
            color: white !important;
        }

        [data-testid="stChatInput"] button:hover {
            background: var(--accent-btn-hover) !important;
        }

        /* ---------- Suggestion buttons ---------- */

        [data-testid="stButton"] > button {
            min-height: 3rem;
            border: 1px solid #303b4b;
            border-radius: 12px;
            background: #141923;
            color: #dce5ef;
            text-align: left;
            transition: border-color 120ms ease, background 120ms ease;
        }

        [data-testid="stButton"] > button:hover {
            border-color: var(--accent);
            background: #19242b;
            color: var(--text-strong);
        }

        /* ---------- Scrollbar ---------- */

        ::-webkit-scrollbar {
            width: 6px;
        }

        ::-webkit-scrollbar-thumb {
            background: #30313c;
            border-radius: 10px;
        }

        /* ---------- Mobile ---------- */

        @media (max-width: 640px) {
            .block-container {
                padding: 1rem 1rem 6rem;
            }

            .brand {
                margin-bottom: 1rem;
            }

            .welcome {
                margin-top: 3vh;
                padding: 1.5rem 1rem;
                border-radius: 18px;
            }

            [data-testid="stChatInput"] {
                margin: 0 0.25rem 0.4rem;
            }
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# BACKEND API
# ============================================================

BACKEND_URL = os.getenv(
    "BACKEND_URL",
    "http://127.0.0.1:8000",
).rstrip("/")


def get_backend_response(
    question: str,
    session_id: str,
) -> dict[str, Any]:
    """Query the FastAPI backend and validate its JSON response."""

    response = requests.post(
        f"{BACKEND_URL}/query",
        json={
            "q": question,
            "thread_id": session_id,
        },
        timeout=60,
    )

    response.raise_for_status()

    try:
        data = response.json()

    except ValueError as error:
        raise ValueError(
            "The backend returned invalid JSON."
        ) from error

    if not isinstance(data, dict):
        raise ValueError(
            "The backend response must be a JSON object."
        )

    return data


# ============================================================
# DISPLAY SOURCE CHUNKS
# ============================================================

def display_sources(sources: list) -> None:
    """Display the retrieved chunks returned by the backend."""

    if not sources:
        return

    with st.expander(
        f"📄 Retrieved context ({len(sources)} chunks)",
        expanded=False,
    ):

        for index, source in enumerate(sources, start=1):

            if isinstance(source, dict):
                chunk_id = source.get("chunk_id", index)
                page = source.get("page")
                content = source.get("content", "")

            else:
                chunk_id = index
                page = None
                content = str(source)

                if content.startswith("CONTENT: "):
                    content = content[len("CONTENT: "):]

            heading = f"Chunk {chunk_id}"

            if page is not None:
                heading += f" | Page {page}"

            st.markdown(
                f"**{escape(str(heading))}**"
            )

            st.markdown(
                f'<div class="source-content">{escape(str(content))}</div>',
                unsafe_allow_html=True,
            )


def build_process_steps(
    question: str,
    plan: list[Any],
    sources: list[Any],
    status: Any,
) -> list[str]:
    """Build a user-facing trace from the stages and results returned by RAG."""
    plan_steps = [
        str(step).strip()
        for step in plan
        if str(step).strip()
    ]
    normalized_status = str(status or "").casefold()

    process_steps = [
        "Question received",
        "Question sent to the assistant",
    ]

    if normalized_status in {"blocked", "error"}:
        process_steps.append("Processing did not complete")
        return process_steps

    is_conversational = any(
        "conversational/memory" in step.casefold()
        for step in plan_steps
    )

    if is_conversational:
        process_steps.extend(
            [
                "Conversation intent identified",
                "Document retrieval skipped",
                "Conversation history selected",
            ]
        )
    else:
        search_query = next(
            (
                step.partition(":")[2].strip()
                for step in plan_steps
                if step.casefold().startswith("search term:")
            ),
            question,
        )
        process_steps.extend(
            [
                "Technical question identified",
                f"Search query prepared: {search_query}",
                "Retriever searched the knowledge base",
                "Retrieved results reranked for relevance",
                f"Context selected ({len(sources)} chunks)",
            ]
        )

    process_steps.append("Answer generated")
    return process_steps


def display_agent_steps(
    steps: list[Any],
    animate: bool = False,
) -> None:
    """Display the RAG stages, optionally animating them before the answer."""

    if not steps:
        return

    step_icons = {
        "question received": "📩",
        "question sent to the assistant": "🤖",
        "conversation intent identified": "💬",
        "document retrieval skipped": "⏭️",
        "conversation history selected": "🧠",
        "technical question identified": "🔍",
        "search query prepared": "🔎",
        "retriever searched the knowledge base": "📚",
        "retrieved results reranked for relevance": "🎯",
        "context selected": "🗂️",
        "answer generated": "✨",
        "built-in conversational response selected": "💬",
        "processing did not complete": "⚠️",
    }

    with st.expander(
        "🔎 Answer process",
        expanded=animate,
    ):

        for step in steps:
            label = str(step).strip()
            normalized_label = label.casefold()
            if (
                not label
                or "guardrail" in normalized_label
                or "safety" in normalized_label
                or "blocked by policy" in normalized_label
            ):
                continue

            icon = next(
                (
                    value
                    for key, value in step_icons.items()
                    if normalized_label.startswith(key)
                ),
                "⚙️",
            )

            with st.status(
                f"{icon} {label}",
                state="running" if animate else "complete",
                expanded=False,
                type="step",
            ) as step_status:
                if animate:
                    time.sleep(0.35)
                    step_status.update(
                        state="complete",
                        expanded=False,
                    )


# ============================================================
# SESSION STATE
# ============================================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "session_id" not in st.session_state:

    st.session_state.session_id = (
        st.session_state.get("thread_id")
        or str(uuid.uuid4())
    )

    log_info(
        "New chat session created",
        session_id=st.session_state.session_id,
    )


AI_AVATAR = "🤖"
USER_AVATAR = "👤"


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.title("🧠 Agent OS")
    st.markdown("---")

    if LOGFIRE_STATUS.startswith("Connected"):
        st.success(f"Logfire: {LOGFIRE_STATUS}")

    else:
        st.warning(f"Logfire: {LOGFIRE_STATUS}")

    st.info(
        f"Memory ID: {st.session_state.session_id[:8]}"
    )

    st.caption(
        f"Backend: {BACKEND_URL}"
    )

    if st.button(
        "🗑️ Clear History & Start New Session",
        type="primary",
        use_container_width=True,
    ):

        log_warning(
            "Chat history cleared; starting a new backend thread",
            previous_session_id=st.session_state.session_id,
        )

        st.session_state.messages = []
        st.session_state.session_id = str(uuid.uuid4())

        log_info(
            "New chat session created",
            session_id=st.session_state.session_id,
        )

        st.rerun()


# ============================================================
# MAIN HEADER
# ============================================================

st.title("🤖 Enterprise Agentic Assistant")


def set_suggested_question(question: str) -> None:
    st.session_state["pending_question"] = question


# ============================================================
# CHAT INPUT
# ============================================================

question = st.chat_input(
    "Ask about Kubernetes or your documents...",
    key="chat_question",
)

if question is None:
    question = st.session_state.pop(
        "pending_question",
        None,
    )


# ============================================================
# WELCOME SCREEN
# ============================================================

if not st.session_state.messages and question is None:

    st.markdown(
        """
        <section class="welcome">
            <div class="welcome-kicker">Your document-aware assistant</div>
            <h2>What would you like to know?</h2>
            <p>
                Ask about your documents or get help with Kubernetes,
                Intel hardware, and enterprise networking. Answers can
                include the source chunks used.
            </p>
        </section>
        """,
        unsafe_allow_html=True,
    )

    suggestions = st.columns(2)

    with suggestions[0]:

        st.button(
            "How do I check the status of a Kubernetes Job?",
            key="suggest_job_status",
            use_container_width=True,
            on_click=set_suggested_question,
            args=(
                "How do I check the status of a Kubernetes Job?",
            ),
        )

    with suggestions[1]:

        st.button(
            "Find relevant information in my documents",
            key="suggest_document_search",
            use_container_width=True,
            on_click=set_suggested_question,
            args=(
                "Find relevant information in my documents.",
            ),
        )


# ============================================================
# DISPLAY CHAT HISTORY
# ============================================================

for message in st.session_state.messages:

    role = message["role"]

    if role == "user":

        with st.chat_message(
            "user",
            avatar=USER_AVATAR,
        ):
            st.markdown(message["content"])

    elif role == "error":

        with st.chat_message(
            "assistant",
            avatar=AI_AVATAR,
        ):
            st.error(message["content"])

    else:

        with st.chat_message(
            "assistant",
            avatar=AI_AVATAR,
        ):

            display_agent_steps(
                message.get("thought_process", [])
            )

            st.markdown(message["content"])

            display_sources(
                message.get("sources", [])
            )


# ============================================================
# HANDLE NEW QUESTION
# ============================================================

if question:

    st.session_state.messages.append(
        {
            "role": "user",
            "content": question,
        }
    )

    with st.chat_message(
        "user",
        avatar=USER_AVATAR,
    ):
        st.markdown(question)

    with trace_span(
        "User chat interaction",
        session_id=st.session_state.session_id,
        query_length=len(question),
    ):

        # ----------------------------------------------------
        # CHECK STATIC RESPONSES FIRST
        # ----------------------------------------------------

        static_response = get_static_response(question)

        if static_response is not None:

            with st.chat_message(
                "assistant",
                avatar=AI_AVATAR,
            ):
                process_steps = [
                    "Question received",
                    "Built-in conversational response selected",
                ]
                display_agent_steps(process_steps, animate=True)
                st.markdown(static_response)

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": static_response,
                    "sources": [],
                    "thought_process": process_steps,
                }
            )

            log_info(
                "Static conversational response served"
            )

        # ----------------------------------------------------
        # CALL FASTAPI BACKEND
        # ----------------------------------------------------

        else:

            backend_error = None
            backend_start_command = None

            data: dict[str, Any] | None = None

            with st.chat_message(
                "assistant",
                avatar=AI_AVATAR,
            ):

                with st.status(
                    "🔍 Agent is thinking...",
                    expanded=True,
                ) as status:

                    try:

                        with trace_span(
                            "Calling RAG backend",
                            session_id=st.session_state.session_id,
                            backend_url=BACKEND_URL,
                        ):

                            data = get_backend_response(
                                question,
                                st.session_state.session_id,
                            )

                        # ------------------------------------
                        # AGENT STEPS
                        # ------------------------------------

                        plan = data.get(
                            "thought_process"
                        ) or []

                        if not isinstance(plan, list):
                            plan = [plan]

                        # ------------------------------------
                        # BACKEND STATUS
                        # ------------------------------------

                        backend_status = data.get("status")

                        if backend_status == "blocked":

                            status.update(
                                label="Request could not be completed",
                                state="error",
                                expanded=False,
                            )

                        elif backend_status == "error":

                            status.update(
                                label="❌ Backend could not answer",
                                state="error",
                                expanded=False,
                            )

                        else:

                            status.update(
                                label="✅ Answer synthesized",
                                state="complete",
                                expanded=False,
                            )

                    # ----------------------------------------
                    # INVALID JSON / RESPONSE
                    # ----------------------------------------

                    except ValueError as error:

                        backend_error = str(error)

                        status.update(
                            label="❌ Invalid backend response",
                            state="error",
                            expanded=False,
                        )

                        log_error(
                            "RAG backend returned invalid JSON",
                            error_type=type(error).__name__,
                        )

                    # ----------------------------------------
                    # HTTP ERRORS (400, 401, 404, 500, ETC.)
                    # ----------------------------------------

                    except requests.exceptions.HTTPError as error:

                        status_code = (
                            error.response.status_code
                            if error.response is not None
                            else "unknown"
                        )

                        backend_error = (
                            f"The RAG backend returned HTTP "
                            f"{status_code}."
                        )

                        status.update(
                            label="❌ Backend request failed",
                            state="error",
                            expanded=False,
                        )

                        log_error(
                            "RAG backend returned an HTTP error",
                            status_code=status_code,
                            error=str(error),
                        )

                    # ----------------------------------------
                    # CONNECTION ERROR
                    # ----------------------------------------

                    except requests.exceptions.ConnectionError as error:

                        backend_error = (
                            f"Cannot establish a connection to "
                            f"the FastAPI backend at {BACKEND_URL}. "
                            f"Check whether Uvicorn is running."
                        )

                        backend_start_command = (
                            "uv run uvicorn app.main:app "
                            "--reload --host 127.0.0.1 "
                            "--port 8000"
                        )

                        status.update(
                            label="❌ Backend connection failed",
                            state="error",
                            expanded=False,
                        )

                        log_error(
                            "Cannot connect to FastAPI",
                            error=str(error),
                            backend_url=BACKEND_URL,
                        )

                    # ----------------------------------------
                    # TIMEOUT ERROR
                    # ----------------------------------------

                    except requests.exceptions.Timeout as error:

                        backend_error = (
                            f"The FastAPI backend at {BACKEND_URL} "
                            f"did not respond within 60 seconds."
                        )

                        status.update(
                            label="⏳ Backend request timed out",
                            state="error",
                            expanded=False,
                        )

                        log_error(
                            "FastAPI request timed out",
                            error=str(error),
                            backend_url=BACKEND_URL,
                        )

                    # ----------------------------------------
                    # OTHER REQUEST ERRORS
                    # ----------------------------------------

                    except requests.exceptions.RequestException as error:

                        backend_error = (
                            f"Backend request failed: "
                            f"{type(error).__name__}: {error}"
                        )

                        status.update(
                            label="❌ Backend request failed",
                            state="error",
                            expanded=False,
                        )

                        log_error(
                            "FastAPI request failed",
                            error=str(error),
                            backend_url=BACKEND_URL,
                        )

                # ------------------------------------------------
                # DISPLAY BACKEND ERROR
                # ------------------------------------------------

                if backend_error is not None:

                    st.error(backend_error)

                    if backend_start_command is not None:

                        st.markdown(
                            "**Start the FastAPI backend using:**"
                        )

                        st.code(
                            backend_start_command,
                            language="powershell",
                        )

                    st.session_state.messages.append(
                        {
                            "role": "error",
                            "content": backend_error,
                        }
                    )

                # ------------------------------------------------
                # DISPLAY SUCCESSFUL RESPONSE
                # ------------------------------------------------

                elif data is not None:

                    raw_answer = data.get("answer")

                    answer = (
                        raw_answer
                        if isinstance(raw_answer, str) and raw_answer
                        else "No response."
                    )

                    sources = data.get("sources") or []

                    if not isinstance(sources, list):
                        sources = [sources]

                    process_steps = build_process_steps(
                        question,
                        plan,
                        sources,
                        data.get("status"),
                    )

                    # --------------------------------------------
                    # STREAM ANSWER
                    # --------------------------------------------

                    def answer_chunks(text: str):

                        for offset in range(0, len(text), 24):

                            yield text[offset:offset + 24]

                            time.sleep(0.005)

                    display_agent_steps(process_steps, animate=True)

                    st.write_stream(
                        answer_chunks(answer)
                    )

                    # --------------------------------------------
                    # DISPLAY SOURCES
                    # --------------------------------------------

                    display_sources(sources)

                    # --------------------------------------------
                    # SAVE CONVERSATION
                    # --------------------------------------------

                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": answer,
                            "sources": sources,
                            "thought_process": process_steps,
                        }
                    )

                    log_info(
                        "Chat cycle completed successfully"
                    )
