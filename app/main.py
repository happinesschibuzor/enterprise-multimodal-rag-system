
# =======================================================
# CRITICAL: Configure Logfire before importing app modules
# =======================================================

import logfire
import os
import uuid

from collections.abc import Callable
from contextlib import asynccontextmanager
from dotenv import load_dotenv

load_dotenv()

logfire.configure(
    token=os.getenv("LOGFIRE_TOKEN")
)


# =======================================================
# APPLICATION IMPORTS
# =======================================================

from fastapi import FastAPI, Response, Request
from pydantic import BaseModel
from typing import Optional

from app.agents.graph import close_memory, initialize_memory
from app.agents.streaming import stream_callback
from app.guardrails.rails import REFUSAL_MESSAGE, check_input


# =======================================================
# REQUEST MODEL
# =======================================================

class QueryRequest(BaseModel):
    q: str
    thread_id: Optional[str] = None


# =======================================================
# SHARED QUERY EXECUTION
# =======================================================

def execute_query(
    agent,
    q: str,
    thread_id: Optional[str] = None,
    on_token: Callable[[str], None] | None = None,
):

    thread_id = thread_id or str(uuid.uuid4())

    # Input Guardrails
    input_is_safe, _ = check_input(q)

    if not input_is_safe:
        logfire.warning("Request blocked by input safety policy")

        return {
            "question": "Blocked by safety policy",
            "thread_id": thread_id,
            "answer": REFUSAL_MESSAGE,
            "thought_process": ["Input blocked by safety policy"],
            "status": "blocked",
            "sources": []
        }

    # Initial LangGraph State
    initial_state = {
        "messages": [
            {"role": "user", "content": q}
        ],
        "current_query": q,
        "document": [],
        "plan": ["Start"],
        "status": "Initializing Graph......"
    }

    # Thread-based Memory Configuration
    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }

    # Execute LangGraph
    callback_token = stream_callback.set(on_token)
    try:
        final_output = agent.invoke(
            initial_state,
            config=config
        )
    finally:
        stream_callback.reset(callback_token)

    return {
        "question": q,
        "thread_id": thread_id,
        "answer": final_output.get("final_answer"),
        "thought_process": final_output.get("plan"),
        "status": final_output.get("status"),
        "sources": final_output.get("document", [])
    }


# =======================================================
# FASTAPI LIFESPAN: INITIALIZE AND CLOSE MEMORY
# =======================================================

@asynccontextmanager
async def lifespan(app: FastAPI):

    try:
        # Initialize the agent once when the API starts
        app.state.agent = initialize_memory()

        logfire.info("RAG Agent initialized successfully")

        yield

    finally:
        # Close memory when the API shuts down
        close_memory()

        logfire.info("RAG Agent memory closed")


# =======================================================
# FASTAPI APPLICATION
# =======================================================

app = FastAPI(
    title="Enterprise Agentic RAG API",
    lifespan=lifespan
)


# =======================================================
# HOME ROUTE
# =======================================================

@app.get("/")
def home():

    return {
        "message": "Enterprise Agentic RAG API is live"
    }


# =======================================================
# GRAPH VISUALIZATION ROUTE
# =======================================================

@app.get("/graph")
def get_graph(request: Request):

    try:
        agent = request.app.state.agent

        png_bytes = agent.get_graph().draw_mermaid_png()

        return Response(
            content=png_bytes,
            media_type="image/png"
        )

    except Exception:
        logfire.exception("Could not generate graph image")

        return {
            "error": "Could not generate graph image"
        }


# =======================================================
# QUERY ROUTE
# =======================================================

@app.post("/query")
def query(
    request: QueryRequest,
    response: Response,
    http_request: Request
):

    try:
        agent = http_request.app.state.agent

        result = execute_query(
            agent=agent,
            q=request.q,
            thread_id=request.thread_id
        )

        return result

    except Exception:
        logfire.exception("Backend execution failed")

        response.status_code = 500

        return {
            "question": request.q,
            "thread_id": request.thread_id,
            "answer": (
                "I apologise, but I encountered an internal error "
                "while processing your request. Please try again later."
            ),
            "thought_process": [
                "Error encountered during execution"
            ],
            "status": "error",
            "sources": []
        }


# =======================================================
# MANUAL TESTING
# =======================================================

if __name__ == "__main__":

    agent = None

    try:
        print("Starting RAG manual test...")

        # Initialize agent for standalone testing
        agent = initialize_memory()

        test_request = QueryRequest(
            q="How do you check the status of Kubernetes Jobs?",
            thread_id="test_user_001"
        )

        result = execute_query(
            agent=agent,
            q=test_request.q,
            thread_id=test_request.thread_id
        )

        print("\n========== RAG RESPONSE ==========")

        print("Question:", result["question"])
        print("Thread ID:", result["thread_id"])
        print("Answer:", result["answer"])
        print("Thought Process:", result["thought_process"])
        print("Status:", result["status"])
        print("Sources:", result["sources"])

        print("==================================\n")

    except Exception:
        logfire.exception("Manual RAG test failed")

    finally:
        # Close memory after standalone testing
        if agent is not None:
            close_memory()
            print("RAG memory closed.")
