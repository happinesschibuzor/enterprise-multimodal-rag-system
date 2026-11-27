from contextlib import ExitStack
from pathlib import Path
import threading
from typing import Any

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import StateGraph, END
from app.config import settings
from app.agents.state import AgentState
from app.agents.nodes.planner import planner_node
from app.agents.nodes.retriever import retrieve_node
from app.agents.nodes.responder import generate_node

# 1. Initialize the state graph
workflow = StateGraph(AgentState)

# 2. Define the nodes
workflow.add_node("Planner", planner_node)
workflow.add_node("Retriever", retrieve_node)
workflow.add_node("Responder", generate_node)



# 3. Define the Edges & Routing Logic
def routing_planner(state: AgentState):
    """
    Routes the workflow based on the planner's decision.
    """

    if state["current_query"] == "CONVERSATIONAL":
        return "responder"
    else:
        return "retriever"

workflow.set_entry_point("Planner")

# Conditonal Edge: Planner -> Retriever or Responder
workflow.add_conditional_edges(
    "Planner", 
    routing_planner,
    {
        "retriever": "Retriever",
        "responder": "Responder"
    })


workflow.add_edge("Retriever", "Responder")
workflow.add_edge("Responder", END)


rag_agent: Any = None
_checkpointer_lock = threading.Lock()
_checkpointer_stack: ExitStack | None = None


def initialize_memory() -> Any:
    """Open the persistent SQLite checkpointer and compile the graph."""
    global rag_agent, _checkpointer_stack
    if rag_agent is not None:
        return rag_agent
    with _checkpointer_lock:
        if rag_agent is None:
            db_path = Path(settings.SQLITE_DB_PATH)
            db_path.parent.mkdir(parents=True, exist_ok=True)
            stack = ExitStack()
            try:
                checkpointer = stack.enter_context(
                    SqliteSaver.from_conn_string(str(db_path))
                )
                rag_agent = workflow.compile(checkpointer=checkpointer)
            except Exception:
                stack.close()
                raise
            _checkpointer_stack = stack
    return rag_agent


def close_memory() -> None:
    """Close the SQLite checkpointer when the application shuts down."""
    global rag_agent, _checkpointer_stack
    with _checkpointer_lock:
        if _checkpointer_stack is not None:
            _checkpointer_stack.close()
            _checkpointer_stack = None
        rag_agent = None


def get_conversation_history(thread_id: str) -> list[dict[str, Any]]:
    """Load the complete persisted conversation for future memory retrieval."""
    agent = initialize_memory()
    snapshot = agent.get_state(
        {"configurable": {"thread_id": thread_id}}
    )
    return list(snapshot.values.get("messages", []))
