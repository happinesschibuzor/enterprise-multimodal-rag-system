from app.agents.state import AgentState
from app.agents.context import count_tokens, format_messages, select_recent_messages
from app.gateway.client import gateway
from app.config import settings
import logfire


def planner_node(state: AgentState) -> AgentState:
    """
    The planner determines if a search is needed based on the ENTIRE conversation"""
    # Get the conversation history (excluding the latest message)
    prompt_template = """
You are an intelligent Assistant Planner
Analyze the conversation history and the latest user message to determine if a search is needed.

CONVERSATION HISTORY:
{history}
LATEST MESSAGE:
"{user_message}"

Task:
1. If the latest message is a greeting (hi, hello) or a question that can be answered using ONLY the conversation history above (e.g., "what is my name"), respond with 'CONVERSATIONAL'.
2. If it is a technical question about Kubernetes, Intel, or Networking that requires fresh documentation, output a refined search query.

Output ONLY 'CONVERSATIONAL' or the search query. 
"""

    base_prompt = prompt_template.format(history="", user_message="")
    history_token_limit = (
        settings.MAX_LLM_INPUT_TOKENS - count_tokens(base_prompt) - 16
    )
    if history_token_limit <= 0:
        raise ValueError("Configured model input token budget is too small for the planner.")

    recent_messages = select_recent_messages(
        state["messages"],
        token_limit=history_token_limit,
    )
    history = format_messages(recent_messages[:-1])
    user_message = recent_messages[-1]["content"] if recent_messages else ""
    prompt = prompt_template.format(history=history, user_message=user_message)

    if count_tokens(prompt) > settings.MAX_LLM_INPUT_TOKENS:
        raise ValueError("Planner prompt exceeds the configured model input token budget.")

    with logfire.span("🧠 Planner Decision"):
        decision = gateway.complete(prompt, cacheable=False).strip()
        logfire.info(f"Intent identified: {decision}")


    if decision == "CONVERSATIONAL":
        return {
            "current_query": "CONVERSATIONAL",
            "status": "Handling converasationally (using memor)......",
            "plan": ["Intent: Conversational/Memory", "Retrieval: Skipped"]
        }

    return {
        "current_query": decision,
        "status": f"Technical research needed. Searching for: {decision}",
        "plan": ["Intent: Technical", f"Search Term: {decision}"]
    }



if __name__ == "__main__":

    test_state: AgentState = {
        "messages": [
            {"role": "user", "content": "What is Kubernetes?"},
        ],
        "current_query": "",
        "documents": [],
        "plan": ["Start"],
        "status": "Testing planner"
    }

    print("\n🚀 Testing Planner Node...\n")

    result = planner_node(test_state)

    print("========== PLANNER RESULT ==========")
    print("Current Query:", result["current_query"])
    print("Status:", result["status"])
    print("Plan:", result["plan"])
    print("====================================")