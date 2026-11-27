
import uuid
import os

from dotenv import load_dotenv
import logfire


# Load environment variables first
load_dotenv(override=True)


# Retrieve the Logfire token
LOGFIRE_TOKEN = os.getenv("LOGFIRE_TOKEN")

if not LOGFIRE_TOKEN:
    raise RuntimeError(
        "LOGFIRE_TOKEN was not found. Check your .env file."
    )


# Configure Logfire before importing application modules
logfire.configure(token=LOGFIRE_TOKEN)


# Import third-party dependencies
from langsmith import Client
from openevals.llm import create_llm_as_judge
from openevals.prompts import (
    CORRECTNESS_PROMPT,
    RAG_GROUNDEDNESS_PROMPT,
)


# Import application modules
from app.agents.graph import initialize_memory
from app.config import settings
from app.gateway.client import gateway
from app.guardrails.rails import check_input


# app.config loads .env with override=True, so enforce this after app imports.
os.environ["LANGSMITH_TRACING"] = "false"
settings.LANGSMITH_TRACING = "false"


DATASET_NAME = "Kubernetes Job Monitoring"


TEST_CASE = [
    {
        "question": "How can I check whether a Kubernetes Job has completed?",
        "answer": (
            "Run `kubectl get jobs` and check COMPLETIONS, DURATION, and AGE. "
            "A value such as 1/1 indicates completion; 0/1 may mean the Job "
            "is still running or has failed."
        ),
    },
    {
        "question": "How do I inspect a Job's pod statuses and related events?",
        "answer": (
            "Run `kubectl describe job <job-name>` to inspect its labels, "
            "selector, completions, Pod statuses, and events."
        ),
    },
    {
        "question": "How can I find the Pod created by hello-job and read its logs?",
        "answer": (
            "Find its Pod with `kubectl get pods -l job-name=hello-job`, "
            "then run `kubectl logs <pod-name>`."
        ),
    },
    {
        "question": "How do I troubleshoot the failed-job example from the tutorial?",
        "answer": (
            "Inspect the Job with `kubectl describe job <job-name>`, check "
            "its status using `kubectl get job <job-name> -o wide`, list "
            "its Pods with `kubectl get pods -l job-name=<job-name>`, "
            "and read logs with `kubectl logs <pod-name>`."
        ),
    },
    {
        "question": "How can I watch output from a running Job as it is produced?",
        "answer": (
            "Run `kubectl logs -f <pod-name>` to stream the Pod's logs in "
            "real time; the tutorial's counter Job prints a new count every "
            "five seconds."
        ),
    },
]


def _llm():
    """
    Return the Groq evaluation judge from the shared ModelRouter.
    """

    with logfire.span("⚖️ Initializing evaluation judge"):

        judge = gateway.router.get_judge_llm()

        logfire.info(
            "✅ Evaluation judge initialized",
            model=judge.model_name,
        )

        return judge


def _ensure_dataset(client: Client):
    """
    Reuse the LangSmith dataset if it exists.
    Otherwise, create it and upload the reference answers.
    """

    with logfire.span("📚 Checking LangSmith dataset"):

        if client.has_dataset(dataset_name=DATASET_NAME):
            logfire.info(
                "Dataset already exists",
                dataset_name=DATASET_NAME,
            )

            return client.read_dataset(
                dataset_name=DATASET_NAME
            )

        logfire.info(
            "Creating LangSmith dataset",
            dataset_name=DATASET_NAME,
            test_case_count=len(TEST_CASE),
        )

        dataset = client.create_dataset(
            dataset_name=DATASET_NAME
        )

        client.create_examples(
            dataset_id=dataset.id,
            examples=[
                {
                    "inputs": {
                        "question": case["question"]
                    },
                    "outputs": {
                        "answer": case["answer"]
                    },
                }
                for case in TEST_CASE
            ],
        )

        logfire.info(
            "Dataset created successfully",
            dataset_name=DATASET_NAME,
            test_case_count=len(TEST_CASE),
        )

        return dataset


def _target(inputs: dict) -> dict:
    """
    Run one evaluation question through the actual LangGraph agent.
    """

    question = inputs["question"]

    input_is_safe, safety_reason = check_input(question)

    if not input_is_safe:
        logfire.error(
            "Evaluation question blocked by input safety policy",
            question=question,
            reason=safety_reason,
        )

        # Fail explicitly instead of evaluating a refusal as an answer.
        raise ValueError(
            f"Evaluation question was blocked by the input safety "
            f"policy. Reason: {safety_reason}"
        )

    agent = initialize_memory()

    thread_id = f"evaluation-{uuid.uuid4().hex}"

    initial_state = {
        "messages": [
            {
                "role": "user",
                "content": question,
            }
        ],
        "current_query": question,
        "document": [],
        "plan": ["Start"],
        "status": "Initializing Graph......",
    }

    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }

    final_output = agent.invoke(
        initial_state,
        config=config,
    )

    answer = final_output.get("final_answer") or ""

    documents = final_output.get("document") or []

    return {
        "answer": answer,
        "context": documents,
    }


def _create_correctness_evaluator():
    """
    Evaluate the generated answer against the reference answer.
    """

    correctness_judge = create_llm_as_judge(
        prompt=CORRECTNESS_PROMPT,
        judge=_llm(),
        feedback_key="correctness",
        continuous=False,
        use_reasoning=True,
    )

    def correctness_evaluator(
        inputs: dict,
        outputs: dict,
        reference_outputs: dict,
        **kwargs,
    ):
        return correctness_judge(
            inputs=inputs,
            outputs={
                "answer": outputs.get("answer", "")
            },
            reference_outputs=reference_outputs,
        )

    return correctness_evaluator


def _create_groundedness_evaluator():
    """
    Evaluate whether the generated answer is supported
    by the retrieved document chunks.
    """

    groundedness_judge = create_llm_as_judge(
        prompt=RAG_GROUNDEDNESS_PROMPT,
        judge=_llm(),
        feedback_key="groundedness",
        continuous=False,
        use_reasoning=True,
    )

    def groundedness_evaluator(
        outputs: dict,
        **kwargs,
    ):
        return groundedness_judge(
            outputs={
                "answer": outputs.get("answer", "")
            },
            context={
                "documents": outputs.get("context", [])
            },
        )

    return groundedness_evaluator


def run_evaluation():
    """
    Create or reuse the dataset and run correctness
    and groundedness evaluations.
    """

    with logfire.span("🧪 Running LangSmith evaluation"):

        client = Client()

        dataset = _ensure_dataset(client)

        correctness_evaluator = _create_correctness_evaluator()

        groundedness_evaluator = _create_groundedness_evaluator()

        logfire.info(
            "Starting evaluation",
            dataset_name=dataset.name,
            test_case_count=len(TEST_CASE),
        )

        results = client.evaluate(
            _target,
            data=dataset.name,
            evaluators=[
                correctness_evaluator,
                groundedness_evaluator,
            ],
            experiment_prefix="Kubernetes-RAG-Evaluation",
            description=(
                "Evaluating the correctness and groundedness "
                "of the Kubernetes RAG application."
            ),
            max_concurrency=1,
        )

        logfire.info(
            "Evaluation completed successfully",
            dataset_name=dataset.name,
        )

        return results


if __name__ == "__main__":

    print("🚀 evals.py execution started")

    try:
        print("🔄 Calling run_evaluation()...")

        results = run_evaluation()

        print("\n✅ Evaluation completed.")
        print(results)

    except Exception as exc:
        print(
            f"❌ Evaluation failed: {type(exc).__name__}: {exc}"
        )
        raise

    finally:
        print("🔒 Closing graph memory...")

        from app.agents.graph import close_memory

        close_memory()

        print("✅ Graph memory closed.")
