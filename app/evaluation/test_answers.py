
import re

import pytest

from app.evaluation.evals import TEST_CASE, _target


def _contains_required_command(required_command, answer):
    if required_command == "kubectl get jobs":
        return re.search(r"\bkubectl\s+get\s+jobs?\b", answer) is not None

    if required_command == "kubectl get job":
        gets_job = re.search(r"\bkubectl\s+get\s+jobs?\b", answer) is not None
        describes_job = "kubectl describe job" in answer
        return gets_job or describes_job

    if required_command == "kubectl describe job":
        describes_job = required_command in answer
        lists_job_pods = re.search(
            r"\bkubectl\s+get\s+pods\s+-l\s+job-name\s*=",
            answer,
        ) is not None
        describes_pod = re.search(
            r"\bkubectl\s+describe\s+(?:pod\b|\$\w+\b)",
            answer,
        ) is not None
        describes_selected_job_pods = (
            lists_job_pods and describes_pod
        )
        return describes_job or describes_selected_job_pods

    return required_command in answer


@pytest.mark.parametrize("test_case", TEST_CASE)
def test_rag_answer_includes_expected_commands(test_case):
    question = test_case["question"]
    expected_answer = test_case["answer"]

    result = _target({"question": question})
    actual_answer = result["answer"].lower()
    expected_commands = re.findall(r"`([^`]+)`", expected_answer)

    assert actual_answer.strip(), f"\nQuestion: {question}\nAnswer was empty"

    for command in expected_commands:
        required_command = command.split("<", 1)[0].strip().lower()
        assert _contains_required_command(required_command, actual_answer), (
            f"\nQuestion: {question}"
            f"\nMissing expected command: {required_command}"
            f"\nActual: {result['answer']}"
        )


def test_job_describe_alternative_requires_selecting_job_pods():
    answer = (
        "kubectl get pods -l job-name=<job-name>\n"
        "kubectl describe pod $pod"
    )

    assert _contains_required_command("kubectl describe job", answer)
    assert not _contains_required_command(
        "kubectl describe job",
        "kubectl describe pod $pod",
    )


def test_job_describe_satisfies_job_status_check():
    assert _contains_required_command(
        "kubectl get job",
        "kubectl describe job failed-job",
    )
    assert not _contains_required_command(
        "kubectl get job",
        "kubectl get pods -l job-name=failed-job",
    )
