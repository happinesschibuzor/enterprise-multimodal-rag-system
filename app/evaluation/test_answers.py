
import re

import pytest

from app.evaluation.evals import TEST_CASE, _target


def _contains_required_command(required_command, answer):
    if required_command == "kubectl get jobs":
        return re.search(r"\bkubectl\s+get\s+jobs?\b", answer) is not None

    if required_command == "kubectl describe job":
        describes_job = required_command in answer
        describes_each_pod = (
            "for p in $(kubectl get pods" in answer
            and "kubectl describe $p" in answer
        )
        return describes_job or describes_each_pod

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


def test_job_describe_alternative_requires_pod_iteration():
    answer = (
        "for p in $(kubectl get pods -l job-name=<job-name> -o name); "
        "do kubectl describe $p; done"
    )

    assert _contains_required_command("kubectl describe job", answer)
    assert not _contains_required_command(
        "kubectl describe job",
        "kubectl describe $p",
    )
