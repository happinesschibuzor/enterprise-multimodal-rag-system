
import re

import pytest

from app.evaluation.evals import TEST_CASE, _target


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
        assert required_command in actual_answer, (
            f"\nQuestion: {question}"
            f"\nMissing expected command: {required_command}"
            f"\nActual: {result['answer']}"
        )
