from app.guardrails.rails import _parse_safety_response


def test_parse_safety_response_accepts_markdown_fence():
    content = '```json\n{"violation": 0, "rationale": "safe"}\n```'

    assert _parse_safety_response(content) == {
        "violation": 0,
        "rationale": "safe",
    }


def test_parse_safety_response_extracts_trailing_object():
    content = 'Reasoning text\n{"violation": 1, "rationale": "blocked"}'

    assert _parse_safety_response(content)["violation"] == 1


def test_parse_safety_response_recovers_violation_from_truncated_json():
    content = '{"violation": 0, "rationale": "Unterminated'

    assert _parse_safety_response(content)["violation"] == 0


def test_parse_safety_response_fails_closed_for_invalid_output():
    result = _parse_safety_response("I cannot classify this request")

    assert result["violation"] == 1
