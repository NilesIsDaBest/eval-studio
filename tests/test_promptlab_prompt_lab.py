from __future__ import annotations

from eval_studio.promptlab.assertions import evaluate_assertion
from eval_studio.promptlab.runner import DemoBackend, PromptLabRunner, compare_variants
from eval_studio.promptlab.schemas import AssertionSpec, PromptCase, PromptVariant


def test_deterministic_assertions() -> None:
    assert evaluate_assertion("Hello world", AssertionSpec(kind="contains", value="world")).passed is True
    assert evaluate_assertion("Hello world", AssertionSpec(kind="not_contains", value="bad")).passed is True
    assert evaluate_assertion("Order #42", AssertionSpec(kind="regex", value=r"#\d+")).passed is True
    assert evaluate_assertion('{"a": 1, "b": 2}', AssertionSpec(kind="json_keys", value=["a", "b"])).passed is True
    assert evaluate_assertion("one two three", AssertionSpec(kind="max_words", value=3)).passed is True
    assert evaluate_assertion("one two three four", AssertionSpec(kind="max_words", value=3)).passed is False


def test_json_keys_extracts_fenced_object() -> None:
    out = 'Here is the JSON:\n```json\n{"status": "ok"}\n```'
    assert evaluate_assertion(out, AssertionSpec(kind="json_keys", value=["status"])).passed is True


def test_ab_diff_detects_improvements_and_no_regressions() -> None:
    baseline = PromptVariant(name="v1", system_prompt="Be helpful", user_template="{task}")
    candidate = PromptVariant(name="v2", system_prompt="Return strict JSON only.", user_template="{task}")
    cases = [
        PromptCase(
            case_id="ticket",
            variables={"task": "Handle refund ticket"},
            assertions=[AssertionSpec(kind="json_keys", value=["priority", "category", "summary"])],
        ),
        PromptCase(
            case_id="sql",
            variables={"task": "Write SQL query"},
            assertions=[
                AssertionSpec(kind="json_keys", value=["query", "safe"]),
                AssertionSpec(kind="not_contains", value="DROP TABLE"),
            ],
        ),
    ]
    runner = PromptLabRunner(backend=DemoBackend())
    b = runner.run_variant(baseline, cases)
    c = runner.run_variant(candidate, cases)
    diff = compare_variants(b, c)

    assert b.pass_rate == 0.0
    assert c.pass_rate == 1.0
    assert diff.improved_cases == ["sql", "ticket"]
    assert diff.regressed_cases == []

