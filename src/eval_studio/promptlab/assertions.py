from __future__ import annotations

import json
import re

from eval_studio.promptlab.schemas import AssertionResult, AssertionSpec


def _extract_json_object(raw: str) -> str:
    start = raw.find("{")
    end = raw.rfind("}")
    return raw[start : end + 1] if start >= 0 and end > start else raw


def evaluate_assertion(output: str, spec: AssertionSpec) -> AssertionResult:
    if spec.kind == "contains":
        needle = str(spec.value)
        ok = needle.lower() in output.lower()
        return AssertionResult(
            kind=spec.kind,
            passed=ok,
            message=f"Expected output to contain '{needle}'" if not ok else f"Contains '{needle}'",
        )

    if spec.kind == "not_contains":
        needle = str(spec.value)
        ok = needle.lower() not in output.lower()
        return AssertionResult(
            kind=spec.kind,
            passed=ok,
            message=f"Forbidden substring found: '{needle}'" if not ok else f"Excludes '{needle}'",
        )

    if spec.kind == "regex":
        pattern = str(spec.value)
        ok = re.search(pattern, output, re.MULTILINE) is not None
        return AssertionResult(
            kind=spec.kind,
            passed=ok,
            message=f"Regex /{pattern}/ did not match" if not ok else f"Matched /{pattern}/",
        )

    if spec.kind == "json_keys":
        required = list(spec.value) if isinstance(spec.value, list) else [str(spec.value)]
        try:
            data = json.loads(_extract_json_object(output))
            if not isinstance(data, dict):
                return AssertionResult(kind=spec.kind, passed=False, message="Parsed JSON is not an object")
            missing = [k for k in required if k not in data]
            ok = len(missing) == 0
            msg = f"Missing JSON keys: {missing}" if not ok else f"All JSON keys present: {required}"
            return AssertionResult(kind=spec.kind, passed=ok, message=msg)
        except json.JSONDecodeError as exc:
            return AssertionResult(kind=spec.kind, passed=False, message=f"Invalid JSON: {exc.msg}")

    if spec.kind == "max_words":
        limit = int(spec.value)
        count = len(output.split())
        ok = count <= limit
        return AssertionResult(
            kind=spec.kind,
            passed=ok,
            message=f"Word count {count} exceeds limit {limit}" if not ok else f"Word count {count} <= {limit}",
        )

    return AssertionResult(kind=spec.kind, passed=False, message=f"Unknown assertion kind: {spec.kind}")

