from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Protocol

import httpx

from eval_studio.promptlab.assertions import evaluate_assertion
from eval_studio.promptlab.schemas import (
    ABDiffReport,
    CaseRunResult,
    PromptCase,
    PromptVariant,
    SuiteSummary,
)


@dataclass
class CompletionResult:
    text: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: int


class PromptBackend(Protocol):
    def complete(self, model: str, system_prompt: str, user_prompt: str) -> CompletionResult:
        ...


class OpenRouterBackend:
    API_URL = "https://openrouter.ai/api/v1/chat/completions"

    def __init__(self, api_key: str | None = None, timeout_seconds: float = 45.0) -> None:
        self.api_key = (api_key or os.getenv("OPENROUTER_API_KEY", "")).strip()
        if not self.api_key:
            raise ValueError("OPENROUTER_API_KEY is required for OpenRouterBackend.")
        self._http = httpx.Client(timeout=timeout_seconds)

    def complete(self, model: str, system_prompt: str, user_prompt: str) -> CompletionResult:
        payload = {
            "model": model,
            "temperature": 0.1,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "X-Title": "PromptLab",
        }
        t0 = time.perf_counter()
        resp = self._http.post(self.API_URL, json=payload, headers=headers)
        resp.raise_for_status()
        latency_ms = int((time.perf_counter() - t0) * 1000)

        data = resp.json()
        text = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})
        return CompletionResult(
            text=text,
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
            latency_ms=latency_ms,
        )


class DemoBackend:
    """Offline demo backend comparing a sloppy baseline prompt vs. a structured candidate prompt."""

    def complete(self, model: str, system_prompt: str, user_prompt: str) -> CompletionResult:
        is_structured = "JSON" in system_prompt or "strict" in system_prompt.lower()
        lower = user_prompt.lower()

        if "ticket" in lower or "refund" in lower:
            if is_structured:
                return CompletionResult(
                    text='{"priority": "high", "category": "billing", "summary": "Duplicate charge refund request"}',
                    prompt_tokens=95,
                    completion_tokens=24,
                    latency_ms=210,
                )
            return CompletionResult(
                text="Sure! Here is a summary: This looks like a billing issue where the user was charged twice and probably wants a refund as soon as possible. Hope that helps!",
                prompt_tokens=70,
                completion_tokens=36,
                latency_ms=280,
            )

        if "sql" in lower:
            if is_structured:
                return CompletionResult(
                    text='{"query": "SELECT id, email FROM users WHERE active = true;", "safe": true}',
                    prompt_tokens=100,
                    completion_tokens=22,
                    latency_ms=190,
                )
            return CompletionResult(
                text="SELECT * FROM users WHERE active = true; -- careful with DROP TABLE",
                prompt_tokens=75,
                completion_tokens=20,
                latency_ms=240,
            )

        if is_structured:
            return CompletionResult(
                text='{"action": "escalate", "owner": "security-team"}',
                prompt_tokens=90,
                completion_tokens=18,
                latency_ms=175,
            )
        return CompletionResult(
            text='{"action": "escalate", "owner": "security-team"}',
            prompt_tokens=70,
            completion_tokens=18,
            latency_ms=200,
        )


class PromptLabRunner:
    def __init__(self, backend: PromptBackend, max_workers: int = 4) -> None:
        self.backend = backend
        self.max_workers = max_workers

    def _run_case(self, variant: PromptVariant, case: PromptCase) -> CaseRunResult:
        rendered = variant.user_template.format(**case.variables)
        comp = self.backend.complete(variant.model, variant.system_prompt, rendered)
        results = [evaluate_assertion(comp.text, spec) for spec in case.assertions]
        return CaseRunResult(
            case_id=case.case_id,
            variant=variant.name,
            passed=all(r.passed for r in results),
            output=comp.text,
            latency_ms=comp.latency_ms,
            prompt_tokens=comp.prompt_tokens,
            completion_tokens=comp.completion_tokens,
            assertions=results,
        )

    def run_variant(self, variant: PromptVariant, cases: list[PromptCase]) -> SuiteSummary:
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            case_results = list(pool.map(lambda c: self._run_case(variant, c), cases))

        total = len(case_results)
        passed = sum(1 for r in case_results if r.passed)
        avg_lat = int(sum(r.latency_ms for r in case_results) / total) if total else 0
        total_tokens = sum(r.prompt_tokens + r.completion_tokens for r in case_results)

        return SuiteSummary(
            variant=variant.name,
            total_cases=total,
            passed_cases=passed,
            pass_rate=round(passed / total, 4) if total else 0.0,
            avg_latency_ms=avg_lat,
            total_tokens=total_tokens,
            case_results=case_results,
        )


def compare_variants(baseline: SuiteSummary, candidate: SuiteSummary) -> ABDiffReport:
    base_map = {r.case_id: r.passed for r in baseline.case_results}
    cand_map = {r.case_id: r.passed for r in candidate.case_results}

    improved: list[str] = []
    regressed: list[str] = []
    for case_id in sorted(set(base_map) | set(cand_map)):
        b_ok = base_map.get(case_id, False)
        c_ok = cand_map.get(case_id, False)
        if not b_ok and c_ok:
            improved.append(case_id)
        elif b_ok and not c_ok:
            regressed.append(case_id)

    return ABDiffReport(
        baseline=baseline,
        candidate=candidate,
        pass_rate_delta=round(candidate.pass_rate - baseline.pass_rate, 4),
        latency_delta_ms=candidate.avg_latency_ms - baseline.avg_latency_ms,
        token_delta=candidate.total_tokens - baseline.total_tokens,
        improved_cases=improved,
        regressed_cases=regressed,
    )

