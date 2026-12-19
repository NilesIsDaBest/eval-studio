from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field

AssertionKind = Literal[
    "contains",
    "not_contains",
    "regex",
    "json_keys",
    "max_words",
]


class AssertionSpec(BaseModel):
    kind: AssertionKind
    value: str | list[str] | int
    description: str = ""


class PromptCase(BaseModel):
    case_id: str
    variables: dict[str, str] = Field(default_factory=dict)
    assertions: list[AssertionSpec] = Field(default_factory=list)


class PromptVariant(BaseModel):
    name: str
    system_prompt: str
    user_template: str
    model: str = "openrouter/free"


class AssertionResult(BaseModel):
    kind: AssertionKind
    passed: bool
    message: str


class CaseRunResult(BaseModel):
    case_id: str
    variant: str
    passed: bool
    output: str
    latency_ms: int
    prompt_tokens: int = 0
    completion_tokens: int = 0
    assertions: list[AssertionResult] = Field(default_factory=list)


class SuiteSummary(BaseModel):
    variant: str
    total_cases: int
    passed_cases: int
    pass_rate: float
    avg_latency_ms: int
    total_tokens: int
    case_results: list[CaseRunResult] = Field(default_factory=list)


class ABDiffReport(BaseModel):
    baseline: SuiteSummary
    candidate: SuiteSummary
    pass_rate_delta: float
    latency_delta_ms: int
    token_delta: int
    improved_cases: list[str] = Field(default_factory=list)
    regressed_cases: list[str] = Field(default_factory=list)

