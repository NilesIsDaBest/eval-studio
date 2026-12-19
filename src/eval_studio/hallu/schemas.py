from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field


class ClaimVerdict(BaseModel):
    claim: str
    status: Literal["supported", "weak", "unsupported"]
    overlap_score: float
    missing_numbers: list[str] = Field(default_factory=list)
    best_source: str = ""


class GroundednessReport(BaseModel):
    groundedness_score: float
    total_claims: int
    supported_count: int
    weak_count: int
    unsupported_count: int
    verdicts: list[ClaimVerdict] = Field(default_factory=list)

