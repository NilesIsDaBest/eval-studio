"""HalluGuard: Groundedness and citation claim verifier for LLM answers."""

from eval_studio.hallu.verifier import split_claims, verify_answer
from eval_studio.hallu.schemas import ClaimVerdict, GroundednessReport

__all__ = ["ClaimVerdict", "GroundednessReport", "split_claims", "verify_answer"]

