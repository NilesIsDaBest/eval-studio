from __future__ import annotations

import re

from eval_studio.hallu.schemas import ClaimVerdict, GroundednessReport

_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "in", "on", "at", "of", "to",
    "for", "and", "or", "with", "that", "this", "it", "as", "by", "from", "be",
}
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?%?\b")


def split_claims(answer: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", answer.strip()) if s.strip()]


def _content_tokens(text: str) -> set[str]:
    return {t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS and len(t) > 1}


def verify_answer(answer: str, sources: dict[str, str]) -> GroundednessReport:
    claims = split_claims(answer)
    if not claims:
        return GroundednessReport(
            groundedness_score=1.0,
            total_claims=0,
            supported_count=0,
            weak_count=0,
            unsupported_count=0,
        )

    source_tokens = {name: _content_tokens(text) for name, text in sources.items()}
    source_numbers = {name: set(_NUMBER_RE.findall(text)) for name, text in sources.items()}
    all_source_numbers: set[str] = set().union(*source_numbers.values()) if source_numbers else set()

    verdicts: list[ClaimVerdict] = []
    for claim in claims:
        c_tokens = _content_tokens(claim)
        c_nums = set(_NUMBER_RE.findall(claim))

        best_src = ""
        best_score = 0.0
        missing_nums: list[str] = []

        for src_name, s_tokens in source_tokens.items():
            if not c_tokens:
                continue
            overlap = len(c_tokens & s_tokens) / len(c_tokens)
            if overlap > best_score:
                best_score = overlap
                best_src = src_name
                missing_nums = sorted(c_nums - source_numbers[src_name])

        if not best_src and c_nums:
            missing_nums = sorted(c_nums - all_source_numbers)

        if missing_nums:
            status = "unsupported"
        elif best_score >= 0.65:
            status = "supported"
        elif best_score >= 0.35:
            status = "weak"
        else:
            status = "unsupported"

        verdicts.append(
            ClaimVerdict(
                claim=claim,
                status=status,
                overlap_score=round(best_score, 3),
                missing_numbers=missing_nums,
                best_source=best_src,
            )
        )

    supported = sum(1 for v in verdicts if v.status == "supported")
    weak = sum(1 for v in verdicts if v.status == "weak")
    unsupported = sum(1 for v in verdicts if v.status == "unsupported")
    score = round((supported + 0.5 * weak) / len(verdicts), 4)

    return GroundednessReport(
        groundedness_score=score,
        total_claims=len(verdicts),
        supported_count=supported,
        weak_count=weak,
        unsupported_count=unsupported,
        verdicts=verdicts,
    )
