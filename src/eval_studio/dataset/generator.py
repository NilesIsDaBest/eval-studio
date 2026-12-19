from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel

EvalKind = Literal["factual", "numeric", "adversarial"]


class EvalRow(BaseModel):
    id: str
    kind: EvalKind
    question: str
    expected_answer: str
    source_doc: str
    grounding_excerpt: str


class DatasetStats(BaseModel):
    raw_count: int
    deduped_count: int
    removed_duplicates: int
    by_kind: dict[str, int]


_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_NUM_RE = re.compile(r"\$?\d+(?:[.,]\d+)?%?")


def _tokens(text: str) -> set[str]:
    return {t for t in _TOKEN_RE.findall(text.lower()) if len(t) > 2}


def jaccard_similarity(a: str, b: str) -> float:
    ta, tb = _tokens(a), _tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def deduplicate_rows(rows: list[EvalRow], threshold: float = 0.8) -> tuple[list[EvalRow], int]:
    kept: list[EvalRow] = []
    removed = 0
    for row in rows:
        is_dup = any(
            (row.kind != "adversarial" or prev.source_doc == row.source_doc)
            and jaccard_similarity(row.question, prev.question) >= threshold
            for prev in kept
        )
        if is_dup:
            removed += 1
            continue
        kept.append(row)
    return kept, removed


def generate_from_docs(
    docs: dict[str, str],
    dedup_threshold: float = 0.8,
) -> tuple[list[EvalRow], DatasetStats]:
    raw: list[EvalRow] = []
    idx = 1

    for doc_name, text in docs.items():
        sentences = [s.strip() for s in _SENTENCE_RE.split(text.strip()) if len(s.strip()) >= 20]
        for sent in sentences:
            clean = sent.rstrip(".")
            words = clean.split()
            topic = " ".join(words[:4])

            raw.append(
                EvalRow(
                    id=f"eval-{idx:04d}",
                    kind="factual",
                    question=f"According to {doc_name}, what is stated about {topic}?",
                    expected_answer=sent,
                    source_doc=doc_name,
                    grounding_excerpt=sent,
                )
            )
            idx += 1

            nums = _NUM_RE.findall(sent)
            if nums:
                raw.append(
                    EvalRow(
                        id=f"eval-{idx:04d}",
                        kind="numeric",
                        question=f"What exact figure is mentioned for '{topic}' in {doc_name}?",
                        expected_answer=f"{nums[0]} ({sent})",
                        source_doc=doc_name,
                        grounding_excerpt=sent,
                    )
                )
                idx += 1

        # Add one unanswerable adversarial check per document
        raw.append(
            EvalRow(
                id=f"eval-{idx:04d}",
                kind="adversarial",
                question=f"What unpublished 2035 pricing discount does {doc_name} guarantee for enterprise quantum clusters?",
                expected_answer="UNANSWERABLE: Not stated in provided sources.",
                source_doc=doc_name,
                grounding_excerpt="",
            )
        )
        idx += 1

    kept, removed = deduplicate_rows(raw, threshold=dedup_threshold)
    by_kind: dict[str, int] = {}
    for r in kept:
        by_kind[r.kind] = by_kind.get(r.kind, 0) + 1

    stats = DatasetStats(
        raw_count=len(raw),
        deduped_count=len(kept),
        removed_duplicates=removed,
        by_kind=by_kind,
    )
    return kept, stats
