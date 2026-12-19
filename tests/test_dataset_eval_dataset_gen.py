from __future__ import annotations

from eval_studio.dataset.generator import generate_from_docs


def test_generates_deduplicated_factual_numeric_and_adversarial_rows() -> None:
    docs = {
        "pricing.md": (
            "Pro plan costs $29 monthly with 50000 requests. "
            "Pro plan costs $29 monthly with 50000 requests. "
            "Support responds within 24 hours on business days."
        )
    }
    rows, stats = generate_from_docs(docs, dedup_threshold=0.8)

    assert stats.removed_duplicates >= 2
    assert stats.by_kind["factual"] >= 2
    assert stats.by_kind["numeric"] >= 2
    assert stats.by_kind["adversarial"] == 1
    assert any("UNANSWERABLE" in r.expected_answer for r in rows)

