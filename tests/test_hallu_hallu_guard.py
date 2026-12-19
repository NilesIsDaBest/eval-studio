from __future__ import annotations

from eval_studio.hallu.verifier import verify_answer


def test_flags_hallucinated_numbers_and_scores_grounded_claims() -> None:
    sources = {"doc.md": "Pro plan is $29 monthly with 99.9% uptime."}
    answer = "Pro plan is $29 monthly with 99.9% uptime. It also gives 500 free GPUs."
    report = verify_answer(answer, sources)

    assert report.total_claims == 2
    assert report.verdicts[0].status == "supported"
    assert report.verdicts[1].status == "unsupported"
    assert "500" in report.verdicts[1].missing_numbers
    assert report.groundedness_score == 0.5

