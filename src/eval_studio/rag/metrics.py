from __future__ import annotations

import math
import time
from typing import Protocol

from eval_studio.rag.schemas import EvalQuery, RetrievalHit, StrategyMetrics


class Retriever(Protocol):
    def search(self, query: str, top_k: int = 5) -> list[RetrievalHit]:
        ...


def evaluate_retriever(
    name: str,
    retriever: Retriever,
    queries: list[EvalQuery],
    k: int = 3,
) -> StrategyMetrics:
    recalls: list[float] = []
    rrs: list[float] = []
    ndcgs: list[float] = []
    latencies_ms: list[float] = []

    for q in queries:
        t0 = time.perf_counter()
        hits = retriever.search(q.query, top_k=k)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        relevant = set(q.relevant_doc_ids)
        seen_docs: list[str] = []
        for h in hits:
            if h.doc_id not in seen_docs:
                seen_docs.append(h.doc_id)

        # Recall@K
        found = sum(1 for d in seen_docs if d in relevant)
        recalls.append(found / len(relevant) if relevant else 0.0)

        # Reciprocal Rank
        rr = 0.0
        for rank, d in enumerate(seen_docs, start=1):
            if d in relevant:
                rr = 1.0 / rank
                break
        rrs.append(rr)

        # NDCG@K
        dcg = 0.0
        for rank, d in enumerate(seen_docs[:k], start=1):
            if d in relevant:
                dcg += 1.0 / math.log2(rank + 1)
        ideal_hits = min(len(relevant), k)
        idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1)) or 1.0
        ndcgs.append(dcg / idcg)

    n = len(queries) or 1
    return StrategyMetrics(
        strategy=name,
        k=k,
        recall_at_k=round(sum(recalls) / n, 4),
        mrr=round(sum(rrs) / n, 4),
        ndcg_at_k=round(sum(ndcgs) / n, 4),
        avg_latency_ms=round(sum(latencies_ms) / n, 3),
    )

