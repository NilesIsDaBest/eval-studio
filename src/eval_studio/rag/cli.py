from __future__ import annotations

import argparse
import json
from pathlib import Path

from rich.console import Console
from rich.table import Table

from eval_studio.rag.chunking import chunk_fixed, chunk_sentences
from eval_studio.rag.metrics import evaluate_retriever
from eval_studio.rag.retrieval import BM25Retriever, HybridRetriever, TFIDFRetriever
from eval_studio.rag.schemas import Document, EvalQuery


def _demo_corpus() -> tuple[list[Document], list[EvalQuery]]:
    docs = [
        Document(
            doc_id="auth_oauth",
            title="OAuth2 Token Refresh",
            text="Use rotating refresh tokens with short-lived JWT access tokens. Store refresh tokens securely in HTTP-only cookies and revoke on reuse detection.",
        ),
        Document(
            doc_id="rate_limit",
            title="Sliding Window Rate Limiting",
            text="A sliding window rate limiter prevents burst abuse by counting requests within a rolling time frame using Redis sorted sets or per-client deques.",
        ),
        Document(
            doc_id="rag_rrf",
            title="Reciprocal Rank Fusion",
            text="Reciprocal Rank Fusion combines BM25 lexical scores with dense or TF-IDF similarity rankings using 1 / (k + rank) without fragile score calibration.",
        ),
        Document(
            doc_id="sqlite_fts",
            title="SQLite FTS5 Search",
            text="SQLite FTS5 enables fast offline full-text indexing on mobile and desktop apps with zero external vector database infrastructure.",
        ),
    ]
    queries = [
        EvalQuery(query_id="q1", query="how to revoke refresh tokens safely", relevant_doc_ids=["auth_oauth"]),
        EvalQuery(query_id="q2", query="prevent burst traffic with rolling window", relevant_doc_ids=["rate_limit"]),
        EvalQuery(query_id="q3", query="fuse bm25 and tfidf rankings", relevant_doc_ids=["rag_rrf"]),
        EvalQuery(query_id="q4", query="offline full text search on mobile", relevant_doc_ids=["sqlite_fts"]),
    ]
    return docs, queries


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="ragbench",
        description="RagBench: Local hybrid RAG engine and retrieval eval harness.",
    )
    parser.add_argument("--demo", action="store_true", help="Run built-in hybrid retrieval benchmark.")
    parser.add_argument("--k", type=int, default=3, help="Top-K cutoff for Recall@K and NDCG@K.")
    parser.add_argument("--out", default="ragbench_report.json", help="Output JSON report path.")
    args = parser.parse_args()

    docs, queries = _demo_corpus()
    fixed_chunks = [c for d in docs for c in chunk_fixed(d, chunk_words=24, overlap_words=6)]
    sent_chunks = [c for d in docs for c in chunk_sentences(d, sentences_per_chunk=2)]

    strategies = [
        ("BM25 (fixed)", BM25Retriever(fixed_chunks)),
        ("TF-IDF (fixed)", TFIDFRetriever(fixed_chunks)),
        ("Hybrid RRF (fixed)", HybridRetriever(fixed_chunks)),
        ("Hybrid RRF (sentences)", HybridRetriever(sent_chunks)),
    ]

    metrics = [evaluate_retriever(name, ret, queries, k=args.k) for name, ret in strategies]
    console = Console()
    table = Table(title=f"RagBench Retrieval Leaderboard (k={args.k})")
    table.add_column("Strategy", style="cyan")
    table.add_column(f"Recall@{args.k}", justify="right")
    table.add_column("MRR", justify="right")
    table.add_column(f"NDCG@{args.k}", justify="right")
    table.add_column("Avg Latency", justify="right")

    for m in metrics:
        table.add_row(
            m.strategy,
            f"{m.recall_at_k:.3f}",
            f"{m.mrr:.3f}",
            f"{m.ndcg_at_k:.3f}",
            f"{m.avg_latency_ms:.3f} ms",
        )
    console.print(table)
    Path(args.out).write_text(
        json.dumps([m.model_dump() for m in metrics], indent=2),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

