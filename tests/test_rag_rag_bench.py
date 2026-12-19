from __future__ import annotations

from eval_studio.rag.chunking import chunk_fixed, chunk_sentences
from eval_studio.rag.metrics import evaluate_retriever
from eval_studio.rag.retrieval import BM25Retriever, HybridRetriever, TFIDFRetriever
from eval_studio.rag.schemas import Document, EvalQuery


def _sample_data() -> tuple[list[Document], list[EvalQuery]]:
    docs = [
        Document(doc_id="d1", title="Auth", text="OAuth refresh token rotation prevents replay attacks. Store tokens securely."),
        Document(doc_id="d2", title="Cache", text="TTL caches evict stale entries automatically. LRU keeps hot keys in memory."),
        Document(doc_id="d3", title="RAG", text="Reciprocal rank fusion merges lexical BM25 with cosine TF-IDF rankings."),
    ]
    queries = [
        EvalQuery(query_id="q1", query="refresh token replay", relevant_doc_ids=["d1"]),
        EvalQuery(query_id="q2", query="evict stale cache keys", relevant_doc_ids=["d2"]),
        EvalQuery(query_id="q3", query="bm25 rank fusion", relevant_doc_ids=["d3"]),
    ]
    return docs, queries


def test_chunking_strategies_produce_non_empty_chunks() -> None:
    docs, _ = _sample_data()
    fixed = chunk_fixed(docs[0], chunk_words=5, overlap_words=2)
    sents = chunk_sentences(docs[0], sentences_per_chunk=1)
    assert len(fixed) >= 2
    assert len(sents) == 2


def test_hybrid_rrf_retrieves_all_relevant_docs() -> None:
    docs, queries = _sample_data()
    chunks = [c for d in docs for c in chunk_sentences(d, sentences_per_chunk=2)]
    for cls, name in [(BM25Retriever, "bm25"), (TFIDFRetriever, "tfidf"), (HybridRetriever, "hybrid")]:
        metrics = evaluate_retriever(name, cls(chunks), queries, k=2)
        assert metrics.recall_at_k == 1.0
        assert metrics.mrr == 1.0
        assert metrics.ndcg_at_k == 1.0

