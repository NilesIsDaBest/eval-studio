from __future__ import annotations

import math
import re
from collections import Counter

from eval_studio.rag.schemas import Chunk, RetrievalHit

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class BM25Retriever:
    """Okapi BM25 lexical retriever."""

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.tokens = [tokenize(c.text) for c in chunks]
        self.tf = [Counter(toks) for toks in self.tokens]
        self.lengths = [len(toks) for toks in self.tokens]
        self.avg_dl = (sum(self.lengths) / len(self.lengths)) if self.lengths else 1.0
        self.df: Counter[str] = Counter()
        for counts in self.tf:
            for term in counts:
                self.df[term] += 1
        self.n_docs = len(chunks)

    def search(self, query: str, top_k: int = 5) -> list[RetrievalHit]:
        q_terms = tokenize(query)
        scores: list[tuple[int, float]] = []
        for idx, counts in enumerate(self.tf):
            dl = self.lengths[idx]
            score = 0.0
            for term in q_terms:
                freq = counts.get(term, 0)
                if freq == 0:
                    continue
                df = self.df.get(term, 0)
                idf = math.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5))
                denom = freq + self.k1 * (1.0 - self.b + self.b * (dl / self.avg_dl))
                score += idf * (freq * (self.k1 + 1.0)) / denom
            if score > 0:
                scores.append((idx, score))
        scores.sort(key=lambda x: x[1], reverse=True)
        return [
            RetrievalHit(
                chunk_id=self.chunks[i].chunk_id,
                doc_id=self.chunks[i].doc_id,
                score=round(s, 5),
                text=self.chunks[i].text,
            )
            for i, s in scores[:top_k]
        ]


class TFIDFRetriever:
    """TF-IDF cosine-similarity retriever."""

    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        docs_tokens = [tokenize(c.text) for c in chunks]
        df: Counter[str] = Counter()
        for toks in docs_tokens:
            for term in set(toks):
                df[term] += 1
        n_docs = len(chunks) or 1
        self.idf = {term: math.log((1 + n_docs) / (1 + count)) + 1.0 for term, count in df.items()}
        self.vectors: list[dict[str, float]] = []
        self.norms: list[float] = []
        for toks in docs_tokens:
            tf = Counter(toks)
            vec = {term: (count / (len(toks) or 1)) * self.idf[term] for term, count in tf.items()}
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
            self.vectors.append(vec)
            self.norms.append(norm)

    def search(self, query: str, top_k: int = 5) -> list[RetrievalHit]:
        q_toks = tokenize(query)
        q_tf = Counter(q_toks)
        q_vec = {t: (c / (len(q_toks) or 1)) * self.idf.get(t, 0.0) for t, c in q_tf.items()}
        q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0

        scores: list[tuple[int, float]] = []
        for idx, vec in enumerate(self.vectors):
            dot = sum(val * vec.get(term, 0.0) for term, val in q_vec.items())
            if dot > 0:
                scores.append((idx, dot / (q_norm * self.norms[idx])))
        scores.sort(key=lambda x: x[1], reverse=True)
        return [
            RetrievalHit(
                chunk_id=self.chunks[i].chunk_id,
                doc_id=self.chunks[i].doc_id,
                score=round(s, 5),
                text=self.chunks[i].text,
            )
            for i, s in scores[:top_k]
        ]


class HybridRetriever:
    """Fuses BM25 and TF-IDF rankings using Reciprocal Rank Fusion (RRF)."""

    def __init__(self, chunks: list[Chunk], rrf_k: int = 60) -> None:
        self.bm25 = BM25Retriever(chunks)
        self.tfidf = TFIDFRetriever(chunks)
        self.rrf_k = rrf_k

    def search(self, query: str, top_k: int = 5) -> list[RetrievalHit]:
        pool_k = max(top_k * 3, 15)
        bm25_hits = self.bm25.search(query, top_k=pool_k)
        tfidf_hits = self.tfidf.search(query, top_k=pool_k)

        fused_scores: dict[str, float] = {}
        hit_map: dict[str, RetrievalHit] = {}
        for rank, hit in enumerate(bm25_hits, start=1):
            fused_scores[hit.chunk_id] = fused_scores.get(hit.chunk_id, 0.0) + 1.0 / (self.rrf_k + rank)
            hit_map[hit.chunk_id] = hit
        for rank, hit in enumerate(tfidf_hits, start=1):
            fused_scores[hit.chunk_id] = fused_scores.get(hit.chunk_id, 0.0) + 1.0 / (self.rrf_k + rank)
            hit_map[hit.chunk_id] = hit

        ordered = sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        return [
            RetrievalHit(
                chunk_id=cid,
                doc_id=hit_map[cid].doc_id,
                score=round(score, 6),
                text=hit_map[cid].text,
            )
            for cid, score in ordered
        ]

