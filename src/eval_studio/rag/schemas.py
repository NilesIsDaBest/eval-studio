from __future__ import annotations

from pydantic import BaseModel, Field


class Document(BaseModel):
    doc_id: str
    title: str
    text: str


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    text: str


class EvalQuery(BaseModel):
    query_id: str
    query: str
    relevant_doc_ids: list[str] = Field(default_factory=list)


class RetrievalHit(BaseModel):
    chunk_id: str
    doc_id: str
    score: float
    text: str


class StrategyMetrics(BaseModel):
    strategy: str
    k: int
    recall_at_k: float
    mrr: float
    ndcg_at_k: float
    avg_latency_ms: float

