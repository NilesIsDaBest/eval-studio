from __future__ import annotations

import re

from eval_studio.rag.schemas import Chunk, Document


def chunk_fixed(doc: Document, chunk_words: int = 80, overlap_words: int = 20) -> list[Chunk]:
    words = doc.text.split()
    if not words:
        return []
    step = max(1, chunk_words - overlap_words)
    chunks: list[Chunk] = []
    for i, start in enumerate(range(0, len(words), step)):
        window = words[start : start + chunk_words]
        if not window:
            break
        chunks.append(
            Chunk(
                chunk_id=f"{doc.doc_id}#f{i}",
                doc_id=doc.doc_id,
                text=" ".join(window),
            )
        )
        if start + chunk_words >= len(words):
            break
    return chunks


def chunk_sentences(doc: Document, sentences_per_chunk: int = 3) -> list[Chunk]:
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", doc.text.strip()) if s.strip()]
    if not sentences:
        return []
    chunks: list[Chunk] = []
    for i in range(0, len(sentences), sentences_per_chunk):
        part = sentences[i : i + sentences_per_chunk]
        chunks.append(
            Chunk(
                chunk_id=f"{doc.doc_id}#s{i}",
                doc_id=doc.doc_id,
                text=" ".join(part),
            )
        )
    return chunks

