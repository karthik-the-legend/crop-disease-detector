# ================================================================
# backend\reranker.py
# Phase 3 (RAG Safety) — cross-encoder reranking over FAISS candidates
#
# FAISS's bi-encoder similarity search is fast but coarse: it embeds the
# query and each chunk independently, so it can't model interactions
# between them. A cross-encoder scores (query, chunk) pairs jointly,
# which is slower per-pair but far more accurate at judging "is this
# chunk actually relevant" — exactly the signal Section 28's evidence
# threshold needs to be meaningful. Retrieve a wide candidate pool from
# FAISS, then let the cross-encoder pick (and score) the few that matter.
#
# Deployment note (Section 75): cross-encoder/ms-marco-MiniLM-L-6-v2 is
# ~90MB and runs fine on CPU at the scale of ~15 candidate passages per
# request; no GPU or extra package is required (sentence-transformers,
# already a dependency, ships CrossEncoder).
# ================================================================
import math
from typing import List, Tuple

from backend.config import RERANKER_MODEL

_reranker = None
_load_failed = False


def _get_reranker():
    """
    Lazily load the cross-encoder once. If it can't load for any reason
    (no internet on first run, corrupt cache, unsupported platform), we
    fall back to FAISS's own ordering rather than crashing the app —
    every caller must check for this via rerank()'s `used_fallback` flag.
    """
    global _reranker, _load_failed
    if _reranker is not None or _load_failed:
        return _reranker
    try:
        from sentence_transformers import CrossEncoder
        print(f"[Reranker] Loading {RERANKER_MODEL}...")
        _reranker = CrossEncoder(RERANKER_MODEL)
        print("[Reranker] Ready.")
    except Exception as e:
        print(f"[Reranker] Failed to load ({e}) — falling back to FAISS ordering only.")
        _load_failed = True
    return _reranker


def rerank(query: str, documents: List, top_k: int) -> Tuple[List, List[float], bool]:
    """
    Rerank FAISS candidate documents against the query.

    Args:
        query     : the search query
        documents : langchain Document objects from FAISS candidate retrieval,
                    already in FAISS's own relevance order
        top_k     : how many to keep after reranking

    Returns:
        (top_documents, scores, used_fallback)
        scores are sigmoid-normalized to [0, 1] — ms-marco cross-encoders
        emit an unbounded relevance logit, and a bounded score is what
        makes a fixed MIN_EVIDENCE_SCORE threshold meaningful across
        different queries.
        used_fallback=True means the reranker was unavailable and the
        FAISS candidate order was truncated to top_k instead — callers
        should treat the returned scores as unknown (None) in that case.
    """
    model = _get_reranker()
    if model is None:
        return documents[:top_k], [None] * min(top_k, len(documents)), True

    pairs = [(query, doc.page_content) for doc in documents]
    raw_scores = model.predict(pairs)
    scores = [1.0 / (1.0 + math.exp(-float(s))) for s in raw_scores]

    ranked = sorted(zip(documents, scores), key=lambda pair: pair[1], reverse=True)
    top = ranked[:top_k]
    top_docs   = [d for d, _ in top]
    top_scores = [s for _, s in top]
    return top_docs, top_scores, False
