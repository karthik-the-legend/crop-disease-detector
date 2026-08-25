# ================================================================
# backend\tests\test_reranker.py
# Phase 3 (RAG Safety) — cross-encoder reranker tests.
# Run: pytest backend/tests/test_reranker.py -v
# NOTE: the "real ordering" test below downloads/loads the actual
# cross-encoder model (~90MB, cached after first run) -- it needs
# network access on a clean machine, same as the existing
# HuggingFaceEmbeddings dependency already does.
# ================================================================
import backend.reranker as reranker_module
from backend.reranker import rerank
from langchain_core.documents import Document


def _doc(text: str, source: str = "test.pdf", page: int = 0) -> Document:
    return Document(page_content=text, metadata={"source": source, "page": page})


def test_fallback_when_reranker_unavailable(monkeypatch):
    monkeypatch.setattr(reranker_module, "_get_reranker", lambda: None)
    docs = [_doc("a"), _doc("b"), _doc("c")]
    top_docs, scores, used_fallback = rerank("query", docs, top_k=2)
    assert used_fallback is True
    assert top_docs == docs[:2]
    assert scores == [None, None]


def test_rerank_returns_requested_count():
    docs = [
        _doc("Mancozeb 0.25% fungicide spray for tomato early blight, 10-day interval."),
        _doc("The weather in Bangalore is pleasant year-round."),
        _doc("Copper oxychloride 3g/litre for potato late blight."),
        _doc("A recipe for making dosa batter at home."),
    ]
    top_docs, scores, used_fallback = rerank(
        "tomato early blight fungicide treatment dosage", docs, top_k=2
    )
    assert len(top_docs) == 2
    assert len(scores) == 2
    if not used_fallback:
        # Scores must be valid probabilities and sorted descending.
        assert all(0.0 <= s <= 1.0 for s in scores)
        assert scores[0] >= scores[1]


def test_relevant_passage_ranks_above_irrelevant_passage():
    relevant   = _doc("Mancozeb 0.25% fungicide spray controls tomato early blight effectively.")
    irrelevant = _doc("The capital of France is Paris, a popular tourist destination.")
    top_docs, scores, used_fallback = rerank(
        "tomato early blight fungicide treatment", [irrelevant, relevant], top_k=2
    )
    if used_fallback:
        import pytest
        pytest.skip("reranker model unavailable in this environment (no network/cache)")
    assert top_docs[0].page_content == relevant.page_content
