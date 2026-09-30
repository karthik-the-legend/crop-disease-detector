# ================================================================
# backend\retrieval_cache.py
# Precomputed treatment retrieval, one entry per disease class.
#
# TreatmentPipeline.ask() builds its retrieval query from the diagnosed
# class alone, and everything after that -- FAISS search, cross-encoder
# rerank, off-target disease filter -- is deterministic over a fixed index.
# So each class's result can be computed once, ahead of time, and read back
# instead of recomputed per request. That's what lets the 512MB free Render
# instance serve diagnoses (LIGHTWEIGHT_SERVING in config.py): live
# retrieval needs sentence-transformers + torch + two text models resident.
#
# The file carries a fingerprint of everything that shapes a result -- the
# index files, model names, retrieval constants, the class list and the code
# of the retrieval steps -- and each entry records the exact query it
# answers. A stale file is ignored, never trusted, and
# tests/test_retrieval_cache.py fails until it is rebuilt:
#     python -m backend.retrieval_cache
# ================================================================
import hashlib
import inspect
import json
from pathlib import Path

from backend.config import (
    VECTORSTORE_DIR, RETRIEVAL_CACHE_PATH,
    EMBEDDING_MODEL, RERANKER_MODEL, RERANK_CANDIDATE_K, TOP_K_RETRIEVAL,
)

_BACKEND_DIR = Path(__file__).parent
# Modules whose logic decides what TreatmentPipeline._retrieve() returns.
_SHAPING_MODULES = ("reranker.py", "disease_relevance.py", "source_metadata.py")

_entries = None   # loaded lazily; {} when the file is missing or stale


def fingerprint() -> str:
    """Hash of every input that shapes a retrieval result."""
    from backend.treatment_pipeline import TreatmentPipeline, _class_names

    h = hashlib.sha256()
    for name in ("index.faiss", "index.pkl"):
        h.update((VECTORSTORE_DIR / name).read_bytes())
    settings = {
        "embedding_model": EMBEDDING_MODEL,
        "reranker_model" : RERANKER_MODEL,
        "candidates"     : RERANK_CANDIDATE_K,
        "top_k"          : TOP_K_RETRIEVAL,
        "classes"        : _class_names(),
    }
    h.update(json.dumps(settings, sort_keys=True).encode())
    sources = [(_BACKEND_DIR / m).read_text(encoding="utf-8") for m in _SHAPING_MODULES]
    sources.append(inspect.getsource(TreatmentPipeline._retrieve))
    for src in sources:
        # A Windows checkout has CRLF line endings, Render's has LF.
        h.update(src.replace("\r\n", "\n").encode())
    return h.hexdigest()


def _load() -> dict:
    global _entries
    if _entries is None:
        _entries = {}
        try:
            data = json.loads(RETRIEVAL_CACHE_PATH.read_text(encoding="utf-8"))
        except FileNotFoundError:
            print(f"[RetrievalCache] {RETRIEVAL_CACHE_PATH.name} not found -- retrieving live.")
            return _entries
        if data.get("fingerprint") != fingerprint():
            print("[RetrievalCache] Stale: the index, retrieval settings or retrieval code changed "
                  "since it was built. Ignoring it. Rebuild: python -m backend.retrieval_cache")
        else:
            _entries = data["entries"]
            print(f"[RetrievalCache] Loaded precomputed retrieval for {len(_entries)} diseases.")
    return _entries


def lookup(query: str, disease_name: str | None):
    """(context, sources, evidence_score) exactly as _retrieve() would return, or None."""
    entry = _load().get(disease_name or "")
    if entry is None or entry["query"] != query:
        return None
    return entry["context"], entry["sources"], entry["evidence_score"]


def build() -> dict:
    """Run live retrieval for every disease class and write the cache file."""
    from backend.treatment_pipeline import TreatmentPipeline, _class_names, retrieval_query

    pipe    = TreatmentPipeline()
    entries = {}
    for disease in _class_names():
        if "healthy" in disease.lower():
            continue   # ask() never retrieves for a healthy plant
        query = retrieval_query(disease)
        context, sources, score = pipe._retrieve(query, disease_name=disease, use_cache=False)
        entries[disease] = {"query": query, "context": context, "sources": sources, "evidence_score": score}
        print(f"  {disease:<55} evidence {score:.3f}  passages {len(sources)}")

    data = {"fingerprint": fingerprint(), "entries": entries}
    RETRIEVAL_CACHE_PATH.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[RetrievalCache] Wrote {len(entries)} entries to {RETRIEVAL_CACHE_PATH}")
    return data


if __name__ == "__main__":
    build()
