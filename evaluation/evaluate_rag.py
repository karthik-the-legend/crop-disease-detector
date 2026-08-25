# ================================================================
# evaluation\evaluate_rag.py
# Phase 7 (Evaluation) — Section 67: RAG retrieval quality
#
# There is no labeled relevance-judgment dataset for this knowledge
# base (no human has marked which passages are "relevant" to which
# query) -- true Recall@k/MRR against ground truth isn't computable
# here. This instead runs a KEYWORD-BASED PROXY across all 38 real
# production queries (the exact query treatment_pipeline.py builds for
# each disease class): does the retrieved evidence actually mention the
# crop, and does it contain a dosage-pattern number? This is the same
# style of check test_faiss.py already did ad hoc for 2-3 hand-picked
# queries -- this makes it exhaustive (all 38 classes) and structured
# (saved report, pass/fail per class), not a replacement for a real
# labeled benchmark.
#
# Run: python -m evaluation.evaluate_rag
# ================================================================
import json
import re
from pathlib import Path

from backend.treatment_pipeline import TreatmentPipeline
from backend.config import DISEASE_SEVERITY_MAP, MIN_EVIDENCE_SCORE

RESULTS_PATH = Path("evaluation/results/rag_evaluation.json")
DOSAGE_PATTERN = re.compile(r'\d+\.?\d*\s*(%|g/l|ml/l|kg/ha|ml/ha|g/litre|ml/litre|ppm|lbs|gms?|g|ml|kg)', re.IGNORECASE)


def _build_query(disease_name: str) -> str:
    clean = disease_name.replace("___", " ").replace("__", " ").replace("_", " ")
    return (
        f"{clean} treatment management control "
        f"fungicide pesticide spray dosage mancozeb copper chlorothalonil ml litre hectare "
        f"cultural practices sanitation resistant varieties biological control integrated pest management"
    )


def main():
    print("Loading TreatmentPipeline (FAISS + embeddings + reranker)...")
    pipe = TreatmentPipeline()

    diseases = [d for d in DISEASE_SEVERITY_MAP.keys() if "healthy" not in d.lower()]
    print(f"Evaluating retrieval for {len(diseases)} non-healthy disease classes...\n")

    results = []
    for disease in diseases:
        crop = disease.split("___")[0].replace("_", " ").replace("(maize)", "").strip().lower()
        query = _build_query(disease)
        context, sources, evidence_score = pipe._retrieve(query)

        mentions_crop   = crop.split()[0] in context.lower() if crop else False
        has_dosage      = bool(DOSAGE_PATTERN.search(context))
        clears_threshold = evidence_score >= MIN_EVIDENCE_SCORE

        results.append({
            "disease": disease,
            "evidence_score": round(evidence_score, 4),
            "clears_evidence_threshold": clears_threshold,
            "context_mentions_crop": mentions_crop,
            "context_has_dosage_pattern": has_dosage,
            "num_sources": len(sources),
            "source_files": sorted(set(s["source"] for s in sources)),
        })
        status = "OK" if clears_threshold else "BELOW THRESHOLD"
        print(f"  [{status:16s}] score={evidence_score:.3f}  crop_match={mentions_crop}  dosage_found={has_dosage}  {disease}")

    n_clear = sum(1 for r in results if r["clears_evidence_threshold"])
    n_crop_match = sum(1 for r in results if r["context_mentions_crop"])
    n_dosage = sum(1 for r in results if r["context_has_dosage_pattern"])

    summary = {
        "n_diseases_evaluated": len(diseases),
        "n_clearing_evidence_threshold": n_clear,
        "pct_clearing_evidence_threshold": round(n_clear / len(diseases), 4),
        "n_context_mentions_crop": n_crop_match,
        "pct_context_mentions_crop": round(n_crop_match / len(diseases), 4),
        "n_context_has_dosage": n_dosage,
        "pct_context_has_dosage": round(n_dosage / len(diseases), 4),
        "note": (
            "Proxy metrics only -- no labeled relevance judgments exist for this knowledge base. "
            "'clears_evidence_threshold' is the real production gate; 'crop_match'/'dosage_found' are "
            "keyword heuristics, not verified relevance labels."
        ),
        "per_disease": results,
    }

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_PATH, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 60)
    print(f"{n_clear}/{len(diseases)} ({n_clear/len(diseases)*100:.0f}%) diseases clear the evidence threshold")
    print(f"{n_crop_match}/{len(diseases)} ({n_crop_match/len(diseases)*100:.0f}%) retrieved contexts mention the crop")
    print(f"{n_dosage}/{len(diseases)} ({n_dosage/len(diseases)*100:.0f}%) retrieved contexts contain a dosage pattern")
    print(f"\nFull report saved to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
