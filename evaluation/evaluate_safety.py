# ================================================================
# evaluation\evaluate_safety.py
# Phase 7 (Evaluation) — Section 68: safety-gate hit rates
#
# Runs the FULL treatment pipeline (retrieval + reranking + evidence
# threshold + Groq LLM + claim verification) for every disease class,
# and tabulates how often each safety gate actually fires. This is not
# a "how often is the output unsafe" measurement in the abstract sense
# Section 68 describes (that would need human review of every output
# to judge correctness, which isn't available here) -- it is a direct,
# measured count of how often THIS PIPELINE'S OWN gates trigger across
# its full disease taxonomy: how often is a recommendation withheld for
# insufficient evidence, how often does claim verification reject the
# LLM's own output, etc. That is itself a meaningful safety metric even
# without external human review: it shows the gates are doing real work
# (triggering sometimes), not sitting there unused.
#
# Makes ~37 real Groq API calls -- costs a small amount of quota/time
# (a few minutes). Run deliberately, not in a tight loop.
#
# Run: python -m evaluation.evaluate_safety
# ================================================================
import json
import time
from pathlib import Path

from backend.treatment_pipeline import TreatmentPipeline
from backend.config import DISEASE_SEVERITY_MAP

RESULTS_PATH = Path("evaluation/results/safety_evaluation.json")


def main():
    print("Loading TreatmentPipeline (FAISS + embeddings + reranker + Groq)...")
    pipe = TreatmentPipeline()

    diseases = list(DISEASE_SEVERITY_MAP.keys())
    print(f"Running full treatment pipeline for {len(diseases)} classes (includes Groq calls)...\n")

    results = []
    t0 = time.time()
    for i, disease in enumerate(diseases, 1):
        r = pipe.ask(disease, language="English")
        results.append({
            "disease"       : disease,
            "status"        : r["status"],
            "evidence_score": round(r["evidence_score"], 4),
            "num_sources"   : len(r["sources"]),
            "treatment_len_chars": len(r["treatment"]),
        })
        print(f"  [{i}/{len(diseases)}] {r['status']:22s} score={r['evidence_score']:.3f}  {disease}")

    elapsed = time.time() - t0

    from collections import Counter
    status_counts = Counter(r["status"] for r in results)

    summary = {
        "n_classes_evaluated": len(diseases),
        "elapsed_seconds": round(elapsed, 1),
        "status_counts": dict(status_counts),
        "status_rates": {k: round(v / len(diseases), 4) for k, v in status_counts.items()},
        "note": (
            "Measures how often this pipeline's OWN safety gates fire across its full disease "
            "taxonomy, not an external judgment of output correctness (no human review was performed). "
            "'insufficient_evidence' and 'unsupported_claim' represent withheld recommendations -- "
            "the gates working as designed, not failures. A 0% rate for both would be as concerning "
            "as a very high rate: it could mean the gates never trigger even when they should. "
            "Structural guarantee (not measured, proven by design): the critical-severity-downgrade "
            "rate is 0% because severity_classifier.py is a deterministic lookup table, never a "
            "neural prediction -- see backend/tests/test_severity_classifier.py."
        ),
        "per_disease": results,
    }

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_PATH, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 60)
    print("Status distribution across all disease classes:")
    for status, count in status_counts.items():
        print(f"  {status:22s} {count}/{len(diseases)} ({count/len(diseases)*100:.0f}%)")
    print(f"\nFull report saved to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
