# ================================================================
# evaluation\evaluate_latency.py
# Phase 7 (Evaluation) — Section 69: per-stage latency
#
# Times each pipeline stage independently across N sample requests:
# image quality check, CNN inference, FAISS+rerank retrieval, Groq LLM
# treatment call, translation. Reports mean/median/p95 per stage so
# it's clear where time actually goes, rather than only the single
# total latency_ms already returned by /diagnose.
#
# Makes real Groq calls (N_SAMPLES treatment + translation calls) --
# costs a small amount of quota/time. Run deliberately.
#
# Run: python -m evaluation.evaluate_latency
# ================================================================
import glob
import json
import statistics
import time
from pathlib import Path

from PIL import Image

from backend.image_quality import check_image_quality
from backend.predict import predict as predict_disease, load_model
from backend.treatment_pipeline import TreatmentPipeline
from backend.translate import from_english

RESULTS_PATH = Path("evaluation/results/latency_evaluation.json")
N_SAMPLES = 8   # kept small -- each sample makes 2 real Groq calls (treatment + translation)


def _percentile(values, pct):
    if not values:
        return None
    sorted_vals = sorted(values)
    idx = min(int(len(sorted_vals) * pct), len(sorted_vals) - 1)
    return sorted_vals[idx]


def _stats(values):
    return {
        "mean_ms"  : round(statistics.mean(values), 1),
        "median_ms": round(statistics.median(values), 1),
        "p95_ms"   : round(_percentile(values, 0.95), 1),
        "min_ms"   : round(min(values), 1),
        "max_ms"   : round(max(values), 1),
        "n"        : len(values),
    }


def main():
    print("Warming up models (not timed)...")
    load_model()
    pipe = TreatmentPipeline()

    sample_paths = glob.glob("data/processed/test/**/*.JPG", recursive=True)[:N_SAMPLES] or \
                   glob.glob("data/processed/test/**/*.jpg", recursive=True)[:N_SAMPLES]
    if not sample_paths:
        print("No sample images found under data/processed/test/ -- aborting.")
        return

    stage_times = {"image_quality_ms": [], "cnn_inference_ms": [], "rag_retrieval_ms": [], "groq_treatment_ms": [], "translation_ms": []}

    for i, path in enumerate(sample_paths, 1):
        with open(path, "rb") as f:
            image_bytes = f.read()
        disease_name = Path(path).parent.name
        print(f"[{i}/{len(sample_paths)}] {disease_name}")

        t0 = time.perf_counter()
        image = Image.open(path).convert("RGB")
        check_image_quality(image)
        stage_times["image_quality_ms"].append((time.perf_counter() - t0) * 1000)

        t0 = time.perf_counter()
        predict_disease(image_bytes)
        stage_times["cnn_inference_ms"].append((time.perf_counter() - t0) * 1000)

        t0 = time.perf_counter()
        clean = disease_name.replace("___", " ").replace("__", " ").replace("_", " ")
        query = f"{clean} fungicide pesticide treatment spray dosage mancozeb copper chlorothalonil ml litre hectare"
        context, sources, score = pipe._retrieve(query)
        stage_times["rag_retrieval_ms"].append((time.perf_counter() - t0) * 1000)

        if "healthy" not in disease_name.lower() and score >= 0.15:
            t0 = time.perf_counter()
            treatment_en = pipe._call_groq(
                "You are an agricultural expert. Answer briefly from context only.",
                f"Context:\n{context}\n\nQuestion:\n{query}",
            )
            stage_times["groq_treatment_ms"].append((time.perf_counter() - t0) * 1000)

            t0 = time.perf_counter()
            from_english(treatment_en, "hi")
            stage_times["translation_ms"].append((time.perf_counter() - t0) * 1000)

    report = {stage: _stats(times) for stage, times in stage_times.items() if times}
    report["note"] = (
        "Measured on this machine's CPU, with a warm model already loaded (excludes ~1-time "
        "startup cost of loading CNN/embeddings/Whisper). Real end-to-end /diagnose latency also "
        "includes FastAPI/network overhead not captured here."
    )

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_PATH, "w") as f:
        json.dump(report, f, indent=2)

    print("\n" + "=" * 60)
    print("PER-STAGE LATENCY (mean / p95, ms)")
    print("=" * 60)
    for stage, stats in report.items():
        if stage == "note":
            continue
        print(f"  {stage:20s} mean={stats['mean_ms']:.0f}ms  p95={stats['p95_ms']:.0f}ms  (n={stats['n']})")
    print(f"\nFull report saved to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
