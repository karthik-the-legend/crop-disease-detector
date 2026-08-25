# ================================================================
# evaluation\evaluate_cnn.py
# Phase 7 (Evaluation) — Section 66/68: CNN accuracy, calibration, OOD-gate
#
# IMPORTANT — what this IS and IS NOT (Section 65 of the upgrade plan):
# This evaluates the CNN on PlantVillage's OWN held-out test split. It
# is NOT the real-world (non-PlantVillage) benchmark Section 65 asks
# for -- there is no dataset of real Indian farmer photos anywhere in
# this project, and this script does not pretend a PlantVillage re-test
# is a substitute for one. Treat every number below as an upper bound
# on real-world performance, not a real-world measurement. Building the
# actual real-world benchmark requires collecting a labeled set of real
# farm photos, which is a data-collection effort, not a coding one.
#
# Run: python -m evaluation.evaluate_cnn
# (from the crop-disease-detector/ directory, with the venv active)
# ================================================================
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torchvision import datasets

from backend.transforms import VAL_TRANSFORMS
from backend.predict import load_model, DEVICE
from backend.ood_detection import assess_prediction, DiagnosisStatus

DATA_DIR    = Path("data/processed/test")
BATCH_SIZE  = 32
N_ECE_BINS  = 10
RESULTS_PATH = Path("evaluation/results/cnn_evaluation.json")


def _top5_accuracy(all_probs: np.ndarray, all_labels: np.ndarray) -> float:
    top5_idx = np.argsort(-all_probs, axis=1)[:, :5]
    hits = [label in row for row, label in zip(top5_idx, all_labels)]
    return float(np.mean(hits))


def _expected_calibration_error(confidences: np.ndarray, correct: np.ndarray, n_bins: int = N_ECE_BINS) -> dict:
    """
    Standard ECE: bin predictions by confidence, compare each bin's mean
    confidence to its actual accuracy, weight by bin size. A LOW ECE
    would mean confidence is well-calibrated; a HIGH ECE (expected here,
    since no calibration has been applied -- see README) confirms the
    documented claim that raw softmax confidence should not be trusted
    as a real probability.
    """
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins = []
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        mask = (confidences > lo) & (confidences <= hi) if i > 0 else (confidences >= lo) & (confidences <= hi)
        if mask.sum() == 0:
            continue
        bin_conf = confidences[mask].mean()
        bin_acc  = correct[mask].mean()
        weight   = mask.sum() / len(confidences)
        ece += weight * abs(bin_acc - bin_conf)
        bins.append({"range": [round(float(lo), 2), round(float(hi), 2)], "count": int(mask.sum()),
                     "mean_confidence": round(float(bin_conf), 4), "accuracy": round(float(bin_acc), 4)})
    return {"ece": round(float(ece), 4), "bins": bins}


def main():
    print("Loading test set...")
    test_ds = datasets.ImageFolder(root=str(DATA_DIR), transform=VAL_TRANSFORMS)
    print(f"Test set: {len(test_ds)} images across {len(test_ds.classes)} classes")

    model, checkpoint_class_names = load_model()
    if test_ds.classes != checkpoint_class_names:
        raise RuntimeError(
            "Test set class order does not match the checkpoint's class_names -- "
            "predictions would be silently mislabeled. Aborting rather than reporting wrong numbers."
        )
    class_names = checkpoint_class_names

    loader = torch.utils.data.DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    all_preds, all_labels, all_confidences, all_probs = [], [], [], []
    all_margins, all_entropies, all_is_healthy_true = [], [], []
    ood_gate_flagged_unknown = 0

    t0 = time.time()
    n_done = 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE)
            logits = model(images)
            probs  = F.softmax(logits, dim=1)

            top_probs, top_idx = probs.max(dim=1)
            sorted_probs, _    = torch.sort(probs, dim=1, descending=True)
            margins  = (sorted_probs[:, 0] - sorted_probs[:, 1])
            entropies = -(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=1)

            for i in range(images.size(0)):
                pred_idx   = top_idx[i].item()
                true_idx   = labels[i].item()
                confidence = top_probs[i].item()
                margin     = margins[i].item()
                entropy    = entropies[i].item()
                is_healthy_pred = "healthy" in class_names[pred_idx].lower()

                assessment = assess_prediction(confidence, margin, entropy, is_healthy_pred)
                if assessment.status == DiagnosisStatus.UNKNOWN:
                    ood_gate_flagged_unknown += 1

                all_preds.append(pred_idx)
                all_labels.append(true_idx)
                all_confidences.append(confidence)
                all_margins.append(margin)
                all_entropies.append(entropy)

            all_probs.append(probs.cpu().numpy())
            n_done += images.size(0)
            if n_done % (BATCH_SIZE * 20) == 0:
                elapsed = time.time() - t0
                print(f"  {n_done}/{len(test_ds)} ({elapsed:.0f}s elapsed)")

    elapsed = time.time() - t0
    print(f"Inference complete: {len(test_ds)} images in {elapsed:.1f}s ({elapsed/len(test_ds)*1000:.1f}ms/image)")

    all_preds       = np.array(all_preds)
    all_labels      = np.array(all_labels)
    all_confidences = np.array(all_confidences)
    all_probs       = np.concatenate(all_probs, axis=0)
    correct         = (all_preds == all_labels).astype(np.float32)

    from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix

    accuracy = accuracy_score(all_labels, all_preds)
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(all_labels, all_preds, average="macro", zero_division=0)
    per_class_report = classification_report(all_labels, all_preds, target_names=class_names, output_dict=True, zero_division=0)
    top5_acc = _top5_accuracy(all_probs, all_labels)
    ece_result = _expected_calibration_error(all_confidences, correct)

    ood_false_refusal_rate = ood_gate_flagged_unknown / len(test_ds)

    # Per-class F1, sorted worst-first -- the classes most worth attention.
    per_class_f1 = sorted(
        [(name, per_class_report[name]["f1-score"], int(per_class_report[name]["support"]))
         for name in class_names],
        key=lambda x: x[1],
    )

    report = {
        "dataset": "PlantVillage test split (NOT a real-world/farmer-photo benchmark -- see Section 65 caveat in this script's docstring)",
        "n_images": len(test_ds),
        "n_classes": len(class_names),
        "inference_time_seconds": round(elapsed, 1),
        "ms_per_image": round(elapsed / len(test_ds) * 1000, 2),
        "top1_accuracy": round(float(accuracy), 4),
        "top5_accuracy": round(float(top5_acc), 4),
        "macro_precision": round(float(macro_p), 4),
        "macro_recall": round(float(macro_r), 4),
        "macro_f1": round(float(macro_f1), 4),
        "calibration": ece_result,
        "ood_gate_unknown_rate_on_in_distribution_data": round(ood_false_refusal_rate, 4),
        "ood_gate_note": (
            "This is the rate at which the Phase 2 OOD/unknown gate refuses a diagnosis on images "
            "that ARE in-distribution (real PlantVillage test images with known labels). A non-trivial "
            "rate here means the gate is sometimes too strict on genuinely valid images -- this is the "
            "real cost of the safety-first design, measured rather than assumed."
        ),
        "worst_5_classes_by_f1": [{"class": n, "f1": round(f, 4), "support": s} for n, f, s in per_class_f1[:5]],
        "best_5_classes_by_f1": [{"class": n, "f1": round(f, 4), "support": s} for n, f, s in per_class_f1[-5:]],
    }

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_PATH, "w") as f:
        json.dump(report, f, indent=2)

    print("\n" + "=" * 60)
    print("RESULTS (PlantVillage test split -- NOT real-world)")
    print("=" * 60)
    print(f"Top-1 accuracy      : {accuracy*100:.2f}%")
    print(f"Top-5 accuracy      : {top5_acc*100:.2f}%")
    print(f"Macro F1            : {macro_f1:.4f}")
    print(f"Expected Calib Error: {ece_result['ece']:.4f}  (confirms confidence is NOT calibrated)")
    print(f"OOD-gate false-refusal rate on in-distribution data: {ood_false_refusal_rate*100:.2f}%")
    print(f"\nWorst 5 classes by F1:")
    for n, f_score, s in per_class_f1[:5]:
        print(f"  {f_score:.3f}  {n}  (n={s})")
    print(f"\nFull report saved to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
