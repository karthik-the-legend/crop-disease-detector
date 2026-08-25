# ================================================================
# backend\multimodal_pipeline.py
# Orchestrates all 9 stages of the multimodal diagnosis pipeline
# Input : image bytes + language code
# Output: DiagnosisResponse (disease, severity, treatment, sources)
# ================================================================
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import base64
import io
import time
from typing import List, Optional

from PIL import Image

from backend.gemini_vision import explain_with_vision
from backend.severity_classifier import classify_severity
from backend.treatment_pipeline import TreatmentPipeline
from backend.translate import from_english
from backend.models import (
    DiagnosisResponse, TopPrediction, Source, ImageQualityInfo,
    MultiImageDiagnosisResponse, PerImageResult, FieldSurveyResponse,
)
from backend.config import SUPPORTED_LANGUAGES, SEVERITY_UNKNOWN
from backend.predict import predict as predict_disease
from backend.image_quality import check_image_quality, quality_failure_message
from backend.ood_detection import assess_prediction, DiagnosisStatus, UNKNOWN_MESSAGE, build_low_margin_message
from backend.gradcam import generate_gradcam
from backend.multi_image import aggregate_diagnoses, PerImageDiagnosis, UNCERTAIN_MULTI_IMAGE_MESSAGE
from backend.field_survey import summarize_field_survey
from backend.escalation import decide_escalation
from backend.weather_risk import assess_weather_risk


class MultimodalPipeline:
    """
    Orchestrates the complete multimodal crop disease diagnosis.
    All heavy models are loaded once at startup — not per request.

    Usage:
        pipeline = MultimodalPipeline()
        result   = pipeline.diagnose(image_bytes, lang_code="te")
        print(result.disease_name, result.treatment)
    """

    def __init__(self):
        print("[MultimodalPipeline] Loading TreatmentPipeline (FAISS + Groq)...")
        self._treatment = TreatmentPipeline()
        print("[MultimodalPipeline] Ready.")

    def _refuse(self, message: str, lang_code: str, t0: float, image_quality: Optional[ImageQualityInfo],
                top5_objs: list, confidence: float, margin: Optional[float], entropy: Optional[float]) -> DiagnosisResponse:
        """
        Build a response that refuses to assert a diagnosis (Section 81 of the
        upgrade plan: "do not turn uncertainty into confidence"). Used both
        when the photo itself is unusable and when the CNN's own output is
        too uncertain to trust (see image_quality.py / ood_detection.py).
        Deliberately skips severity classification, RAG retrieval, and the
        LLM call entirely — there is nothing to ground a treatment in, and
        no reason to spend a Groq call on a case we're not going to answer.
        """
        text = from_english(message, lang_code) if lang_code != "en" else message
        escalation = decide_escalation(
            status=DiagnosisStatus.UNKNOWN.value, evidence_status=None, severity=SEVERITY_UNKNOWN, low_confidence=True
        )
        return DiagnosisResponse(
            disease_name          = "Unknown",
            confidence            = confidence,
            severity              = SEVERITY_UNKNOWN,
            top3                  = top5_objs[:3],
            is_healthy            = False,
            gemini_explanation    = None,
            treatment             = text,
            sources               = [],
            latency_ms            = round((time.time() - t0) * 1000),
            lang_code             = lang_code,
            low_confidence        = True,
            status                = DiagnosisStatus.UNKNOWN.value,
            top5                  = top5_objs,
            margin                = margin,
            entropy               = entropy,
            calibrated_confidence = None,
            image_quality         = image_quality,
            requires_escalation   = escalation.requires_escalation,
            escalation_reason     = escalation.reason,
        )

    def diagnose(
        self,
        image_bytes: bytes,
        lang_code  : str = "en",
        disease_name: Optional[str] = None,
        confidence  : Optional[float] = None,
        top3        : Optional[list]  = None,
        is_healthy  : Optional[bool]  = None,
        low_conf    : Optional[bool]  = None,
        include_explanation: bool = False,
        temperature_c      : Optional[float] = None,
        humidity_pct       : Optional[float] = None,
        recent_rainfall_mm : Optional[float] = None,
    ) -> DiagnosisResponse:
        """
        Full pipeline for a single crop image.

        Stage 1 : image bytes received
        Stage 2 : image quality gate -> CNN -> OOD/unknown gate (predict.py,
                  image_quality.py, ood_detection.py handle the CNN path;
                  callers may instead pass a pre-computed result directly,
                  which skips all of Stage 2's gating — used by tests/CLI)
        Stage 3 : Groq Vision confirms + explains (if confidence < 0.85)
        Stage 4 : classify_severity -> MILD / MODERATE / CRITICAL
        Stage 5 : TreatmentPipeline retrieves treatment from FAISS + Groq
        Stage 6 : Translate treatment to target language
        Stage 8 : weather-risk + escalation decision (Section 26/71/72)

        Args:
            image_bytes : Raw image bytes (JPEG/PNG)
            lang_code   : "en"/"hi"/"te"/"ta"/"kn"
            disease_name: CNN predicted class name (pre-computed result; bypasses gating)
            confidence  : CNN top-1 confidence (0.0-1.0)
            top3        : List of top-3 predictions
            is_healthy  : Whether plant is healthy
            temperature_c, humidity_pct, recent_rainfall_mm: optional caller-
                supplied weather readings (Section 26/72) -- never fetched
                from a live weather service. Omit any of them and
                weather_risk is simply not computed (not guessed).
            low_conf    : Whether confidence is below threshold
            include_explanation: compute a Grad-CAM heatmap (Section 15/51).
                Opt-in and off by default -- it's a second forward+backward
                pass on top of inference, and is meant for a "why this
                result?" / expert-mode panel, not every farmer-facing request.

        Returns:
            DiagnosisResponse with all fields populated
        """
        t0       = time.time()
        language = SUPPORTED_LANGUAGES.get(lang_code, "English")

        image_quality_obj = None
        top5_objs: list   = []
        margin, entropy   = None, None

        # Stage 2: run the CNN (with quality + OOD gating) when the caller
        # hasn't already supplied a result. Pre-supplied results (used by
        # tests and the CLI harness at the bottom of this file) skip gating
        # entirely — the caller is explicitly asserting what to test.
        if disease_name is None:
            image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            quality = check_image_quality(image)
            image_quality_obj = ImageQualityInfo(
                is_acceptable = quality.is_acceptable,
                blur_variance = quality.blur_variance,
                brightness    = quality.brightness,
                green_ratio   = quality.green_ratio,
                reasons       = quality.reasons,
            )
            if not quality.is_acceptable:
                return self._refuse(
                    quality_failure_message(quality), lang_code, t0,
                    image_quality_obj, [], 0.0, None, None,
                )

            cnn_result   = predict_disease(image_bytes)
            disease_name = cnn_result["disease"]
            confidence   = cnn_result["confidence"]
            top3         = cnn_result["top3"]
            is_healthy   = cnn_result["is_healthy"]
            low_conf     = cnn_result["low_confidence"]
            margin       = cnn_result["margin"]
            entropy      = cnn_result["entropy"]
            top5_objs    = [TopPrediction(**p) for p in cnn_result["top5"]]

            assessment = assess_prediction(confidence, margin, entropy, is_healthy)
            if assessment.status == DiagnosisStatus.UNKNOWN:
                # Section 23: when a low margin between the top two classes is
                # the ONLY problem (not also low confidence or high entropy),
                # a targeted follow-up is more useful than the generic refusal.
                if assessment.failed_checks == ["low_margin"]:
                    message = build_low_margin_message(cnn_result["top5"])
                else:
                    message = UNKNOWN_MESSAGE
                return self._refuse(
                    message, lang_code, t0,
                    image_quality_obj, top5_objs, confidence, margin, entropy,
                )

        top3_objs = [TopPrediction(**p) for p in (top3 or [])]
        if not top5_objs:
            top5_objs = top3_objs
        is_healthy = is_healthy if is_healthy is not None else True
        low_conf   = low_conf   if low_conf   is not None else False
        status     = DiagnosisStatus.HEALTHY.value if is_healthy else DiagnosisStatus.KNOWN_DISEASE.value

        #  Stage 3: Groq Vision (only if confidence < 0.85)
        gemini_explanation = explain_with_vision(
            image_bytes, disease_name, confidence
        )

        #  Stage 4: Severity Classification
        sev_result = classify_severity(disease_name)

        #  Stage 5: RAG Treatment Retrieval (always in English)
        rag_result       = self._treatment.ask(disease_name, language="English")
        treatment_en     = rag_result["treatment"]
        sources_raw      = rag_result["sources"]
        evidence_score   = rag_result["evidence_score"]
        evidence_status  = rag_result["status"]

        #  Stage 6: Translate to farmer's language
        treatment = from_english(treatment_en, lang_code) if lang_code != "en" else treatment_en

        if gemini_explanation and lang_code != "en":
            gemini_explanation = from_english(gemini_explanation, lang_code)

        #  Stage 7 (opt-in): Grad-CAM visual explanation (Section 15/51)
        gradcam_image_base64 = None
        if include_explanation:
            try:
                png_bytes, _ = generate_gradcam(image_bytes)
                gradcam_image_base64 = base64.b64encode(png_bytes).decode("ascii")
            except Exception as e:
                # Transparency aid only -- never let it break a diagnosis
                # that otherwise succeeded, same pattern as gemini_vision.py.
                print(f"[GradCAM] Failed to generate ({e}) — omitting from response.")

        #  Stage 8: weather risk (only if weather was actually supplied) + escalation
        weather_result = assess_weather_risk(disease_name, temperature_c, humidity_pct, recent_rainfall_mm)
        escalation = decide_escalation(status, evidence_status, sev_result.level, low_conf)

        latency_ms = round((time.time() - t0) * 1000)

        return DiagnosisResponse(
            disease_name          = disease_name,
            confidence             = confidence,
            severity               = sev_result.level,
            top3                   = top3_objs,
            is_healthy             = is_healthy,
            gemini_explanation     = gemini_explanation,
            treatment              = treatment,
            sources                = [Source(**s) for s in sources_raw],
            latency_ms             = latency_ms,
            lang_code              = lang_code,
            low_confidence         = low_conf,
            status                 = status,
            top5                   = top5_objs,
            margin                 = margin,
            entropy                = entropy,
            calibrated_confidence  = None,
            image_quality          = image_quality_obj,
            evidence_confidence    = evidence_score,
            evidence_status        = evidence_status,
            gradcam_image_base64   = gradcam_image_base64,
            requires_escalation    = escalation.requires_escalation,
            escalation_reason      = escalation.reason,
            weather_risk           = weather_result.risk.value,
            weather_risk_reason    = weather_result.reason,
        )

    def _gate_images(self, images: List[bytes], filenames: Optional[List[Optional[str]]] = None) -> List[PerImageDiagnosis]:
        """
        Run the Stage 2 quality/CNN/OOD gate independently on each image.
        Shared by diagnose_multi() (Section 16 — same-plant consensus) and
        diagnose_field() (Section 56 — cross-plant frequency survey), which
        differ only in how they AGGREGATE these per-image results, not in
        how each image is individually gated.
        """
        filenames = filenames or [None] * len(images)
        per_image: List[PerImageDiagnosis] = []
        for img_bytes, filename in zip(images, filenames):
            image   = Image.open(io.BytesIO(img_bytes)).convert("RGB")
            quality = check_image_quality(image)
            if not quality.is_acceptable:
                per_image.append(PerImageDiagnosis(
                    filename=filename, disease_name="Unknown", confidence=0.0, status="unknown"
                ))
                continue

            cnn_result = predict_disease(img_bytes)
            assessment = assess_prediction(
                cnn_result["confidence"], cnn_result["margin"], cnn_result["entropy"], cnn_result["is_healthy"]
            )
            per_image.append(PerImageDiagnosis(
                filename     = filename,
                disease_name = cnn_result["disease"],
                confidence   = cnn_result["confidence"],
                status       = assessment.status.value,
            ))
        return per_image

    def diagnose_multi(
        self,
        images    : List[bytes],
        filenames : Optional[List[Optional[str]]] = None,
        lang_code : str = "en",
    ) -> MultiImageDiagnosisResponse:
        """
        Section 16 — diagnose from multiple photos of the same plant.

        Each image is independently quality-gated, classified, and
        OOD-gated (the exact same Stage 2 logic as diagnose(), not a
        separate lighter check) before any aggregation happens. Only
        images that produce a usable read vote on the outcome; if the
        votes don't form a real majority, the result is "uncertain"
        rather than an arbitrary pick (see backend/multi_image.py).

        On a clear consensus, the full severity/RAG/treatment pipeline
        runs ONCE for the consensus disease (not once per image) via
        diagnose()'s pre-computed-result bypass path.
        """
        t0 = time.time()
        per_image = self._gate_images(images, filenames)
        agg = aggregate_diagnoses(per_image)
        per_image_results = [
            PerImageResult(filename=r.filename, disease_name=r.disease_name, confidence=r.confidence, status=r.status)
            for r in agg.per_image
        ]

        if agg.is_uncertain:
            text = from_english(UNCERTAIN_MULTI_IMAGE_MESSAGE, lang_code) if lang_code != "en" else UNCERTAIN_MULTI_IMAGE_MESSAGE
            escalation = decide_escalation(
                status=DiagnosisStatus.UNKNOWN.value, evidence_status=None, severity=SEVERITY_UNKNOWN, low_confidence=True
            )
            return MultiImageDiagnosisResponse(
                disease_name          = "Unknown",
                confidence            = 0.0,
                severity              = SEVERITY_UNKNOWN,
                top3                  = [],
                is_healthy            = False,
                treatment             = text,
                sources               = [],
                latency_ms            = round((time.time() - t0) * 1000),
                lang_code             = lang_code,
                low_confidence        = True,
                status                = DiagnosisStatus.UNKNOWN.value,
                per_image_results     = per_image_results,
                agreement_ratio       = agg.agreement_ratio,
                consistency           = agg.consistency,
                valid_image_count     = agg.valid_image_count,
                total_image_count     = agg.total_image_count,
                requires_escalation   = escalation.requires_escalation,
                escalation_reason     = escalation.reason,
            )

        # Consensus confidence is the mean of the votes that actually agreed
        # with it -- a real statistic over the images that support this
        # disease, not an average across disagreeing images (Section 16
        # explicitly warns against blindly averaging).
        matching = [r.confidence for r in agg.per_image if r.disease_name == agg.consensus_disease and r.status != "unknown"]
        consensus_confidence = sum(matching) / len(matching)

        # Run the full pipeline once for the consensus, using the first
        # uploaded image as the representative photo for the Groq Vision
        # explanation step (an arbitrary but simple, disclosed choice).
        base = self.diagnose(
            images[0],
            lang_code    = lang_code,
            disease_name = agg.consensus_disease,
            confidence   = consensus_confidence,
            is_healthy   = "healthy" in agg.consensus_disease.lower(),
        )

        # diagnose()'s own latency_ms only covers that single call -- override
        # with the true end-to-end time including the per-image gating above.
        base_fields = base.model_dump()
        base_fields["latency_ms"] = round((time.time() - t0) * 1000)

        return MultiImageDiagnosisResponse(
            **base_fields,
            per_image_results = per_image_results,
            agreement_ratio   = agg.agreement_ratio,
            consistency       = agg.consistency,
            valid_image_count = agg.valid_image_count,
            total_image_count = agg.total_image_count,
        )

    def diagnose_field(
        self,
        images    : List[bytes],
        filenames : Optional[List[Optional[str]]] = None,
    ) -> FieldSurveyResponse:
        """
        Section 56 — survey a batch of photos across POSSIBLY DIFFERENT
        plants in a field and report a class-frequency breakdown, not a
        single consensus diagnosis (contrast with diagnose_multi(), which
        assumes all photos are the same plant). No treatment/RAG call is
        made here -- this is a sampling summary, not a per-plant diagnosis;
        a farmer who wants treatment for a specific plant should use
        /diagnose or /diagnose-multi on that plant's own photos.
        """
        per_image = self._gate_images(images, filenames)
        summary   = summarize_field_survey(per_image)
        return FieldSurveyResponse(
            total_images         = summary.total_images,
            valid_image_count    = summary.valid_image_count,
            unknown_image_count  = summary.unknown_image_count,
            class_counts         = summary.class_counts,
            affected_image_ratio = summary.affected_image_ratio,
            caveat                = summary.caveat,
            per_image_results     = [
                PerImageResult(filename=r.filename, disease_name=r.disease_name, confidence=r.confidence, status=r.status)
                for r in summary.per_image
            ],
        )


if __name__ == "__main__":
    import glob

    pipeline  = MultimodalPipeline()
    test_imgs = glob.glob("data/processed/test/**/*.jpg", recursive=True)[:3]

    if not test_imgs:
        test_imgs = glob.glob("data/**/*.jpg", recursive=True)[:3]

    if test_imgs:
        for img_path in test_imgs:
            with open(img_path, "rb") as f:
                img_bytes = f.read()

            disease = os.path.basename(os.path.dirname(img_path))
            result  = pipeline.diagnose(
                image_bytes  = img_bytes,
                lang_code    = "te",
                disease_name = disease,
                confidence   = 0.72,
                is_healthy   = "healthy" in disease.lower(),
            )
            print(f"\nDisease   : {result.disease_name}")
            print(f"Severity  : {result.severity}")
            print(f"Treatment : {result.treatment[:150]}")
            print(f"Sources   : {[s.source for s in result.sources]}")
            print(f"Latency   : {result.latency_ms}ms")
    else:
        # Test without real images
        print("\nNo images found — running with mock data\n")
        result = pipeline.diagnose(
            image_bytes  = b"mock",
            lang_code    = "te",
            disease_name = "Tomato___Early_blight",
            confidence   = 0.72,
            is_healthy   = False,
        )
        print(f"Disease   : {result.disease_name}")
        print(f"Severity  : {result.severity}")
        print(f"Treatment : {result.treatment[:200]}")
        print(f"Latency   : {result.latency_ms}ms")

        result2 = pipeline.diagnose(
            image_bytes  = b"mock",
            lang_code    = "en",
            disease_name = "Tomato___healthy",
            confidence   = 0.98,
            is_healthy   = True,
        )
        print(f"\nHealthy test — is_healthy: {result2.is_healthy}")
        print(f"Treatment : {result2.treatment}")
