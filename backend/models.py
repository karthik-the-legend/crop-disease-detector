# ================================================================
# backend\models.py
# Pydantic schemas for all FastAPI request/response types
# ================================================================
from pydantic import BaseModel
from typing import List, Optional
from enum import Enum


class SeverityLevel(str, Enum):
    MILD     = "mild"
    MODERATE = "moderate"
    CRITICAL = "critical"
    UNKNOWN  = "unknown"


class Source(BaseModel):
    source  : str   # "01_icar_tomato_diseases.pdf"
    page    : int   # 0-indexed page number
    content : str   # first 200 chars of chunk

    # Phase 3 (RAG Safety) — derived from the filename only (see
    # backend/source_metadata.py); organization is None when it can't be
    # identified, never guessed.
    organization : Optional[str] = None
    source_tier  : Optional[int] = None
    category     : Optional[str] = None


class TopPrediction(BaseModel):
    disease    : str
    confidence : float


class ImageQualityInfo(BaseModel):
    """Phase 2 (Vision Safety) — see backend/image_quality.py."""
    is_acceptable : bool
    blur_variance : float
    brightness    : float
    green_ratio   : float
    reasons       : List[str] = []


class DiagnosisResponse(BaseModel):
    disease_name       : str
    confidence         : float
    severity           : str                  # "mild"/"moderate"/"critical"/"unknown"
    top3               : List[TopPrediction]
    is_healthy         : bool
    gemini_explanation : Optional[str] = None # vision model explanation
    treatment          : str                  # RAG-grounded treatment text
    sources            : List[Source]         # which PDFs cited
    latency_ms         : int
    lang_code          : str  = "en"
    low_confidence     : bool = False

    # Phase 2 (Vision Safety) additions — all optional so existing clients
    # that only read the fields above keep working unchanged.
    status                 : str = "known_disease"   # "known_disease" / "healthy" / "unknown"
    top5                   : List[TopPrediction] = []
    margin                 : Optional[float] = None
    entropy                : Optional[float] = None
    calibrated_confidence  : Optional[float] = None  # always None until calibration is implemented — do not treat `confidence` as calibrated
    image_quality          : Optional[ImageQualityInfo] = None

    # Phase 3 (RAG Safety) additions. `status` above is about the IMAGE/CNN
    # diagnosis (known_disease/healthy/unknown); `evidence_status` is a
    # separate, independent judgement about whether the TREATMENT text is
    # actually grounded in retrieved sources. A disease can be confidently
    # identified (status="known_disease", severity computed as normal) while
    # evidence_status="insufficient_evidence" -- severity is deterministic
    # and doesn't depend on whether we found sourced treatment guidance;
    # only the treatment text and sources are withheld in that case.
    evidence_confidence    : Optional[float] = None   # sigmoid-normalized cross-encoder score (0-1)
    evidence_status        : Optional[str] = None     # "healthy" / "supported" / "insufficient_evidence" / "unsupported_claim"

    # Phase 5 (Multimodal UX) addition — base64-encoded PNG Grad-CAM overlay
    # (Section 15/51), only populated when the request opted in via
    # include_explanation=True. This is a transparency/debugging aid, NOT
    # proof the diagnosis is correct — never present it as such in the UI.
    gradcam_image_base64   : Optional[str] = None

    # Phase 6 (Advanced Agriculture) additions.
    # Section 71 — machine-readable human-in-the-loop signal (see
    # backend/escalation.py) instead of leaving callers to regex-parse
    # prose across 5 languages to decide whether to flag a case.
    requires_escalation    : bool = False
    escalation_reason      : Optional[str] = None
    # Section 26/72 — only populated when the request supplied weather
    # readings (temperature_c & humidity_pct query params); never calls a
    # live weather service. See backend/weather_risk.py.
    weather_risk           : Optional[str] = None   # "low"/"moderate"/"high"/"not_applicable"/"insufficient_data"
    weather_risk_reason    : Optional[str] = None


class VoiceDiagnosisResponse(DiagnosisResponse):
    transcript          : str  # Whisper transcription of farmer voice
    transcript_language : str  # detected language code


class PerImageResult(BaseModel):
    """Phase 5 (Multimodal UX, Section 16) — one uploaded image's own, independent read."""
    filename     : Optional[str] = None
    disease_name : str
    confidence   : float
    status       : str   # "known_disease" / "healthy" / "unknown"


class MultiImageDiagnosisResponse(DiagnosisResponse):
    """
    Result of /diagnose-multi. Extends DiagnosisResponse with the per-image
    breakdown and how much the images agreed — see backend/multi_image.py.
    Deliberately NOT a blind average of confidences: `consistency` and
    `agreement_ratio` reflect a majority vote among images that each
    independently passed the quality/OOD gate, not an averaged probability.
    """
    per_image_results : List[PerImageResult]
    agreement_ratio    : float
    consistency        : str   # "High" / "Moderate" / "Uncertain" / "No valid images"
    valid_image_count  : int
    total_image_count  : int


class ProgressionSnapshotRequest(BaseModel):
    """One prior diagnosis to compare — see backend/progression.py (Section 55)."""
    disease_name : str
    severity     : str
    confidence   : float
    is_healthy   : bool
    date         : Optional[str] = None


class ProgressionResponse(BaseModel):
    verdict     : str   # "improving" / "worsening" / "stable" / "uncertain"
    explanation : str
    caveat      : str


class FieldSurveyResponse(BaseModel):
    """Result of /diagnose-field — see backend/field_survey.py (Section 56)."""
    total_images         : int
    valid_image_count    : int
    unknown_image_count  : int
    class_counts         : dict
    affected_image_ratio : float
    caveat               : str
    per_image_results    : List[PerImageResult]


class HealthResponse(BaseModel):
    status     : str
    cnn_loaded : bool
    rag_loaded : bool
    version    : str = "1.0.0"
    # "lightweight" (ONNX, torch-free -- config.LIGHTWEIGHT_SERVING) or "full"
    serving_mode: str = "full"
    # GET /advice exists on this server; the app only offers it when this is set
    advice     : bool = True


class ErrorResponse(BaseModel):
    error   : str
    message : str
    detail  : Optional[str] = None


class AdviceResponse(BaseModel):
    """GET /advice — treatment text for a disease the app already diagnosed on the device."""
    disease   : str
    status    : str            # same values as DiagnosisResponse.evidence_status
    treatment : str
    sources   : List[Source]
