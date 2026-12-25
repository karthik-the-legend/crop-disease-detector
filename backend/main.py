# ================================================================
# backend\main.py
# FastAPI server — 5 endpoints exposing the multimodal pipeline
# Run: uvicorn backend.main:app --reload --port 8000
# ================================================================
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import threading
from contextlib import asynccontextmanager

from typing import List

from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from backend.multimodal_pipeline import MultimodalPipeline
from backend.voice_handler import transcribe_bytes, load_whisper_model
from backend.predict import load_model as load_cnn_model
from backend.models import (
    DiagnosisResponse, VoiceDiagnosisResponse, HealthResponse, MultiImageDiagnosisResponse,
    FieldSurveyResponse, ProgressionSnapshotRequest, ProgressionResponse, AdviceResponse,
)
from backend.progression import compare_progression, ProgressionSnapshot
from backend.config import (
    CLASS_NAMES_PATH,
    AGRI_PDF_DIR,
    MAX_UPLOAD_IMAGE_BYTES,
    MAX_UPLOAD_AUDIO_BYTES,
    MAX_MULTI_IMAGE_COUNT,
    LIGHTWEIGHT_SERVING,
    DISEASE_SEVERITY_MAP,
    SUPPORTED_LANGUAGES,
    BASE_DIR,
)
from typing import Optional


#  Model loading
#
# Models are loaded LAZILY, on the first request that needs them, rather than
# during startup. uvicorn does not bind the port until the lifespan startup
# block finishes, and this app's startup can take many minutes on a cold host:
# it downloads a 271MB CNN checkpoint, pulls two HuggingFace models
# (embeddings + reranker) and Whisper, then loads all of them. Hosts that
# expect a port within a short window (Render among them) treat that as a
# failed boot and kill the container -- producing a restart loop that never
# gets far enough to serve anything.
#
# Loading on demand means the port binds immediately and the host sees a
# healthy service, at the cost of a slower first request. EAGER_LOAD_MODELS=1
# restores the old pre-loading behaviour where startup time doesn't matter.
_pipeline = None
_pipeline_lock = threading.Lock()


def get_pipeline() -> MultimodalPipeline:
    """
    Return the shared MultimodalPipeline, building it on first use.

    Double-checked locking: FastAPI runs sync endpoints in a thread pool, so
    two concurrent first-requests could otherwise each construct a pipeline
    and load a second copy of every model into memory.
    """
    global _pipeline
    if _pipeline is None:
        with _pipeline_lock:
            if _pipeline is None:
                print("[Models] Loading pipeline on first use (CNN + FAISS + embeddings)...")
                load_cnn_model()
                _pipeline = MultimodalPipeline()
                print("[Models] Pipeline ready.")
    return _pipeline


_treatment = None


def get_treatment():
    """
    The treatment pipeline on its own, for GET /advice. The app diagnoses on
    the phone, so advice must not pay for loading the CNN.
    """
    global _treatment
    if _pipeline is not None:
        return _pipeline._treatment
    with _pipeline_lock:
        if _treatment is None:
            from backend.treatment_pipeline import TreatmentPipeline
            _treatment = TreatmentPipeline()
        return _treatment


def models_loaded() -> bool:
    """Whether the heavy models are resident. Never triggers a load."""
    return _pipeline is not None


#  Startup / Shutdown lifecycle
@asynccontextmanager
async def lifespan(app: FastAPI):
    if os.getenv("EAGER_LOAD_MODELS", "").strip() in ("1", "true", "True"):
        print("[Startup] EAGER_LOAD_MODELS set — loading everything before serving...")
        get_pipeline()
        if not LIGHTWEIGHT_SERVING:   # lightweight: voice goes to Groq, no local Whisper
            load_whisper_model()
        print("[Startup] All models loaded.")
    else:
        print("[Startup] Ready. Models will load on first use.")
    yield
    print("[Shutdown] Goodbye.")


app = FastAPI(
    title       = "Crop Disease Detector — Multimodal AI",
    description = (
        "CNN + Groq Vision + RAG treatment retrieval "
        "for 38 crop diseases in 4 Indian languages."
    ),
    version  = "1.0.0",
    lifespan = lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins  = ["*"],
    allow_methods  = ["*"],
    allow_headers  = ["*"],
)


#  POST /diagnose 
@app.post("/diagnose", response_model=DiagnosisResponse)
async def diagnose_image(
    image    : UploadFile = File(...),
    lang_code: str        = Query("en", description="hi/te/ta/kn/en"),
    explain  : bool       = Query(False, description="Also compute a Grad-CAM visual explanation (slower; for an expert/debug 'why this result' panel, not routine farmer use)"),
    temperature_c      : Optional[float] = Query(None, description="Section 26/72: optional weather reading you supply -- never fetched automatically"),
    humidity_pct       : Optional[float] = Query(None, description="Section 26/72: optional weather reading you supply -- never fetched automatically"),
    recent_rainfall_mm : Optional[float] = Query(None, description="Section 26/72: optional recent rainfall reading"),
):
    """Upload a crop leaf photo. Returns disease, severity, treatment in your language."""
    allowed = ["image/jpeg", "image/png", "image/jpg"]
    if image.content_type not in allowed:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported image type: {image.content_type}"
        )
    img_bytes = await image.read()
    if len(img_bytes) > MAX_UPLOAD_IMAGE_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Image exceeds the {MAX_UPLOAD_IMAGE_BYTES // (1024*1024)}MB upload limit."
        )
    return get_pipeline().diagnose(
        img_bytes, lang_code=lang_code, include_explanation=explain,
        temperature_c=temperature_c, humidity_pct=humidity_pct, recent_rainfall_mm=recent_rainfall_mm,
    )


#  POST /diagnose-multi
@app.post("/diagnose-multi", response_model=MultiImageDiagnosisResponse)
async def diagnose_multi_image(
    images    : List[UploadFile] = File(...),
    lang_code : str              = Query("en", description="hi/te/ta/kn/en"),
):
    """
    Upload multiple photos of the same plant (Section 16). Each is
    independently quality/OOD-gated; the result reflects how much they
    actually agreed, not an average confidence -- see backend/multi_image.py.
    """
    if not images:
        raise HTTPException(status_code=400, detail="At least one image is required.")
    if len(images) > MAX_MULTI_IMAGE_COUNT:
        raise HTTPException(
            status_code=400,
            detail=f"At most {MAX_MULTI_IMAGE_COUNT} images are allowed per request."
        )

    allowed = ["image/jpeg", "image/png", "image/jpg"]
    image_bytes_list = []
    filenames        = []
    for image in images:
        if image.content_type not in allowed:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported image type: {image.content_type}"
            )
        content = await image.read()
        if len(content) > MAX_UPLOAD_IMAGE_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"Image '{image.filename}' exceeds the {MAX_UPLOAD_IMAGE_BYTES // (1024*1024)}MB upload limit."
            )
        image_bytes_list.append(content)
        filenames.append(image.filename)

    return get_pipeline().diagnose_multi(image_bytes_list, filenames=filenames, lang_code=lang_code)


#  POST /diagnose-field
@app.post("/diagnose-field", response_model=FieldSurveyResponse)
async def diagnose_field_survey(
    images : List[UploadFile] = File(...),
):
    """
    Upload a batch of photos across a field (Section 56) -- unlike
    /diagnose-multi, these may be DIFFERENT plants. Returns a class-
    frequency breakdown of the batch, explicitly labeled as a sample
    statistic, not a field-wide prevalence estimate. No treatment/RAG
    call is made -- this is a survey, not a per-plant diagnosis.
    """
    if not images:
        raise HTTPException(status_code=400, detail="At least one image is required.")

    allowed = ["image/jpeg", "image/png", "image/jpg"]
    image_bytes_list = []
    filenames        = []
    for image in images:
        if image.content_type not in allowed:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported image type: {image.content_type}"
            )
        content = await image.read()
        if len(content) > MAX_UPLOAD_IMAGE_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"Image '{image.filename}' exceeds the {MAX_UPLOAD_IMAGE_BYTES // (1024*1024)}MB upload limit."
            )
        image_bytes_list.append(content)
        filenames.append(image.filename)

    return get_pipeline().diagnose_field(image_bytes_list, filenames=filenames)


#  POST /compare-progression
@app.post("/compare-progression", response_model=ProgressionResponse)
async def compare_progression_endpoint(
    earlier : ProgressionSnapshotRequest,
    later   : ProgressionSnapshotRequest,
):
    """
    Compare two prior /diagnose results for the same plant over time
    (Section 55) -- e.g. before and after treatment. Takes the two
    diagnoses' own summaries (disease/severity/confidence), not raw
    images; nothing is re-run through the CNN. See backend/progression.py
    for why this compares structured outputs rather than image pixels.
    """
    result = compare_progression(
        ProgressionSnapshot(**earlier.model_dump()),
        ProgressionSnapshot(**later.model_dump()),
    )
    return ProgressionResponse(verdict=result.verdict.value, explanation=result.explanation, caveat=result.caveat)


#  POST /diagnose-voice
@app.post("/diagnose-voice", response_model=VoiceDiagnosisResponse)
async def diagnose_with_voice(
    image: UploadFile = File(...),
    audio: UploadFile = File(...),
):
    """
    Upload crop image + voice note.
    Whisper transcribes voice and detects language automatically.
    """
    audio_allowed = [
        "audio/mpeg", "audio/wav", "audio/ogg",
        "audio/mp4", "audio/x-m4a", "audio/mp3",
    ]
    if audio.content_type not in audio_allowed:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported audio type: {audio.content_type}"
        )

    img_bytes   = await image.read()
    audio_bytes = await audio.read()
    if len(img_bytes) > MAX_UPLOAD_IMAGE_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Image exceeds the {MAX_UPLOAD_IMAGE_BYTES // (1024*1024)}MB upload limit."
        )
    if len(audio_bytes) > MAX_UPLOAD_AUDIO_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Audio exceeds the {MAX_UPLOAD_AUDIO_BYTES // (1024*1024)}MB upload limit."
        )
    ext = "." + audio.filename.split(".")[-1]

    # Transcribe voice  detect language. A transcription failure (Groq down or
    # rate-limited, undecodable audio) degrades to an English diagnosis of the
    # photo with an empty transcript rather than failing the whole request.
    try:
        transcript_data = transcribe_bytes(audio_bytes, ext)
    except Exception as e:
        print(f"[Voice] Transcription failed ({type(e).__name__}: {e}); diagnosing the photo in English.")
        transcript_data = {"text": "", "language": "unknown", "lang_code": "en"}
    lang_code       = transcript_data["lang_code"]

    # Run diagnosis in detected language
    base_result = get_pipeline().diagnose(img_bytes, lang_code=lang_code)

    return VoiceDiagnosisResponse(
        **base_result.model_dump(),
        transcript          = transcript_data["text"],
        transcript_language = transcript_data["language"],
    )


#  GET /diseases 
@app.get("/diseases")
async def list_diseases():
    """List all 38 crop disease classes the CNN can detect."""
    if not CLASS_NAMES_PATH.exists():
        # Return from config if file not found
        from backend.config import DISEASE_SEVERITY_MAP
        names = list(DISEASE_SEVERITY_MAP.keys())
        return {"diseases": names, "count": len(names)}

    with open(CLASS_NAMES_PATH) as f:
        names = json.load(f)
    return {"diseases": names, "count": len(names)}


#  GET /advice
@app.get("/advice", response_model=AdviceResponse)
def advice(
    disease   : str = Query(..., max_length=80, description="Class name, e.g. Tomato___Late_blight"),
    lang_code : str = Query("en", description="hi/te/ta/kn/en"),
):
    """
    Document-grounded treatment advice for a disease name. Used by the app in
    app/, which runs the photo check on the phone and sends only this name.
    A plain `def`: retrieval and the LLM call block, so FastAPI must run it in
    its thread pool rather than on the event loop.
    """
    # Only known classes reach the LLM prompt -- never free text from a client.
    if disease not in DISEASE_SEVERITY_MAP:
        raise HTTPException(status_code=404, detail="Unknown disease class.")
    if lang_code not in SUPPORTED_LANGUAGES:
        raise HTTPException(status_code=400, detail="Unsupported language.")
    r = get_treatment().ask(disease, language=SUPPORTED_LANGUAGES[lang_code])
    return AdviceResponse(disease=disease, status=r["status"], treatment=r["treatment"], sources=r["sources"])


#  GET /health
@app.get("/health", response_model=HealthResponse)
async def health_check():
    """
    Liveness check for the frontend and for the host's health probe.

    Deliberately cheap: it reports whether models are resident but never
    loads them. A health probe that triggered a multi-minute model load
    would time out and get the container killed -- the very failure the
    lazy loading above exists to avoid.

    cnn_loaded was previously hard-coded True regardless of reality; it now
    reflects actual state, so "ok" with cnn_loaded=false legitimately means
    "serving, models not warmed yet".
    """
    loaded = models_loaded()
    return HealthResponse(
        status       = "ok",
        cnn_loaded   = loaded,
        rag_loaded   = loaded,
        serving_mode = "lightweight" if LIGHTWEIGHT_SERVING else "full",
    )


#  GET /sources 
@app.get("/sources")
async def list_sources():
    """List agricultural PDFs in the knowledge base."""
    pdfs = sorted(AGRI_PDF_DIR.glob("*.pdf"))
    return {
        "sources": [p.name for p in pdfs],
        "count"  : len(pdfs),
    }


#  The app itself (app/dist, built with `npm run build`). Mounted last so every
#  API route above wins; absent on an API-only deployment.
_APP_DIR = BASE_DIR / "app" / "dist"
if _APP_DIR.is_dir():
    from fastapi.staticfiles import StaticFiles
    app.mount("/", StaticFiles(directory=_APP_DIR, html=True), name="app")
