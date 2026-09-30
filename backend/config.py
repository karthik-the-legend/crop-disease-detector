# ================================================================
# backend\config.py
# ALL constants — never hardcode values in other files
# ================================================================
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

#  Paths 
BASE_DIR           = Path(__file__).parent.parent
AGRI_PDF_DIR       = BASE_DIR / "data" / "agri_pdfs"
VECTORSTORE_DIR    = BASE_DIR / "vectorstore"
LOGS_DIR           = BASE_DIR / "logs"
MODEL_PATH         = BASE_DIR / "models" / "best_model.pth"
CLASS_NAMES_PATH   = BASE_DIR / "data" / "class_names.json"

VECTORSTORE_DIR.mkdir(exist_ok=True)
LOGS_DIR.mkdir(exist_ok=True)

# The trained checkpoint is 271MB -- too large for a normal GitHub push and
# not committed to this repo (models/*.pth is gitignored). On a host with
# ephemeral disk (e.g. Render's free tier), predict.py downloads it from here
# on first startup if MODEL_PATH doesn't already exist. Override via the
# MODEL_DOWNLOAD_URL env var if you host the checkpoint somewhere else.
MODEL_DOWNLOAD_URL = os.getenv(
    "MODEL_DOWNLOAD_URL",
    "https://drive.google.com/uc?id=1uTMU4NsYLAO2vhqqLR6u7rQ2KZ66pgXk",
)

#  Lightweight serving (Render free plan, 512MB)
# `import torch` + torchvision + transformers alone hold ~380MB, so the full
# stack can't serve a single diagnosis in 512MB. With LIGHTWEIGHT_SERVING=1
# the API never imports torch:
#   - the CNN runs on ONNX Runtime (ONNX_MODEL_PATH, exported from the same
#     checkpoint at build time by prefetch_models.py -- identical outputs)
#   - Grad-CAM comes from the same ONNX model's layer4 output (exactly CAM,
#     which equals Grad-CAM for this architecture; see gradcam.py)
#   - treatment retrieval is read from RETRIEVAL_CACHE_PATH, precomputed per
#     disease with the full embeddings + reranker (see retrieval_cache.py)
#   - voice is transcribed by Groq's hosted Whisper instead of a local model
# Off by default: local development and bigger hosts run the torch stack.
LIGHTWEIGHT_SERVING = os.getenv("LIGHTWEIGHT_SERVING", "").strip() in ("1", "true", "True")
ONNX_MODEL_PATH      = BASE_DIR / "models" / "best_model.onnx"
RETRIEVAL_CACHE_PATH = VECTORSTORE_DIR / "retrieval_cache.json"
GROQ_WHISPER_MODEL   = "whisper-large-v3-turbo"

#  API Keys 
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY not found in .env file")

#  Embedding Model 
# Change this line in config.py
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

#  RAG Chunking
# 250 words (not 300 like Aarogya AI)
# Agricultural PDFs are denser — pesticide dosages must stay
# together in one chunk, not split across two
CHUNK_SIZE      = 250
CHUNK_OVERLAP   = 40
# Final passages returned/cited, after reranking (Phase 3). Raised from 3 to 5
# after finding the general-purpose ms-marco cross-encoder (trained on natural-
# language passage relevance) can rank flowing prose above terse tabular
# dosage rows — even when the table row is the more useful passage. A live
# check found the correct "Tomato Early Blight, Mancozeb 40%+Azoxystrobin 7%,
# 600g+105g/500L" dosage row demoted from FAISS's #1 to reranked #4; keeping
# 5 passages instead of 3 keeps it in context. See Phase 3 summary.
TOP_K_RETRIEVAL = 5

#  RAG Retrieval — Candidate + Rerank (Phase 3 — RAG Safety)
# Retrieve a wide candidate pool from FAISS (cheap, coarse), then let a
# cross-encoder (reranker.py) judge relevance jointly per (query, chunk)
# pair and keep only TOP_K_RETRIEVAL of them (Section 27/29).
RERANK_CANDIDATE_K = 15
RERANKER_MODEL      = "cross-encoder/ms-marco-MiniLM-L-6-v2"
# Minimum sigmoid-normalized reranker score (0-1) a query's BEST passage
# must clear before we let the LLM generate a treatment at all (Section 28).
# Spot-checked (not a full labeled benchmark) against 10 real queries: genuine
# disease-treatment queries scored 0.49-0.98, while out-of-scope queries
# (car repair, smartphone cameras) and adjacent-but-irrelevant agricultural
# queries (cattle vaccination, rice irrigation) scored 0.0001-0.02 — a wide,
# clean gap. 0.15 sits in that gap. Revisit with a real labeled relevance
# benchmark before trusting this at the edges (see Phase 3 summary).
MIN_EVIDENCE_SCORE  = 0.15

#  Treatment Safety (Phase 4) — shared between translate.py (protects these
# terms from translation) and treatment_facts.py (verifies the LLM actually
# named a pesticide/dosage that exists in the retrieved evidence, rather
# than trusting its output on the strength of prompt wording alone).
KNOWN_PESTICIDES = [
    "Mancozeb", "Chlorothalonil", "Copper Oxychloride", "Metalaxyl",
    "Captan", "Carbendazim", "Propiconazole", "Tebuconazole",
    "Fenamidone", "Cymoxanil", "Iprodione", "Thiram",
    "Streptocycline", "Kasugamycin", "Bordeaux Mixture",
    "Azoxystrobin", "Propineb", "Ridomil", "Chlorpyrifos",
]
# Units are listed LONGEST-FIRST and guarded by a "not followed by a letter"
# lookahead. Both matter: with the old short-first order, "3.0 g/litre" matched
# only the prefix "g/l", and worse, "100 gal" matched the bare "g" of "gal" and
# was read as a 100-gram dose. Alternation returns the first match, so a longer
# unit has to be tried before a shorter one that prefixes it.
DOSAGE_REGEX_PATTERN = (
    r'\d+\.?\d*\s*(?:g/litre|ml/litre|kg/ha|ml/ha|g/l|ml/l|ppm|lbs?|gms?|kg|g|ml|%)(?![A-Za-z])'
)

# A bare number, with no unit attached. Needed because agricultural PDFs put
# the unit in a table's COLUMN HEADER ("Fungicide and lbs/100 gals") and then
# list bare values ("Maneb, 1.5"). See treatment_facts.py for how this is used
# -- it widens what counts as "present in the source", never what counts as a
# dosage claim.
BARE_NUMBER_REGEX_PATTERN = r'\d+\.?\d*'

#  LLM
LLM_MODEL       = "openai/gpt-oss-120b"   # Groq model for text (llama-3.3-70b-versatile was retired)
VISION_MODEL    = "meta-llama/llama-4-scout-17b-16e-instruct"  # Groq vision model
LLM_TEMPERATURE = 0.1   # near-zero: pesticide advice must be factual
LLM_MAX_TOKENS  = 900
# gpt-oss-120b is a reasoning model — its hidden chain-of-thought counts against
# max_tokens. Without capping effort, reasoning alone can consume the whole
# budget and leave zero tokens for the actual answer (finish_reason "length",
# empty content). "low" leaves enough headroom for the real response.
LLM_REASONING_EFFORT = "low"

# Groq's free tier caps tokens-per-minute; a 429 used to surface to the farmer
# as an HTTP 500. Retry briefly (honouring the wait Groq states) before giving
# up, then fail safe with a message rather than a crash.
GROQ_MAX_RETRIES      = 3
GROQ_RETRY_BASE_SECONDS = 2.0

#  CNN Confidence Thresholds
CNN_CONFIDENCE_HIGH = 0.85  # above this: trust CNN, skip vision check
CNN_CONFIDENCE_LOW  = 0.40  # below this: warn user about low confidence

#  Image Quality Gate (Phase 2 — Vision Safety)
# Reject before running the CNN at all if the photo itself is unusable.
# Thresholds are heuristic starting points, not empirically tuned — revisit
# once real farmer-photo feedback is available (see Section 65 of the
# upgrade plan: PlantVillage-tuned thresholds may not transfer).
MIN_IMAGE_WIDTH   = 128
MIN_IMAGE_HEIGHT  = 128
BLUR_VARIANCE_MIN = 25.0    # Laplacian-variance floor; below this, image is likely out of focus
BRIGHTNESS_MIN    = 25.0    # mean grayscale 0-255; below this, image is likely too dark
BRIGHTNESS_MAX    = 235.0   # above this, image is likely blown out / overexposed
GREEN_RATIO_MIN   = 0.12    # fraction of pixels in a green-ish hue band; a crude, unvalidated
                            # proxy for "a plant is probably in frame" — NOT a trained leaf
                            # detector. Deliberately lenient (leaves range from pale yellow-green
                            # to deep blue-green, and disease can discolor large areas) so it only
                            # catches clearly leaf-free photos (people, walls, documents, skies).

#  OOD / Unknown Detection (Phase 2 — Vision Safety)
# Practical proxy for out-of-distribution / uncertain predictions: max-softmax
# confidence + top1-vs-top2 margin + entropy of the full 38-class distribution
# (Hendrycks & Gimpel-style MSP baseline). This is NOT a trained OOD detector —
# it is a cheap, deployable heuristic appropriate to the current single-model
# constraints. Do not describe predictions gated by this as "calibrated".
OOD_CONFIDENCE_MIN = 0.50   # below this raw top-1 softmax, do not assert a disease
OOD_MARGIN_MIN     = 0.15   # below this (top1 - top2), the model is torn between two classes
OOD_ENTROPY_MAX    = 2.0    # above this (nats, over 38 classes; max possible ≈ ln(38) ≈ 3.64),
                            # the distribution is too spread out to trust

#  Upload limits (Section 74 — no cap existed before this)
MAX_UPLOAD_IMAGE_BYTES = 10 * 1024 * 1024   # 10 MB — generous for a phone photo
MAX_UPLOAD_AUDIO_BYTES = 25 * 1024 * 1024   # 25 MB — a few minutes of voice note
MAX_MULTI_IMAGE_COUNT  = 5                  # /diagnose-multi (Section 16) — enough for a few angles, bounds per-request compute

#  Whisper
WHISPER_MODEL_SIZE = "base"

#  Languages 
SUPPORTED_LANGUAGES = {
    "hi": "Hindi",
    "te": "Telugu",
    "ta": "Tamil",
    "kn": "Kannada",
    "en": "English",
}

#  Severity constants
SEVERITY_CRITICAL = "critical"
SEVERITY_MODERATE = "moderate"
SEVERITY_MILD     = "mild"
SEVERITY_UNKNOWN  = "unknown"   # image quality/OOD gate refused a diagnosis — never a neural guess

#  Disease Severity Map — all 38 PlantVillage classes 
# CRITICAL : high spread rate, can wipe out entire crop quickly
# MODERATE : manageable with treatment applied within 48 hours
# MILD     : slow spread, low immediate risk, monitor and act
DISEASE_SEVERITY_MAP = {
    "Tomato___Bacterial_spot"                           : SEVERITY_CRITICAL,
    "Tomato___Late_blight"                              : SEVERITY_CRITICAL,
    # These two keys previously used "__" and a different spelling
    # ("Tomato__Tomato_YellowLeaf__Curl_Virus") than the class names the model
    # actually predicts, so the lookup never matched and BOTH silently fell
    # through to the MODERATE default -- a real critical-severity downgrade,
    # exactly what this rule-based table exists to prevent. Keys now match
    # data/class_names.json verbatim; a test enforces that going forward.
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus"            : SEVERITY_CRITICAL,
    "Tomato___Tomato_mosaic_virus"                      : SEVERITY_CRITICAL,
    "Potato___Late_blight"                              : SEVERITY_CRITICAL,
    "Orange___Haunglongbing_(Citrus_greening)"          : SEVERITY_CRITICAL,
    "Grape___Black_rot"                                 : SEVERITY_CRITICAL,
    "Corn_(maize)___Northern_Leaf_Blight"               : SEVERITY_CRITICAL,
    # "Apple___Fire_blight" was listed here but is NOT one of the 38 classes
    # this model can predict, so the entry was dead. The real, unmapped Apple
    # class is Black_rot; it is recorded as MODERATE, which is the severity it
    # already received in practice via the default, so this makes existing
    # behaviour explicit rather than changing it. Flagged for agronomist
    # review -- this particular assignment is not one this codebase can
    # source from the ICAR/FAO documents it has.
    "Apple___Black_rot"                                 : SEVERITY_MODERATE,
    "Tomato___Early_blight"                             : SEVERITY_MODERATE,
    "Tomato___Septoria_leaf_spot"                       : SEVERITY_MODERATE,
    "Tomato___Spider_mites Two-spotted_spider_mite"     : SEVERITY_MODERATE,
    "Tomato___Target_Spot"                              : SEVERITY_MODERATE,   # was "Tomato__Target_Spot" -- never matched
    "Potato___Early_blight"                             : SEVERITY_MODERATE,
    "Apple___Apple_scab"                                : SEVERITY_MODERATE,
    "Apple___Cedar_apple_rust"                          : SEVERITY_MODERATE,
    "Cherry_(including_sour)___Powdery_mildew"          : SEVERITY_MODERATE,
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": SEVERITY_MODERATE,
    "Corn_(maize)___Common_rust_"                       : SEVERITY_MODERATE,
    "Grape___Esca_(Black_Measles)"                      : SEVERITY_MODERATE,
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)"        : SEVERITY_MODERATE,
    "Peach___Bacterial_spot"                            : SEVERITY_MODERATE,
    "Pepper,_bell___Bacterial_spot"                     : SEVERITY_MODERATE,
    "Squash___Powdery_mildew"                           : SEVERITY_MODERATE,
    "Strawberry___Leaf_scorch"                          : SEVERITY_MODERATE,
    "Tomato___Leaf_Mold"                                : SEVERITY_MILD,
    "Apple___healthy"                                   : SEVERITY_MILD,
    "Blueberry___healthy"                               : SEVERITY_MILD,
    "Cherry_(including_sour)___healthy"                 : SEVERITY_MILD,
    "Corn_(maize)___healthy"                            : SEVERITY_MILD,
    "Grape___healthy"                                   : SEVERITY_MILD,
    "Peach___healthy"                                   : SEVERITY_MILD,
    "Pepper,_bell___healthy"                            : SEVERITY_MILD,
    "Potato___healthy"                                  : SEVERITY_MILD,
    "Raspberry___healthy"                               : SEVERITY_MILD,
    "Soybean___healthy"                                 : SEVERITY_MILD,
    "Strawberry___healthy"                              : SEVERITY_MILD,
    "Tomato___healthy"                                  : SEVERITY_MILD,
}
