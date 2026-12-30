# Crop Disease Detector 🌱

A multimodal agricultural decision-support tool: a farmer photographs (or describes by voice) a crop leaf, a ResNet-50 CNN identifies the likely disease, a rule-based system assigns severity, and a retrieval-augmented pipeline drafts treatment guidance grounded in real ICAR/FAO agricultural documents — in English, Hindi, Telugu, Tamil, or Kannada.

> **This system is a decision-support tool, not a substitute for a qualified agricultural professional.** It is explicitly designed to refuse a diagnosis or treatment recommendation rather than guess when the evidence is insufficient — see "Safety design" below. Always confirm serious or uncertain cases with a local agriculture officer or Krishi Vigyan Kendra (KVK).

## The farmer app (`app/`)

A phone app (installable web app, and an Android APK) that checks a leaf photo **on the phone, with no internet**. Nothing is uploaded.

1. Pick the crop, then take or choose a photo.
2. Dark, blurred, over-exposed or leafless photos are refused with a reason.
3. A 48-class EfficientNet-B0 ranks only the chosen crop's conditions, and says "strong match", "possible match" or "not sure". If the photo doesn't look like that crop at all, it says so.
4. The answer comes with what to do now, how to prevent it, a photo to compare against, a map of the area that led to the answer, and the free Kisan Call Centre number. The guide never gives pesticide doses.

5. More leaves of the same plant can be added; their scores are averaged. In a simulation on PlantDoc validation photos (random photos of the same class standing in for one plant), one leaf was right 76% of the time, three 85% and five 87%.
6. A refused photo can still be checked, but never as a "strong match". A crop that isn't covered leads to the Kisan Call Centre instead of a wrong answer.
7. "Good time to spray?" shows rain, wind and midday heat for today and tomorrow. This is the one screen that needs internet: it sends a position rounded to about 10 km to [Open-Meteo](https://open-meteo.com/) (free for non-commercial use, CC BY 4.0).

It also checks many photos of one field, keeps a history on the phone with filters and charts, opens a live camera with a hint about the picture, shows each crop as a plant that can be turned in 3D, gathers the steps for each sick plant in one "Do now" list, reminds the farmer to check a sick plant again, has a light and a dark screen, reads results aloud, and works in English, Hindi, Telugu, Tamil and Kannada. When the backend is reachable, an extra button asks it for the document-grounded advice below (`GET /advice`); only the disease name is sent.

```bash
cd app && npm install
npm run dev                  # http://localhost:5188
npm run build                # app/dist; the FastAPI server then serves it at /
npm test && npm run e2e      # content tests; real-browser tests (needs Edge)
npx impeccable detect <url>  # design checks; axe-core accessibility checks run inside e2e
npm run android              # sync into app/android, then: cd android && ./gradlew assembleDebug
npm run site                 # the website: puts the app and newest APK into ../site/dist, ready for any static host
npm run site:test            # website checks (layout, accessibility, links, slow network)
npm run e2e:model            # 45 photos must get exactly the answers saved in e2e/data/model.json
node scripts/logo.mjs        # remakes every icon and the opening screen from public/icons/mark.svg
```

### Accuracy on real-world photos

Measured on the 236 photos of [PlantDoc](https://github.com/pratikkayal/PlantDoc-Dataset)'s official test split, which training never saw. The app's figures come from the exact model file it ships (`training/results.json`).

| | Server ResNet-50 | App model |
|---|---|---|
| Right, any of all classes | 28.4% | **68.2%** |
| Right, once the crop is chosen | 56.4% | **83.1%** |

These two rows use all 236 photos, including 26 of crops the app does not offer (blueberry, raspberry, soybean), which have one possible answer and cannot be wrong. The figures quoted to farmers leave them out (`training/per_crop.py`):

- **81%** right once the crop is chosen (170 of 210); the ResNet-50 falls to 51%.
- **75%** on the sick leaves alone (109 of 146).
- "Strong match" was right in 123 of 142, so about 1 in 7 or 8 is wrong.
- Cherry, peach and strawberry had healthy leaves only, and orange has no real-world photos at all.
- PlantDoc's photos were collected from the internet by its authors. They are not photos we took in fields.

- On lab-style PlantVillage photos the app model scores 95.7% with the crop chosen; the ResNet-50 scores 99.79% there and is the better choice only for that kind of photo.
- Rice (99.5%) and cotton (95.0%) were tested on held-out photos from the same collections they were trained on, so expect lower in a new field.
- There were no healthy rice, orange or squash photos to train on. The app never says "strong match" for those crops and explains why.
- The guide text and translations have not been reviewed by an agronomist or by native speakers.

## System architecture

```
Farmer
  │
  ├─ Photo ──────────────► Image Quality Gate ──► ResNet-50 CNN ──► Confidence/OOD Gate
  │                         (blur/exposure/           (38 classes,        (max-softmax +
  │                          resolution/leaf            14 crops)          margin + entropy;
  │                          heuristic)                                   refuses rather
  │                                                                        than guesses)
  └─ Voice ──────────────► Whisper (auto language detection) ─────────────────┘
                                                        │
                                            Rule-based Severity Classifier
                                            (mild / moderate / critical / unknown —
                                             a neural model can never downgrade a
                                             hard-coded CRITICAL disease)
                                                        │
                                FAISS candidate retrieval (15) ──► Cross-encoder rerank (top 5)
                                                        │                     │
                                                        │          Evidence-score threshold
                                                        │          (refuses rather than guesses
                                                        │           when nothing relevant enough
                                                        │           was actually found)
                                                        ▼
                                        Groq LLM (context-grounded treatment text)
                                                        │
                                        Translation (pesticide names/dosages protected)
                                                        │
                                                  gTTS audio + farmer response
```

FastAPI backend (`backend/`) + Streamlit frontend (`frontend/streamlit_app.py`). Endpoints: `/diagnose`, `/diagnose-multi`, `/diagnose-field`, `/compare-progression`, `/diagnose-voice`, `/diseases`, `/sources`, `/health`.

## Safety design (Phase 2 of the ongoing upgrade)

The core product principle: **do not turn uncertainty into confidence.**

- **Image quality gate** (`backend/image_quality.py`) — rejects photos that are too blurry, too dark/bright, too low-resolution, or don't contain plant-like colour at all, *before* presenting any diagnosis. This is a lightweight heuristic (Laplacian-variance blur, brightness, a green-hue-band leaf proxy) — it is **not** a trained leaf/crop detector, and is not validated against real farmer photos yet.
- **Confidence/OOD gate** (`backend/ood_detection.py`) — even when the CNN produces an output, the system checks raw top-1 confidence, the margin between the top two predictions, and the entropy of the full 38-class distribution. If any of these look untrustworthy, the result is `status: "unknown"` with a message asking for another photo or a KVK referral — **never** the nearest guessed class. This is the Maximum-Softmax-Probability baseline (Hendrycks & Gimpel), a practical proxy appropriate to a single-model deployment, not a trained OOD detector.
- **No confidence inflation** — the `confidence` field is raw CNN softmax output. `calibrated_confidence` is always `null` until a real temperature-scaling calibration pass is done against the validation set (not yet implemented — see Limitations).
- **Severity stays rule-based** — `backend/severity_classifier.py` is a deterministic lookup table, deliberately not a second neural model, so a CRITICAL disease can never be silently downgraded by a probabilistic system.
- **Treatment stays evidence-grounded** — the LLM is instructed to answer only from retrieved ICAR/FAO passages and never invent a pesticide or dosage; healthy-plant cases never get pesticide advice at all.
- **Upload limits** — 10MB image / 25MB audio caps to prevent unbounded uploads.

### RAG safety (Phase 3)

- **Candidate retrieval + reranking** (`backend/reranker.py`) — FAISS returns a wide candidate pool (15 chunks), which a cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) then scores jointly against the query, keeping only the top 5. If the reranker fails to load, retrieval falls back to FAISS's own order rather than crashing (logged when it happens).
- **Evidence threshold** (Section 28) — the single best reranked passage must clear a minimum relevance score before the LLM is even asked to write a treatment. Spot-checked (not a full labeled benchmark) against 10 real queries: genuine disease-treatment queries scored 0.49–0.98, out-of-scope and adjacent-but-irrelevant agricultural queries scored 0.0001–0.02. Below threshold, the response is `evidence_status: "insufficient_evidence"` with a KVK referral — no LLM call is made at all.
- **Source authority metadata** (`backend/source_metadata.py`) — each cited source is tagged with an organization (ICAR/FAO/unidentified) and authority tier, derived from the filename's own naming convention. No publication date is ever attached, since none exists anywhere in the pipeline — dates are `null`, never invented.
- **A real, disclosed limitation found while testing this**: the general-purpose reranker is trained on natural-language passage relevance and can rank flowing academic prose *above* terse tabular dosage data — even when the table row is the actually-useful passage. A live check found the correct "Tomato Early Blight, Mancozeb 40%+Azoxystrobin 7%, 600g+105g/500L" dosage row demoted from FAISS's #1 candidate to reranked #4. Raising the kept passages from 3 to 5 keeps it in context for now; a domain-tuned reranker (or a hybrid FAISS-rank + rerank-score blend) would be a more durable fix.

### Wrong-disease retrieval filter

A diagnosis of **Tomato Early blight** was returning treatment text written for **Tomato Late blight**. The reranker scores "tomato fungicide dosage" prose highly regardless of which tomato disease it discusses, and this knowledge base holds far more late-blight material — so the top-ranked passage for an early-blight query was purely late blight, and the LLM (correctly answering from the context it was handed) produced late-blight advice.

`backend/disease_relevance.py` derives each disease's **same-crop sibling diseases from the model's own class list** — no hand-maintained table that can drift — and drops passages that name a sibling while never naming the diagnosed disease. Filtering runs over the full reranked list *before* the top-K slice, so it pulls better passages up rather than just shrinking the context. A passage naming both (a combined "Early blight & Late blight" dosage row) counts as on-target, since it genuinely covers the diagnosis.

The LLM prompt now also states the diagnosed disease plainly instead of leaving it buried in the keyword-stuffed retrieval query, and is told to say so rather than substitute another disease's treatment when the context doesn't cover the diagnosis.

**Known residual limitation:** a passage discussing a sibling disease *without naming it* — a results table inside a late-blight paper that only says "fungicide yield increase" — is undetectable this way and is kept as neutral. This narrows the failure; it does not eliminate it.

### Treatment safety (Phase 4)

- **Claim verification** (`backend/treatment_facts.py`) — after the LLM writes a treatment recommendation, the system independently re-parses both the LLM's output and the retrieved context for pesticide names and dosage numbers, and requires every pesticide/dosage the LLM claimed to actually appear in the context. This is a deterministic text check, not another LLM call asking "was that grounded?" — self-report is not verification. If a claim isn't backed by the context, the treatment text is withheld (`evidence_status: "unsupported_claim"`) and a KVK referral is shown instead, never a possibly-fabricated recommendation.
- **Scope of what's actually verified**: this checks pesticide *identity* and dosage *numbers* specifically — the two failure modes that are physically/legally dangerous if wrong. It does **not** verify general agronomic claims ("use crop rotation", "plant resistant varieties") sentence-by-sentence against the source; those remain prompt-instructed but not independently checked. A live test confirmed the IPM-related sentences an LLM response added were grounded in a real retrieved passage (an FAO IPM training-guide page), but this class of claim isn't guarded the same way a pesticide/dosage claim is.
- **IPM-aware retrieval** (Section 37) — the retrieval query no longer only asks for chemical/fungicide passages; it also searches for cultural, sanitation, resistant-variety, and biological-control content, so chemical spraying isn't structurally the only kind of answer the system can ever surface. Verified live: a maize common rust query now returns both a chemical dosage and genuine cultural/IPM measures sourced from the knowledge base, when the source material actually contains them.
- **Evidence threshold catches genuinely uncovered diseases too** — verified live with `Squash___Powdery_mildew`, whose PDF coverage is thin: the system correctly returned `insufficient_evidence` (score 0.11, below the 0.15 threshold) rather than inventing a plausible-sounding treatment.

### Multimodal UX (Phase 5)

- **Grad-CAM visual explanation** (`backend/gradcam.py`, Section 15/51) — an opt-in (`?explain=true`, off by default) heatmap showing which regions of the photo most influenced the CNN's prediction. A live check confirmed it correctly highlights the actual blight lesions on a real leaf, not random background — but per Section 15, this is a transparency/debugging aid, **not proof the diagnosis is correct**, and the UI says so explicitly next to the image. Costs a second forward+backward pass, which is why it's opt-in rather than automatic.
- **Multi-image diagnosis** (`backend/multi_image.py`, `/diagnose-multi`, Section 16) — upload 2-5 photos of the same plant; each is independently quality/OOD-gated, then combined by majority vote among the images that produced a usable read (not a blind average of confidences). Verified live: 3 agreeing early-blight photos correctly reach a "High" consistency consensus; an early-blight photo mixed with a healthy photo correctly returns "Uncertain" and asks for more photos, rather than picking one arbitrarily.
- **Targeted follow-up on close calls** (`build_low_margin_message` in `backend/ood_detection.py`, Section 23) — when the CNN is torn between exactly two candidate diseases (and that's the *only* problem — not also low confidence or high entropy), the refusal names both candidates and asks a few generic clarifying questions (spread rate, position on the plant, growth stage) instead of a generic "try another photo." Deliberately generic, not tailored per disease-pair — see Limitations.
- **Farmer/Expert mode split** (Section 53) — the Streamlit sidebar has an "Expert mode" toggle; off by default, so a farmer sees only the diagnosis/severity/treatment. When on, it requests Grad-CAM and shows a "why this result?" panel with margin/entropy/image-quality metrics and the heatmap.

### Advanced agriculture (Phase 6)

Most of Section 78's Phase 6 is explicitly scoped in the upgrade plan itself as "prepare an extension point," not a full build — there's no live weather API, no consent-based storage system, and no multi-day image archive anywhere in this project. This phase implements what's honestly buildable now and leaves the rest as clearly-labeled, documented interfaces rather than pretending they're wired up.

- **Human-in-the-loop escalation** (`backend/escalation.py`, Section 71) — every response now carries `requires_escalation`/`escalation_reason` fields, computed centrally instead of left for each caller to regex-parse prose across 5 languages. Escalates on: unknown diagnosis, withheld treatment (insufficient evidence / unsupported claim), low CNN confidence, or **CRITICAL severity regardless of confidence** — a fast-spreading disease warrants a second opinion even when the model is sure. Verified live: a confident (100%) late-blight diagnosis still correctly flags `critical_severity`.
- **Weather-aware spread risk** (`backend/weather_risk.py`, Section 26/72) — optional `temperature_c`/`humidity_pct`/`recent_rainfall_mm` query params on `/diagnose`. **No live weather API is called anywhere** — omit the params and `weather_risk` is simply `"insufficient_data"`, never guessed. When supplied, applies one general, well-established rule (warm + humid + wet conditions favor foliar fungal/bacterial spread), not disease-specific epidemiological thresholds this pipeline can't verify sourcing for. Viral diseases correctly return `"not_applicable"` (they're vector-borne, not weather-driven).
- **Disease progression tracking** (`backend/progression.py`, `/compare-progression`, Section 55) — compares two prior diagnosis *summaries* (not raw images — Section 55 explicitly warns against claiming treatment effectiveness from visual similarity) and classifies improving/worsening/stable/uncertain. A same-severity confidence swing is deliberately treated as noise, not a verdict; every result carries an explicit "not a clinical assessment" caveat. The Streamlit UI lets you save a diagnosis as a session-local baseline and compare a later one against it — no server-side storage.
- **Field-level survey** (`backend/field_survey.py`, `/diagnose-field`, Section 56) — upload a batch of photos across *possibly different* plants; returns a class-frequency breakdown (matches Section 56's own worked example: 25 photos → Healthy 17 / Early Blight 6 / Unknown 2), explicitly labeled a sample statistic, not a field-wide prevalence estimate. Distinct from `/diagnose-multi`, which assumes all photos are the *same* plant and votes toward one consensus.
- **Farm history — extension point only, not a working feature** (`backend/farm_history.py`, Section 57) — defines the intended record schema (crop, diagnoses, severities, treatment notes; explicitly *no* name/phone/GPS field exists on it — guarded by a test) and the consent notice that would need to be shown, but wires up no actual storage. Building real persistence without a real consent UI and retention/deletion policy would let the app silently start collecting farmer data with no way to honor a deletion request — worse than not having the feature.
- **Knowledge graph (Section 73) — deliberately not built.** Section 73's stated purpose is "validate RAG outputs," which Phase 4's `treatment_facts.py` (pesticide/dosage claim verification) already does with a deterministic check. Building a graph database on top would be the "huge graph when a simple structured check suffices" the spec itself warns against, without more structured source data to justify it.

## Evaluation (Phase 7)

Scripts under `evaluation/` (run manually, not part of the pytest suite — they run real inference across the full test set and make real Groq calls): `evaluate_cnn.py`, `evaluate_rag.py`, `evaluate_safety.py`, `evaluate_latency.py`. Raw JSON reports are under `evaluation/results/`.

**What this is not**: Section 65 of the upgrade plan asks for a real-world benchmark using actual Indian farmer photos, compared against PlantVillage performance. There is still no Indian farmer dataset in this project. The closest real-world check is PlantDoc (see "Accuracy on real field photos" above), where this ResNet-50 falls to **28.4%**. Every number below is on lab-style photos and is an upper bound, not a real-world measurement.

**CNN — PlantVillage test split, 10,327 images** (`evaluate_cnn.py`):
- Top-1 accuracy **99.79%**, top-5 **99.99%**, macro F1 **0.997** — independently confirms the checkpoint's own claimed validation accuracy, now measured on the held-out test split specifically.
- Weakest class: `Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot`, F1 0.954 (n=100) — the one class worth watching if accuracy ever seems to regress.
- Expected Calibration Error: **0.001** — misleadingly good-looking. 99.3% of test predictions land in the 0.9–1.0 confidence bin, where accuracy is also ~99.9%, so the metric is dominated by the easy, already-near-perfect regime. It says nothing about calibration in the rare low-confidence bins (a combined 73 samples across 0.3–0.9) or, more importantly, under the real-world distribution shift the model has never been tested against. **Still not calibrated in any validated sense — this number does not change that.**
- OOD/unknown-gate false-refusal rate on in-distribution data: **0.12%** (12/10,327) — the safety gate rarely misfires on clean, correctly-labeled images, which is the real cost of Phase 2's safety-first design, measured rather than assumed.

**RAG retrieval — all 26 non-healthy disease classes** (`evaluate_rag.py`, keyword-proxy metrics, not labeled relevance judgments):
- 23/26 (88%) clear the evidence threshold. The 3 that don't — `Orange___Haunglongbing_(Citrus_greening)`, `Apple___Cedar_apple_rust`, `Squash___Powdery_mildew` — correctly and safely return `insufficient_evidence` rather than a guess; this reflects genuinely thin coverage of those diseases across the 10 source PDFs, a real knowledge-base gap worth targeting if those crops matter to your users.
- 65% of retrieved contexts contain the crop name as a literal substring — likely an **undercount of the proxy check itself**, not the retrieval: several PDFs say "Maize" where the check searched for "Corn," which the retrieval and reranking handled correctly (evidenced by high evidence scores on those same classes) but the naive keyword check didn't credit.

**Safety-gate hit rates — all 38 classes** (`evaluate_safety.py`, ~38 real Groq calls): `supported` 47%, `healthy` 32%, `insufficient_evidence` 8%, **`unsupported_claim` 13%**.

That 13% led to a real finding, not just a number: investigating one case (`Tomato___Bacterial_spot`) by repeating the identical query 4 times showed the LLM giving the **same correct dosage** every time ("Maneb 1.5 lb / BCS 4 lb per 100 gal," genuinely present in the source PDF's table), yet claim verification passed 3 times and failed once — **purely because the LLM happened to write "lbs" once instead of "lb," and only the plural was in the recognized-unit regex.** This was a false positive, not real hallucination-catching. **Fixed** (`DOSAGE_REGEX_PATTERN` in `config.py` now accepts singular and plural units alike; regression test added in `test_treatment_facts.py`). A second, deeper contributor is still open: that source PDF states the unit once as a table column header ("lbs/100 gal") rather than repeating it next to every value, so the *context-side* number extraction misses those figures entirely regardless of unit spelling — a structural limitation of "the unit must immediately follow the number" that a future fix should address (see Limitations).

**Latency — per-stage, 8 samples, warm models, CPU** (`evaluate_latency.py`): image quality ~13ms, CNN inference ~690ms (p95 1533ms), RAG retrieval ~1.7s (p95 5.4s), Groq treatment call ~1.7s (p95 4.7s), translation ~2.5s (p95 14s). The wide gaps between mean and p95 are Groq API latency variance, not local compute — this machine's CPU inference itself is the smaller, more predictable share of total request time.

## Known limitations (honestly, not just what's on the roadmap)

- Confidence is **not calibrated** in any validated sense. The measured 0.001 ECE (see Evaluation) is an artifact of the test set being 99.3% easy/high-confidence cases, not evidence of real calibration — temperature scaling against a held-out set is still a concrete, unstarted next step.
- The verified 99.79% test-split accuracy (see Evaluation) is still on PlantVillage's own held-out split — on real field photos (PlantDoc) the same model gets **28.4%**, and 37.7% of its answers there are wrong while more than 85% confident. Use the app's model for field photos.
- The leaf/crop "presence" check is a colour heuristic, not a trained detector — it will miss some non-plant images and may occasionally flag a real, heavily-diseased leaf.
- Groq's currently available models do not include a vision-capable one, so the "visual explanation" (XAI) feature has nothing to call right now and returns no explanation (it fails gracefully rather than crashing).
- The evidence-score threshold (0.15) is spot-checked against 10 queries, not a labeled relevance benchmark — treat it as a reasonable starting point, not a validated cutoff.
- Claim verification (`backend/treatment_facts.py`) only checks pesticide names and dosage numbers — the specific claims that are dangerous if wrong. It does not verify every agronomic sentence (e.g. cultural/IPM advice) against the source text; those remain prompt-instructed, not independently checked. Evaluation also found it requires a number to be *immediately* followed by a recognized unit token — source tables that state a unit once as a column header (common in older/imperial-unit PDFs) aren't associated with their per-row values, so correct, real dosages can still be misflagged as unsupported. The singular/plural unit gap that caused this to be visibly non-deterministic is fixed; the header-association gap is not.
- There is no full structured treatment knowledge base (crop/disease/active-ingredient/dosage/unit as queryable records across the whole corpus) — facts are extracted and verified on-demand per query, not pre-built at ingestion time.
- Contradiction detection between disagreeing sources is not implemented — it needs structured, comparable fields (active ingredient, dosage) to detect a real conflict rather than a text diff, which is a natural extension once a full structured knowledge base exists.
- Grad-CAM is not validated against expert-annotated lesion regions — one visual spot-check looked correct, but "looked correct once" is not the same as a systematic evaluation.
- The low-margin follow-up questions (Section 23) are generic, not tailored to the specific pair of contending diseases — building genuinely differentiating questions per disease pair would need verified differentiation criteria this pipeline doesn't have sourced from anywhere.
- Multi-image aggregation only votes on the CNN's disease label; it doesn't (yet) cross-check image quality, lighting consistency, or whether the photos are actually of the same plant.
- Growth stage and location/region are not yet accepted as structured inputs — Sections 24/25 call for this, but nothing in the current retrieval or knowledge base can actually use them yet, and adding unused fields wouldn't provide real benefit.
- Weather-risk (Section 26/72) is one general rule (warm+humid+wet favors fungal/bacterial spread), not a disease-specific epidemiological model — it hasn't been validated against real outbreak data, and disease-specific thresholds (e.g. exact humidity/duration needed for a particular pathogen) would need sourcing this pipeline doesn't have.
- Disease progression (Section 55) compares only disease label, rule-based severity, and CNN confidence over time — it has no way to verify the two diagnoses are actually of the same plant, and doesn't use image comparison at all (deliberately, per Section 55's own warning against claiming treatment effectiveness from visual similarity).
- Field survey (Section 56) assumes each uploaded photo is a different, independently-sampled plant; it doesn't detect or correct for a farmer accidentally uploading multiple photos of the same plant into a field survey.
- Farm history (Section 57) and the knowledge graph (Section 73) are intentionally not implemented as working features — see the Phase 6 section above for why.
- The wrong-disease retrieval filter only detects siblings that are **named** in a passage; sibling content that never states its own disease name still passes through as neutral (see the section above).
- Claim verification is deliberately **asymmetric**, and the loose half is a real, accepted tradeoff. What counts as a *claim* is strict (only numbers the LLM attaches to a dosage unit); what counts as *present in the source* is broad (any numeric token in the retrieved context, unit-attached or not). The broad half exists because agricultural PDFs put units in table column headers ("Fungicide and lbs/100 gals") above bare values ("Maneb, 1.5") — without it, correct answers grounded in exactly those tables were rejected and the farmer got a refusal instead of real advice. **The cost:** a fabricated dose that coincidentally equals some unrelated number in the context (a page number, a yield percentage) will now pass verification. Closing that properly requires dosages parsed into structured records tied to their units — the structured-treatment-knowledge-base work listed below as unimplemented.
- Four diseases return `insufficient_evidence` (Citrus greening, Apple black rot, Cedar apple rust, Squash powdery mildew) — genuine knowledge-base coverage gaps, correctly refusing rather than guessing.
- `Apple___Black_rot`'s MODERATE severity is recorded to make the previous accidental default explicit; the classification itself has not been reviewed by an agronomist and is not sourced from the ICAR/FAO documents.
- There is a real, growing automated test suite under `backend/tests/` (`pytest`, 120 tests; the 3 Grad-CAM tests skip unless `data/processed/test/` exists locally) — most of the rest of the codebase still relies on manually-run smoke scripts (`test_*.py` at the repo root), not real assertions.

## 🎯 Model Performance
 
- **Architecture**: ResNet-50 (pretrained on ImageNet)
- **Best Validation Accuracy**: Check `logs/training_log.json`
- **Training Dataset**: PlantVillage (38 classes)
- **Fine-tuning Strategy**: Layers 3, 4, and classifier
 
## 📊 Dataset
 
- **Source**: [PlantVillage Dataset](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset)
- **Classes**: 38 plant disease categories
- **Split**: 70% train, 20% validation, 10% test
- **Preprocessing**: ImageNet normalization
 
## 🏗️ Architecture Details
 
```
ResNet-50 (Pretrained on ImageNet)
├── Frozen: conv1, bn1, layer1, layer2
├── Fine-tuned: layer3, layer4
└── Classifier: Dropout(0.3) + Linear(2048 → 38)
```
 
## 📈 Training Configuration
 
- **Epochs**: 15
- **Optimizer**: Adam (lr=0.001)
- **Scheduler**: StepLR (step_size=7, gamma=0.1)
- **Batch Size**: 32
- **Data Augmentation**:
  - Random horizontal flip (50%)
  - Random vertical flip (30%)
  - Random rotation (±30°)
  - Color jitter
  - Random crop
 
## 📁 Project Structure
 
```
crop-disease-detector/
├── backend/                # FastAPI app + ML/RAG pipeline
│   ├── main.py              # 8 endpoints, model lifecycle
│   ├── multimodal_pipeline.py  # orchestrates CNN -> severity -> RAG -> translation
│   ├── predict.py            # ResNet-50 inference
│   ├── image_quality.py      # Phase 2: pre-CNN photo quality gate
│   ├── ood_detection.py      # Phase 2: confidence/OOD "unknown" gate
│   ├── severity_classifier.py, treatment_pipeline.py, translate.py, voice_handler.py
│   ├── prefetch_models.py    # build-time model download + ONNX export (render.yaml)
│   ├── retrieval_cache.py    # per-disease retrieval, precomputed (LIGHTWEIGHT_SERVING)
│   └── tests/                # pytest suite
├── app/                    # farmer app: offline PWA + Android (React, ONNX Runtime Web, Capacitor)
├── site/                   # website (plain HTML/CSS); `npm run site` in app/ builds it into site/dist
├── training/               # trains and measures the app's on-device model
├── frontend/
│   └── streamlit_app.py     # original web UI
├── data/
│   ├── agri_pdfs/           # 10 ICAR/FAO source documents
│   ├── processed/{train,val,test}/
│   └── class_names.json
├── vectorstore/             # FAISS index built from data/agri_pdfs + retrieval_cache.json
├── models/best_model.pth
├── logs/{training_log.json, training_curves.png}
└── README.md
```
 
## 🚀 Quick Start

### Running the full app

```bash
# Backend (from crop-disease-detector/)
uvicorn backend.main:app --reload --port 8001

# Frontend (separate terminal)
streamlit run frontend/streamlit_app.py
```
Requires a `.env` file with `GROQ_API_KEY=...` (see `requirements.txt` for dependencies).

### Running tests

```bash
pytest backend/tests/ -v
```

### Deployment (Render)

`render.yaml` is a Render Blueprint for two free-plan services: the FastAPI backend and the Streamlit frontend (`API_BASE` points it at the backend; `GROQ_API_KEY` is set in the dashboard).

The full PyTorch stack can't run in the free plan's 512MB: imports alone hold ~285MB and one photo diagnosis reached ~540MB (~950MB once Whisper loads for voice), so the first diagnosis got the process OOM-killed. The backend therefore runs with **`LIGHTWEIGHT_SERVING=1`**, which never imports torch:

- **CNN on ONNX Runtime.** At build time `backend/prefetch_models.py` downloads the checkpoint, writes the ResNet-50 as an ONNX graph, and installs it only if it reproduces torchvision's outputs on a fixed input (max logit difference ~1e-5). `test_lightweight_serving.py` also checks ONNX vs torch agreement wherever both models exist.
- **Grad-CAM from the same graph.** For this architecture Grad-CAM on layer4 equals CAM exactly (see `backend/gradcam.py`), which the ONNX model outputs directly — no autograd needed.
- **Precomputed retrieval.** The retrieval query depends only on the diagnosed class, so `vectorstore/retrieval_cache.json` stores each disease's retrieval result from the real embeddings + reranker + off-target filter. It carries a fingerprint of the index, settings and retrieval code; a stale file is ignored and `test_retrieval_cache.py` fails until you rebuild it with `python -m backend.retrieval_cache`.
- **Voice via Groq's hosted Whisper** (`whisper-large-v3-turbo`) instead of a local model.

Measured in a container with the free plan's limits (512MB, 0.1 CPU): ~50MB idle, ~185MB peak across photo, Hindi/Telugu, Grad-CAM and voice diagnoses; ~6.5s for the first diagnosis after a start, ~2–5s after. The build also fits in 512MB (largest step ~250MB). Free services sleep after 15 idle minutes and take a minute or two to wake, so open the app shortly before a demo. Without `LIGHTWEIGHT_SERVING` (local development, or a host with ≥2GB) everything runs on the original PyTorch stack.

`data/processed/` (the PlantVillage split) is no longer tracked in git. To recreate it, download PlantVillage from Kaggle into `data/raw/` and run `python backend/prepare_data.py`; it's only needed for training and `evaluation/evaluate_cnn.py`.

### Running evaluation (Phase 7)

Heavier, on-demand scripts — not part of the pytest suite. `evaluate_cnn.py` runs real inference over the full 10k-image test split (~15-30 min on CPU); `evaluate_rag.py` and `evaluate_safety.py` make real network/Groq calls.

```bash
python -m evaluation.evaluate_cnn      # accuracy, calibration, OOD-gate rate
python -m evaluation.evaluate_rag      # retrieval evidence-threshold pass rate
python -m evaluation.evaluate_safety   # safety-gate hit rates (makes ~38 Groq calls)
python -m evaluation.evaluate_latency  # per-stage timing (makes real Groq calls)
```

### Training (Google Colab)
 
1. Clone repository:
```python
!git clone https://github.com/karthik-the-legend/crop-disease-detector.git
%cd crop-disease-detector
```
 
2. Download dataset and train (see notebook cells)
 
### Inference
 
```python
import torch
from torchvision import models, transforms
from PIL import Image
 
# Load model
checkpoint = torch.load('models/best_model.pth')
model = models.resnet50(weights=None)
model.fc = nn.Sequential(
    nn.Dropout(0.3),
    nn.Linear(2048, 38)
)
model.load_state_dict(checkpoint['model_state'])
model.eval()
 
# Preprocess image
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])
 
# Predict
image = Image.open('path/to/image.jpg')
input_tensor = transform(image).unsqueeze(0)
with torch.no_grad():
    output = model(input_tensor)
    pred_class = output.argmax(1).item()
    
print(f"Predicted: {checkpoint['class_names'][pred_class]}")
```
 
## 📊 Results
 
Training curves and detailed metrics available in `logs/training_log.json`
 
## 🛠️ Requirements
 
```
torch>=2.0.0
torchvision>=0.15.0
tqdm
matplotlib
PIL
```
 
## 📝 License
 
MIT License
 
## 👤 Author
 
**Karthik**
- GitHub: [@karthik-the-legend](https://github.com/karthik-the-legend)
 
---
*Trained on Google Colab with GPU acceleration*
