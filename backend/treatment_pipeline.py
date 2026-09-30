# ================================================================
# backend\treatment_pipeline.py
# RAG pipeline — FAISS retrieval + direct Groq API (no langchain-groq)
# ================================================================
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import re
import time

from groq import Groq, RateLimitError

from backend import retrieval_cache
from backend.config import (
    VECTORSTORE_DIR,
    EMBEDDING_MODEL,
    LIGHTWEIGHT_SERVING,
    GROQ_API_KEY,
    TOP_K_RETRIEVAL,
    RERANK_CANDIDATE_K,
    MIN_EVIDENCE_SCORE,
    LLM_MODEL,
    LLM_TEMPERATURE,
    LLM_MAX_TOKENS,
    LLM_REASONING_EFFORT,
    CLASS_NAMES_PATH,
    DISEASE_SEVERITY_MAP,
    GROQ_MAX_RETRIES,
    GROQ_RETRY_BASE_SECONDS,
)
from backend.reranker import rerank
from backend.source_metadata import classify_source
from backend.treatment_facts import verify_claims, UNSUPPORTED_CLAIM_MESSAGE
from backend.disease_relevance import filter_passages


def _retry_after_seconds(err) -> float | None:
    """
    Groq's rate-limit errors state the wait in the message ("try again in
    8.6475s"). Honouring the server's own figure beats guessing. Returns
    None when no such hint is present, so the caller falls back to
    exponential backoff. Capped so a malformed/hostile value can't stall
    a request for minutes.
    """
    match = re.search(r"try again in ([\d.]+)s", str(err), re.IGNORECASE)
    if not match:
        return None
    try:
        return min(float(match.group(1)) + 0.5, 30.0)
    except ValueError:
        return None


def _class_names() -> list:
    """
    The model's real class list, used to derive same-crop sibling diseases.
    Falls back to the severity map's keys if the file is unavailable (a test
    now enforces that the two agree, so either source is equivalent).
    """
    try:
        import json
        with open(CLASS_NAMES_PATH, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return list(DISEASE_SEVERITY_MAP.keys())


def retrieval_query(disease_name: str) -> str:
    """
    The retrieval query for a diagnosed class. A pure function of the class
    -- which is what makes per-disease precomputation (retrieval_cache.py)
    exact rather than approximate.

    Section 37: don't structurally limit retrieval to chemical control alone
    — include IPM/cultural/biological terms too, so a resistant-variety or
    cultural-practice passage has a chance to be retrieved and reranked in if
    one exists and is relevant. The evidence threshold + reranker still decide
    what actually comes back; this just stops chemical spraying being the only
    thing the query could ever surface.
    """
    clean_name = disease_name.replace("___", " ").replace("__", " ").replace("_", " ")
    return (
        f"{clean_name} treatment management control "
        f"fungicide pesticide spray dosage mancozeb copper chlorothalonil ml litre hectare "
        f"cultural practices sanitation resistant varieties biological control "
        f"integrated pest management"
    )


LLM_UNAVAILABLE_MESSAGE = (
    "The advice service is temporarily unavailable (it may be busy). Your crop "
    "was still identified, shown above. Please try again in a few minutes, or "
    "consult your local agriculture officer or Krishi Vigyan Kendra (KVK)."
)

INSUFFICIENT_EVIDENCE_MESSAGE = (
    "I could not find sufficiently reliable agricultural guidance for this "
    "diagnosis in the available sources. Please consult your local agriculture "
    "officer or Krishi Vigyan Kendra (KVK) for treatment advice."
)

SYSTEM_PROMPT = """You are an agricultural expert assistant helping Indian farmers.
You ONLY answer using information from the context provided.
You NEVER recommend treatments not mentioned in the context.

RULES (follow all 7 strictly):
1. Answer ONLY from the provided context. If the context does not contain
   the answer, say "I do not have specific treatment information for this
   disease. Please consult your local ICAR Krishi Vigyan Kendra."
2. Name the SPECIFIC pesticide exactly as written in the context
   (e.g. "Mancozeb 0.25%", not just "a fungicide"). Never invent a
   pesticide name, active ingredient, or dosage number that is not
   written in the context, even if it looks like an obvious omission.
3. Include the dosage (ml per litre, g per litre, or kg per hectare)
   exactly as written in the context, if mentioned — never estimate,
   round, or infer a dosage from a different crop or product.
4. If the context ALSO mentions non-chemical measures (cultural practices,
   sanitation, resistant varieties, biological or mechanical control),
   mention those too and do not present chemical spraying as the only
   option when the context offers alternatives.
5. End your response with:
   "Consult your local agriculture officer or KVK before applying any pesticide."
6. Keep your response under 150 words.
7. Do not fabricate a source, page number, or organization — cite only what
   you were given.
8. Answer for the SPECIFIC disease named in the question. Crops often have
   several similar diseases (e.g. tomato early blight vs late blight) and the
   context may mention more than one. Never present another disease's
   treatment as if it were the diagnosed one — if the context does not cover
   the named disease, say so plainly.
9. Quote every dosage figure exactly as the context writes it. Do NOT add,
   sum, convert or otherwise derive new numbers. For a mixture written as
   "600g+105g", report it as 600 g + 105 g — never as a combined total: the
   farmer applies each product at its own rate, so a summed figure is not an
   applicable dose.
"""


class TreatmentPipeline:
    """
    RAG pipeline: FAISS retrieval + Groq LLM for treatment advice.

    Usage:
        pipe   = TreatmentPipeline()
        result = pipe.ask("Tomato___Early_blight", language="Telugu")
        print(result["treatment"])
        print(result["sources"])
    """

    def __init__(self):
        # The embedding model + FAISS index load on first live retrieval, not
        # here: with a fresh retrieval cache most requests never need them,
        # and a lightweight (torch-free) server must never load them at all.
        self._vectorstore = None
        self._groq = Groq(api_key=GROQ_API_KEY)
        print("[TreatmentPipeline] Ready.")

    def _get_vectorstore(self):
        if self._vectorstore is None:
            from langchain_community.vectorstores import FAISS
            from langchain_community.embeddings import HuggingFaceEmbeddings
            print("[TreatmentPipeline] Loading embeddings + FAISS index...")
            embeddings = HuggingFaceEmbeddings(
                model_name    = EMBEDDING_MODEL,
                model_kwargs  = {"device": "cpu"},
                encode_kwargs = {"normalize_embeddings": True},
            )
            self._vectorstore = FAISS.load_local(
                str(VECTORSTORE_DIR),
                embeddings,
                allow_dangerous_deserialization=True,
            )
        return self._vectorstore

    def _retrieve(self, query: str, disease_name: str | None = None,
                  use_cache: bool = True) -> tuple[str, list[dict], float]:
        """
        Candidate retrieval + reranking (Phase 3 — RAG Safety, Section 27/29),
        then an off-target disease filter (see backend/disease_relevance.py).

        FAISS returns a wide, coarse candidate pool; the cross-encoder reranker
        scores each candidate against the query jointly. When disease_name is
        given, passages that name a DIFFERENT disease of the same crop and
        never name the diagnosed one are dropped before the top-K slice --
        without that, a Tomato Early blight query returned a top-ranked
        passage purely about Tomato Late blight, and the LLM duly wrote
        late-blight treatment advice for an early-blight diagnosis.

        Filtering happens on the full reranked list rather than after the
        top-K slice, so removing wrong-disease passages pulls better ones up
        instead of just shrinking the context.

        Returns the best (highest) reranked score of the KEPT passages, so the
        evidence threshold (Section 28) reflects what the LLM actually sees.

        A per-disease result precomputed by retrieval_cache.py is returned
        as-is when it matches this exact query and is still fresh.
        """
        if use_cache:
            cached = retrieval_cache.lookup(query, disease_name)
            if cached is not None:
                return cached
        if LIGHTWEIGHT_SERVING:
            # Live retrieval would load sentence-transformers + torch -- the
            # memory a lightweight server exists to avoid (it would be
            # OOM-killed). Returning no evidence makes ask() refuse with a
            # KVK referral instead. With a fresh cache this can't happen for
            # any diagnosable class; a stale one is logged at load.
            print(f"[TreatmentPipeline] No precomputed retrieval for {disease_name!r}; "
                  "live retrieval is disabled under LIGHTWEIGHT_SERVING.")
            return "", [], 0.0

        candidates = self._get_vectorstore().similarity_search(query, k=RERANK_CANDIDATE_K)
        if not candidates:
            return "", [], 0.0

        ranked, ranked_scores, used_fallback = rerank(query, candidates, top_k=len(candidates))
        if used_fallback:
            print("[TreatmentPipeline] Reranker unavailable — using FAISS candidate order as-is.")

        if disease_name:
            report = filter_passages([d.page_content for d in ranked], disease_name, _class_names())
            if report.dropped:
                print(f"[TreatmentPipeline] Dropped {len(report.dropped)} off-target passage(s) "
                      f"naming another {disease_name.split('___')[0]} disease.")
            order = report.kept
        else:
            order = list(range(len(ranked)))

        order = order[:TOP_K_RETRIEVAL]
        docs   = [ranked[i] for i in order]
        scores = [ranked_scores[i] for i in order]

        context = "\n\n".join(d.page_content for d in docs)
        sources = []
        for d, score in zip(docs, scores):
            filename = d.metadata.get("source", "").split("/")[-1]
            meta = classify_source(filename)
            sources.append({
                "source"      : filename,
                "page"        : d.metadata.get("page", 0),
                "content"     : d.page_content[:200],
                "organization": meta.organization,
                "source_tier" : meta.source_tier,
                "category"    : meta.category,
            })

        # Best-evidence score drives the threshold decision in ask(). When the
        # reranker fell back (score is None for every candidate), treat
        # evidence as "unknown, but not zero" — we still have a real FAISS
        # match, we just can't quantify it the same way. Rather than block
        # every request whenever the reranker fails to load, fall back to
        # trusting FAISS's own top-1 candidate order (this only ever
        # matters if the cross-encoder failed to load in the first place,
        # which is itself logged above).
        real_scores = [s for s in scores if s is not None]
        best_score  = max(real_scores) if real_scores else 1.0
        return context, sources, best_score

    def _call_groq(self, system: str, user: str) -> str:
        """
        Call the Groq LLM, retrying briefly on rate limits.

        Groq's free tier enforces a tokens-per-minute cap; without this, a
        429 propagated all the way out as an HTTP 500 to the farmer (Section
        60 requires Groq failures to degrade gracefully, not crash). Retries
        honour the wait Groq itself asks for when it supplies one, and give
        up after GROQ_MAX_RETRIES so a request can never hang indefinitely.
        Raises on final failure -- ask() converts that into a safe refusal
        message rather than a broken response.
        """
        last_error = None
        for attempt in range(GROQ_MAX_RETRIES + 1):
            try:
                resp = self._groq.chat.completions.create(
                    model            = LLM_MODEL,
                    temperature      = LLM_TEMPERATURE,
                    max_tokens       = LLM_MAX_TOKENS,
                    reasoning_effort = LLM_REASONING_EFFORT,
                    messages         = [
                        {"role": "system", "content": system},
                        {"role": "user",   "content": user},
                    ],
                )
                return resp.choices[0].message.content
            except RateLimitError as e:
                last_error = e
                if attempt >= GROQ_MAX_RETRIES:
                    break
                wait = _retry_after_seconds(e) or (GROQ_RETRY_BASE_SECONDS * (2 ** attempt))
                print(f"[TreatmentPipeline] Groq rate limit; retrying in {wait:.1f}s "
                      f"(attempt {attempt + 1}/{GROQ_MAX_RETRIES})")
                time.sleep(wait)
        raise last_error

    def ask(self, disease_name: str, language: str = "English") -> dict:
        """
        Get treatment advice for a diagnosed crop disease.

        Args:
            disease_name : PlantVillage class name e.g. "Tomato___Early_blight"
            language     : English / Hindi / Telugu / Tamil / Kannada

        Returns:
            {"treatment": str, "sources": list, "evidence_score": float, "status": str}
            status is "healthy" / "supported" / "insufficient_evidence" /
            "unsupported_claim" — for the latter two, `treatment` is already
            a refusal message, not a grounded recommendation.
        """
        clean_name = (
            disease_name
            .replace("___", " ")
            .replace("__",  " ")
            .replace("_",   " ")
        )

        if "healthy" in disease_name.lower():
            treatment_en   = (
                f"The {clean_name} appears healthy. No disease detected. "
                "Maintain good farming practices: proper irrigation, "
                "balanced fertilisation, and regular monitoring."
            )
            sources        = []
            evidence_score = 1.0
            status         = "healthy"

        else:
            query = retrieval_query(disease_name)
            context, sources, evidence_score = self._retrieve(query, disease_name=disease_name)

            # Evidence threshold (Section 28): if even the best-reranked
            # passage doesn't clear the bar, don't hand it to the LLM at all
            # -- there's nothing reliable to ground an answer in.
            if evidence_score < MIN_EVIDENCE_SCORE:
                treatment_en = INSUFFICIENT_EVIDENCE_MESSAGE
                sources      = []
                status       = "insufficient_evidence"
            else:
                # State the diagnosed disease plainly rather than leaving it
                # buried in the keyword-stuffed retrieval query -- the query's
                # generic terms ("fungicide dosage mancozeb...") otherwise
                # dominate, and the model drifts toward whichever disease the
                # context happens to discuss most.
                user_msg = (
                    f"Context:\n{context}\n\n"
                    f"The diagnosed disease is: {clean_name}\n"
                    f"Give treatment guidance for {clean_name} specifically. If the context "
                    f"only covers a different disease, say so instead of giving that disease's "
                    f"treatment."
                )
                try:
                    treatment_en = self._call_groq(SYSTEM_PROMPT, user_msg)
                except Exception as e:
                    # Section 60: an LLM outage or exhausted rate limit must
                    # degrade to a safe refusal, never an HTTP 500 or a
                    # half-formed answer. Falls through to the normal
                    # translation path below so the message still reaches the
                    # farmer in their own language.
                    print(f"[TreatmentPipeline] Groq call failed after retries: {e}")
                    return self._finish(
                        LLM_UNAVAILABLE_MESSAGE, [], evidence_score, "llm_unavailable", language
                    )

                # Claim verification (Section 36/42): re-check the LLM's own
                # output against the context independently of the prompt's
                # instructions -- an instruction is not a guarantee. If it
                # named a pesticide or dosage number that isn't actually in
                # the context, withhold the text rather than show a possibly
                # fabricated recommendation.
                verification = verify_claims(treatment_en, context)
                if verification.is_supported:
                    status = "supported"
                else:
                    print(
                        "[TreatmentPipeline] Claim verification failed — "
                        f"unsupported pesticides={verification.unsupported_pesticides}, "
                        f"unsupported dosages={verification.unsupported_dosages}"
                    )
                    treatment_en = UNSUPPORTED_CLAIM_MESSAGE
                    sources      = []
                    status       = "unsupported_claim"

        return self._finish(treatment_en, sources, evidence_score, status, language)

    def _finish(self, treatment_en: str, sources: list, evidence_score: float,
                status: str, language: str) -> dict:
        """
        Translate (if needed) and package the result. Shared by every exit
        path in ask() so a refusal is delivered in the farmer's own language
        exactly like a normal answer is.

        A translation failure is never allowed to lose the answer: the
        English text is returned instead, since usable advice in the wrong
        language beats no advice at all.
        """
        lang_map  = {
            "Hindi"  : "hi", "Telugu": "te",
            "Tamil"  : "ta", "Kannada": "kn", "English": "en",
        }
        lang_code = lang_map.get(language, "en")
        treatment = treatment_en
        if lang_code != "en":
            try:
                treatment = self._translate(treatment_en, lang_code)
            except Exception as e:
                print(f"[TreatmentPipeline] Translation failed ({e}) — returning English text.")

        return {
            "treatment"     : treatment,
            "sources"       : sources,
            "evidence_score": evidence_score,
            "status"        : status,
        }

    def _translate(self, text: str, lang_code: str) -> str:
        """Translate using Groq — no external API needed."""
        lang_names = {"hi": "Hindi", "te": "Telugu", "ta": "Tamil", "kn": "Kannada"}
        lang_name  = lang_names.get(lang_code, "Hindi")
        return self._call_groq(
            system = (
                f"Translate the following agricultural advice to {lang_name}. "
                f"Keep pesticide names, dosages and numbers exactly as they are. "
                f"Return only the translated text."
            ),
            user = text,
        )


if __name__ == "__main__":
    pipe = TreatmentPipeline()

    print("\n" + "="*55)
    print("Test 1 — Tomato Early Blight (English):")
    r1 = pipe.ask("Tomato___Early_blight", "English")
    print(r1["treatment"])
    print(f"Sources: {[s['source'] for s in r1['sources']]}")

    print("\n" + "="*55)
    print("Test 2 — Potato Late Blight (Telugu):")
    r2 = pipe.ask("Potato___Late_blight", "Telugu")
    print(r2["treatment"][:300])

    print("\n" + "="*55)
    print("Test 3 — Healthy plant:")
    r3 = pipe.ask("Tomato___healthy")
    print(r3["treatment"])
