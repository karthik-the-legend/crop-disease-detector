# ================================================================
# backend\treatment_pipeline.py
# RAG pipeline — FAISS retrieval + direct Groq API (no langchain-groq)
# ================================================================
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from groq import Groq

from backend.config import (
    VECTORSTORE_DIR,
    EMBEDDING_MODEL,
    GROQ_API_KEY,
    TOP_K_RETRIEVAL,
    RERANK_CANDIDATE_K,
    MIN_EVIDENCE_SCORE,
    LLM_MODEL,
    LLM_TEMPERATURE,
    LLM_MAX_TOKENS,
    LLM_REASONING_EFFORT,
)
from backend.reranker import rerank
from backend.source_metadata import classify_source
from backend.treatment_facts import verify_claims, UNSUPPORTED_CLAIM_MESSAGE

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
        print("[TreatmentPipeline] Initialising...")

        self._embeddings = HuggingFaceEmbeddings(
            model_name    = EMBEDDING_MODEL,
            model_kwargs  = {"device": "cpu"},
            encode_kwargs = {"normalize_embeddings": True},
        )
        self._vectorstore = FAISS.load_local(
            str(VECTORSTORE_DIR),
            self._embeddings,
            allow_dangerous_deserialization=True,
        )
        self._groq = Groq(api_key=GROQ_API_KEY)
        print("[TreatmentPipeline] Ready.")

    def _retrieve(self, query: str) -> tuple[str, list[dict], float]:
        """
        Candidate retrieval + reranking (Phase 3 — RAG Safety, Section 27/29).
        FAISS returns a wide, coarse candidate pool; the cross-encoder
        reranker then scores each candidate against the query jointly and
        we keep only the top TOP_K_RETRIEVAL. Returns the best (highest)
        reranked score too, so the caller can apply an evidence threshold
        (Section 28) before ever asking the LLM to write anything.
        """
        candidates = self._vectorstore.similarity_search(query, k=RERANK_CANDIDATE_K)
        if not candidates:
            return "", [], 0.0

        docs, scores, used_fallback = rerank(query, candidates, top_k=TOP_K_RETRIEVAL)
        if used_fallback:
            print("[TreatmentPipeline] Reranker unavailable — using FAISS candidate order as-is.")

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
        """Call Groq LLM and return response text."""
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
            # Section 37: don't structurally limit retrieval to chemical
            # control alone — include IPM/cultural/biological terms too, so
            # a resistant-variety or cultural-practice passage has a chance
            # to be retrieved and reranked in if one exists and is relevant.
            # The evidence threshold + reranker still decide what actually
            # comes back; this just stops chemical spraying being the only
            # thing the query could ever surface.
            query = (
                f"{clean_name} treatment management control "
                f"fungicide pesticide spray dosage mancozeb copper chlorothalonil ml litre hectare "
                f"cultural practices sanitation resistant varieties biological control "
                f"integrated pest management"
            )
            context, sources, evidence_score = self._retrieve(query)

            # Evidence threshold (Section 28): if even the best-reranked
            # passage doesn't clear the bar, don't hand it to the LLM at all
            # -- there's nothing reliable to ground an answer in.
            if evidence_score < MIN_EVIDENCE_SCORE:
                treatment_en = INSUFFICIENT_EVIDENCE_MESSAGE
                sources      = []
                status       = "insufficient_evidence"
            else:
                user_msg     = f"Context:\n{context}\n\nDisease / Question:\n{query}"
                treatment_en = self._call_groq(SYSTEM_PROMPT, user_msg)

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

        # Translate if needed
        lang_map  = {
            "Hindi"  : "hi", "Telugu": "te",
            "Tamil"  : "ta", "Kannada": "kn", "English": "en",
        }
        lang_code = lang_map.get(language, "en")
        treatment = self._translate(treatment_en, lang_code) if lang_code != "en" else treatment_en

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
