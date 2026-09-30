# ================================================================
# frontend\streamlit_app.py
# Crop Disease Detector — Day 21 Version
# Added: gTTS audio + config.toml theme + custom CSS
# ================================================================
import base64, io, json, os, requests
import streamlit as st
import plotly.express as px
import pandas as pd
from gtts import gTTS
from PIL import Image

#  Page config
st.set_page_config(
    page_title            = " Crop Disease Detector",
    page_icon             = "",
    layout                = "wide",
    initial_sidebar_state = "expanded",
)

#  Custom CSS 
st.markdown("""
<style>
    .stProgress > div > div { background: #1a6b52 !important; }
    .streamlit-expanderHeader {
        font-size: 0.8rem !important;
        color: #55ddaa !important;
        background: #1a2820 !important;
        border-radius: 4px !important;
    }
    [data-testid="metric-container"] {
        background: #1a1d24;
        border: 1px solid #333;
        border-radius: 6px;
    }
    footer { visibility: hidden; }
    .main .block-container { padding-top: 1.5rem; }
    .severity-critical {
        background: #dc354522;
        border: 1px solid #dc354555;
        border-radius: 8px;
        padding: 10px 16px;
    }
    .severity-moderate {
        background: #ffc10722;
        border: 1px solid #ffc10755;
        border-radius: 8px;
        padding: 10px 16px;
    }
</style>
""", unsafe_allow_html=True)

def _get_api_base() -> str:
    """
    Resolve the backend URL: an API_BASE environment variable wins (local
    dev / Docker / Render-style deploys), then a Streamlit Cloud secret of
    the same name, falling back to localhost.

    Env is checked FIRST deliberately: merely probing st.secrets when no
    secrets.toml exists makes Streamlit surface a "No secrets files found"
    notice in the app itself. Checking env first means that probe only
    happens where a secrets file actually exists (Streamlit Cloud), so the
    notice never reaches the UI.
    """
    from_env = os.environ.get("API_BASE")
    if from_env:
        return from_env
    try:
        if "API_BASE" in st.secrets:
            return st.secrets["API_BASE"]
    except Exception:
        pass   # no secrets.toml present -- not an error
    return "http://localhost:8001"


API_BASE = _get_api_base()

LANG_MAP = {
    "Telugu" : "te",
    "Hindi"  : "hi",
    "Tamil"  : "ta",
    "Kannada": "kn",
    "English": "en",
}

GTTS_LANG = {"hi": "hi", "te": "te", "ta": "ta", "kn": "kn", "en": "en"}

SEVERITY_STYLES = {
    "critical": ("", "#dc3545", "CRITICAL — Apply treatment TODAY"),
    "moderate": ("", "#ffc107", "MODERATE — Apply within 48 hours"),
    "mild"    : ("", "#28a745", "MILD — Monitor regularly"),
}


#  Helpers
def diagnose_image(img_bytes: bytes, lang_code: str, explain: bool = False, weather: dict = None) -> dict:
    try:
        params = {"lang_code": lang_code, "explain": str(explain).lower()}
        if weather:
            params.update({k: v for k, v in weather.items() if v is not None})
        r = requests.post(
            f"{API_BASE}/diagnose",
            params  = params,
            files   = {"image": ("upload.jpg", img_bytes, "image/jpeg")},
            # A sleeping free-plan backend takes a minute or two to wake
            # before it even starts on the request.
            timeout = 180,
        )
        r.raise_for_status()
        return r.json()
    except requests.exceptions.ConnectionError:
        st.error("Cannot connect to backend. Run: uvicorn backend.main:app --port 8001")
        return {}
    except Exception as e:
        st.error(f"Error: {e}")
        return {}


def diagnose_multi(images: list, lang_code: str) -> dict:
    try:
        r = requests.post(
            f"{API_BASE}/diagnose-multi?lang_code={lang_code}",
            files   = [("images", (f.name, f.getvalue(), "image/jpeg")) for f in images],
            timeout = 120,
        )
        r.raise_for_status()
        return r.json()
    except requests.exceptions.ConnectionError:
        st.error("Cannot connect to backend. Run: uvicorn backend.main:app --port 8001")
        return {}
    except Exception as e:
        st.error(f"Error: {e}")
        return {}


def diagnose_field(images: list) -> dict:
    try:
        r = requests.post(
            f"{API_BASE}/diagnose-field",
            files   = [("images", (f.name, f.getvalue(), "image/jpeg")) for f in images],
            timeout = 180,
        )
        r.raise_for_status()
        return r.json()
    except requests.exceptions.ConnectionError:
        st.error("Cannot connect to backend. Run: uvicorn backend.main:app --port 8001")
        return {}
    except Exception as e:
        st.error(f"Error: {e}")
        return {}


def compare_progression_api(earlier: dict, later: dict) -> dict:
    try:
        r = requests.post(f"{API_BASE}/compare-progression", json={"earlier": earlier, "later": later}, timeout=30)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        st.error(f"Error: {e}")
        return {}


def check_backend() -> bool:
    try:
        r = requests.get(f"{API_BASE}/health", timeout=3)
        return r.status_code == 200
    except Exception:
        return False


@st.cache_data(show_spinner=False)
def text_to_speech(text: str, lang_code: str) -> bytes:
    """
    Convert treatment text to speech using gTTS.
    Cached so same text+language never regenerates in same session.
    """
    gtts_lang = GTTS_LANG.get(lang_code, "en")
    try:
        tts = gTTS(text=text[:500], lang=gtts_lang, slow=False)
        buf = io.BytesIO()
        tts.write_to_fp(buf)
        buf.seek(0)
        return buf.read()
    except Exception:
        return b""   # TTS failure must never break the app


def render_severity_badge(level: str):
    emoji, colour, label = SEVERITY_STYLES.get(level, SEVERITY_STYLES["mild"])
    st.markdown(
        f'<span style="background:{colour}22;color:{colour};'
        f'border:1px solid {colour}55;padding:6px 16px;'
        f'border-radius:100px;font-size:0.85rem;font-weight:700;">'
        f'{emoji} {label}</span>',
        unsafe_allow_html=True,
    )
    st.markdown("")


def render_top3_chart(top3: list):
    if not top3:
        return
    names = [
        p.get("disease", "")
         .replace("___", " — ")
         .replace("__", " ")
         .replace("_", " ")[:35]
        for p in top3
    ]
    confs = [round(p.get("confidence", 0) * 100, 1) for p in top3]
    df    = pd.DataFrame({"Disease": names, "Confidence %": confs})
    fig   = px.bar(
        df,
        x                      = "Confidence %",
        y                      = "Disease",
        orientation            = "h",
        color                  = "Confidence %",
        color_continuous_scale = ["#28a745", "#ffc107", "#dc3545"],
        range_x                = [0, 100],
        title                  = f"Top-{len(top3)} CNN Predictions",
        text                   = "Confidence %",
    )
    fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    fig.update_layout(
        height              = 200,
        margin              = dict(l=0, r=40, t=40, b=0),
        showlegend          = False,
        coloraxis_showscale = False,
        plot_bgcolor        = "rgba(0,0,0,0)",
        paper_bgcolor       = "rgba(0,0,0,0)",
        font_color          = "#ffffff",
    )
    st.plotly_chart(fig, use_container_width=True)


def render_result(result: dict, lang_name: str, lang_code: str, auto_tts: bool, expert_mode: bool = False):
    if not result:
        return

    status     = result.get("status", "known_disease")
    disease    = result.get("disease_name", "Unknown")
    conf       = result.get("confidence", 0)
    severity   = result.get("severity", "mild")
    treatment  = result.get("treatment", "")
    sources    = result.get("sources", [])
    latency    = result.get("latency_ms", 0)
    is_healthy = result.get("is_healthy", False)
    low_conf   = result.get("low_confidence", False)
    top3       = result.get("top3", [])
    groq_exp   = result.get("gemini_explanation")

    # Phase 5 (Multimodal UX, Section 16): if this came from /diagnose-multi,
    # show how much the uploaded photos actually agreed before anything else.
    if "agreement_ratio" in result:
        consistency = result.get("consistency", "Uncertain")
        badge_color = {"High": "#28a745", "Moderate": "#ffc107"}.get(consistency, "#dc3545")
        st.markdown(
            f'<span style="background:{badge_color}22;color:{badge_color};'
            f'border:1px solid {badge_color}55;padding:4px 12px;border-radius:100px;'
            f'font-size:0.8rem;font-weight:700;">Image agreement: {consistency} '
            f'({result.get("valid_image_count",0)}/{result.get("total_image_count",0)} usable photos)</span>',
            unsafe_allow_html=True,
        )
        with st.expander(" Per-photo breakdown"):
            for pr in result.get("per_image_results", []):
                name = (pr.get("disease_name") or "Unknown").replace("___", " — ").replace("_", " ")
                st.write(f"- {pr.get('filename') or 'photo'}: **{name}** ({pr.get('confidence',0)*100:.0f}%, {pr.get('status')})")
        st.markdown("")

    # Phase 2 (Vision Safety): the backend refuses to assert a diagnosis when
    # the photo is unusable or the model's own output is too uncertain — show
    # that refusal plainly rather than rendering it like a normal result.
    if status == "unknown":
        st.markdown("###  Unable to Diagnose")
        st.warning(treatment)
        with st.expander(" Why this result?"):
            iq = result.get("image_quality")
            if iq and not iq.get("is_acceptable", True):
                st.write("Image quality issues detected:", ", ".join(iq.get("reasons", [])))
            if conf:
                st.write(f"Model confidence: {conf*100:.1f}% (below the threshold needed to trust a result)")
            if result.get("margin") is not None:
                st.write(f"Margin between top-2 predictions: {result['margin']*100:.1f}%")
        st.caption(f" {latency}ms | Language: {lang_name}")
        return

    display_name = (
        disease
        .replace("___", " — ")
        .replace("__",  " ")
        .replace("_",   " ")
    )

    # Disease header
    st.markdown(f"### {' Plant Appears Healthy' if is_healthy else ' ' + display_name}")

    # Severity badge
    render_severity_badge(severity)

    if low_conf:
        st.warning(" Low confidence — retake photo in better lighting.")

    # Phase 6 (Section 71): explicit human-in-the-loop signal. Most refusal
    # cases already say "consult your KVK" in the treatment text itself; this
    # specifically surfaces the one case that otherwise looks like a normal,
    # confident result -- a CRITICAL disease, which warrants a second opinion
    # regardless of how sure the model was.
    if result.get("requires_escalation") and result.get("escalation_reason") == "critical_severity":
        st.error(" This is a CRITICAL-severity disease — consider a second opinion from your local agriculture officer or KVK even though the model is confident.")

    # Confidence
    st.markdown(f"**CNN Confidence: {conf*100:.1f}%**")
    st.progress(float(conf))
    st.caption(f" {latency}ms | Language: {lang_name}")

    # Phase 6 (Section 26/72): only shown when the request supplied weather
    # readings and a risk band was actually computed.
    weather_risk = result.get("weather_risk")
    if weather_risk in ("low", "moderate", "high"):
        risk_color = {"low": "#28a745", "moderate": "#ffc107", "high": "#dc3545"}[weather_risk]
        st.markdown(
            f'<span style="background:{risk_color}22;color:{risk_color};border:1px solid {risk_color}55;'
            f'padding:4px 12px;border-radius:100px;font-size:0.8rem;font-weight:700;">'
            f' Spread risk (weather): {weather_risk.upper()}</span>',
            unsafe_allow_html=True,
        )
        st.caption(result.get("weather_risk_reason", ""))

    # Top-3 chart
    if low_conf and top3:
        render_top3_chart(top3)
    elif top3:
        with st.expander(" Top 3 Predictions"):
            render_top3_chart(top3)

    st.divider()

    # Groq Vision XAI explanation
    if groq_exp:
        st.markdown("####  Visual AI Explanation")
        st.info(f"**Groq Vision observed:** {groq_exp}")
        st.divider()

    # Treatment text — Phase 3/4 (RAG + Treatment Safety): distinguish a
    # real, sourced recommendation from a refusal to guess, whether because
    # evidence was too weak (Phase 3) or because the LLM's own claims
    # couldn't be verified against that evidence (Phase 4).
    evidence_status = result.get("evidence_status")
    if evidence_status in ("insufficient_evidence", "unsupported_claim"):
        st.markdown("###  Treatment Advice")
        st.warning(treatment)
    else:
        st.markdown("###  Treatment Advice")
        st.markdown(treatment)
        evidence_conf = result.get("evidence_confidence")
        if evidence_conf is not None:
            st.caption(f"Evidence confidence: {evidence_conf*100:.0f}%")

    # gTTS audio playback
    if auto_tts and treatment:
        with st.spinner(" Generating audio..."):
            audio_bytes = text_to_speech(treatment, lang_code)
        if audio_bytes:
            st.markdown("**Listen to treatment advice:**")
            st.audio(audio_bytes, format="audio/mp3", start_time=0)
        else:
            st.caption(" Audio unavailable — check internet connection")

    # Sources
    if sources:
        with st.expander(f" Sources ({len(sources)} verified passages)"):
            st.caption("Every recommendation is grounded in these verified documents.")
            for s in sources:
                org_tag = f" · {s['organization']}" if s.get("organization") else ""
                st.markdown(f"**{s['source']} — Page {s['page']+1}{org_tag}**")
                st.caption(str(s.get("content", ""))[:200] + "...")

    # Expert mode — Section 51/53: technical details behind an expandable
    # panel so a normal farmer isn't shown ML internals by default.
    if expert_mode:
        with st.expander(" Why this result? (expert mode)"):
            st.write(f"**Status:** {status} | **Evidence status:** {evidence_status or 'n/a'}")
            st.write(f"**Raw CNN confidence:** {conf*100:.1f}% (not calibrated — see README)")
            if result.get("margin") is not None:
                st.write(f"**Margin (top1 vs top2):** {result['margin']*100:.1f}%")
            if result.get("entropy") is not None:
                st.write(f"**Entropy:** {result['entropy']:.3f} nats")
            iq = result.get("image_quality")
            if iq:
                st.write(f"**Image quality:** blur_variance={iq.get('blur_variance')}, "
                         f"brightness={iq.get('brightness')}, green_ratio={iq.get('green_ratio')}")
            top5 = result.get("top5") or top3
            if top5:
                st.caption("Top predictions:")
                render_top3_chart(top5)

            gradcam_b64 = result.get("gradcam_image_base64")
            if gradcam_b64:
                st.markdown("**Model attention (Grad-CAM)**")
                st.caption(
                    "This highlights which regions of the photo most influenced the model's "
                    "prediction. It does NOT prove the diagnosis is correct — it can highlight "
                    "a leaf edge or background just as easily as the actual lesion. Use it for "
                    "transparency, not as confirmation."
                )
                st.image(base64.b64decode(gradcam_b64), caption="Grad-CAM overlay", use_container_width=True)
            elif expert_mode:
                st.caption("Grad-CAM not requested for this result.")

    st.divider()


#  Sidebar 
with st.sidebar:
    st.markdown("##  Crop Disease Detector")
    st.markdown("---")

    selected_lang = st.selectbox(" Select Your Language", list(LANG_MAP.keys()), index=0)
    lang_code     = LANG_MAP[selected_lang]

    st.markdown("---")
    st.markdown("###  Knowledge Base")
    st.markdown(" ICAR Crop Disease Guides")
    st.markdown(" FAO Pesticide Bulletins")
    st.markdown(" 38 Disease Classes")
    st.markdown(" 54,306 Training Images")

    st.markdown("---")
    auto_tts = st.checkbox(" Auto-play treatment audio", value=True)
    expert_mode = st.checkbox(
        " Expert mode", value=False,
        help="Shows technical details (confidence margin/entropy, image-quality metrics, "
             "Grad-CAM visual explanation) behind a 'why this result?' panel. Off by default "
             "so farmer-facing results stay simple (Section 53)."
    )

    st.markdown("---")
    with st.expander(" Weather (optional)"):
        st.caption("You enter these yourself — nothing is fetched automatically. Leave blank to skip spread-risk estimation.")
        w_temp = st.number_input("Temperature (°C)", min_value=-10.0, max_value=55.0, value=None, step=1.0)
        w_humidity = st.number_input("Humidity (%)", min_value=0.0, max_value=100.0, value=None, step=1.0)
        w_rain = st.number_input("Recent rainfall (mm)", min_value=0.0, max_value=500.0, value=None, step=1.0)

    st.markdown("---")
    if check_backend():
        st.success(f" Backend: Online ({API_BASE})")
    else:
        hint = (
            "Run: uvicorn backend.main:app --port 8001"
            if API_BASE.startswith("http://localhost")
            else "Check the Render dashboard logs -- it may still be starting, asleep (free tier), or crashed."
        )
        st.error(f" Backend: Offline\nTried: {API_BASE}\n{hint}")

    st.markdown("---")
    st.warning(
        " Agricultural advice only. "
        "Always consult your local KVK or agriculture officer "
        "before applying any pesticide."
    )


#  Main 
st.title(" Crop Disease Detector")
st.caption(
    f"CNN ResNet-50 + Groq Vision + RAG Treatment  "
    f"ICAR / FAO Sources  Language: {selected_lang}"
)

c1, c2, c3, c4 = st.columns(4)
c1.metric(" Diseases",        "38 classes")
c2.metric(" Training Images", "54,306")
c3.metric(" Languages",       "4 Indian")
c4.metric(" PDF Sources",     "10 ICAR/FAO")

st.divider()

#  Section 1: Image upload 
st.markdown("###  Upload Crop Leaf Photo")
uploaded = st.file_uploader(
    "Upload a crop leaf photo",
    type = ["jpg", "jpeg", "png"],
    help = "Upload a clear photo of a single crop leaf",
)

if uploaded:
    col_img, col_result = st.columns([1, 2])
    with col_img:
        st.image(uploaded, caption="Uploaded Leaf", use_container_width=True)
        st.caption(f"File: {uploaded.name} | Size: {len(uploaded.getvalue())//1024}KB")
    with col_result:
        weather = {"temperature_c": w_temp, "humidity_pct": w_humidity, "recent_rainfall_mm": w_rain}
        with st.spinner(" Analysing — this may take 5-10 seconds..."):
            result = diagnose_image(uploaded.getvalue(), lang_code, explain=expert_mode, weather=weather)
        render_result(result, selected_lang, lang_code, auto_tts, expert_mode=expert_mode)

        # Phase 6 (Section 55): track progression over time by comparing
        # this diagnosis to one saved earlier -- no images are stored
        # server-side, just the diagnosis summary, in this session only.
        if result and result.get("status") in ("known_disease", "healthy"):
            st.markdown("---")
            col_save, col_compare = st.columns(2)
            with col_save:
                if st.button(" Save as baseline for progress tracking"):
                    st.session_state["progression_baseline"] = {
                        "disease_name": result["disease_name"],
                        "severity"    : result["severity"],
                        "confidence"  : result["confidence"],
                        "is_healthy"  : result["is_healthy"],
                    }
                    st.success("Saved. Upload a later photo and click 'Compare' to see the trend.")
            baseline = st.session_state.get("progression_baseline")
            with col_compare:
                if baseline and st.button(" Compare with saved baseline"):
                    later = {
                        "disease_name": result["disease_name"],
                        "severity"    : result["severity"],
                        "confidence"  : result["confidence"],
                        "is_healthy"  : result["is_healthy"],
                    }
                    prog = compare_progression_api(baseline, later)
                    if prog:
                        verdict_color = {"improving": "#28a745", "worsening": "#dc3545", "stable": "#ffc107"}.get(prog["verdict"], "#888")
                        st.markdown(
                            f'<span style="background:{verdict_color}22;color:{verdict_color};'
                            f'border:1px solid {verdict_color}55;padding:4px 12px;border-radius:100px;'
                            f'font-size:0.85rem;font-weight:700;">{prog["verdict"].upper()}</span>',
                            unsafe_allow_html=True,
                        )
                        st.write(prog["explanation"])
                        st.caption(prog["caveat"])
else:
    st.info(
        " Upload a crop leaf photo above to get started.\n\n"
        "The AI will detect the disease, assess severity, and provide "
        "treatment advice from ICAR/FAO sources in your language."
    )

#  Section 1b: Multiple photos (Section 16)
st.markdown("---")
st.markdown("###  Or Upload Several Photos of the Same Plant")
st.caption("Useful when one photo isn't conclusive — the result reflects how much the photos actually agree, not just an average.")
multi_uploaded = st.file_uploader(
    "Upload 2-5 photos of the same affected plant",
    type                = ["jpg", "jpeg", "png"],
    accept_multiple_files = True,
    key                 = "multi_upload",
)

if multi_uploaded and len(multi_uploaded) >= 2:
    cols = st.columns(min(len(multi_uploaded), 5))
    for c, f in zip(cols, multi_uploaded):
        c.image(f, use_container_width=True, caption=f.name)

    if st.button(" Diagnose from Multiple Photos", type="primary"):
        with st.spinner(f" Analysing {len(multi_uploaded)} photos..."):
            multi_result = diagnose_multi(multi_uploaded, lang_code)
        render_result(multi_result, selected_lang, lang_code, auto_tts, expert_mode=expert_mode)
elif multi_uploaded and len(multi_uploaded) == 1:
    st.caption(" Add at least one more photo, or use the single-photo uploader above.")

#  Section 1c: Field survey (Section 56)
st.markdown("---")
st.markdown("###  Or Survey Several Plants Across Your Field")
st.caption("Unlike the option above, these can be DIFFERENT plants — you'll get a breakdown, not one diagnosis. This is a sample statistic, not treatment advice for any single plant.")
field_uploaded = st.file_uploader(
    "Upload photos from around your field",
    type                = ["jpg", "jpeg", "png"],
    accept_multiple_files = True,
    key                 = "field_upload",
)

if field_uploaded:
    if st.button(f" Survey {len(field_uploaded)} Photos", type="secondary"):
        with st.spinner(f" Analysing {len(field_uploaded)} photos..."):
            survey = diagnose_field(field_uploaded)
        if survey:
            st.markdown(
                f"**{survey['valid_image_count']}/{survey['total_images']} photos usable** "
                f"({survey['unknown_image_count']} could not be diagnosed)"
            )
            if survey["class_counts"]:
                names  = [n.replace("___", " — ").replace("_", " ") for n in survey["class_counts"].keys()]
                counts = list(survey["class_counts"].values())
                df = pd.DataFrame({"Condition": names, "Count": counts})
                fig = px.bar(df, x="Count", y="Condition", orientation="h", title="Photos per condition")
                fig.update_layout(height=250, margin=dict(l=0, r=20, t=40, b=0),
                                   plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", font_color="#ffffff")
                st.plotly_chart(fig, use_container_width=True)
                st.metric("Affected-photo ratio", f"{survey['affected_image_ratio']*100:.0f}%")
            st.caption(survey["caveat"])

#  Section 2: Voice + Image
st.markdown("---")
st.markdown("###  Or Upload Image + Voice Together")
st.caption("Whisper auto-detects your language — no need to select manually")

col_v1, col_v2 = st.columns(2)
with col_v1:
    st.markdown("**Crop leaf photo**")
    voice_image = st.file_uploader(
        "Crop leaf photo",
        type             = ["jpg", "jpeg", "png"],
        key              = "voice_image",
        label_visibility = "collapsed",
    )
with col_v2:
    st.markdown("**Voice note (any Indian language)**")
    voice_audio = st.file_uploader(
        "Voice note",
        type             = ["mp3", "wav", "ogg", "m4a"],
        key              = "voice_audio",
        label_visibility = "collapsed",
    )

if voice_image and voice_audio:
    st.audio(voice_audio, format=voice_audio.type)
    if st.button(" Diagnose with Voice", type="primary"):
        with st.spinner(" Whisper transcribing + analysing..."):
            try:
                r = requests.post(
                    f"{API_BASE}/diagnose-voice",
                    files   = {
                        "image": (voice_image.name, voice_image.getvalue(), "image/jpeg"),
                        "audio": (voice_audio.name, voice_audio.getvalue(), voice_audio.type),
                    },
                    timeout = 180,   # allows for a free-plan backend waking up
                )
                r.raise_for_status()
                vr         = r.json()
                transcript = vr.get("transcript", "")
                v_lang     = vr.get("transcript_language", "unknown")
                v_code     = vr.get("lang_code", "en")

                st.success(f" Whisper heard ({v_lang}): **{transcript}**")

                col_vi, col_vr = st.columns([1, 2])
                with col_vi:
                    st.image(voice_image, caption="Uploaded Leaf", use_container_width=True)
                with col_vr:
                    render_result(vr, v_lang, v_code, auto_tts, expert_mode=expert_mode)

            except Exception as e:
                st.error(f"Voice diagnosis failed: {e}")

elif voice_image and not voice_audio:
    st.caption(" Add a voice note to use voice diagnosis")
elif voice_audio and not voice_image:
    st.caption(" Add a leaf photo to use voice diagnosis")
