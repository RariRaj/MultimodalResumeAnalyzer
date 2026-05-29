# ═══════════════════════════════════════════════════════════════
#  AI-POWERED RESUME ANALYZER AND JOB MATCHER
#  Multimodal + Generative AI Project
#
#  Stack:
#    PDF parsing      → pdfplumber
#    Classification   → BiLSTM + Custom Attention (your trained model)
#    GenAI feedback   → Google Gemini 2.0 Flash API
#    Deployment       → Streamlit Cloud
# ═══════════════════════════════════════════════════════════════

import os
import re
import json
import pickle
import warnings
import numpy as np
import streamlit as st
import pdfplumber
import google.generativeai as genai
import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras.layers import Layer
from tensorflow.keras.preprocessing.sequence import pad_sequences

warnings.filterwarnings("ignore")
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"


# ══════════════════════════════════════════════════════════════
#  1. GEMINI API SETUP
#  Get your free API key at: https://aistudio.google.com
#  Add it to Streamlit secrets as: GEMINI_API_KEY = "your_key"
# ══════════════════════════════════════════════════════════════


def setup_gemini():
    """
    Initialise Gemini API.
    Reads key from Streamlit secrets (deployment)
    or environment variable (local development).
    """
    try:
        # Streamlit Cloud — add in Settings → Secrets
        api_key = st.secrets["GEMINI_API_KEY"]
    except Exception:
        # Local development — set as environment variable
        api_key = os.getenv("GEMINI_API_KEY", "")

    if not api_key:
        st.error(
            "❌ Gemini API key not found.\n\n"
            "**Local:** Set `GEMINI_API_KEY` as an environment variable.\n\n"
            "**Streamlit Cloud:** Add it in Settings → Secrets:\n"
            "```\nGEMINI_API_KEY = 'your_key_here'\n```\n\n"
            "Get a free key at: https://aistudio.google.com"
        )
        return None

    genai.configure(api_key=api_key)
    return genai.GenerativeModel("gemini-2.5-flash")


# ══════════════════════════════════════════════════════════════
#  2. ATTENTION LAYER — must match training exactly
# ══════════════════════════════════════════════════════════════


class AttentionLayer(Layer):
    """
    Bahdanau-style additive self-attention.
    e_t = tanh(h_t @ W + b)
    a_t = softmax(e)_t
    context = Σ_t (a_t * h_t)
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def build(self, input_shape):
        self.W = self.add_weight(
            name="attention_W",
            shape=(input_shape[-1], 1),
            initializer="glorot_uniform",
            trainable=True,
        )
        self.b = self.add_weight(
            name="attention_b",
            shape=(1,),
            initializer="zeros",
            trainable=True,
        )
        super().build(input_shape)

    def call(self, x):
        e = tf.nn.tanh(tf.matmul(x, self.W) + self.b)
        a = tf.nn.softmax(e, axis=1)
        context = tf.reduce_sum(x * a, axis=1)
        return context

    def get_config(self):
        return super().get_config()


# ══════════════════════════════════════════════════════════════
#  3. MODEL BUILDER — identical to training architecture
# ══════════════════════════════════════════════════════════════


def build_model(num_classes=43, max_vocab=25000, max_len=300):
    l2 = tf.keras.regularizers.l2(1e-4)

    inputs = tf.keras.Input(shape=(max_len,), name="resume_input")

    x = layers.Embedding(
        input_dim=max_vocab,
        output_dim=256,
        embeddings_regularizer=l2,
        name="word_embedding",
    )(inputs)
    x = layers.SpatialDropout1D(0.2, name="spatial_dropout")(x)
    x = layers.Bidirectional(
        layers.LSTM(128, return_sequences=True, dropout=0.2, recurrent_dropout=0.1),
        name="bilstm",
    )(x)

    attention_out = AttentionLayer(name="attention")(x)
    maxpool_out = layers.GlobalMaxPooling1D(name="global_max_pool")(x)
    x = layers.Concatenate(name="combine")([attention_out, maxpool_out])

    x = layers.BatchNormalization(name="batch_norm_1")(x)
    x = layers.Dropout(0.4, name="dropout_1")(x)
    x = layers.Dense(512, activation="relu", kernel_regularizer=l2, name="dense_1")(x)
    x = layers.BatchNormalization(name="batch_norm_2")(x)
    x = layers.Dropout(0.35, name="dropout_2")(x)
    x = layers.Dense(256, activation="relu", kernel_regularizer=l2, name="dense_2")(x)
    x = layers.BatchNormalization(name="batch_norm_3")(x)
    x = layers.Dropout(0.25, name="dropout_3")(x)
    x = layers.Dense(128, activation="relu", kernel_regularizer=l2, name="dense_3")(x)
    x = layers.Dropout(0.2, name="dropout_4")(x)

    outputs = layers.Dense(num_classes, activation="softmax", name="output")(x)

    return tf.keras.Model(inputs=inputs, outputs=outputs, name="ResumeClassifier")


# ══════════════════════════════════════════════════════════════
#  4. LOAD ALL ARTEFACTS
# ══════════════════════════════════════════════════════════════


@st.cache_resource
def load_model_and_assets():
    curr_dir = os.path.dirname(os.path.abspath(__file__))
    assets = os.path.join(curr_dir, "streamlit_assets")

    weights_path = os.path.join(assets, "model_weights.weights.h5")
    tokenizer_path = os.path.join(assets, "tokenizer.pkl")
    le_path = os.path.join(assets, "label_encoder.pkl")
    config_path = os.path.join(assets, "config.json")

    if os.path.exists(config_path):
        with open(config_path) as f:
            cfg = json.load(f)
        max_len = cfg.get("MAX_LEN", 300)
        max_vocab = cfg.get("MAX_VOCAB", 25000)
        num_classes = cfg.get("NUM_CLASSES", 43)
    else:
        max_len, max_vocab, num_classes = 300, 25000, 43

    model = build_model(num_classes=num_classes, max_vocab=max_vocab, max_len=max_len)
    _ = model(tf.zeros((1, max_len), dtype=tf.int32), training=False)

    if not os.path.exists(weights_path):
        st.error(f"❌ Weights not found: {weights_path}")
        return None, None, None, None

    try:
        model.load_weights(weights_path)
    except Exception as e:
        st.error(f"❌ Weight loading failed:\n{e}")
        return None, None, None, None

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with open(tokenizer_path, "rb") as f:
            tokenizer = pickle.load(f)
        with open(le_path, "rb") as f:
            le = pickle.load(f)

    return model, tokenizer, le, max_len


# ══════════════════════════════════════════════════════════════
#  5. PDF TEXT EXTRACTION — multimodal input
# ══════════════════════════════════════════════════════════════


def extract_text_from_pdf(uploaded_file) -> str:
    """
    Extract raw text from an uploaded PDF file using pdfplumber.

    Parameters:
        uploaded_file: Streamlit UploadedFile object

    Returns:
        str — extracted text from all pages joined together
    """
    text = ""
    try:
        with pdfplumber.open(uploaded_file) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
    except Exception as e:
        st.error(f"❌ PDF extraction failed: {e}")
        return ""

    if not text.strip():
        st.warning(
            "⚠️ Could not extract text from this PDF.\n"
            "This may be a scanned/image-based PDF. "
            "Please paste your resume text manually below."
        )
    return text.strip()


# ══════════════════════════════════════════════════════════════
#  6. TEXT CLEANING — same as training pipeline
# ══════════════════════════════════════════════════════════════

import nltk
import time


def _download_stopwords(max_attempts: int = 3) -> bool:
    for attempt in range(max_attempts):
        try:
            nltk.download("stopwords", quiet=True, force=True)
            from nltk.corpus import stopwords as _sw

            _ = _sw.words("english")
            return True
        except Exception:
            if attempt < max_attempts - 1:
                time.sleep(2)
    return False


_nltk_ok = _download_stopwords()

if _nltk_ok:
    from nltk.corpus import stopwords as _nltk_sw

    _NLTK_STOPS = set(_nltk_sw.words("english"))
else:
    _NLTK_STOPS = {
        "i",
        "me",
        "my",
        "we",
        "our",
        "you",
        "your",
        "he",
        "him",
        "his",
        "she",
        "her",
        "they",
        "them",
        "what",
        "this",
        "that",
        "am",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "have",
        "has",
        "had",
        "do",
        "does",
        "did",
        "a",
        "an",
        "the",
        "and",
        "but",
        "or",
        "as",
        "of",
        "at",
        "by",
        "for",
        "with",
        "in",
        "out",
        "on",
        "off",
        "to",
        "from",
        "up",
        "down",
        "not",
        "so",
        "than",
        "too",
        "very",
        "can",
        "will",
        "just",
        "should",
        "now",
        "s",
        "t",
        "don",
        "won",
        "ain",
    }

RESUME_GENERIC_WORDS = {
    "experience",
    "work",
    "company",
    "team",
    "management",
    "skills",
    "responsibilities",
    "working",
    "worked",
    "years",
    "role",
    "position",
    "job",
    "career",
    "professional",
    "strong",
    "ability",
    "knowledge",
    "excellent",
    "good",
    "including",
    "also",
    "well",
    "able",
    "various",
    "using",
    "used",
    "use",
    "ensure",
    "provide",
    "support",
    "help",
    "new",
    "current",
    "currently",
    "previous",
    "looking",
    "seeking",
    "responsible",
    "managing",
    "leading",
    "develop",
    "developed",
    "developing",
    "maintain",
    "maintained",
}
ALL_STOP = _NLTK_STOPS.union(RESUME_GENERIC_WORDS)

DOMAIN_BOOST = {
    "database administrator": "dba nosql mongodb redis elasticsearch oracle database administration backup recovery replication clustering",
    "sql developer": "tsql plsql stored procedures triggers views sql server mysql postgresql query optimization",
    "python developer": "django flask fastapi pandas numpy scikit tensorflow pytorch python scripting automation",
    "java developer": "spring boot hibernate maven gradle junit jvm tomcat microservices java enterprise",
    "react developer": "react jsx redux hooks typescript webpack frontend ui ux components css html angular vue",
    "etl developer": "etl pipeline informatica talend ssis pentaho data warehouse extract transform load airflow",
    "network security engineer": "firewall vpn ids ips penetration testing cybersecurity siem nist encryption ssl tls vulnerability",
    "information technology": "helpdesk itil service desk hardware troubleshooting active directory windows linux sysadmin it support",
}


def clean_resume(text: str, category: str = None) -> str:
    text = str(text)
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    text = text.lower().strip()
    words = [w for w in text.split() if w not in ALL_STOP and len(w) > 2]
    text = " ".join(words)
    if category:
        cat_lower = category.lower()
        for key, boost in DOMAIN_BOOST.items():
            if key in cat_lower or cat_lower in key:
                text = text + " " + boost
    return text


# ══════════════════════════════════════════════════════════════
#  7. TWO-PASS CLASSIFICATION — your BiLSTM + Attention model
# ══════════════════════════════════════════════════════════════


def classify_resume(resume_text, model, tokenizer, le, max_len=300, top_n=3):
    """
    Two-pass inference for best accuracy.
    Pass 1 → initial category.
    Pass 2 → refine with domain boost keywords.
    """

    def _infer(text):
        seq = tokenizer.texts_to_sequences([text])
        padded = pad_sequences(seq, maxlen=max_len, padding="post", truncating="post")
        return model.predict(padded, verbose=0)[0]

    proba1 = _infer(clean_resume(resume_text))
    top_cat = le.classes_[np.argmax(proba1)]

    proba = _infer(clean_resume(resume_text, category=top_cat))
    top_idx = np.argsort(proba)[::-1][:top_n]

    return [
        {"category": le.classes_[i], "confidence": float(proba[i])} for i in top_idx
    ]


# ══════════════════════════════════════════════════════════════
#  8. GEMINI ANALYSIS — the GenAI heart of the project
#  One structured prompt → Gemini returns JSON with 5 sections
# ══════════════════════════════════════════════════════════════


def analyze_resume_with_gemini(
    gemini_model, resume_text: str, predicted_category: str, confidence: float
) -> dict:
    """
    Send resume + predicted category to Gemini 2.0 Flash.
    Returns structured analysis with 5 components.

    Parameters:
        gemini_model       : Gemini GenerativeModel instance
        resume_text        : raw resume text
        predicted_category : BiLSTM predicted job category
        confidence         : prediction confidence (0-1)

    Returns:
        dict with keys: score, skill_gap, suggestions,
                        improved_bullets, cover_letter
    """

    prompt = f"""
You are an expert career coach and HR specialist with 15 years of experience.
Analyze the following resume and provide structured feedback.

PREDICTED JOB CATEGORY: {predicted_category}
MODEL CONFIDENCE: {confidence*100:.1f}%

RESUME TEXT:
{resume_text[:3000]}

Respond ONLY with a valid JSON object. No markdown, no explanation outside JSON.
Use this exact structure:

{{
  "score": <integer 0-100 representing overall resume quality>,
  "score_breakdown": {{
    "content_quality": <0-25>,
    "technical_skills": <0-25>,
    "experience_clarity": <0-25>,
    "ats_friendliness": <0-25>
  }},
  "skill_gap": {{
    "present_skills": ["skill1", "skill2", "skill3"],
    "missing_skills": ["skill1", "skill2", "skill3", "skill4", "skill5"],
    "recommended_certifications": ["cert1", "cert2"]
  }},
  "suggestions": [
    "Specific actionable improvement suggestion 1",
    "Specific actionable improvement suggestion 2",
    "Specific actionable improvement suggestion 3",
    "Specific actionable improvement suggestion 4",
    "Specific actionable improvement suggestion 5"
  ],
  "improved_bullets": [
    "Rewritten bullet point 1 — stronger and more quantified",
    "Rewritten bullet point 2 — stronger and more quantified",
    "Rewritten bullet point 3 — stronger and more quantified"
  ],
  "cover_letter": "A professional 3-paragraph cover letter for a {predicted_category} role. First paragraph: strong opening. Second paragraph: relevant skills and achievements. Third paragraph: confident closing with call to action."
}}
"""

    try:
        response = gemini_model.generate_content(prompt)
        raw = response.text.strip()

        # Clean any accidental markdown fences
        raw = re.sub(r"```json\s*", "", raw)
        raw = re.sub(r"```\s*", "", raw)
        raw = raw.strip()

        result = json.loads(raw)
        return result

    except json.JSONDecodeError:
        # If JSON parse fails, return a graceful fallback
        return {
            "score": 0,
            "score_breakdown": {
                "content_quality": 0,
                "technical_skills": 0,
                "experience_clarity": 0,
                "ats_friendliness": 0,
            },
            "skill_gap": {
                "present_skills": [],
                "missing_skills": [],
                "recommended_certifications": [],
            },
            "suggestions": ["Gemini response could not be parsed. Please try again."],
            "improved_bullets": [],
            "cover_letter": "Could not generate cover letter. Please try again.",
        }
    except Exception as e:
        st.error(f"❌ Gemini API error: {e}")
        return None


# ══════════════════════════════════════════════════════════════
#  9. UI HELPER — score colour
# ══════════════════════════════════════════════════════════════


def score_colour(score: int) -> str:
    if score >= 80:
        return "🟢"
    elif score >= 60:
        return "🟡"
    else:
        return "🔴"


# ══════════════════════════════════════════════════════════════
#  10. STREAMLIT UI
# ══════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="AI Resume Analyzer",
    page_icon="📄",
    layout="wide",
)

# Header
st.title("📄 AI-Powered Resume Analyzer")
st.markdown(
    "Upload your resume as a **PDF** or paste the text directly. "
    "The system will classify your job category using **BiLSTM + Attention** "
    "and generate personalised feedback using **Google Gemini AI**."
)
st.divider()

# Sidebar — about
with st.sidebar:
    st.header("ℹ️ How it works")
    st.markdown("""
    **Step 1 — Multimodal Input**
    Upload a PDF resume or paste text directly.

    **Step 2 — PDF Extraction**
    `pdfplumber` extracts text from your PDF.

    **Step 3 — NLP Classification**
    BiLSTM + Attention model classifies your resume
    into 1 of 43 professional job categories.

    **Step 4 — GenAI Analysis**
    Google Gemini AI analyses your resume and provides:
    - Quality score (0–100)
    - Skill gap analysis
    - 5 improvement suggestions
    - Rewritten bullet points
    - Auto-generated cover letter
    """)
    st.divider()
    st.markdown("**Tech Stack**")
    st.markdown("""
    - 🧠 BiLSTM + Attention (TensorFlow)
    - 🤖 Google Gemini 2.0 Flash
    - 📄 pdfplumber (PDF parsing)
    - 🚀 Streamlit Cloud
    """)

# Load model
model, tokenizer, le, MAX_LEN = load_model_and_assets()
if model is None:
    st.stop()

# Setup Gemini
gemini_model = setup_gemini()

# ── INPUT SECTION ─────────────────────────────────────────────
st.subheader("📥 Input Your Resume")

input_method = st.radio(
    "Choose input method:", ["📎 Upload PDF", "✍️ Paste Text"], horizontal=True
)

resume_text = ""

if input_method == "📎 Upload PDF":
    uploaded_file = st.file_uploader(
        "Upload your resume (PDF only)",
        type=["pdf"],
        help="Max 5MB. Text-based PDFs work best. Scanned PDFs may not extract correctly.",
    )
    if uploaded_file:
        with st.spinner("📄 Extracting text from PDF..."):
            resume_text = extract_text_from_pdf(uploaded_file)
        if resume_text:
            st.success(f"✅ Text extracted — {len(resume_text.split())} words found")
            with st.expander("Preview extracted text"):
                st.text(
                    resume_text[:1000] + "..."
                    if len(resume_text) > 1000
                    else resume_text
                )

else:
    resume_text = st.text_area(
        "Paste your resume text here",
        height=300,
        placeholder="Paste the full text of your resume...",
    )

# ── ANALYSE BUTTON ────────────────────────────────────────────
st.divider()

col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    analyse_btn = st.button(
        "🔍 Analyse My Resume",
        type="primary",
        use_container_width=True,
        disabled=(not resume_text.strip()),
    )

# ── RESULTS ───────────────────────────────────────────────────
if analyse_btn and resume_text.strip():

    # ── Step 1: Classify ──────────────────────────────────────
    with st.spinner("🧠 Classifying resume with BiLSTM + Attention..."):
        results = classify_resume(resume_text, model, tokenizer, le, max_len=MAX_LEN)

    top_category = results[0]["category"]
    top_confidence = results[0]["confidence"]

    # ── Step 2: Show classification results ───────────────────
    st.subheader("🎯 Job Category Prediction")

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        st.metric(
            label="Top Prediction",
            value=top_category,
            delta=f"{top_confidence*100:.1f}% confidence",
        )
    with col_b:
        st.metric(
            label="2nd Prediction",
            value=results[1]["category"],
            delta=f"{results[1]['confidence']*100:.1f}%",
        )
    with col_c:
        st.metric(
            label="3rd Prediction",
            value=results[2]["category"],
            delta=f"{results[2]['confidence']*100:.1f}%",
        )

    # Confidence bars
    st.markdown("**Prediction confidence:**")
    for r in results:
        conf = r["confidence"] * 100
        st.progress(int(conf), text=f"{r['category']} — {conf:.1f}%")

    st.divider()

    # ── Step 3: Gemini AI Analysis ────────────────────────────
    if gemini_model is None:
        st.warning("⚠️ Gemini API not configured. Showing classification only.")
        st.stop()

    with st.spinner("🤖 Gemini AI is analysing your resume..."):
        analysis = analyze_resume_with_gemini(
            gemini_model, resume_text, top_category, top_confidence
        )

    if analysis is None:
        st.error("❌ Gemini analysis failed. Please try again.")
        st.stop()

    # ── RESULTS TABS ──────────────────────────────────────────
    st.subheader("🤖 Gemini AI Analysis")

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "📊 Score",
            "🔍 Skill Gap",
            "💡 Suggestions",
            "✍️ Improved Bullets",
            "📝 Cover Letter",
        ]
    )

    # TAB 1 — Score
    with tab1:
        score = analysis.get("score", 0)
        icon = score_colour(score)

        col_score, col_breakdown = st.columns([1, 2])

        with col_score:
            st.markdown(f"### {icon} Overall Score")
            st.markdown(
                f"<h1 style='font-size:72px;margin:0'>{score}</h1>"
                f"<p style='color:gray'>out of 100</p>",
                unsafe_allow_html=True,
            )
            if score >= 80:
                st.success("Excellent resume! Minor tweaks needed.")
            elif score >= 60:
                st.warning("Good foundation. Improvements will help.")
            else:
                st.error("Needs significant improvement.")

        with col_breakdown:
            st.markdown("### Score Breakdown")
            breakdown = analysis.get("score_breakdown", {})
            categories_bd = {
                "Content Quality": breakdown.get("content_quality", 0),
                "Technical Skills": breakdown.get("technical_skills", 0),
                "Experience Clarity": breakdown.get("experience_clarity", 0),
                "ATS Friendliness": breakdown.get("ats_friendliness", 0),
            }
            for label, val in categories_bd.items():
                max_val = 25
                pct = int((val / max_val) * 100)
                colour = "🟢" if pct >= 70 else "🟡" if pct >= 50 else "🔴"
                st.markdown(f"**{colour} {label}**: {val}/25")
                st.progress(pct)

    # TAB 2 — Skill Gap
    with tab2:
        st.markdown(f"### Skill Gap Analysis for **{top_category}**")

        skill_gap = analysis.get("skill_gap", {})

        col_have, col_missing = st.columns(2)

        with col_have:
            st.markdown("#### ✅ Skills You Have")
            present = skill_gap.get("present_skills", [])
            if present:
                for skill in present:
                    st.markdown(f"- {skill}")
            else:
                st.info("No specific skills identified.")

        with col_missing:
            st.markdown("#### ❌ Missing Skills to Add")
            missing = skill_gap.get("missing_skills", [])
            if missing:
                for skill in missing:
                    st.markdown(f"- {skill}")
            else:
                st.success("No major skill gaps detected!")

        certs = skill_gap.get("recommended_certifications", [])
        if certs:
            st.markdown("#### 🏅 Recommended Certifications")
            for cert in certs:
                st.markdown(f"- {cert}")

    # TAB 3 — Suggestions
    with tab3:
        st.markdown("### 💡 Top 5 Improvement Suggestions")
        suggestions = analysis.get("suggestions", [])
        if suggestions:
            for i, tip in enumerate(suggestions, 1):
                st.markdown(
                    f"""<div style='background:var(--secondary-background-color);
                    border-left:4px solid #4CAF50;
                    padding:12px 16px;
                    border-radius:0 8px 8px 0;
                    margin-bottom:10px'>
                    <strong>#{i}</strong> {tip}
                    </div>""",
                    unsafe_allow_html=True,
                )
        else:
            st.info("No suggestions available.")

    # TAB 4 — Improved Bullets
    with tab4:
        st.markdown("### ✍️ AI-Rewritten Bullet Points")
        st.caption(
            "These are stronger, quantified versions of your experience bullets. "
            "Copy and adapt them for your resume."
        )
        bullets = analysis.get("improved_bullets", [])
        if bullets:
            for bullet in bullets:
                st.markdown(
                    f"""<div style='background:var(--secondary-background-color);
                    border-left:4px solid #2196F3;
                    padding:10px 14px;
                    border-radius:0 8px 8px 0;
                    margin-bottom:8px'>
                    ▸ {bullet}
                    </div>""",
                    unsafe_allow_html=True,
                )
            # Copy button
            all_bullets = "\n".join([f"• {b}" for b in bullets])
            st.download_button(
                label="📋 Download improved bullets",
                data=all_bullets,
                file_name="improved_bullets.txt",
                mime="text/plain",
            )
        else:
            st.info("No bullet improvements generated.")

    # TAB 5 — Cover Letter
    with tab5:
        st.markdown(f"### 📝 Auto-Generated Cover Letter")
        st.caption(
            f"Generated for: **{top_category}** role. "
            "Edit before sending — personalise with company name and specific role."
        )
        cover_letter = analysis.get("cover_letter", "")
        if cover_letter:
            st.text_area(
                label="Cover Letter",
                value=cover_letter,
                height=400,
                key="cover_letter_display",
            )
            st.download_button(
                label="📥 Download Cover Letter",
                data=cover_letter,
                file_name=f"cover_letter_{top_category.replace(' ', '_')}.txt",
                mime="text/plain",
            )
        else:
            st.info("No cover letter generated.")

    # ── FOOTER ────────────────────────────────────────────────
    st.divider()
    st.caption(
        "🧠 Classification: BiLSTM + Custom Attention (TensorFlow) | "
        "🤖 Analysis: Google Gemini 2.0 Flash | "
        "📄 PDF Parsing: pdfplumber | "
        "🚀 Deployed on Streamlit Cloud"
    )
