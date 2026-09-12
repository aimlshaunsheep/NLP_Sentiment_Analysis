import streamlit as st
import pandas as pd
import plotly.express as px
import matplotlib.pyplot as plt
import re
import requests
from pathlib import Path
from textblob import TextBlob
from wordcloud import WordCloud

# --- Thread tuning (must be set BEFORE importing torch) ---
import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

# --- NLTK setup ---
import nltk
from nltk.stem import WordNetLemmatizer
from nltk.corpus import wordnet
from nltk import pos_tag

# Download NLTK data (only needed once)
for resource, path in [
    ('punkt', 'tokenizers/punkt'),
    ('averaged_perceptron_tagger', 'taggers/averaged_perceptron_tagger'),
    ('averaged_perceptron_tagger_eng', 'taggers/averaged_perceptron_tagger_eng'),
    ('brown', 'corpora/brown'),
    ('movie_reviews', 'corpora/movie_reviews'),
    ('wordnet', 'corpora/wordnet'),
    ('omw-1.4', 'corpora/omw-1.4'),
]:
    try:
        nltk.data.find(path)
    except LookupError:
        nltk.download(resource, quiet=True)

# --- Transformers setup ---
import torch
torch.set_num_threads(4)

from transformers import (
    pipeline,
    AutoTokenizer,
    AutoConfig,
    AutoModelForSeq2SeqLM,
)

# Set page configuration first
st.set_page_config(page_title="NLP Sentiment Analyzer", layout="wide")

# --- Custom CSS ---
st.markdown("""
<style>
    /* ================================================================
       STREAMLIT THEME VARIABLE OVERRIDES
       ================================================================ */
    :root,
    [data-testid="stAppViewContainer"],
    [data-baseweb="notification"] {
        --alert-warning-background: rgba(185, 28, 28, 0.55) !important;
        --alert-warning-border-color: rgba(252, 165, 165, 0.7) !important;
        --alert-warning-color: #fef2f2 !important;
        --alert-error-background: rgba(185, 28, 28, 0.55) !important;
        --alert-info-background: rgba(185, 28, 28, 0.55) !important;
        --alert-success-background: rgba(22, 163, 74, 0.55) !important;
        --alert-success-border-color: rgba(134, 239, 172, 0.7) !important;
        --alert-success-color: #f0fdf4 !important;
    }

    [data-testid="stAppViewContainer"] .block-container {
        padding-top: 1rem !important;
        padding-bottom: 1rem !important;
    }

    /* ============================================================
       SIDEBAR: one big blue glass box with flex layout
       Top content flows naturally, model box is pinned to bottom
       ============================================================ */
    [data-testid="stSidebar"] {
        background: transparent !important;
    }
    [data-testid="stSidebar"] > div {
        background: transparent !important;
    }

    /* The inner block is the glass panel + a full-height flex column */
    [data-testid="stSidebar"] > div:first-child {
        background: linear-gradient(135deg,
                    rgba(56, 130, 246, 0.28),
                    rgba(37, 99, 235, 0.18)) !important;
        backdrop-filter: blur(14px);
        -webkit-backdrop-filter: blur(14px);
        border: 1px solid rgba(147, 197, 253, 0.45) !important;
        border-radius: 16px !important;
        box-shadow:
            0 8px 32px rgba(37, 99, 235, 0.25),
            inset 0 1px 1px rgba(255, 255, 255, 0.25),
            inset 0 -1px 1px rgba(30, 64, 175, 0.15) !important;
        padding: 18px 14px 16px 14px !important;
        margin: 10px 8px !important;
        box-sizing: border-box;
        width: calc(100% - 16px) !important;
        display: flex !important;
        flex-direction: column !important;
        min-height: calc(100vh - 20px) !important;
    }

    /* Sidebar title */
    .glass-box-title {
        color: #dbeafe;
        font-size: 1.5rem;
        font-weight: 1000;
        margin: 0 0 14px 0;
        letter-spacing: 0.6px;
        text-shadow: 0 1px 3px rgba(0, 0, 0, 0.35);
    }

    /* Sidebar radio options */
    [data-testid="stSidebar"] [role="radiogroup"] {
        gap: 8px;
        display: flex;
        flex-direction: column;
        width: 100%;
    }

    [data-testid="stSidebar"] [role="radiogroup"] label {
        display: flex !important;
        align-items: center;
        width: 100% !important;
        box-sizing: border-box !important;
        background: rgba(255, 255, 255, 0.08);
        border: 1px solid rgba(147, 197, 253, 0.25);
        border-radius: 10px;
        padding: 10px 12px !important;
        margin: 0 !important;
        color: #eff6ff !important;
        font-weight: 500;
        transition: all 0.22s ease;
        cursor: pointer;
        backdrop-filter: blur(6px);
        -webkit-backdrop-filter: blur(6px);
    }

    [data-testid="stSidebar"] [role="radiogroup"] label:hover {
        background: rgba(96, 165, 250, 0.22);
        border-color: rgba(191, 219, 254, 0.55);
        transform: translateX(3px);
    }

    [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
        background: linear-gradient(135deg,
                    rgba(96, 165, 250, 0.45),
                    rgba(59, 130, 246, 0.32));
        border-color: rgba(191, 219, 254, 0.75);
        box-shadow: 0 4px 14px rgba(59, 130, 246, 0.35),
                    inset 0 1px 0 rgba(255, 255, 255, 0.3);
    }

    [data-testid="stSidebar"] [role="radiogroup"] label > div {
        width: 100%;
    }

    [data-testid="stSidebar"] [role="radiogroup"] label > div:first-child {
        display: none;
    }

    /* Sidebar widget labels */
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] .stSlider label,
    [data-testid="stSidebar"] .stCheckbox label {
        color: #dbeafe !important;
    }

    /* ============================================================
       Pin the model box to the bottom:
       target the markdown block that contains the model-inline-box
       using :has(), so we don't accidentally push other widgets
       ============================================================ */
    [data-testid="stSidebar"] > div:first-child > div:has(.model-bottom-pin) {
        margin-top: auto !important;
    }

    /* Inline model info block — pinned bottom-left */
    .model-inline-box {
        background: rgba(15, 23, 42, 0.42);
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        border: 1px solid rgba(147, 197, 253, 0.4);
        border-radius: 12px;
        padding: 12px 14px 10px 14px;
        color: #eff6ff;
        box-shadow:
            inset 0 1px 1px rgba(255, 255, 255, 0.18),
            0 4px 14px rgba(37, 99, 235, 0.22);
        text-align: left;
    }

    .model-inline-box .model-label {
        font-weight: 700;
        color: #bfdbfe;
        font-size: 0.82rem;
        letter-spacing: 1.2px;
        text-transform: uppercase;
        margin-bottom: 6px;
        display: block;
        text-align: left;
    }

    .model-inline-box .model-id {
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        background: rgba(15, 23, 42, 0.55);
        border: 1px solid rgba(147, 197, 253, 0.3);
        border-radius: 8px;
        padding: 6px 8px;
        font-size: 0.78rem;
        color: #e0f2fe;
        word-break: break-all;
        display: block;
        margin-bottom: 6px;
        text-align: left;
    }

    .model-inline-box .model-desc {
        color: #dbeafe;
        font-size: 0.85rem;
        font-weight: 500;
        text-align: left;
    }

    /* ============ BLUE GLASS HEADER ============ */
    .red-header-glass {
        background: linear-gradient(135deg,
                    rgba(56, 130, 246, 0.32),
                    rgba(37, 99, 235, 0.22));
        backdrop-filter: blur(14px);
        -webkit-backdrop-filter: blur(14px);
        border: 1px solid rgba(147, 197, 253, 0.5);
        border-radius: 14px;
        padding: 10px 16px 8px 16px;
        margin: 0 auto 14px auto;
        max-width: 1500px;
        box-shadow:
            0 6px 22px rgba(37, 99, 235, 0.3),
            inset 0 1px 1px rgba(255, 255, 255, 0.25),
            inset 0 -1px 1px rgba(30, 64, 175, 0.18);
        text-align: center;
    }

    .red-header-glass h1 {
        color: #eff6ff !important;
        font-size: 2.2rem !important;
        font-weight: 800 !important;
        margin: 8px 0 4px 0 !important;
        letter-spacing: 1px;
        text-shadow: 0 1px 4px rgba(0, 0, 0, 0.4);
    }

    .red-header-glass p {
        color: #bfdbfe !important;
        font-size: 0.9rem !important;
        margin: 0 !important;
        font-weight: 500;
        letter-spacing: 0.25px;
    }

    /* Streamlit container styled as a red glass box */
    div[data-testid="stVerticalBlock"]:has(> div > div > .red-box-marker) {
        background: linear-gradient(135deg,
                    rgba(239, 68, 68, 0.26),
                    rgba(185, 28, 28, 0.18)) !important;
        backdrop-filter: blur(14px);
        -webkit-backdrop-filter: blur(14px);
        border: 1px solid rgba(252, 165, 165, 0.45) !important;
        border-radius: 18px !important;
        padding: 22px 24px 20px 24px !important;
        margin-bottom: 18px !important;
        box-shadow:
            0 8px 32px rgba(185, 28, 28, 0.25),
            inset 0 1px 1px rgba(255, 255, 255, 0.22),
            inset 0 -1px 1px rgba(127, 29, 29, 0.18) !important;
    }

    .red-box-marker {
        display: none;
    }

    .red-content-title {
        color: #fff1f2;
        font-size: 1.6rem;
        font-weight: 800;
        margin: 0 0 14px 0;
        letter-spacing: 0.5px;
        text-shadow: 0 1px 3px rgba(0, 0, 0, 0.35);
    }

    div[data-testid="stVerticalBlock"]:has(> div > div > .red-box-marker) textarea {
        background: rgba(15, 23, 42, 0.28) !important;
        border: 1px solid rgba(252, 165, 165, 0.4) !important;
        border-radius: 10px !important;
        color: #fff5f5 !important;
    }

    div[data-testid="stVerticalBlock"]:has(> div > div > .red-box-marker) textarea::placeholder {
        color: rgba(254, 202, 202, 0.6) !important;
    }

    div[data-testid="stVerticalBlock"]:has(> div > div > .red-box-marker) label {
        color: #fecaca !important;
    }

    /* ============ BLUE GLASS BUTTONS ============ */
    div[data-testid="stButton"] > button,
    div[data-testid="stDownloadButton"] > button,
    div[data-testid="stVerticalBlock"]:has(> div > div > .red-box-marker) .stButton > button,
    div[data-testid="stVerticalBlock"]:has(> div > div > .red-box-marker) .stDownloadButton > button {
        background: linear-gradient(135deg,
                    rgba(96, 165, 250, 0.75),
                    rgba(59, 130, 246, 0.6)) !important;
        border: 1px solid rgba(191, 219, 254, 0.85) !important;
        border-radius: 10px !important;
        color: #ffffff !important;
        font-weight: 600 !important;
        padding: 8px 26px !important;
        transition: all 0.22s ease !important;
        box-shadow: 0 4px 14px rgba(59, 130, 246, 0.4) !important;
    }

    div[data-testid="stButton"] > button:hover,
    div[data-testid="stDownloadButton"] > button:hover,
    div[data-testid="stVerticalBlock"]:has(> div > div > .red-box-marker) .stButton > button:hover,
    div[data-testid="stVerticalBlock"]:has(> div > div > .red-box-marker) .stDownloadButton > button:hover {
        background: linear-gradient(135deg,
                    rgba(59, 130, 246, 0.95),
                    rgba(37, 99, 235, 0.9)) !important;
        border-color: rgba(191, 219, 254, 1) !important;
        color: #ffffff !important;
        transform: translateY(-1px) !important;
        box-shadow: 0 6px 22px rgba(37, 99, 235, 0.7) !important;
    }

    div[data-testid="stButton"] > button:focus,
    div[data-testid="stDownloadButton"] > button:focus,
    div[data-testid="stVerticalBlock"]:has(> div > div > .red-box-marker) .stButton > button:focus {
        outline: none !important;
        box-shadow: 0 0 0 3px rgba(147, 197, 253, 0.45),
                    0 6px 18px rgba(59, 130, 246, 0.55) !important;
    }

    div[data-testid="stButton"] > button:active,
    div[data-testid="stDownloadButton"] > button:active,
    div[data-testid="stVerticalBlock"]:has(> div > div > .red-box-marker) .stButton > button:active {
        transform: translateY(0) !important;
        background: linear-gradient(135deg,
                    rgba(37, 99, 235, 0.95),
                    rgba(29, 78, 216, 0.9)) !important;
        box-shadow: 0 3px 10px rgba(37, 99, 235, 0.5) !important;
    }

    /* ================================================================
       ALERT BOXES — RED WARNINGS + GREEN SUCCESS
       ================================================================ */
    div[data-testid="stAlert"][kind="warning"],
    div[data-testid="stAlert"][kind="error"],
    div[data-testid="stAlert"][kind="info"],
    div[data-testid="stAlert"][data-baseweb="notification"][kind="warning"] {
        background: rgba(185, 28, 28, 0.55) !important;
        background-color: rgba(185, 28, 28, 0.55) !important;
        background-image: linear-gradient(135deg,
                    rgba(239, 68, 68, 0.55),
                    rgba(185, 28, 28, 0.55)) !important;
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border: 1px solid rgba(252, 165, 165, 0.7) !important;
        border-radius: 14px !important;
        box-shadow:
            0 6px 22px rgba(185, 28, 28, 0.4),
            inset 0 1px 1px rgba(255, 255, 255, 0.25) !important;
        color: #fef2f2 !important;
        overflow: hidden !important;
    }

    div[data-testid="stAlert"][kind="warning"] > div,
    div[data-testid="stAlert"][kind="warning"] > div > div,
    div[data-testid="stAlert"][kind="warning"] > div > div > div,
    div[data-testid="stAlert"][kind="error"] > div,
    div[data-testid="stAlert"][kind="error"] > div > div,
    div[data-testid="stAlert"][kind="error"] > div > div > div,
    div[data-testid="stAlert"][kind="info"] > div,
    div[data-testid="stAlert"][kind="info"] > div > div,
    div[data-testid="stAlert"][kind="info"] > div > div > div {
        background: transparent !important;
        background-color: transparent !important;
        background-image: none !important;
        border: none !important;
        box-shadow: none !important;
    }

    div[data-testid="stAlert"][kind="warning"] *,
    div[data-testid="stAlert"][kind="error"] *,
    div[data-testid="stAlert"][kind="info"] * {
        background-color: transparent !important;
        background-image: none !important;
        color: #fef2f2 !important;
    }

    div[data-testid="stAlert"][kind="warning"] > div:first-child,
    div[data-testid="stAlert"][kind="error"] > div:first-child,
    div[data-testid="stAlert"][kind="info"] > div:first-child {
        background: transparent !important;
        border-left: none !important;
    }

    div[data-testid="stAlert"][kind="success"],
    div[data-testid="stAlert"].stSuccess,
    div[data-testid="stAlert"][data-baseweb="notification"][kind="success"] {
        background: rgba(22, 163, 74, 0.55) !important;
        background-color: rgba(22, 163, 74, 0.55) !important;
        background-image: linear-gradient(135deg,
                    rgba(34, 197, 94, 0.55),
                    rgba(22, 163, 74, 0.55)) !important;
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border: 1px solid rgba(134, 239, 172, 0.7) !important;
        border-radius: 14px !important;
        box-shadow:
            0 6px 22px rgba(22, 163, 74, 0.4),
            inset 0 1px 1px rgba(255, 255, 255, 0.25) !important;
        color: #f0fdf4 !important;
        overflow: hidden !important;
    }

    div[data-testid="stAlert"][kind="success"] > div,
    div[data-testid="stAlert"][kind="success"] > div > div,
    div[data-testid="stAlert"][kind="success"] > div > div > div,
    div[data-testid="stAlert"].stSuccess > div,
    div[data-testid="stAlert"].stSuccess > div > div,
    div[data-testid="stAlert"].stSuccess > div > div > div {
        background: transparent !important;
        background-color: transparent !important;
        background-image: none !important;
        border: none !important;
        box-shadow: none !important;
    }

    div[data-testid="stAlert"][kind="success"] *,
    div[data-testid="stAlert"].stSuccess * {
        background-color: transparent !important;
        background-image: none !important;
        color: #f0fdf4 !important;
    }

    div[data-testid="stAlert"][kind="success"] > div:first-child,
    div[data-testid="stAlert"].stSuccess > div:first-child {
        background: transparent !important;
        border-left: none !important;
    }
</style>
""", unsafe_allow_html=True)


# --- Constants ---
HF_API_URL = "https://api-inference.huggingface.co/models/nateraw/bert-base-uncased-emotion"
LOCAL_MODEL_ID = "bhadresh-savani/distilbert-base-uncased-emotion"
SUMMARIZER_MODEL_ID = "sshleifer/distilbart-cnn-6-6"

CHUNK_TOKENS = 200
CHUNK_MIN_LENGTH = 30
CHUNK_MAX_LENGTH = 80

WORDCLOUD_COLORMAP = "Blues"

STOPWORDS = {
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your",
    "yours", "yourself", "yourselves", "he", "him", "his", "himself", "she",
    "her", "hers", "herself", "it", "its", "itself", "they", "them", "their",
    "theirs", "themselves", "what", "which", "who", "whom", "this", "that",
    "these", "those", "am", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "having", "do", "does", "did", "doing", "a", "an",
    "the", "and", "but", "if", "or", "because", "as", "until", "while", "of",
    "at", "by", "for", "with", "about", "against", "between", "into", "through",
    "during", "before", "after", "above", "below", "to", "from", "up", "down",
    "in", "out", "on", "off", "over", "under", "again", "further", "then",
    "once", "here", "there", "when", "where", "why", "how", "all", "any",
    "both", "each", "few", "more", "most", "other", "some", "such", "no",
    "nor", "not", "only", "own", "same", "so", "than", "too", "very", "s",
    "t", "can", "will", "just", "don", "should", "now", "d", "ll", "m", "o",
    "re", "ve", "y", "ain", "aren", "couldn", "didn", "doesn", "hadn", "hasn",
    "haven", "isn", "ma", "mightn", "mustn", "needn", "shan", "shouldn",
    "wasn", "weren", "won", "wouldn", "also", "would", "could", "should",
    "may", "might", "must", "shall", "one", "two", "get", "got", "go", "going",
    "gone", "make", "made", "like", "liked", "much", "many", "even", "still",
    "us", "let", "yet", "say", "said", "says", "see", "saw", "seen",
}

_lemmatizer = WordNetLemmatizer()


# --- Cached Model Loading ---

@st.cache_resource(show_spinner=False)
def load_local_emotion_model():
    try:
        classifier = pipeline(
            "text-classification",
            model=LOCAL_MODEL_ID,
            top_k=None,
            device=-1,
        )
        return classifier
    except Exception as e:
        st.error(f"Failed to load local model: {e}")
        return None


@st.cache_resource(show_spinner=False)
def load_summarizer():
    try:
        tokenizer = AutoTokenizer.from_pretrained(SUMMARIZER_MODEL_ID)
        config = AutoConfig.from_pretrained(SUMMARIZER_MODEL_ID)
        with torch.device("meta"):
            model = AutoModelForSeq2SeqLM.from_config(config)
        model = model.to_empty(device="cpu")
        # Load checkpoint in bfloat16 to halve RAM usage
        loaded = AutoModelForSeq2SeqLM.from_pretrained(
            SUMMARIZER_MODEL_ID,
            torch_dtype=torch.bfloat16,
        )
        real_state_dict = {}
        for k, v in loaded.state_dict().items():
            if v.is_meta:
                real_state_dict[k] = torch.empty_like(v, device="cpu")
            else:
                real_state_dict[k] = v
        del loaded
        model.load_state_dict(real_state_dict, strict=True)
        # Cast entire model to bfloat16 so generation uses half the memory
        model = model.to(torch.bfloat16)
        model.eval()
        with torch.inference_mode():
            _ = model.generate(
                tokenizer("warm up", return_tensors="pt")["input_ids"],
                num_beams=1,
            )
        return model, tokenizer
    except Exception as e:
        st.error(f"Failed to load summarizer: {e}")
        return None, None


# --- Helper Functions ---

def get_hf_token():
    possible_paths = [
        Path.home() / ".streamlit" / "secrets.toml",
        Path.cwd() / ".streamlit" / "secrets.toml",
    ]
    if not any(p.exists() for p in possible_paths):
        return None
    try:
        return st.secrets.get("HF_TOKEN", None)
    except (FileNotFoundError, KeyError):
        return None


def clean_data(data):
    if not data:
        return ""
    data = re.sub(r"(http\S+|www\S+)", "", data)
    data = re.sub(r"[^a-zA-Z0-9\s.,!?'\"]", "", data)
    data = re.sub(r"([a-zA-Z])\1{2,}", r"\1", data)
    data = re.sub(r"([?!,.])\1{1,}", r"\1", data)
    data = re.sub(r"\s+", " ", data).strip()
    data = data.lower()
    return data


def clean_for_summary(data):
    if not data:
        return ""
    data = re.sub(r"(http\S+|www\S+)", "", data)
    data = re.sub(r"\s+", " ", data).strip()
    data = re.sub(r"\s+([.,!?])", r"\1", data)
    return data


def _get_wordnet_pos(treebank_tag):
    if treebank_tag.startswith('J'):
        return wordnet.ADJ
    elif treebank_tag.startswith('V'):
        return wordnet.VERB
    elif treebank_tag.startswith('N'):
        return wordnet.NOUN
    elif treebank_tag.startswith('R'):
        return wordnet.ADV
    else:
        return wordnet.NOUN


def lemmatize_text(text):
    if not text:
        return []
    words = re.findall(r'\b[a-z]{3,}\b', text.lower())
    if not words:
        return []
    tagged = pos_tag(words)
    lemmas = []
    for word, tag in tagged:
        if word in STOPWORDS:
            continue
        wn_pos = _get_wordnet_pos(tag)
        lemma = _lemmatizer.lemmatize(word, pos=wn_pos)
        if lemma and lemma not in STOPWORDS and len(lemma) >= 3:
            lemmas.append(lemma)
    return lemmas


def get_word_frequencies(text, use_lemmatization=True):
    if not text:
        return {}
    if use_lemmatization:
        words = lemmatize_text(text)
    else:
        words = [
            w for w in re.findall(r'\b[a-z]{3,}\b', text.lower())
            if w not in STOPWORDS
        ]
    freq = {}
    for word in words:
        freq[word] = freq.get(word, 0) + 1
    return freq


def fallback_sentiment(text):
    if not text:
        return []
    blob = TextBlob(text)
    polarity = blob.sentiment.polarity
    if polarity > 0.3:
        return [
            {"label": "joy", "score": min(1.0, (polarity + 1) / 1.5)},
            {"label": "love", "score": min(0.8, (polarity + 0.5) / 1.5)},
            {"label": "surprise", "score": min(0.6, abs(polarity) / 1.5)},
            {"label": "neutral", "score": max(0.1, 1 - abs(polarity))},
        ]
    elif polarity < -0.3:
        return [
            {"label": "anger", "score": min(1.0, abs(polarity))},
            {"label": "sadness", "score": min(0.9, abs(polarity) * 0.8)},
            {"label": "fear", "score": min(0.7, abs(polarity) * 0.6)},
            {"label": "neutral", "score": max(0.1, 1 - abs(polarity))},
        ]
    else:
        return [
            {"label": "neutral", "score": 0.8},
            {"label": "joy", "score": 0.1},
            {"label": "sadness", "score": 0.1},
        ]


def analyze_emotion(text):
    if not text:
        return [], "textblob"
    hf_token = get_hf_token()
    if hf_token:
        headers = {"Authorization": f"Bearer {hf_token}"}
        try:
            response = requests.post(
                HF_API_URL, headers=headers,
                json={"inputs": text}, timeout=30,
            )
            if response.status_code == 200:
                return response.json(), "api"
        except Exception:
            pass
    classifier = load_local_emotion_model()
    if classifier is not None:
        try:
            truncated = " ".join(text.split()[:400])
            results = classifier(truncated)
            if results and isinstance(results[0], list):
                formatted = [
                    {"label": r["label"], "score": r["score"]}
                    for r in results[0]
                ]
            else:
                formatted = [
                    {"label": r["label"], "score": r["score"]}
                    for r in results
                ]
            formatted = sorted(formatted, key=lambda x: x["score"], reverse=True)
            return formatted, "local"
        except Exception as e:
            st.warning(f"Local model error: {e}. Using TextBlob fallback.")
    return fallback_sentiment(text), "textblob"


def process_emotion_results(results):
    if not results:
        return None, None
    sorted_results = sorted(results, key=lambda x: x["score"], reverse=True)[:5]
    labels = [item["label"].capitalize() for item in sorted_results]
    scores = [item["score"] * 100 for item in sorted_results]
    return labels, scores


def perform_advanced_analysis(text):
    if not text:
        return None, None, None
    cleaned_text = clean_data(text)
    chunks = []
    words = cleaned_text.split()
    chunk_size = 350
    for i in range(0, len(words), chunk_size):
        chunk = " ".join(words[i:i + chunk_size])
        if chunk:
            chunks.append(chunk)
    all_labels = None
    all_scores = []
    for chunk in chunks:
        if len(chunk) < 10:
            continue
        results, _ = analyze_emotion(chunk)
        labels, scores = process_emotion_results(results)
        if labels and scores:
            if all_labels is None:
                all_labels = labels
            all_scores.append(scores)
    if not all_scores or not all_labels:
        return None, None, None
    num_emotions = len(all_scores[0])
    avg_scores = [
        sum(scores[i] for scores in all_scores) / len(all_scores)
        for i in range(num_emotions)
    ]
    return all_labels, avg_scores, chunks


# --- Summarizer ---

def _split_into_chunks(text, tokenizer, max_tokens=CHUNK_TOKENS):
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    chunks = []
    current_sentences = []
    current_tokens = 0
    for sent in sentences:
        if not sent.strip():
            continue
        sent_tokens = len(tokenizer.encode(sent, add_special_tokens=False))
        if sent_tokens > max_tokens:
            if current_sentences:
                chunks.append(" ".join(current_sentences))
                current_sentences, current_tokens = [], 0
            words = sent.split()
            piece, piece_tokens = [], 0
            for w in words:
                w_tokens = len(tokenizer.encode(w, add_special_tokens=False)) + 1
                if piece_tokens + w_tokens > max_tokens and piece:
                    chunks.append(" ".join(piece))
                    piece, piece_tokens = [w], w_tokens
                else:
                    piece.append(w)
                    piece_tokens += w_tokens
            if piece:
                chunks.append(" ".join(piece))
            continue
        if current_tokens + sent_tokens > max_tokens and current_sentences:
            chunks.append(" ".join(current_sentences))
            current_sentences, current_tokens = [sent], sent_tokens
        else:
            current_sentences.append(sent)
            current_tokens += sent_tokens
    if current_sentences:
        chunks.append(" ".join(current_sentences))
    return chunks


def _run_summarizer(model, tokenizer, text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=1024)
    with torch.inference_mode():
        output_ids = model.generate(
            inputs["input_ids"],
            attention_mask=inputs.get("attention_mask"),
            num_beams=4,
            min_length=CHUNK_MIN_LENGTH,
            max_length=CHUNK_MAX_LENGTH,
            length_penalty=1.0,
            early_stopping=False,
            no_repeat_ngram_size=0,
        )
    return tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()


def summary(text):
    if not text or not text.strip():
        return ""
    model, tokenizer = load_summarizer()
    if model is None:
        return "Summarizer model could not be loaded."
    cleaned = clean_for_summary(text)
    chunks = _split_into_chunks(cleaned, tokenizer, max_tokens=CHUNK_TOKENS)
    if not chunks:
        return ""
    chunk_summaries = []
    for i, chunk in enumerate(chunks):
        try:
            chunk_summaries.append(_run_summarizer(model, tokenizer, chunk))
        except Exception as e:
            st.warning(f"Chunk {i+1} summarization failed: {e}")
            chunk_summaries.append(chunk)
    return " ".join(chunk_summaries).strip()


# --- Streamlit UI ---

# 1) Blue glass header — top of page
st.markdown(
    """
    <div class="red-header-glass">
        <h1>NLP Sentiment &amp; Emotion Analyzer</h1>
        <p>Analyze emotion and sentiments.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ============================================================
# SIDEBAR — top: analysis type + options
#           bottom: model info (pinned via margin-top: auto)
# ============================================================
st.sidebar.markdown(
    '<p class="glass-box-title">Select Analysis Type</p>',
    unsafe_allow_html=True,
)

analysis_type = st.sidebar.radio(
    "Select Analysis Type",
    ["Advanced Emotion Analysis", "Summarize", "Word Cloud"],
    label_visibility="collapsed",
    key="analysis_type_radio",
)

if analysis_type == "Word Cloud":
    st.sidebar.markdown("---")
    st.sidebar.markdown(
        '<p style="color:#dbeafe; font-weight:700; font-size:1rem; '
        'margin: 0 0 6px 0; letter-spacing:0.4px;">Word Cloud Settings</p>',
        unsafe_allow_html=True,
    )
    max_words = st.sidebar.slider("Max words", 0, 100, 100, step=5)
    use_lemmatization = st.sidebar.checkbox(
        "Lemmatize words", value=True,
        help="Reduce words to base form (running -> run, better -> good)",
    )
else:
    max_words = 100
    use_lemmatization = True

if analysis_type == "Advanced Emotion Analysis":
    _model_id = LOCAL_MODEL_ID
    _model_desc = "DistilBERT emotion classifier"
elif analysis_type == "Summarize":
    _model_id = SUMMARIZER_MODEL_ID
    _model_desc = "DistilBART CNN 12-6 summarizer"
else:
    _model_id = None
    _model_desc = None

# Model info block — wrapped with a marker so CSS can push its parent
# block to the bottom of the sidebar using `margin-top: auto`
if _model_id:
    st.sidebar.markdown(
        f"""
        <div class="model-bottom-pin">
            <div class="model-inline-box">
                <span class="model-label">Model</span>
                <span class="model-id">{_model_id}</span>
                <span class="model-desc">{_model_desc}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# --- Main App ---

if analysis_type == "Advanced Emotion Analysis":
    with st.container():
        st.markdown('<div class="red-box-marker"></div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="red-content-title">Advanced Emotion Analysis</div>',
            unsafe_allow_html=True,
        )
        user_input = st.text_area("Enter your text here:", height=250, key="adv_input")

    if st.button("Analyze  Text", key="advanced_btn"):
        if user_input:
            with st.spinner("Processing text..."):
                labels, avg_scores, chunks = perform_advanced_analysis(user_input)

                if labels and avg_scores:
                    st.success(f"Analyzed {len(chunks)} chunks successfully.")

                    pairs = sorted(
                        zip(labels, avg_scores), key=lambda x: x[1], reverse=True
                    )
                    sorted_labels = [p[0] for p in pairs]
                    sorted_scores = [p[1] for p in pairs]

                    emotion_emoji = {
                        "Joy": "😊", "Love": "❤️", "Surprise": "😲",
                        "Anger": "😠", "Sadness": "😢", "Fear": "😨",
                        "Neutral": "😐",
                    }
                    emotion_color = {
                        "Joy": "#facc15",
                        "Love": "#ef4444",
                        "Surprise": "#a855f7",
                        "Anger": "#dc2626",
                        "Sadness": "#3b82f6",
                        "Fear": "#f97316",
                        "Neutral": "#94a3b8",
                    }

                    emoji_labels = [
                        f"{emotion_emoji.get(l, '•')} {l}" for l in sorted_labels
                    ]
                    bar_colors = [
                        emotion_color.get(l, "#60a5fa") for l in sorted_labels
                    ]

                    col1, col2, col3 = st.columns([1, 1, 1])
                    with col1:
                        st.metric(
                            "Primary Emotion",
                            sorted_labels[0],
                            f"{sorted_scores[0]:.1f}%",
                        )
                    with col2:
                        st.metric(
                            "Secondary Emotion",
                            sorted_labels[1] if len(sorted_labels) > 1 else "—",
                            f"{sorted_scores[1]:.1f}%" if len(sorted_scores) > 1 else "",
                        )
                    with col3:
                        st.metric(
                            "Chunks Analyzed",
                            len(chunks),
                            "✓ done",
                        )

                    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

                    df = pd.DataFrame({
                        "Emotion": emoji_labels,
                        "Score": sorted_scores,
                        "Color": bar_colors,
                    })

                    fig = px.bar(
                        df,
                        x="Emotion",
                        y="Score",
                        color="Emotion",
                        color_discrete_map={el: c for el, c in zip(emoji_labels, bar_colors)},
                        text=[f"{s:.1f}%" for s in sorted_scores],
                    )

                    fig.update_traces(
                        textposition="outside",
                        textfont=dict(size=15, color="#eff6ff", family="sans-serif"),
                        marker=dict(
                            line=dict(color="rgba(255,255,255,0.35)", width=1.5),
                        ),
                        hovertemplate="<b>%{x}</b><br>Score: %{y:.2f}%<extra></extra>",
                    )

                    fig.update_layout(
                        title=dict(
                            text="Emotion Distribution Across Chunks",
                            font=dict(size=24, color="#eff6ff", family="sans-serif"),
                            x=0.5,
                            xanchor="center",
                        ),
                        xaxis=dict(
                            title=None,
                            tickfont=dict(size=15, color="#eff6ff"),
                            gridcolor="rgba(147,197,253,0.0)",
                            zeroline=False,
                        ),
                        yaxis=dict(
                            title=dict(
                                text="Average Confidence (%)",
                                font=dict(size=15, color="#bfdbfe"),
                            ),
                            tickfont=dict(size=13, color="#dbeafe"),
                            range=[0, max(sorted_scores) * 1.18],
                            gridcolor="rgba(147,197,253,0.18)",
                            zeroline=False,
                        ),
                        plot_bgcolor="rgba(15,23,42,0.15)",
                        paper_bgcolor="rgba(0,0,0,0)",
                        height=520,
                        margin=dict(l=40, r=40, t=80, b=60),
                        showlegend=False,
                        bargap=0.28,
                        font=dict(family="sans-serif"),
                    )

                    st.plotly_chart(fig, use_container_width=True)

                    with st.expander("🔍 View Text Chunks"):
                        for i, chunk in enumerate(chunks):
                            st.write(f"**Chunk {i+1}:**")
                            st.write(chunk)
                            st.divider()
                else:
                    st.warning("Could not analyze the text.")
        else:
            st.warning("Please enter some text to analyze.")

elif analysis_type == "Summarize":
    with st.container():
        st.markdown('<div class="red-box-marker"></div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="red-content-title">Text Summarizer</div>',
            unsafe_allow_html=True,
        )
        user_input = st.text_area("Enter your long text here:", height=300, key="sum_input")

    if st.button("Summarize", key="summary_btn"):
        if user_input and user_input.strip():
            with st.spinner("Summarizing... this may take a moment on CPU."):
                try:
                    result = summary(user_input)
                    if result:
                        st.success("Summary generated.")
                        st.markdown(
                            f"<div style='font-size:16px; line-height:1.6'>{result}</div>",
                            unsafe_allow_html=True,
                        )
                        orig_words = len(user_input.split())
                        summ_words = len(result.split())
                        ratio = (summ_words / orig_words * 100) if orig_words else 0
                        c1, c2, c3 = st.columns(3)
                        c1.metric("Original words", orig_words)
                        c2.metric("Summary words", summ_words)
                        c3.metric("Compression", f"{ratio:.1f}%")
                        st.download_button(
                            "Download Summary",
                            data=result, file_name="summary.txt", mime="text/plain",
                        )
                    else:
                        st.warning("Could not generate a summary. Try a longer text.")
                except Exception as e:
                    st.error(f"Summarization error: {e}")
        else:
            st.warning("Please enter some text to summarize.")

elif analysis_type == "Word Cloud":
    with st.container():
        st.markdown('<div class="red-box-marker"></div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="red-content-title">Word Cloud Generator</div>',
            unsafe_allow_html=True,
        )
        st.markdown("Visualize the most frequent words.")
        user_input = st.text_area("Enter your text here:", height=250, key="wc_input")

    if st.button("Generate Word Cloud", key="wordcloud_btn"):
        if user_input:
            cleaned_text = clean_data(user_input)
            if len(cleaned_text.split()) < 5:
                st.warning("Please enter a longer text (at least 5 words).")
            else:
                with st.spinner("Generating word cloud..."):
                    freq = get_word_frequencies(
                        cleaned_text, use_lemmatization=use_lemmatization
                    )
                    if not freq:
                        st.warning("No meaningful words found after removing stopwords.")
                    else:
                        effective_max_words = max_words if max_words > 0 else len(freq)

                        wordcloud = WordCloud(
                            width=1600, height=800, background_color="white",
                            colormap=WORDCLOUD_COLORMAP,
                            max_words=effective_max_words,
                            prefer_horizontal=0.7, relative_scaling=0.5,
                            min_font_size=10,
                        ).generate_from_frequencies(freq)
                        fig, ax = plt.subplots(figsize=(16, 8))
                        ax.imshow(wordcloud, interpolation="bilinear")
                        ax.axis("off")
                        st.pyplot(fig)
                        plt.close(fig)
                        col1, col2 = st.columns([1, 1])
                        with col1:
                            st.subheader("Top Words")
                            top_words = sorted(freq.items(), key=lambda x: x[1], reverse=True)[:15]
                            top_df = pd.DataFrame(top_words, columns=["Word", "Count"])
                            st.dataframe(top_df, use_container_width=True, hide_index=True)
                        with col2:
                            st.subheader("Word Frequency Chart")
                            top_10 = sorted(freq.items(), key=lambda x: x[1], reverse=True)[:10]
                            top_df = pd.DataFrame(top_10, columns=["Word", "Count"])
                            bar_fig = px.bar(
                                top_df, x="Count", y="Word", orientation="h",
                                color="Count", color_continuous_scale="Blues",
                            )
                            bar_fig.update_layout(
                                yaxis={"categoryorder": "total ascending"},
                                plot_bgcolor="rgba(15,23,42,0.15)",
                                paper_bgcolor="rgba(0,0,0,0)",
                                font=dict(color="#eff6ff"),
                            )
                            st.plotly_chart(bar_fig, use_container_width=True)
                        st.divider()
                        mode_label = "**Lemmatized**" if use_lemmatization else "**Original**"
                        st.caption(
                            f"Total words: **{len(cleaned_text.split())}** | "
                            f"Unique meaningful words: **{len(freq)}** | "
                            f"Color scheme: **Blues** | "
                            f"Mode: {mode_label}"
                        )
        else:
            st.warning("Please enter some text to generate a word cloud.")
