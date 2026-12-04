from pathlib import Path
import pickle
import re

import tensorflow as tf
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from tensorflow.keras.preprocessing.sequence import pad_sequences

try:
    from .net import Attention, MAX_LEN, MaskedAttention
except ImportError:
    from net import Attention, MAX_LEN, MaskedAttention

try:
    import nltk
except ImportError:
    nltk = None

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "detector.keras"
TOKENIZER_PATH = BASE_DIR / "model" / "tokenizer.pkl"
POS_TOKENIZER_PATH = BASE_DIR / "model" / "pos_tokenizer.pkl"
FRONTEND_DIR = BASE_DIR.parent / "frontend"

# --- NLTK data setup: download into the backend folder at startup ---
NLTK_DIR = BASE_DIR / "nltk_data"
if nltk is not None:
    NLTK_DIR.mkdir(exist_ok=True)
    nltk.data.path.insert(0, str(NLTK_DIR))
    for pkg in ["punkt_tab", "averaged_perceptron_tagger_eng"]:
        nltk.download(pkg, download_dir=str(NLTK_DIR), quiet=True)
# --------------------------------------------------------------------

app = FastAPI(title="VeriSyntax — AI Text Detector API", version="1.2.0")



# Allow standalone frontend (file:// or separate dev port) to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

if not MODEL_PATH.exists() or not TOKENIZER_PATH.exists():
    raise RuntimeError(
        f"Missing model artifacts in {BASE_DIR / 'model'}. "
        "Expected detector.keras and tokenizer.pkl."
    )

# Loaded once at startup
model = tf.keras.models.load_model(
    MODEL_PATH,
    custom_objects={"Attention": Attention, "MaskedAttention": MaskedAttention},
)
with open(TOKENIZER_PATH, "rb") as f:
    tok = pickle.load(f)

pos_tok = None
if POS_TOKENIZER_PATH.exists():
    with open(POS_TOKENIZER_PATH, "rb") as f:
        pos_tok = pickle.load(f)

IS_DUAL_INPUT = len(model.inputs) == 2


class Body(BaseModel):
    text: str


def _extract_words(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9']+", text)


def _extract_pos_sequence(text: str) -> str:
    if nltk is None:
        raise HTTPException(
            500,
            "Dual-input POS model is loaded, but 'nltk' is not installed in the backend environment.",
        )
    try:
        tokens = nltk.word_tokenize(text)
        tagged = nltk.pos_tag(tokens)
    except LookupError as exc:
        raise HTTPException(
            500,
            "NLTK POS tagger corpora missing. Run: python -m nltk.downloader punkt_tab averaged_perceptron_tagger_eng",
        ) from exc
    return " ".join(tag for _, tag in tagged)


def _compute_confidence(prob: float) -> str:
    margin = abs(prob - 0.5)
    if margin >= 0.25:
        return "High"
    if margin >= 0.10:
        return "Moderate"
    return "Borderline"


@app.get("/health")
def health():
    return {
        "ok": True,
        "model_loaded": model is not None,
        "dual_input_pos": IS_DUAL_INPUT,
        "pos_tokenizer_loaded": pos_tok is not None,
        "max_len": MAX_LEN,
        "vocab_limit": getattr(tok, "num_words", None),
        "vocab_indexed": len(getattr(tok, "word_index", {})),
        "document_count": getattr(tok, "document_count", None),
    }


@app.get("/model-info")
def model_info():
    return {
        "paper": {
            "title": "Detection of AI-Generated Texts: A Bi-LSTM and Attention-Based Approach",
            "authors": ["John Blake", "Abu Saleh Musa Miah", "Krzysztof Kredens", "Jungpil Shin"],
            "venue": "IEEE Access, Vol. 13, 2025",
            "doi": "10.1109/ACCESS.2025.3562750",
        },
        "runtime_model": {
            "architecture": (
                "Dual-Input Word + POS -> Conv1D(128, 3) -> MaxPool(2) -> Bi-LSTM(64) -> MaskedAttention(64) + GlobalAvgPool Residual -> Dense(64) -> Sigmoid"
                if IS_DUAL_INPUT
                else "Embedding(30000, 32) -> Conv1D(128, 3) -> MaxPool(2) -> Bi-LSTM(64) -> Attention(64) + Residual Flatten -> Dense(64) -> Sigmoid"
            ),
            "max_len": MAX_LEN,
            "trainable_params": int(model.count_params()),
            "pos_tagging_active": IS_DUAL_INPUT and pos_tok is not None,
            "vocab_indexed": len(getattr(tok, "word_index", {})),
            "trained_documents": getattr(tok, "document_count", None),
        },
    }


@app.post("/predict")
def predict(b: Body):
    raw_text = b.text.strip()
    if not raw_text:
        raise HTTPException(400, "Please enter some text to analyze.")

    words = _extract_words(raw_text)
    if len(words) < 30:
        raise HTTPException(
            400,
            f"Enter at least 30 words for analysis (currently {len(words)} words).",
        )

    seq = tok.texts_to_sequences([raw_text])[0]
    if not seq:
        raise HTTPException(400, "No recognizable tokens found in the submitted text.")

    oov_index = tok.word_index.get(tok.oov_token, 1) if getattr(tok, "oov_token", None) else 1
    active_seq = seq[:MAX_LEN]
    oov_count = sum(1 for idx in active_seq if idx == oov_index)
    oov_ratio = round(oov_count / max(len(active_seq), 1), 4)

    x_words = pad_sequences(
        [seq],
        maxlen=MAX_LEN,
        padding="post",
        truncating="post",
    )

    if IS_DUAL_INPUT:
        if pos_tok is None:
            raise HTTPException(
                500,
                "Loaded dual-input model requires backend/model/pos_tokenizer.pkl.",
            )
        pos_seq = _extract_pos_sequence(raw_text)
        x_pos = pad_sequences(
            pos_tok.texts_to_sequences([pos_seq]),
            maxlen=MAX_LEN,
            padding="post",
            truncating="post",
        )
        prob = float(model.predict([x_words, x_pos], verbose=0)[0][0])
    else:
        prob = float(model.predict(x_words, verbose=0)[0][0])

    sentences = [s for s in re.split(r"[.!?]+", raw_text) if s.strip()]
    lower_words = [w.lower() for w in words]
    lexical_diversity = round(len(set(lower_words)) / max(len(lower_words), 1), 4)

    num_words = getattr(tok, "num_words", 30000) or 30000
    token_preview = []
    for w in words[:160]:
        idx = tok.word_index.get(w.lower())
        in_vocab = idx is not None and idx < num_words and idx != oov_index
        token_preview.append({"token": w, "in_vocab": in_vocab})

    return {
        "label": "Likely AI-generated" if prob >= 0.5 else "Likely human-written",
        "ai_probability": round(prob, 4),
        "human_probability": round(1.0 - prob, 4),
        "confidence": _compute_confidence(prob),
        "stats": {
            "word_count": len(words),
            "token_count": len(seq),
            "max_tokens": MAX_LEN,
            "truncated": len(seq) > MAX_LEN,
            "oov_count": oov_count,
            "oov_ratio": oov_ratio,
            "sentence_count": len(sentences),
            "lexical_diversity": lexical_diversity,
        },
        "token_preview": token_preview,
    }


if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
