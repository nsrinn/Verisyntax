"""
Colab Training Script — Aligned with:
Blake, Miah, Kredens, & Shin (IEEE Access, 2025)
"Detection of AI-Generated Texts: A Bi-LSTM and Attention-Based Approach"
DOI: 10.1109/ACCESS.2025.3562750

Usage in Google Colab:
1. Upload net.py and colab_train.py (or open AI_Text_Detector_Colab.ipynb).
2. Run without a local CSV (auto-downloads a public Hugging Face dataset):
   !pip install -q tensorflow nltk scikit-learn pandas numpy datasets
   !python colab_train.py --epochs 12 --max-samples 12000
   OR run with your own uploaded CSV:
   !python colab_train.py --csv my_file.csv --text-col text --label-col label --epochs 12
3. Copy the generated files from `model/` into `backend/model/`:
   - detector.keras
   - tokenizer.pkl
   - pos_tokenizer.pkl
"""

import argparse
import os
import pickle
import re
from pathlib import Path

import nltk
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer

try:
    from .net import MAX_LEN, VOCAB, MaskedAttention, build_paper_model
except ImportError:
    from net import MAX_LEN, VOCAB, MaskedAttention, build_paper_model


def ensure_nltk():
    for pkg in ("punkt", "punkt_tab", "averaged_perceptron_tagger", "averaged_perceptron_tagger_eng"):
        try:
            nltk.download(pkg, quiet=True)
        except Exception:
            pass


def clean_text(text: str) -> str:
    text = str(text).strip()
    text = re.sub(r"\s+", " ", text)
    return text


def extract_pos_sequence(text: str) -> str:
    tokens = nltk.word_tokenize(text)
    tagged = nltk.pos_tag(tokens)
    return " ".join(tag for _, tag in tagged)


def normalize_label(val) -> int | None:
    if isinstance(val, (int, np.integer, float, np.floating)):
        if int(val) in (0, 1):
            return int(val)
    s = str(val).strip().lower()
    if s in ("0", "0.0", "human", "human-written", "real", "false"):
        return 0
    if s in ("1", "1.0", "ai", "ai-generated", "generated", "machine", "gpt", "chatgpt", "fake", "true"):
        return 1
    return None


def _pick_columns(df: pd.DataFrame, text_col: str, label_col: str) -> pd.DataFrame:
    cols_lower = {c.lower(): c for c in df.columns}
    t_col = cols_lower.get(text_col.lower())
    l_col = cols_lower.get(label_col.lower())

    if not t_col:
        for cand in ("text", "abstract", "content", "essay", "article", "document", "sentence", "prompt"):
            if cand in cols_lower:
                t_col = cols_lower[cand]
                break
    if not l_col:
        for cand in ("label", "generated", "is_ai", "ai_generated", "class", "target", "source", "category"):
            if cand in cols_lower:
                l_col = cols_lower[cand]
                break

    if not t_col or not l_col:
        raise ValueError(
            f"Could not detect text/label columns automatically. Available columns: {list(df.columns)}. "
            "Pass them explicitly with --text-col <col> --label-col <col>."
        )
    print(f"Using columns: text='{t_col}', label='{l_col}'")
    return df[[t_col, l_col]].dropna().rename(columns={t_col: "text", l_col: "label"})


def _read_tabular_file(path: str, text_col: str, label_col: str) -> pd.DataFrame:
    lower = path.lower()
    if lower.endswith(".csv"):
        raw_df = pd.read_csv(path)
    elif lower.endswith(".tsv"):
        raw_df = pd.read_csv(path, sep="\t")
    elif lower.endswith(".jsonl") or lower.endswith(".json"):
        raw_df = pd.read_json(path, lines=lower.endswith(".jsonl"))
    elif lower.endswith(".parquet"):
        raw_df = pd.read_parquet(path)
    else:
        raw_df = pd.read_csv(path)
    return _pick_columns(raw_df, text_col, label_col)


def load_source_dataframe(args) -> pd.DataFrame:
    if args.csv:
        if not os.path.exists(args.csv):
            local = [f for f in os.listdir(".") if f.lower().endswith((".csv", ".tsv", ".json", ".jsonl", ".parquet"))]
            hint = f" Found dataset files here: {local}." if local else " No dataset files found in current directory."
            raise FileNotFoundError(
                f"Dataset file '{args.csv}' not found.{hint} "
                "Pass the exact filename with --csv."
            )
        return _read_tabular_file(args.csv, args.text_col, args.label_col)

    # Auto-detect uploaded dataset file in current directory (/content in Colab)
    local_files = sorted(
        f for f in os.listdir(".")
        if f.lower().endswith((".csv", ".tsv", ".jsonl", ".parquet"))
        and not f.lower().startswith("sample_")
    )
    if local_files:
        print(f"Auto-detected local dataset file: {local_files[0]}")
        return _read_tabular_file(local_files[0], args.text_col, args.label_col)

    from datasets import get_dataset_config_names, load_dataset

    print(f"No local CSV found; downloading Hugging Face dataset: {args.hf_dataset} ...")
    try:
        configs = get_dataset_config_names(args.hf_dataset)
    except Exception:
        configs = []

    if args.hf_config:
        ds = load_dataset(args.hf_dataset, args.hf_config)
    elif configs and "default" not in configs:
        ds = load_dataset(args.hf_dataset, configs[0])
    else:
        ds = load_dataset(args.hf_dataset)

    frames = []
    for split_name in ds.keys():
        part = ds[split_name].to_pandas()
        try:
            frames.append(_pick_columns(part, args.text_col, args.label_col))
        except ValueError:
            pass

    if not frames:
        raise ValueError(f"Could not find ('text', 'label') columns in {args.hf_dataset}.")
    return pd.concat(frames, ignore_index=True).dropna()


def balance_lengths(
    df: pd.DataFrame,
    min_words: int = 35,
    max_words: int = 350,
    max_samples: int = 12000,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Prevent shortcut learning on sequence length by normalizing and matching
    word-count windows across Human (0) and AI (1) classes.
    """
    if max_samples and len(df) > max_samples * 2:
        df = df.sample(n=max_samples * 2, random_state=seed)

    rng = np.random.default_rng(seed)
    rows = []
    for _, row in df.iterrows():
        lbl = normalize_label(row["label"])
        if lbl is None:
            continue
        words = clean_text(row["text"]).split()
        if len(words) < min_words:
            continue
        cap = int(rng.integers(min_words, min(len(words), max_words) + 1)) if len(words) > min_words else len(words)
        rows.append({"text": " ".join(words[:cap]), "label": lbl})

    out = pd.DataFrame(rows)
    if out.empty or out["label"].nunique() < 2:
        raise ValueError("Dataset must contain both Human (0) and AI (1) rows with at least 35 words.")

    per_class = out["label"].value_counts().min()
    if max_samples:
        per_class = min(per_class, max_samples // 2)

    balanced = (
        pd.concat(
            [grp.sample(n=per_class, random_state=seed) for _, grp in out.groupby("label")],
            ignore_index=True,
        )
        .sample(frac=1.0, random_state=seed)
        .reset_index(drop=True)
    )
    return balanced


def load_glove_matrix(glove_path: str, word_index: dict, vocab_size: int, emb_dim: int) -> np.ndarray | None:
    if not glove_path or not os.path.exists(glove_path):
        return None
    embeddings = {}
    with open(glove_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip().split(" ")
            if len(parts) - 1 != emb_dim:
                continue
            embeddings[parts[0]] = np.asarray(parts[1:], dtype="float32")

    matrix = np.random.normal(scale=0.05, size=(vocab_size, emb_dim)).astype("float32")
    matrix[0] = 0.0
    hits = 0
    for word, idx in word_index.items():
        if idx < vocab_size and word in embeddings:
            matrix[idx] = embeddings[word]
            hits += 1
    print(f"Loaded GloVe vectors: {hits}/{min(len(word_index), vocab_size)} tokens matched.")
    return matrix


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="", help="Optional path to CSV with text & label columns")
    parser.add_argument("--text-col", default="text")
    parser.add_argument("--label-col", default="label")
    parser.add_argument("--hf-dataset", default="artem9k/ai-text-detection-pile")
    parser.add_argument("--hf-config", default="")
    parser.add_argument("--max-samples", type=int, default=12000)
    parser.add_argument("--glove", default="", help="Optional path to glove.6B.100d.txt")
    parser.add_argument("--emb-dim", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--out-dir", default="model")
    args = parser.parse_args()

    ensure_nltk()

    raw_df = load_source_dataframe(args)
    df = balance_lengths(raw_df, max_samples=args.max_samples)
    print(f"Balanced dataset size: {len(df)} | Class counts:\n{df['label'].value_counts()}")

    print("Extracting Part-of-Speech (POS) tag sequences...")
    df["pos_seq"] = [extract_pos_sequence(t) for t in df["text"]]

    train_df, temp_df = train_test_split(df, test_size=0.30, stratify=df["label"], random_state=42)
    val_df, test_df = train_test_split(temp_df, test_size=0.50, stratify=temp_df["label"], random_state=42)

    word_tok = Tokenizer(num_words=VOCAB, oov_token="<unk>")
    word_tok.fit_on_texts(train_df["text"])

    pos_tok = Tokenizer(num_words=64, lower=False, filters="", oov_token="<POS_UNK>")
    pos_tok.fit_on_texts(train_df["pos_seq"])

    def encode(split: pd.DataFrame):
        x_w = pad_sequences(word_tok.texts_to_sequences(split["text"]), maxlen=MAX_LEN, padding="post", truncating="post")
        x_p = pad_sequences(pos_tok.texts_to_sequences(split["pos_seq"]), maxlen=MAX_LEN, padding="post", truncating="post")
        y = split["label"].to_numpy(dtype="float32")
        return [x_w, x_p], y

    x_train, y_train = encode(train_df)
    x_val, y_val = encode(val_df)
    x_test, y_test = encode(test_df)

    emb_matrix = load_glove_matrix(args.glove, word_tok.word_index, VOCAB, args.emb_dim)
    pos_vocab_size = min(64, len(pos_tok.word_index) + 2)

    model = build_paper_model(
        max_len=MAX_LEN,
        vocab_size=VOCAB,
        emb_dim=args.emb_dim,
        pos_vocab_size=pos_vocab_size,
        pos_emb_dim=16,
        embedding_matrix=emb_matrix,
    )
    model.summary()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "detector.keras"

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2),
        ModelCheckpoint(str(model_path), monitor="val_accuracy", save_best_only=True),
    ]

    model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
    )

    best = tf.keras.models.load_model(model_path, custom_objects={"MaskedAttention": MaskedAttention})
    probs = best.predict(x_test, verbose=0).ravel()
    preds = (probs >= 0.5).astype(int)
    print("\nTest Classification Report:")
    print(classification_report(y_test, preds, target_names=["Human", "AI"]))
    print("Test ROC-AUC:", round(roc_auc_score(y_test, probs), 4))

    with open(out_dir / "tokenizer.pkl", "wb") as f:
        pickle.dump(word_tok, f)
    with open(out_dir / "pos_tokenizer.pkl", "wb") as f:
        pickle.dump(pos_tok, f)
    print(f"Saved artifacts to {out_dir.resolve()}")


if __name__ == "__main__":
    main()
