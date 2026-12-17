"""Stage 5b – Utility evaluation: is the anonymised text still useful?

1. Downstream task agreement: a zero-shot topic classifier labels the original and the
   anonymised text; agreement = share of documents that get the same topic.
2. Semantic similarity: cosine similarity between sentence embeddings of original and
   anonymised text (1.0 = same meaning, lower = meaning changed).
"""
import numpy as np
import pandas as pd
import torch
from src import config

_classifier = None
_embedder = None
DEVICE = 0 if torch.cuda.is_available() else -1


def load_classifier():
    global _classifier
    if _classifier is None:
        from transformers import pipeline
        _classifier = pipeline("zero-shot-classification", model=config.UTILITY_CLASSIFIER, device=DEVICE)
    return _classifier


def load_embedder():
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer
        _embedder = SentenceTransformer(config.EMBEDDING_MODEL, device="cuda" if DEVICE == 0 else "cpu")
    return _embedder


def classify(texts, batch_size=16):
    """Top topic label for each text."""
    results = load_classifier()(list(texts), candidate_labels=config.TOPIC_LABELS,
                                hypothesis_template=config.TOPIC_TEMPLATE, batch_size=batch_size)
    if isinstance(results, dict):          # a single text returns a dict, not a list
        results = [results]
    return [r["labels"][0] for r in results]


def cosine_similarities(texts_a, texts_b, batch_size=32):
    """Cosine similarity per document pair (embeddings are normalised, so a dot product suffices)."""
    model = load_embedder()
    a = model.encode(list(texts_a), batch_size=batch_size, normalize_embeddings=True, convert_to_numpy=True)
    b = model.encode(list(texts_b), batch_size=batch_size, normalize_embeddings=True, convert_to_numpy=True)
    return (a * b).sum(axis=1)


def run(df, anon_col="anonymised"):
    """Add topic_original, topic_anonymised and cosine columns; return (df, summary)."""
    df = df.copy()
    df["topic_original"] = classify(df["text"])
    df["topic_anonymised"] = classify(df[anon_col])
    df["topic_same"] = df["topic_original"] == df["topic_anonymised"]
    df["cosine"] = cosine_similarities(df["text"], df[anon_col])
    return df, summarise(df)


def summarise(df):
    return pd.Series({
        "documents": len(df),
        "topic agreement": df["topic_same"].mean(),
        "mean cosine similarity": df["cosine"].mean(),
        "median cosine similarity": df["cosine"].median(),
        "min cosine similarity": df["cosine"].min(),
        "docs changed by anonymisation": int((df["text"] != df["anonymised"]).sum()) if "anonymised" in df else np.nan,
    })