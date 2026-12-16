"""Stage 2 – Clean & profile.
Cleaning is offset-preserving (text length never changes), so gold spans stay valid."""
import re
import unicodedata
import pandas as pd
import matplotlib.pyplot as plt
from src import config

TAG_RE = re.compile(r"<[^>]+>")          # HTML/markup tags
TOKEN_RE = re.compile(r"\w+|[^\w\s]")    # simple tokenizer: words and punctuation


def _normalise_char(ch):
    """Tabs, newlines, non-breaking/zero-width spaces, control chars -> one normal space."""
    if ch != " " and (ch.isspace() or unicodedata.category(ch) in ("Cc", "Cf")):
        return " "
    return ch


def clean_text(text):
    nfc = unicodedata.normalize("NFC", text)            # unify Unicode forms
    if len(nfc) == len(text):                           # only if it doesn't shift positions
        text = nfc
    text = TAG_RE.sub(lambda m: " " * len(m.group()), text)   # tag -> same number of spaces
    text = "".join(_normalise_char(c) for c in text)
    return text                                          # NOT lower-cased: capitals help NER


def clean(df):
    df = df.copy()
    cleaned = df["text"].apply(clean_text)
    assert (cleaned.str.len() == df["text"].str.len()).all(), "cleaning changed text length!"
    df["was_changed"] = cleaned != df["text"]
    df["text"] = cleaned
    return df


def profile(df):
    tokens = df["text"].apply(TOKEN_RE.findall)
    all_tokens = [t for doc in tokens for t in doc]
    return pd.Series({
        "documents": len(df),
        "documents changed by cleaning": int(df["was_changed"].sum()),
        "tokens": len(all_tokens),
        "types (unique tokens)": len(set(all_tokens)),
        "avg tokens per doc": round(len(all_tokens) / len(df), 1),
        "avg characters per doc": round(df["text"].str.len().mean(), 1),
    })


def pii_counts(dev, test):
    def count(df):
        return pd.Series([s["type"] for spans in df["gold_spans"] for s in spans]).value_counts()
    table = pd.DataFrame({"dev": count(dev), "test": count(test)}).fillna(0).astype(int)
    table["total"] = table.sum(axis=1)
    return table.sort_values("total", ascending=False)


def plot_pii_counts(counts, path=None):
    ax = counts["total"].sort_values().plot.barh(figsize=(7, 4), color="steelblue")
    ax.set_xlabel("Number of gold PII items")
    ax.set_title("Gold PII items per type (dev + test)")
    plt.tight_layout()
    if path:
        plt.savefig(path, dpi=150)
    return ax


def run(dev, test, save=True):
    dev, test = clean(dev), clean(test)
    stats = profile(pd.concat([dev, test]))
    counts = pii_counts(dev, test)
    if save:
        (config.OUTPUT_DIR / "tables").mkdir(parents=True, exist_ok=True)
        (config.OUTPUT_DIR / "charts").mkdir(parents=True, exist_ok=True)
        stats.to_csv(config.OUTPUT_DIR / "tables" / "data_profile.csv", header=["value"])
        counts.to_csv(config.OUTPUT_DIR / "tables" / "gold_pii_counts.csv")
        plot_pii_counts(counts, config.OUTPUT_DIR / "charts" / "gold_pii_counts.png")
    return dev, test, stats, counts