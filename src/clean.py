"""Stage 2 - Clean & profile.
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
    # "Cc" = control characters, "Cf" = invisible format characters (e.g. zero-width space).
    # Each one is replaced by exactly ONE space, so the text length stays the same.
    if ch != " " and (ch.isspace() or unicodedata.category(ch) in ("Cc", "Cf")):
        return " "
    return ch


def clean_text(text):
    """Clean one text without changing its length (character positions stay valid)."""
    nfc = unicodedata.normalize("NFC", text)            # unify Unicode forms
    if len(nfc) == len(text):                           # only if it doesn't shift positions
        text = nfc
    text = TAG_RE.sub(lambda m: " " * len(m.group()), text)   # tag -> same number of spaces
    text = "".join(_normalise_char(c) for c in text)
    return text                                          # NOT lower-cased: capitals help NER


def clean(df):
    """Clean every document and mark which ones changed (column 'was_changed')."""
    df = df.copy()                                       # never modify the caller's table
    cleaned = df["text"].apply(clean_text)
    # Safety check: if any length changed, the gold offsets would be wrong, so stop here.
    assert (cleaned.str.len() == df["text"].str.len()).all(), "cleaning changed text length!"
    df["was_changed"] = cleaned != df["text"]
    df["text"] = cleaned
    return df


def profile(df):
    """Data profile for the report (Table 2): documents, tokens, types, average length."""
    tokens = df["text"].apply(TOKEN_RE.findall)          # list of tokens per document
    all_tokens = [t for doc in tokens for t in doc]      # one long list of all tokens
    return pd.Series({
        "documents": len(df),
        "documents changed by cleaning": int(df["was_changed"].sum()),
        "tokens": len(all_tokens),
        "types (unique tokens)": len(set(all_tokens)),   # set() removes duplicates (case-sensitive)
        "avg tokens per doc": round(len(all_tokens) / len(df), 1),
        "avg characters per doc": round(df["text"].str.len().mean(), 1),
    })


def pii_counts(dev, test):
    """Number of gold PII items per type in dev, test and both (data for Figure 1)."""
    def count(df):
        # flatten all gold spans of all documents and count their types
        return pd.Series([s["type"] for spans in df["gold_spans"] for s in spans]).value_counts()
    table = pd.DataFrame({"dev": count(dev), "test": count(test)}).fillna(0).astype(int)
    table["total"] = table.sum(axis=1)
    return table.sort_values("total", ascending=False)


def plot_pii_counts(counts, path=None):
    """Horizontal bar chart of gold PII items per type; saved as PNG if a path is given."""
    ax = counts["total"].sort_values().plot.barh(figsize=(7, 4), color="steelblue")
    ax.set_xlabel("Number of gold PII items")
    ax.set_title("Gold PII items per type (dev + test)")
    plt.tight_layout()
    if path:
        plt.savefig(path, dpi=150)
    return ax


def run(dev, test, save=True):
    """Stage 2: clean both splits, build the profile and PII counts, and save them."""
    dev, test = clean(dev), clean(test)
    stats = profile(pd.concat([dev, test]))              # profile of all 800 documents together
    counts = pii_counts(dev, test)
    if save:
        (config.OUTPUT_DIR / "tables").mkdir(parents=True, exist_ok=True)
        (config.OUTPUT_DIR / "charts").mkdir(parents=True, exist_ok=True)
        stats.to_csv(config.OUTPUT_DIR / "tables" / "data_profile.csv", header=["value"])
        counts.to_csv(config.OUTPUT_DIR / "tables" / "gold_pii_counts.csv")
        plot_pii_counts(counts, config.OUTPUT_DIR / "charts" / "gold_pii_counts.png")
    return dev, test, stats, counts