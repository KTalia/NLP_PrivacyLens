"""Stage 4 – Anonymise: replace detected PII spans with type placeholders such as [PERSON]."""
from src import config


def placeholder(span):
    """The text that replaces a span, e.g. [PERSON] or [ID]."""
    return f"[{span['type']}]"


def anonymise_text(text, spans):
    """Replace spans right-to-left, so earlier positions stay valid while the text changes length."""
    for s in sorted(spans, key=lambda s: s["start"], reverse=True):
        text = text[:s["start"]] + placeholder(s) + text[s["end"]:]   # text before + [TYPE] + text after
    return text


def anonymise(df, span_col="combined_spans", out_col="anonymised"):
    """Add a column with the anonymised text."""
    if config.ANONYMISE_MODE != "placeholder":
        raise NotImplementedError("Only placeholder mode is implemented (pseudonymisation is a planned extension).")
    df = df.copy()
    df[out_col] = [anonymise_text(t, sp) for t, sp in zip(df["text"], df[span_col])]
    return df


def save(df, name, out_col="anonymised"):
    """Save doc_id, original and anonymised text to outputs/anonymised/<name>.csv."""
    path = config.OUTPUT_DIR / "anonymised" / f"{name}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    df[["doc_id", "text", out_col]].to_csv(path, index=False, encoding="utf-8-sig")   # utf-8-sig: opens correctly in Excel
    return path