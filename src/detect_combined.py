"""Stage 3c – Combined detector: merge regex and NER spans, resolve overlaps."""


def merge_spans(regex_spans, ner_spans):
    """Keep the LONGER span when two overlap; on equal length prefer regex (its types are more specific)."""
    candidates = list(regex_spans) + list(ner_spans)
    candidates.sort(key=lambda s: (-(s["end"] - s["start"]),             # longest first
                                   0 if s["source"] == "regex" else 1,    # tie: regex before NER
                                   s["start"]))
    kept = []
    for s in candidates:
        if any(s["start"] < k["end"] and k["start"] < s["end"] for k in kept):
            continue                                   # overlaps a span we already kept
        kept.append(s)
    return sorted(kept, key=lambda s: s["start"])


def detect(df):
    """Add a 'combined_spans' column (needs 'regex_spans' and 'ner_spans')."""
    df = df.copy()
    df["combined_spans"] = [merge_spans(r, n) for r, n in zip(df["regex_spans"], df["ner_spans"])]
    return df