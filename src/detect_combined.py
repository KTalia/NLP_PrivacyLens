"""Stage 3c – Combined detector: merge regex and NER spans, resolve overlaps."""


def merge_spans(regex_spans, ner_spans):
    """Keep the LONGER span when two overlap; on equal length prefer regex (its types are more specific)."""
    candidates = list(regex_spans) + list(ner_spans)          # one list with the spans of both detectors
    candidates.sort(key=lambda s: (-(s["end"] - s["start"]),             # longest first
                                   0 if s["source"] == "regex" else 1,    # tie: regex before NER
                                   s["start"]))
    kept = []
    for s in candidates:
        # Example: NER finds "Fannie" inside "Fannie.Reynolds@gmail.com"; the longer
        # regex EMAIL span was kept first, so the shorter NER span is skipped here.
        if any(s["start"] < k["end"] and k["start"] < s["end"] for k in kept):
            continue                                   # overlaps a span we already kept
        kept.append(s)
    return sorted(kept, key=lambda s: s["start"])     # back to reading order


def detect(df):
    """Add a 'combined_spans' column (needs 'regex_spans' and 'ner_spans')."""
    df = df.copy()
    df["combined_spans"] = [merge_spans(r, n) for r, n in zip(df["regex_spans"], df["ner_spans"])]
    return df