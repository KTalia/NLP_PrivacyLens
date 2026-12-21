"""Manual check of gold labels on the dev set (brief: at least 50 docs checked by hand).

Workflow: export() writes a CSV with the gold spans marked in each text; the CSV is
filled in by hand (wrong spans, missed PII, notes); summarise() counts the problems.
"""
import pandas as pd
from src import config

CHECK_FILE = config.ROOT / "data" / "annotated" / "dev_handcheck.csv"


def mark_spans(text, spans):
    """Insert [[value | TYPE/LABEL]] around each gold span (right to left, so positions stay valid)."""
    # Working from the last span to the first means inserting text never shifts
    # the positions of the spans that are still to be marked.
    for s in sorted(spans, key=lambda s: s["start"], reverse=True):
        tag = f"{s['type']}/{s['label']}"
        text = text[:s["start"]] + f"[[{text[s['start']:s['end']]} | {tag}]]" + text[s["end"]:]
    return text


def export(dev):
    """Write one row per dev document with the gold spans marked, plus empty columns to fill in."""
    if CHECK_FILE.exists():                               # never overwrite the finished review
        print(f"{CHECK_FILE.name} already exists – not overwriting your review.")
        return
    table = pd.DataFrame({
        "doc_id": dev["doc_id"],
        "marked_text": [mark_spans(t, sp) for t, sp in zip(dev["text"], dev["gold_spans"])],
        "n_gold_spans": dev["gold_spans"].apply(len),
        "wrong_spans": "",     # fill in: number of spans with wrong boundary / wrong label / not PII
        "missed_pii": "",      # fill in: number of PII items with no label
        "notes": "",           # fill in: what was wrong, or anything worth mentioning
    })
    CHECK_FILE.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(CHECK_FILE, index=False, encoding="utf-8-sig")   # utf-8-sig: Excel shows characters correctly
    print(f"Wrote {len(table)} documents to {CHECK_FILE}")


def summarise():
    """Read your filled-in file and count the problems."""
    table = pd.read_csv(CHECK_FILE, encoding="utf-8-sig")
    for col in ["wrong_spans", "missed_pii"]:
        # empty cells become 0; anything that is not a number is treated as 0 too
        table[col] = pd.to_numeric(table[col], errors="coerce").fillna(0).astype(int)
    summary = pd.Series({
        "documents checked": len(table),
        "gold spans checked": table["n_gold_spans"].sum(),
        "wrong spans": table["wrong_spans"].sum(),
        "missed PII items": table["missed_pii"].sum(),
        "documents with at least one problem": int(((table["wrong_spans"] + table["missed_pii"]) > 0).sum()),
    })
    (config.OUTPUT_DIR / "tables").mkdir(parents=True, exist_ok=True)
    summary.to_csv(config.OUTPUT_DIR / "tables" / "handcheck_summary.csv", header=["value"])
    # also return the documents that have a note, to read them in the notebook
    return summary, table[table["notes"].notna()][["doc_id", "notes"]]