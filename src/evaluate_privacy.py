"""Stage 5a – Privacy evaluation: did we find (and therefore remove) the personal data?

Matching rule (brief, section 7.1): a predicted span is correct if it OVERLAPS a gold span.
- Type-agnostic: any overlap counts ("was it PII at all?").
- Type-aware:    overlap AND the same type ("was the type correct?").
Gold spans of type OUT_OF_SCOPE are not scored. A prediction that only overlaps
out-of-scope gold is ignored (it is not a mistake to mask data the dataset calls PII).
"""
import matplotlib.pyplot as plt
import pandas as pd
from src import config


def _overlaps(a, b):
    """True if two spans share at least one character."""
    return a["start"] < b["end"] and b["start"] < a["end"]


def match(df, pred_col):
    """One row per gold span and one row per predicted span, with match results."""
    gold_rows, pred_rows = [], []
    for _, r in df.iterrows():                         # one document at a time
        gold = list(r["gold_spans"])
        in_scope = [g for g in gold if g["type"] != config.OUT_OF_SCOPE]
        preds = list(r[pred_col])

        # Recall side: for each in-scope gold item, was it found by any prediction?
        for g in in_scope:
            hits = [p for p in preds if _overlaps(p, g)]
            gold_rows.append({
                "doc_id": r["doc_id"], "type": g["type"], "label": g["label"],
                "text": r["text"][g["start"]:g["end"]],
                "found": bool(hits),                                    # type-agnostic
                "found_same_type": any(p["type"] == g["type"] for p in hits),   # type-aware
            })

        # Precision side: for each prediction, is it a true positive, a false positive or ignored?
        for p in preds:
            hits = [g for g in in_scope if _overlaps(p, g)]
            if hits:
                status = "TP"
            elif any(_overlaps(p, g) for g in gold):   # only overlaps out-of-scope gold
                status = "IGNORED"
            else:
                status = "FP"
            pred_rows.append({
                "doc_id": r["doc_id"], "type": p["type"], "source": p.get("source", ""),
                "rule": p.get("rule", ""), "text": r["text"][p["start"]:p["end"]],
                "status": status,
                "same_type": any(g["type"] == p["type"] for g in hits),
            })
    return pd.DataFrame(gold_rows), pd.DataFrame(pred_rows)


def _prf(tp_pred, n_pred, tp_gold, n_gold):
    """Precision, recall and F1 (returns 0 instead of dividing by zero)."""
    precision = tp_pred / n_pred if n_pred else 0.0    # correct predictions / all scored predictions
    recall = tp_gold / n_gold if n_gold else 0.0       # gold items found / all in-scope gold items
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def scores(df, pred_col):
    """Overall precision, recall, F1 (type-agnostic and type-aware) and document leak rate."""
    gold, pred = match(df, pred_col)
    scored = pred[pred["status"] != "IGNORED"] if len(pred) else pred   # ignored predictions are not counted
    n_pred = len(scored)

    p, r, f = _prf((scored["status"] == "TP").sum() if n_pred else 0, n_pred,
                   gold["found"].sum(), len(gold))
    pt, rt, ft = _prf(scored["same_type"].sum() if n_pred else 0, n_pred,
                      gold["found_same_type"].sum(), len(gold))

    # A document "leaks" if at least one of its in-scope gold items was missed.
    leaked_docs = gold.loc[~gold["found"], "doc_id"].nunique()
    return pd.Series({
        "precision": p, "recall": r, "f1": f,
        "precision (type-aware)": pt, "recall (type-aware)": rt, "f1 (type-aware)": ft,
        "doc leak rate": leaked_docs / len(df),          # divided by ALL documents in the split
        "gold items": len(gold), "predicted spans": n_pred,
        "false positives": int((scored["status"] == "FP").sum()) if n_pred else 0,
        "missed (false negatives)": int((~gold["found"]).sum()),
    })


def recall_per_type(df, pred_col):
    """Gold count and recall per PII type (Table B)."""
    gold, _ = match(df, pred_col)
    table = gold.groupby("type").agg(gold_items=("found", "size"),
                                     recall=("found", "mean"),              # mean of True/False = share found
                                     recall_type_aware=("found_same_type", "mean"))
    return table.reindex([t for t in config.PII_TYPES if t in table.index])   # fixed order of types


def errors(df, pred_col):
    """Missed gold items (false negatives) and false positives, for the error analysis."""
    gold, pred = match(df, pred_col)
    fn = gold[~gold["found"]][["doc_id", "type", "label", "text"]]
    fp = pred[pred["status"] == "FP"][["doc_id", "type", "source", "rule", "text"]] if len(pred) else pred
    return fn, fp


# Colours for the three detectors in the chart (fixed order: regex, NER, combined).
SYSTEM_COLOURS = {"regex": "#257de0", "NER": "#f47230", "combined": "#00b894"}
SYSTEM_NAMES = {"regex": "Regex", "NER": "HF NER", "combined": "Combined"}


def plot_recall_per_type(per_type, path=None, title="Recall per PII type (test set)"):
    """Grouped bar chart of recall per PII type for the three detectors; saved as PNG if a path is given."""
    recall = per_type.xs("recall", axis=1, level=1)                        # one column per detector
    order = per_type[("combined", "gold_items")].sort_values(ascending=False).index   # most frequent type first
    recall = recall.loc[order, list(SYSTEM_COLOURS)].rename(columns=SYSTEM_NAMES)
    fig, ax = plt.subplots(figsize=(8, 4))
    recall.plot.bar(ax=ax, width=0.8, color=list(SYSTEM_COLOURS.values()), edgecolor="white", linewidth=1)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Recall")
    ax.set_xlabel("PII type (most frequent first)")
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=0)
    ax.grid(axis="y", color="#dddddd", linewidth=0.8)
    ax.set_axisbelow(True)                                                 # grid behind the bars
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(title="Detector", frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
        plt.close(fig)
    return ax
