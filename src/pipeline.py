"""Run the whole PrivacyLens pipeline once, with the settings fixed on the dev set.

Stages: ingest -> clean -> detect (regex, NER, combined) -> anonymise -> evaluate -> store.
Every stage is timed; all result tables go to outputs/tables/ (prefix = split name).
"""
import time
from contextlib import contextmanager

import pandas as pd
import torch

from src import (config, ingest, clean, detect_rules, detect_ner, detect_combined,
                 anonymise, evaluate_privacy as ev, evaluate_utility as ut)

# The three systems that are compared: name in the tables -> column with its spans.
SYSTEMS = {"regex": "regex_spans", "NER": "ner_spans", "combined": "combined_spans"}


@contextmanager
def timed(rows, stage, n_docs):
    """Measure how long the code inside the 'with' block takes."""
    t0 = time.perf_counter()                 # start the clock
    yield                                    # the code inside the 'with' block runs here
    seconds = time.perf_counter() - t0
    rows.append({"stage": stage, "seconds": round(seconds, 3), "documents": n_docs,
                 "docs_per_second": round(n_docs / seconds, 1) if seconds > 0 and n_docs else None})


def run(split="test", save=True):
    """Run all stages on one split ('test' for final numbers, 'dev' for checks)."""
    device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    timing = []                              # one row per timed stage

    # 1-2. Ingest and clean (both splits are cleaned; only one is evaluated)
    with timed(timing, "ingest", config.SAMPLE_SIZE):
        dev, test = ingest.load_or_run()
    with timed(timing, "clean & profile", len(dev) + len(test)):
        dev, test, _, _ = clean.run(dev, test, save=save)
    df = test if split == "test" else dev    # the split that is evaluated in this run
    n = len(df)

    # 3. Detect
    with timed(timing, "regex detection", n):
        df = detect_rules.detect(df)
    with timed(timing, "NER model loading", 0):        # loading is timed separately from detection
        detect_ner.load_model()
    with timed(timing, "NER detection", n):
        df = detect_ner.detect(df)
    with timed(timing, "combine spans", n):
        df = detect_combined.detect(df)

    # 4. Anonymise
    with timed(timing, "anonymise", n):
        df = anonymise.anonymise(df)

    # 5a. Privacy evaluation
    with timed(timing, "privacy evaluation", n):
        privacy = pd.DataFrame({name: ev.scores(df, col) for name, col in SYSTEMS.items()})         # Table A
        per_type = pd.concat({name: ev.recall_per_type(df, col) for name, col in SYSTEMS.items()}, axis=1)   # Table B
        fn, fp = ev.errors(df, "combined_spans")       # error analysis uses the combined detector

    # 5b. Utility evaluation
    with timed(timing, "utility models loading", 0):
        ut.load_classifier()
        ut.load_embedder()
    with timed(timing, "utility evaluation", n):
        df, utility = ut.run(df)

    timing = pd.DataFrame(timing)
    timing["device"] = device                # GPU name, or "CPU"

    results = {"docs": df, "privacy": privacy, "recall_per_type": per_type, "utility": utility,
               "missed": fn, "false_positives": fp, "timing": timing}

    # 6. Store
    if save:
        tables = config.OUTPUT_DIR / "tables"
        tables.mkdir(parents=True, exist_ok=True)
        anonymise.save(df, f"{split}_anonymised")
        privacy.to_csv(tables / f"{split}_privacy_scores.csv")
        per_type.to_csv(tables / f"{split}_recall_per_type.csv")
        (config.OUTPUT_DIR / "charts").mkdir(parents=True, exist_ok=True)
        ev.plot_recall_per_type(per_type, config.OUTPUT_DIR / "charts" / f"{split}_recall_per_type.png",
                                title=f"Recall per PII type ({split} set)")
        utility.to_csv(tables / f"{split}_utility.csv", header=["value"])
        fn.to_csv(tables / f"{split}_missed_pii.csv", index=False)
        fp.to_csv(tables / f"{split}_false_positives.csv", index=False)
        timing.to_csv(tables / f"{split}_timing.csv", index=False)
        df[["doc_id", "topic_original", "topic_anonymised", "cosine"]].to_csv(
            tables / f"{split}_utility_per_doc.csv", index=False)

    return results