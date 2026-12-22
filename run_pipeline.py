"""PrivacyLens – single entry point.

Usage (from the project folder, with the venv active):
    python run_pipeline.py              # final run on the test set
    python run_pipeline.py --split dev  # same pipeline on the dev set, plus the dev-only tables:
                                        #   NER threshold comparison, detector comparison, manual-check summary
"""
import argparse
from datetime import datetime

import pandas as pd

from src import config, pipeline, detect_ner, handcheck, evaluate_privacy as ev

# Print wide tables in full instead of cutting them with "...".
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", None)

THRESHOLDS = [0.5, 0.7, 0.9]    # NER confidence thresholds compared on the dev set


def threshold_experiment(dev):
    """Score the NER detector at each threshold (dev set only; used to choose config.NER_THRESHOLD)."""
    dev = dev.copy()
    rows = []
    for thr in THRESHOLDS:
        col = f"ner_{thr}"
        # Re-filter the saved raw entities, so the model does not have to run again.
        dev[col] = dev["ner_raw"].apply(lambda ents: detect_ner.to_spans(ents, thr))
        s = ev.scores(dev, col)
        per_type = ev.recall_per_type(dev, col)["recall"]
        s["recall PERSON"] = per_type.get("PERSON")
        s["recall LOCATION"] = per_type.get("LOCATION")
        s["recall ORG"] = per_type.get("ORG")
        s.name = thr
        rows.append(s)
    table = pd.DataFrame(rows)
    table.index.name = "threshold"
    return table


def dev_tables(results):
    """Extra tables that are produced only in the dev run and saved to outputs/tables/."""
    tables = config.OUTPUT_DIR / "tables"
    tables.mkdir(parents=True, exist_ok=True)

    # NER threshold comparison
    thr_table = threshold_experiment(results["docs"])
    thr_table.to_csv(tables / "ner_threshold_dev.csv")
    print("\n=== NER threshold comparison (dev) ===")
    print(thr_table[["precision", "recall", "f1", "recall PERSON", "recall LOCATION", "recall ORG",
                     "false positives", "predicted spans"]].round(3))

    # The three detectors side by side
    comparison = results["privacy"].round(3)
    comparison.to_csv(tables / "detector_comparison_dev.csv")
    print("\n=== Detector comparison (dev) ===")
    print(comparison)

    # Manual check of the gold labels (reads the hand-filled data/annotated/dev_handcheck.csv)
    if handcheck.CHECK_FILE.exists():
        summary, _ = handcheck.summarise()          # also saves handcheck_summary.csv
        print("\n=== Manual check of gold labels (dev) ===")
        print(summary.to_string())
    else:
        print(f"\n{handcheck.CHECK_FILE.name} not found - manual-check summary skipped.")


if __name__ == "__main__":      # runs only when started from the command line, not when imported
    # Read the optional --split argument (default: test).
    parser = argparse.ArgumentParser(description="Run the PrivacyLens anonymisation pipeline.")
    parser.add_argument("--split", choices=["dev", "test"], default="test")
    args = parser.parse_args()

    started = datetime.now()
    print(f"Run started:  {started:%Y-%m-%d %H:%M:%S} (split: {args.split})")

    results = pipeline.run(split=args.split)      # runs all six stages and saves the outputs

    # Print the main result tables to the terminal (they are also saved as CSV files).
    print(f"\n=== Privacy ({args.split}) ===")
    print(results["privacy"].round(3))
    print(f"\n=== Recall per type ({args.split}) ===")
    print(results["recall_per_type"].round(2))
    print(f"\n=== Utility ({args.split}) ===")
    print(results["utility"].round(3))
    print("\n=== Timing ===")
    print(results["timing"].to_string(index=False))

    if args.split == "dev":
        dev_tables(results)

    print("\nAll tables saved to outputs/tables/")

    finished = datetime.now()
    print(f"Run finished: {finished:%Y-%m-%d %H:%M:%S} (took {(finished - started).total_seconds():.0f} s)")