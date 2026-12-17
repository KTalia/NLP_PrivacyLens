"""PrivacyLens – single entry point.

Usage (from the project folder, with the venv active):
    python run_pipeline.py              # final run on the test set
    python run_pipeline.py --split dev  # same pipeline on the dev set
"""
import argparse

import pandas as pd

from src import pipeline

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", None)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the PrivacyLens anonymisation pipeline.")
    parser.add_argument("--split", choices=["dev", "test"], default="test")
    args = parser.parse_args()

    results = pipeline.run(split=args.split)

    print(f"\n=== Privacy ({args.split}) ===")
    print(results["privacy"].round(3))
    print(f"\n=== Recall per type ({args.split}) ===")
    print(results["recall_per_type"].round(2))
    print(f"\n=== Utility ({args.split}) ===")
    print(results["utility"].round(3))
    print("\n=== Timing ===")
    print(results["timing"].to_string(index=False))
    print("\nAll tables saved to outputs/tables/")