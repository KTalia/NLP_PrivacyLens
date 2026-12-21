"""PrivacyLens – single entry point.

Usage (from the project folder, with the venv active):
    python run_pipeline.py              # final run on the test set
    python run_pipeline.py --split dev  # same pipeline on the dev set
"""
import argparse

import pandas as pd

from src import pipeline

# Print wide tables in full instead of cutting them with "...".
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", None)

if __name__ == "__main__":      # runs only when started from the command line, not when imported
    # Read the optional --split argument (default: test).
    parser = argparse.ArgumentParser(description="Run the PrivacyLens anonymisation pipeline.")
    parser.add_argument("--split", choices=["dev", "test"], default="test")
    args = parser.parse_args()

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
    print("\nAll tables saved to outputs/tables/")