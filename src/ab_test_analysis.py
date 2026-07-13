"""
A/B Test Analysis — e-commerce landing page conversion
======================================================

Question: Does the new landing page ("treatment") convert visitors better
than the old landing page ("control")?

This script walks through a full A/B test analysis:
  1. Load & inspect the data
  2. Validity / sanity checks on the experiment
  3. Two-proportion hypothesis test
  4. Interpretation (statistical + practical significance)
  5. Visualization

It is written to read top-to-bottom like an analyst's worked example.
Run with:  python src/ab_test_analysis.py
"""

from pathlib import Path

import pandas as pd

# Resolve paths relative to the repo root so the script runs from anywhere.
REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = REPO_ROOT / "data" / "ab_data.csv"


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the A/B test dataset and parse the timestamp column."""
    df = pd.read_csv(path, parse_dates=["timestamp"])
    return df


# ---------------------------------------------------------------------------
# STEP 1 — Setup & data load
# ---------------------------------------------------------------------------
def step1_inspect(df: pd.DataFrame) -> None:
    """Print the shape, columns, dtypes and a few rows so we know what we have.

    Each row is one visitor session:
      user_id       unique-ish visitor id
      timestamp     when the visit happened
      group         'control' or 'treatment' (the experiment arm)
      landing_page  'old_page' or 'new_page' (what they were actually shown)
      converted     1 if the visitor converted, 0 otherwise (our outcome)
    """
    print("=" * 70)
    print("STEP 1 — DATA LOAD & INSPECTION")
    print("=" * 70)
    print(f"Shape: {df.shape[0]:,} rows x {df.shape[1]} columns\n")
    print("Columns & dtypes:")
    print(df.dtypes.to_string())
    print("\nFirst 5 rows:")
    print(df.head().to_string(index=False))
    print("\nGroup sizes:")
    print(df["group"].value_counts().to_string())
    print(f"\nOverall conversion rate: {df['converted'].mean():.4f}")


if __name__ == "__main__":
    df = load_data()
    step1_inspect(df)
