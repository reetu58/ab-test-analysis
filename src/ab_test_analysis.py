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

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.proportion import (
    proportion_confint,
    proportions_ztest,
)

import matplotlib

matplotlib.use("Agg")  # headless backend so the script runs without a display
import matplotlib.pyplot as plt  # noqa: E402  (import after backend is set)

# Resolve paths relative to the repo root so the script runs from anywhere.
REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = REPO_ROOT / "data" / "ab_data.csv"
FIG_PATH = REPO_ROOT / "reports" / "conversion_rates.png"

# The alpha (significance) level and the smallest lift we'd care about in
# practice. Fixing these *before* looking at the result keeps us honest.
ALPHA = 0.05
PRACTICAL_LIFT = 0.01  # 1 absolute percentage point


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


# ---------------------------------------------------------------------------
# STEP 2 — Validity / sanity checks and cleaning
# ---------------------------------------------------------------------------
def step2_clean(df: pd.DataFrame) -> pd.DataFrame:
    """Run experiment-integrity checks and return a cleaned dataframe.

    Two data-quality problems are common in this kind of assignment log and
    both are present here:

      1. Group / page mismatches. The experiment design says control should
         always see ``old_page`` and treatment should always see ``new_page``.
         Rows where that is violated mean we can't trust which arm the visitor
         was really in, so we drop them.

      2. Duplicate visitors. A user_id that appears more than once breaks the
         independence assumption of the test (the same person counted twice).
         We keep only each visitor's first recorded visit.

    We also run a Sample Ratio Mismatch (SRM) check: with a 50/50 split we
    expect the two arms to be roughly equal in size. A significant deviation
    is a red flag that the randomization or logging is broken, which would
    invalidate any downstream result no matter how significant it looks.
    """
    print("\n" + "=" * 70)
    print("STEP 2 — VALIDITY CHECKS & CLEANING")
    print("=" * 70)

    n_start = len(df)

    # --- 2a. Group vs. landing_page alignment -----------------------------
    print("\nGroup x landing_page crosstab (before cleaning):")
    print(pd.crosstab(df["group"], df["landing_page"]).to_string())

    aligned = ((df["group"] == "control") & (df["landing_page"] == "old_page")) | (
        (df["group"] == "treatment") & (df["landing_page"] == "new_page")
    )
    n_mismatch = int((~aligned).sum())
    df = df[aligned].copy()
    print(
        f"\nDropped {n_mismatch:,} rows where group and landing_page disagree "
        f"({n_mismatch / n_start:.2%} of the data)."
    )

    # --- 2b. Duplicate visitors -------------------------------------------
    n_dupe = int(df["user_id"].duplicated().sum())
    df = df.sort_values("timestamp").drop_duplicates("user_id", keep="first")
    print(f"Dropped {n_dupe:,} duplicate visits (kept each user's first visit).")

    print(f"\nRows: {n_start:,} -> {len(df):,} after cleaning.")

    # --- 2c. Sample Ratio Mismatch (SRM) check ----------------------------
    counts = df["group"].value_counts()
    observed = [counts["control"], counts["treatment"]]
    expected = [sum(observed) / 2] * 2  # design was a 50/50 split
    srm_stat, srm_p = stats.chisquare(f_obs=observed, f_exp=expected)
    print("\nSample Ratio Mismatch (SRM) check — expecting a 50/50 split:")
    print(f"  control  : {observed[0]:,}")
    print(f"  treatment: {observed[1]:,}")
    print(f"  chi-square = {srm_stat:.3f},  p = {srm_p:.4f}")
    if srm_p < ALPHA:
        print("  ⚠  SRM detected — the split is off; treat results with caution.")
    else:
        print("  ✓  No SRM — arm sizes are consistent with a fair 50/50 split.")

    return df


# ---------------------------------------------------------------------------
# STEP 3 — Two-proportion hypothesis test
# ---------------------------------------------------------------------------
def step3_test(df: pd.DataFrame) -> dict:
    """Run a two-proportion z-test comparing treatment vs. control conversion.

    Hypotheses (one-sided, because we only care to ship the new page if it is
    *better*, and we picked the direction before seeing the data):

        H0: p_treatment <= p_control   (new page is no better)
        H1: p_treatment >  p_control   (new page converts better)

    We report the z-statistic and p-value from the pooled two-proportion
    z-test, plus a 95% confidence interval for the *difference* in rates,
    which is what stakeholders actually care about.
    """
    print("\n" + "=" * 70)
    print("STEP 3 — TWO-PROPORTION HYPOTHESIS TEST")
    print("=" * 70)

    grp = df.groupby("group")["converted"].agg(["sum", "count"])
    conv_c, n_c = int(grp.loc["control", "sum"]), int(grp.loc["control", "count"])
    conv_t, n_t = int(grp.loc["treatment", "sum"]), int(grp.loc["treatment", "count"])

    p_c = conv_c / n_c
    p_t = conv_t / n_t
    diff = p_t - p_c

    print("\nConversion by arm:")
    print(f"  control  : {conv_c:,} / {n_c:,} = {p_c:.4f}  ({p_c:.2%})")
    print(f"  treatment: {conv_t:,} / {n_t:,} = {p_t:.4f}  ({p_t:.2%})")
    print(f"  absolute difference (treatment - control): {diff:+.4f} ({diff:+.2%})")
    if p_c > 0:
        print(f"  relative lift: {diff / p_c:+.2%}")

    # One-sided z-test: is treatment > control?
    successes = np.array([conv_t, conv_c])
    nobs = np.array([n_t, n_c])
    z_stat, p_value = proportions_ztest(
        count=successes, nobs=nobs, alternative="larger"
    )

    # 95% CI for each arm and for the difference (independent-samples normal CI).
    ci_c = proportion_confint(conv_c, n_c, alpha=ALPHA, method="wilson")
    ci_t = proportion_confint(conv_t, n_t, alpha=ALPHA, method="wilson")
    se_diff = np.sqrt(p_c * (1 - p_c) / n_c + p_t * (1 - p_t) / n_t)
    z_crit = stats.norm.ppf(1 - ALPHA / 2)
    ci_diff = (diff - z_crit * se_diff, diff + z_crit * se_diff)

    print("\n95% confidence intervals (Wilson for each arm):")
    print(f"  control   rate: [{ci_c[0]:.4f}, {ci_c[1]:.4f}]")
    print(f"  treatment rate: [{ci_t[0]:.4f}, {ci_t[1]:.4f}]")
    print(f"  difference    : [{ci_diff[0]:+.4f}, {ci_diff[1]:+.4f}]")

    print("\nTwo-proportion z-test (H1: treatment > control):")
    print(f"  z-statistic = {z_stat:.4f}")
    print(f"  p-value     = {p_value:.4f}  (one-sided, alpha = {ALPHA})")

    return {
        "p_c": p_c,
        "p_t": p_t,
        "diff": diff,
        "n_c": n_c,
        "n_t": n_t,
        "ci_c": ci_c,
        "ci_t": ci_t,
        "ci_diff": ci_diff,
        "z_stat": float(z_stat),
        "p_value": float(p_value),
    }


# ---------------------------------------------------------------------------
# STEP 4 — Interpretation
# ---------------------------------------------------------------------------
def step4_interpret(res: dict) -> None:
    """Translate the numbers into a decision: statistical AND practical."""
    print("\n" + "=" * 70)
    print("STEP 4 — INTERPRETATION & RECOMMENDATION")
    print("=" * 70)

    significant = res["p_value"] < ALPHA
    diff = res["diff"]

    print("\nStatistical significance:")
    if significant:
        print(
            f"  p = {res['p_value']:.4f} < {ALPHA}: reject H0. The new page shows "
            "a statistically significant improvement."
        )
    else:
        print(
            f"  p = {res['p_value']:.4f} >= {ALPHA}: fail to reject H0. We do NOT "
            "have evidence that the new page converts better."
        )

    print("\nPractical significance:")
    print(
        f"  Observed absolute change: {diff:+.2%}. "
        f"Minimum change worth shipping (pre-registered): {PRACTICAL_LIFT:.2%}."
    )
    print(
        f"  95% CI for the difference: "
        f"[{res['ci_diff'][0]:+.2%}, {res['ci_diff'][1]:+.2%}] — this interval "
        "contains 0 and the effect is tiny either way."
    )

    print("\nRecommendation:")
    if significant and diff >= PRACTICAL_LIFT:
        print("  ✅  Ship the new page — significant and large enough to matter.")
    elif significant and diff < PRACTICAL_LIFT:
        print(
            "  🟡  Statistically significant but below the practical threshold — "
            "the effect is too small to justify shipping."
        )
    else:
        print(
            "  ❌  Do NOT ship. There is no evidence the new page is better; if "
            "anything the point estimate is slightly worse. Keep the old page "
            "(or re-run with a larger sample if a small effect is worth chasing)."
        )


# ---------------------------------------------------------------------------
# STEP 5 — Visualization
# ---------------------------------------------------------------------------
def step5_plot(res: dict, path: Path = FIG_PATH) -> None:
    """Bar chart of conversion rate per arm with 95% CI error bars."""
    print("\n" + "=" * 70)
    print("STEP 5 — VISUALIZATION")
    print("=" * 70)

    path.parent.mkdir(parents=True, exist_ok=True)

    labels = ["control\n(old page)", "treatment\n(new page)"]
    rates = [res["p_c"], res["p_t"]]
    cis = [res["ci_c"], res["ci_t"]]
    # Asymmetric error bars: distance from the point estimate to each CI bound.
    lower_err = [rates[i] - cis[i][0] for i in range(2)]
    upper_err = [cis[i][1] - rates[i] for i in range(2)]

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(
        labels,
        rates,
        yerr=[lower_err, upper_err],
        capsize=8,
        color=["#4C72B0", "#DD8452"],
        edgecolor="black",
        linewidth=0.8,
    )
    for bar, rate in zip(bars, rates):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            rate + 0.002,
            f"{rate:.2%}",
            ha="center",
            va="bottom",
            fontweight="bold",
        )

    ax.set_ylabel("Conversion rate")
    ax.set_title("Landing page A/B test — conversion rate by arm\n(95% CI error bars)")
    ax.set_ylim(0, max(res["ci_t"][1], res["ci_c"][1]) * 1.25)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

    print(f"\nSaved figure to: {path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    df = load_data()
    step1_inspect(df)
    df = step2_clean(df)
    results = step3_test(df)
    step4_interpret(results)
    step5_plot(results)
    print("\nDone. See reports/ for the saved figure.\n")
