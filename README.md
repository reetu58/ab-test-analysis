# A/B Test Analysis — E-commerce Landing Page Conversion

A complete, end-to-end A/B test analysis written as a readable, top-to-bottom
worked example. It answers a single business question:

> **Does the new landing page ("treatment") convert visitors better than the
> old landing page ("control")?**

## TL;DR — the result

**No.** After cleaning the data, the new page converted **11.59%** of visitors
vs. **12.22%** for the old page. A one-sided two-proportion z-test gives
**p = 0.73**, so we fail to reject the null — there is **no evidence** the new
page is better (if anything it's marginally worse). The 95% CI for the
difference, **[-2.7%, +1.4%]**, straddles zero. **Recommendation: keep the old
page.**

![Conversion rate by arm](reports/conversion_rates.png)

## What the analysis does

The script (`src/ab_test_analysis.py`) runs five steps:

1. **Load & inspect** — shape, dtypes, group sizes, overall conversion rate.
2. **Validity checks & cleaning** — the part that separates a real analysis
   from a naïve one:
   - Drop rows where `group` and `landing_page` disagree (control should see
     `old_page`, treatment should see `new_page`) — these are untrustworthy.
   - Drop duplicate visitors (keep each user's first visit) to preserve the
     independence assumption.
   - **Sample Ratio Mismatch (SRM) check** — a chi-square test that the arms
     are consistent with the intended 50/50 split. If randomization is broken,
     no downstream p-value can be trusted.
3. **Hypothesis test** — pooled two-proportion z-test plus Wilson confidence
   intervals for each arm and a CI for the difference.
4. **Interpretation** — separates **statistical** significance from
   **practical** significance (a pre-registered minimum effect worth shipping)
   and turns it into a ship / don't-ship decision.
5. **Visualization** — a conversion-rate bar chart with 95% CI error bars,
   saved to `reports/conversion_rates.png`.

## How to run

```bash
pip install -r requirements.txt
python src/ab_test_analysis.py
```

The script is self-contained: it loads `data/ab_data.csv`, prints the full
analysis to the console, and writes the figure to `reports/`.

## Talking points for discussion

- **Why drop the mismatched rows?** ~2% of rows had a `group`/`landing_page`
  contradiction. We can't know which arm those visitors were really in, so
  including them adds noise (or bias) with no upside.
- **Why the SRM check first?** A significant sample-ratio mismatch invalidates
  the experiment regardless of how the conversion numbers look — it's the first
  thing to rule out. Here it passes (p = 0.37).
- **Why one-sided?** We only planned to ship the new page if it was *better*,
  and we fixed that direction before seeing the data.
- **Statistical vs. practical significance.** Even a "significant" result below
  the minimum detectable effect we care about (1 percentage point) wouldn't
  justify a launch. Here we don't even have significance.
- **What would I do next?** If a sub-1-point lift were still worth chasing, a
  **power analysis** would tell us the sample size needed to detect it; the
  current ~2k-per-arm sample can only reliably detect fairly large effects.

## Project layout

```
.
├── data/
│   └── ab_data.csv              # committed sample data (runs out of the box)
├── reports/
│   └── conversion_rates.png     # generated figure
├── src/
│   └── ab_test_analysis.py      # the full analysis
├── requirements.txt
└── README.md
```

## Data

Each row is one visitor session:

| column         | meaning                                             |
| -------------- | --------------------------------------------------- |
| `user_id`      | visitor id                                          |
| `timestamp`    | when the visit happened                             |
| `group`        | `control` or `treatment` (the experiment arm)       |
| `landing_page` | `old_page` or `new_page` (what they were shown)     |
| `converted`    | `1` if the visitor converted, else `0` (outcome)    |
