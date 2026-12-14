# Module 02 — EDA with uncertainty

**Time:** ~2 h · **Pipeline step:** 02 · **Exercises:** [`exercises/02_eda.ipynb`](../exercises/02_eda.ipynb) · Prev: [01](01_audit.md) · Next: [03](03_preprocessing.md)

## Why this module

EDA here isn't about pretty charts; it's about **calibrating your expectations** for everything that follows. Three facts
established in this module drive every later design decision: the outcomes are extremely rare, the strongest-looking
segments are tiny, and the conversion rate drifts down over time.

## Learning objectives

- Quantify class imbalance and choose metrics accordingly.
- Report a rate with a **Wilson** confidence interval and know why not to use the normal approximation.
- Distinguish an overall association (Cramér's V) from a few high-lift cells.
- Diagnose drift versus right-censoring.
- Treat missingness as information.

## Read first

| What | Where |
|---|---|
| The project's EDA | [`notebooks/02_eda.ipynb`](../../notebooks/02_eda.ipynb) (or `reports/eda/02_eda.html`) |
| Clean table builder | `build_clean` in [`src/sales_reinforcer/preprocess.py`](../../src/sales_reinforcer/preprocess.py) |
| Wilson interval | `wilson` in [`src/sales_reinforcer/workflows.py`](../../src/sales_reinforcer/workflows.py) |

## Core ideas

### 1. Imbalance changes the metric

Subscription is about **1 : 230**; first call among outreach prospects about **1 : 31**. Accuracy is meaningless.
The project uses **PR-AUC** (equals the base rate for a useless model), **ROC-AUC** (0.5 for a useless model) and
**lift at a contact budget** (1.0 for a useless model), and enforces **minimum segment support** so tiny lucky groups can't win.

### 2. Every rate gets an interval

12 calls out of 41 is a 29% rate with a 95% Wilson interval of roughly **18%–45%**. Wilson behaves well at small n and at
0 or n successes, where the normal (Wald) interval collapses to a single point or escapes [0, 1].

### 3. Weak overall, strong in pockets

Cramér's V between pooled country and first call is about **0.11**: a small association. Yet India shows **6.5× lift**,
South Africa 3.4×. Both statements are true: most prospects sit in large near-average countries. For targeting, the
pockets matter, *if* they're real and *if* they'll be contacted again. Hold that thought until Module 09.

### 4. Drift, not censoring

The first-call rate by contact quarter falls from ~9% (2020 Q4) to ~1% (2021 Q4). With a **median of 9 days** from
contact to call, recent cohorts had ample time to convert, so this is mostly real **drift** in process, lists or capacity.
Consequence: evaluation must be **chronological**.

### 5. Missingness is a signal

Rows with no outreach status or first-contact date convert ~15× more and hold most demos: a different, likely **inbound**
population. That becomes the `is_inbound` flag, and the reason the project analyses outreach and all-prospect populations separately.

## What the project found

- Subscription is too sparse for segment ranking on its own: **first call becomes the primary target** for segment search,
  with subscription reported alongside it.
- Demos are almost exclusively an inbound-population event.
- The funnel steps behave like **independent recorded events**, not a strict sequence.
- The brief named employment and training interest; **the export has neither**, so only country and education are available for targeting.

## Pitfalls

- Ranking segments by raw rate: the top will always be tiny groups with 2/3 or 3/4.
- Reading a falling rate over time as "recent leads haven't converted yet" without checking the lag distribution.
- Dropping rows with missing values, which here would discard most subscribers.

## Exercises

[`exercises/02_eda.ipynb`](../exercises/02_eda.ipynb): imbalance ratios · implement Wilson · a country table with intervals
and a forest plot · Cramér's V · drift by quarter.

## Check your understanding

1. Why does the project pool countries with fewer than 30 rows into "Other" rather than showing them?
   <details><summary>Answer</summary>Their rates are dominated by noise (intervals span most of [0, 1]) and they would top any ranking by chance. Pooling keeps them in the data while preventing spurious "best segment" findings. In Module 03 the same pooling is <em>fitted on train only</em>.</details>
2. A colleague proposes oversampling subscribers to 50% to "fix" the imbalance. What happens to PR-AUC and to calibrated probabilities?
   <details><summary>Answer</summary>Resampling the <em>training</em> data can help some learners, but probabilities are no longer calibrated to the real base rate, and evaluation must still be on the untouched, imbalanced distribution, or PR-AUC becomes meaningless. Class weights (used here) achieve the same emphasis without distorting the data.</details>
3. How would you check whether drift is in the *population* (who is contacted) or in the *conversion process* (how well a given type of prospect converts)?
   <details><summary>Answer</summary>Compare the country and education mix by quarter (population shift) with within-segment rates by quarter, e.g. USA-only rate over time (conditional shift). Here both moved: strong markets disappear after early 2021, and USA rates fall too.</details>
