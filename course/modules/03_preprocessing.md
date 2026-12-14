# Module 03 — Leakage-safe preprocessing and splits

**Time:** ~2.5 h · **Pipeline step:** 03 · **Exercises:** [`exercises/03_preprocessing.ipynb`](../exercises/03_preprocessing.ipynb) · Prev: [02](02_eda.md) · Next: [04](04_baselines.md)

## Why this module

Leakage is the most common reason a model that looked great fails in production. It rarely looks like "we used the
target as a feature". It looks like a category list fitted on all rows, a random split over drifting data, or a label
window that quietly includes the future. This module builds the datasets every later step uses, and the **checks that prove** they're clean.

## Learning objectives

- Separate features by **decision time**: targeting, activity and context.
- Define a label with a window, and handle right-censoring.
- Split chronologically by **whole days**.
- Fit preprocessing on train only, persist it, and apply it unchanged to validation and test.
- Write automated leakage checks and run them in the pipeline and the tests.

## Read first

| What | Where |
|---|---|
| The pipeline | [`src/sales_reinforcer/preprocess.py`](../../src/sales_reinforcer/preprocess.py): `DatasetSpec`, `EXCLUDED`, `build_clean`, `chronological_split`, `fit_categories`, `make_outreach_first_call`, `check_leakage`, `run` |
| Decisions | [`configs/preprocessing.json`](../../configs/preprocessing.json) |
| Tests | [`tests/test_preprocess.py`](../../tests/test_preprocess.py) |
| Project notebook | [`notebooks/03_preprocessing.ipynb`](../../notebooks/03_preprocessing.ipynb) |
| Output manifest | `data/processed/MANIFEST.json` (local, git-ignored) |

## Core ideas

### 1. Feature groups by decision time

```python
DatasetSpec(
    targeting=("country", "education"),     # known before contact → may decide "who to contact"
    activity=("outreach_depth",),           # recorded during outreach → association analysis only
    context=("contact_quarter",),           # population/time → controls and diagnostics, never a lever
)
```

The groups are part of the dataset definition, not a comment, so later code can't accidentally use an activity as a
targeting input.

### 2. Two datasets for two questions

| Dataset | Population | Label | Split |
|---|---|---|---|
| `outreach_first_call` (primary) | Outreach prospects with a first-contact date | First call within **180 days** | **Chronological** by contact day, 60/20/20 |
| `all_subscribed` (secondary) | All prospects, incl. likely inbound | Subscribed | Stratified random (inbound rows have no dates) |

### 3. Label windows and censoring

A prospect contacted three weeks before the export ends hasn't had a fair chance to be called. The project keeps a
prospect only if they had **≥ 180 days of follow-up** (1,963 censored rows), and counts a call as positive only if it came within
180 days. The window keeps 282 of 313 outreach first calls (p90 lag: 91 days). It's marked **provisional**: a business question.

### 4. Chronological split by whole days

Boundaries are the days whose cumulative share of rows is closest to 60% and 80%, and **no day straddles two splits**:

| Split | Contacts | Rows | First calls | Rate |
|---|---|---|---|---|
| train | 2020-03-10 → 2021-04-03 | 4,880 | 209 | 4.3% |
| validation | 2021-04-04 → 2021-05-23 | 1,641 | 42 | 2.6% |
| test | 2021-05-24 → 2021-10-30 | 1,615 | 31 | 1.9% |

The falling rate is the drift from Module 02, deliberately built into the evaluation.

### 5. Fit on train, apply everywhere

`fit_categories` keeps values with ≥ 30 **training** rows (plus `Unknown`); everything else becomes `Other`. The kept lists are
saved in the manifest, and validation and test are transformed with them. A value that only appears later falls into `Other`.
`one_hot` uses the fitted lists to give every split identical columns.

### 6. Leakage checks as code

`check_leakage(ds)` fails if an `EXCLUDED` column is a feature, if the target is a feature, if a kept category is absent from
train, or if chronological splits overlap. `run()` raises if any check fails, and the tests assert it too.

## Pitfalls

- Fitting *anything* (pooling, scaling, imputation, target encoding, feature selection) on all rows.
- Splitting rows rather than days: same-day contacts were often part of one batch and share outcomes.
- Using `contact_quarter` as a predictor: it "works" in-sample and is useless for future quarters.
- Changing a provisional decision without re-running downstream steps. The checksums in Module 09 will catch you.

## Exercises

[`exercises/03_preprocessing.ipynb`](../exercises/03_preprocessing.ipynb): implement the chronological split · implement
train-only pooling · measure the leak of all-rows pooling · break `check_leakage` on purpose · censoring and window sensitivity.

## Check your understanding

1. Calls dated *before* first contact (13 rows) are kept as positive and flagged. Why not drop them?
   <details><summary>Answer</summary>They're recording errors in the dates, not evidence that no call happened. Dropping them would remove real positives; making them negative would be wrong. The flag (<code>negative_call_lag</code>) keeps the decision visible and testable.</details>
2. Why is `all_subscribed` split randomly when Module 02 argued for chronological splits?
   <details><summary>Answer</summary>Inbound rows have no dates, so they can't be ordered in time. The dataset is used mainly for descriptive subscription analysis, and with ~10 positives per evaluation split it isn't used for fine model comparison. The limitation is stated in the manifest.</details>
3. What's the difference between "a feature is leaky" and "a feature is not available at decision time"? Give an example of each from this project.
   <details><summary>Answer</summary>Leaky: encodes the outcome itself or something after it, e.g. <code>stage</code> ("subscribed already"). Not available at decision time: legitimately before the outcome but after the decision, e.g. <code>outreach_depth</code> for "whom to contact". The first must never be used; the second may be analysed as an activity, never used for targeting.</details>
