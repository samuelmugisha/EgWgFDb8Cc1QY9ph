# Module 04 — Supervised baselines before any RL

**Time:** ~2.5 h · **Pipeline step:** 04 · **Exercises:** [`exercises/04_baselines.ipynb`](../exercises/04_baselines.ipynb) · Prev: [03](03_preprocessing.md) · Next: [05](05_rl_environment.md)

## Why this module

Before asking whether an RL agent finds good segments, you need to know **how much signal there is to find**. Supervised
baselines answer that cheaply. If logistic regression on country and education barely beats chance, no search algorithm over
the same features can do much better: an agent can't create signal that isn't in the features.

## Learning objectives

- Run the protocol: fit on train, select on validation, score test once with bootstrap intervals.
- Compute precision, recall and lift at a contact budget **with correct tie handling**.
- Include trivial references (a constant prior, a segment-rate lookup) and interpret results relative to them.
- Recognise a feature that is predictive but unusable at decision time.
- Measure the cost of drift by comparing random-split and chronological results.

## Read first

| What | Where |
|---|---|
| Metrics, models, protocol | [`src/sales_reinforcer/baselines.py`](../../src/sales_reinforcer/baselines.py): `top_k_stats`, `choose_threshold`, `bootstrap_ci`, `PriorModel`, `SegmentRateModel`, `model_specs`, `run_baselines`, `random_split_check` |
| Tests | [`tests/test_baselines.py`](../../tests/test_baselines.py) |
| Project notebook | [`notebooks/04_baselines.ipynb`](../../notebooks/04_baselines.ipynb) |
| Results | [`reports/baselines/baseline_results.json`](../../reports/baselines/baseline_results.json) |

## Core ideas

### 1. The protocol

| Stage | Split | What happens |
|---|---|---|
| Fit | train | Each model with each hyperparameter setting |
| Select | validation | Best hyperparameters by PR-AUC; F1 threshold |
| Report | test, **once** | All metrics, stratified-bootstrap 95% CIs |

Models: constant **prior** · **segment-rate lookup** (smoothed historical rate per country × education cell, the rule an RL
segment must beat) · logistic regression · decision tree · random forest · CatBoost, all class-weighted.

### 2. The business metric: lift at a budget

"If we call the top 10% by score, how many first calls do we get compared with random?" With heavy ties in scores, the naive
"sort and take k" breaks ties by **row order**. Since the file is ordered by contact date and earlier contacts convert more, a
constant model then shows fake lift (1.95× oldest-first, 0.53× newest-first, Task 2). `top_k_stats` fills tied slots at
the tied group's **mean** outcome, so a constant model has lift exactly 1. A test pins this down.

### 3. Two feature sets, two purposes

| Set | Features | Test PR-AUC (LR) | Use |
|---|---|---|---|
| `targeting` | country, education | ≈ 0.04 (base 0.019) | The honest benchmark for "who to contact" |
| `targeting+activity` | + outreach depth | ≈ 0.23 | **Diagnostic only**: depth is known after outreach and may be a consequence of engagement |

The jump says *where* the predictability lives (in the sales activity, not in who the prospect is), not that you can use it.

### 4. Drift has a price

Ignoring time (repeated stratified CV), targeting-only logistic regression reaches ROC-AUC ≈ **0.64**. Chronologically,
validation is at chance (≈ 0.53) and test modestly above it (≈ 0.6). The strongest training markets (India, South Africa,
Saudi Arabia) were barely contacted later; validation is ~73% USA, test ~80%.

## What the project found

- Targeting features carry **weak, unstable** signal: chance on validation, about 2× PR-AUC and ~3× lift at 10% on test, from small counts.
- Permutation importance for targeting-only models is at noise level; with activity included, outreach depth carries nearly all of it.
- Subscription is weakly predictable from demographics; the **inbound flag** dominates. Population, not person.
- This is the bar for Module 07: RL over country × education can't beat it by much, because the signal isn't there.

## Pitfalls

- Selecting hyperparameters or thresholds on test.
- Reporting a single PR-AUC without an interval when the test split has 31 positives.
- Treating feature importance (permutation, odds ratios, SHAP) as causal.

## Exercises

[`exercises/04_baselines.ipynb`](../exercises/04_baselines.ipynb): tie-aware `top_k` · demonstrate the tie bug · targeting-only
benchmark · add an activity feature · random-split vs chronological.

## Check your understanding

1. Why include a constant **prior** model in the results table at all?
   <details><summary>Answer</summary>It anchors every metric: PR-AUC = base rate, ROC-AUC = 0.5, lift = 1. A model is only interesting relative to it, and it catches metric bugs: if the prior shows lift ≠ 1, the metric is broken.</details>
2. The F1-optimal threshold is chosen on validation. Why might it flag a very different share of prospects on test?
   <details><summary>Answer</summary>Drift: the score distribution and the base rate both change between periods. That's one reason the project emphasises budget-based metrics (top K%), which don't depend on a threshold.</details>
3. Random forest has the best test PR-AUC among targeting models. Should it be "the" model?
   <details><summary>Answer</summary>No. The selection rule is validation PR-AUC, and choosing by test is selection on test. The intervals also overlap heavily. Module 09 shows the advantage comes mostly from missing-data patterns.</details>
