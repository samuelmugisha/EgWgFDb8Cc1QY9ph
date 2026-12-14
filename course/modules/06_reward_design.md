# Module 06 — Designing and testing a reward

**Time:** ~3 h · **Pipeline step:** 06 · **Exercises:** [`exercises/06_reward_design.ipynb`](../exercises/06_reward_design.ipynb) · Prev: [05](05_rl_environment.md) · Next: [07](07_agents.md)

## Why this module

In RL the reward *is* the specification. Module 05 showed the methodology's initial reward prefers a big below-average
group. This module fixes the reward, and more importantly shows how to **evaluate a reward on held-out outcomes before
any agent is trained**. That's the step most RL projects skip.

## Learning objectives

- Write a multi-objective reward and understand how scaling changes its preferences.
- Define a measurable criterion for "a good reward" in business terms.
- Use forward-chaining folds to tune on development data without touching test.
- Apply a product-level **sanity rule** and the **one-standard-error rule**.
- Freeze the result in configuration with its provenance.

## Read first

| What | Where |
|---|---|
| Reward | [`src/sales_reinforcer/rl/rewards.py`](../../src/sales_reinforcer/rl/rewards.py): `SegmentReward` |
| Tuning | [`src/sales_reinforcer/rl/reward_tuning.py`](../../src/sales_reinforcer/rl/reward_tuning.py): `forward_folds`, `prospect_scores`, `evaluate_config`, `bootstrap_se`, `tune` |
| Script | [`scripts/tune_reward.py`](../../scripts/tune_reward.py) |
| Result | [`reports/rl/reward_tuning.json`](../../reports/rl/reward_tuning.json), `reward` block of [`configs/rl.json`](../../configs/rl.json) |
| Notebook | [`notebooks/06_reward_design.ipynb`](../../notebooks/06_reward_design.ipynb) |

## Core ideas

### 1. The reward

**R = w<sub>C</sub>·C + w<sub>V</sub>·V − w<sub>K</sub>·K** if K ≥ 1 and size ≥ min support; otherwise R = −1.

C = conversion, V = coverage (share of prospects), K = number of conditions. Two variants of C:

| Scale | C | At the base rate | Effect |
|---|---|---|---|
| raw | ĉ | ≈ 0.04 | Coverage dominates; big groups win |
| **lift** | ĉ / (ĉ + p₀) | 0.5 | Rewards *relative* conversion; comparable across base rates |

Optional shrinkage (`prior_strength`) pulls small-segment rates toward the base rate.

### 2. What makes a reward good?

> **If prospects are ranked by the best reward of a segment they belong to, do *later* prospects convert better?**

Score = max reward over feasible segments containing the prospect (−1 if none). Metric = PR-AUC ÷ base rate on the evaluation
window (1.0 = random), averaged over folds; lift at 10% and 20% reported.

### 3. Forward-chaining folds

Validation alone can't discriminate: seven weeks, 42 first calls, ~73% USA, and almost none of the strong markets. Every
config scores ≈ 1.0 there. Instead, the development data (train + validation, **never test**) is reused as four folds:

| Origin | Fit on contacts before | Evaluate on next 42 days |
|---|---|---|
| 2021-01-15 | 1,103 rows | 2,117 rows |
| 2021-02-15 | 2,511 | 2,297 |
| 2021-03-15 | 3,968 | 1,708 |
| 2021-04-04 | 4,880 | 1,339 |

Categories are re-fitted inside each fold.

### 4. A sanity rule from the product

A ranked list shown to sales must not lead with clearly below-average groups: the first min(5, #above-base) segments need
lift ≥ 0.9 on the fit data. The metric alone doesn't encode this. **No raw-scale configuration passes it for targeting**, so lift
scaling is required, not just better.

### 5. One-SE rule

216 configurations per workflow (scale × shrinkage × w_C × w_K × min support). The top score is partly luck, so: take the
best sane config, compute its bootstrap SE, keep all sane configs within one SE, and choose the one **closest to the
methodology defaults**. That selects the least-tuned config that is statistically as good as the best.

## What the project found

| Workflow | Frozen reward | Dev score (PR-AUC ÷ base) |
|---|---|---|
| targeting | lift-scaled C, min support **30**, w_C 0.7, w_V 0.3, w_K 0.005 | 1.14 |
| activity | lift-scaled C, min support **50**, same weights | 5.36 |

Under the frozen targeting reward, the top segments are India, UAE, South Africa / B12 and B15 instead of the USA. Two warnings
carry forward: `education = B12` and `country = South Africa` are nearly the same 93 people, and these markets were barely
contacted after the training period.

## Pitfalls

- Tuning a reward by looking at which segments it ranks first and picking the list you like (that's selection by eye).
- Tuning on test, or on validation alone when it can't discriminate.
- Adding penalties ad hoc (γ < 1, step costs) that change preferences without being declared in the reward.

## Exercises

[`exercises/06_reward_design.ipynb`](../exercises/06_reward_design.ipynb): write the reward · compare raw vs lift rankings ·
implement prospect scoring over forward folds · reproduce the one-SE choice from the stored grid.

## Check your understanding

1. Lift-scaled C is 0.5 at the base rate. Why is that bounded form better than plain lift (ĉ / p₀)?
   <details><summary>Answer</summary>Plain lift is unbounded: a small segment with 4× lift would swamp coverage and complexity entirely. ĉ/(ĉ+p₀) maps lift ℓ to ℓ/(ℓ+1), so 2× → 0.67 and 6× → 0.86, with diminishing returns that keep the three terms on comparable scales.</details>
2. The activity workflow scores ~5.4 while targeting scores ~1.1. What does that say?
   <details><summary>Answer</summary>Segments built from outreach depth rank later prospects far better than chance; segments from country and education barely do. It's the same message as Module 04, now in the reward's own terms.</details>
3. Why keep the original values under `reward_initial` in `configs/rl.json`?
   <details><summary>Answer</summary>Provenance and ablation: you can always re-run with the methodology's reward to show what changed and why, and tests can check both.</details>
