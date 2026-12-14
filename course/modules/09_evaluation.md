# Module 09 — Held-out evaluation and an honest recommendation

**Time:** ~2.5 h · **Pipeline step:** 09 · **Exercises:** [`exercises/09_evaluation.ipynb`](../exercises/09_evaluation.ipynb) · Prev: [08](08_workflows.md) · Next: [10](10_capstone.md)

## Why this module

Everything so far was built so that this step is a *measurement*, not a negotiation: segments frozen, inputs checksummed,
test split untouched. Now you score once, compare fairly, look for where any advantage really comes from, and write a
recommendation that's useful precisely because it says what the evidence does **not** support.

## Learning objectives

- Verify a freeze and evaluate frozen definitions on the test period only.
- Give each segment a verdict, and use a binomial test when a segment is too small to estimate.
- Compare segment rules with models at an **equal contact budget**.
- Run a subgroup analysis to find the source of a model's advantage.
- Write a recommendation for a non-technical decision-maker.

## Read first

| What | Where |
|---|---|
| Evaluation | [`src/sales_reinforcer/evaluation.py`](../../src/sales_reinforcer/evaluation.py): `load_frozen`, `evaluate_segments`, `verdict`, `train_rate_consistency`, `rule_scores`, `bootstrap_budget`, `subgroup_table` |
| Script | [`scripts/evaluate_test.py`](../../scripts/evaluate_test.py) |
| Results | [`reports/evaluation/`](../../reports/evaluation/), and the full report `reports/evaluation/09_evaluation.html` |
| Summary for the dashboard | [`reports/dashboard/sales_reinforcer_summary.json`](../../reports/dashboard/sales_reinforcer_summary.json) |
| Notebook | [`notebooks/09_evaluation.ipynb`](../../notebooks/09_evaluation.ipynb) |

## Core ideas

### 1. One reader of the test split

`evaluation.py` is the only module that scores the test split, and it does so only after `load_frozen()` confirms the
data manifest and RL config are unchanged since the freeze. "We didn't tune on test" becomes a property the code enforces.

### 2. Verdicts, and when "untestable" still tells you something

| Verdict | Rule (test, n rows, k positives) |
|---|---|
| untestable | n < 30 |
| confirmed | rate ≥ base and Wilson lower bound > base |
| consistent (CI includes base) | rate ≥ base, lower bound ≤ base |
| failed | rate < base |

India has n = 12, "untestable" for *estimating* a rate, but 0/12 when training said 29% has probability
**P = 0.016** under the training rate. Too small to estimate, big enough to reject the claim.

### 3. Equal budget

At a 10% contact budget (162 calls on test):

| Method | Expected first calls | 95% interval |
|---|---|---|
| Random contact | 3.1 | — |
| Frozen targeting shortlist | 3.5 | 1.8 – 6.0 |
| Logistic regression (targeting) | ≈ 10 | ≈ 5 – 16 |

### 4. Where does the model's edge come from?

The logistic regression's top 20% selects **every** prospect with unknown country: 8% of test, but 10 of its 31 first calls.
Among prospects with a known country it selects 13% and recalls 24% of their calls, only modestly better than random selection.
**The advantage is a missing-data pattern**, which depends on how records are created, not on who the prospect is.

## What the project found

| Workflow | Verdicts (20 frozen segments each) | Headline |
|---|---|---|
| targeting | 1 confirmed · 2 consistent · 2 failed · 15 untestable | **Not supported.** India failed; the other strong markets weren't contacted |
| activity | 3 confirmed · 1 consistent · 1 failed · 15 untestable | **Replicated.** `outreach_depth = 2`: 8.6× → 7.4× → **4.8×** (13 / 140) |
| subscription_activity | 9 confirmed · 2 consistent · 9 untestable | **Replicated.** First call 22×, demo 32×; all 9 test subscribers had a first call, 8 a demo |

**Recommendations** (`recommendations` in the dashboard summary):

1. Don't deploy an automated targeting rule; keep market choice a business decision.
2. Run a small randomised forward test for the untested markets (India's 0/12 already argues against it).
3. Test the second-message effect properly: log message and call timestamps, then randomise a second message to non-responders.
4. Treat call and demo capacity as the subscription bottleneck.
5. Fix data capture before the next analysis: status and first-contact date for every prospect; keep missing as missing.
6. Investigate the overall decline (≈ 9% → ≈ 1% first-call rate), which is larger than any segment effect.

**Limitations:** associations only; small test counts (31 first calls, 9 subscribers); a test period that is 80% USA, so markets
not contacted after early 2021 can't be evaluated; several data decisions are still provisional pending business answers.

## Pitfalls

- "It's untestable, so we don't know anything": use the binomial check against the training claim.
- Comparing methods at different budgets or thresholds.
- Writing the recommendation in metric jargon.

## Exercises

[`exercises/09_evaluation.ipynb`](../exercises/09_evaluation.ipynb): verify the freeze · verdicts · the India binomial check ·
all verdicts · equal-budget comparison · subgroup analysis · **write the memo**.

## Check your understanding

1. The shortlist rule gets 3.5 calls at a 10% budget; random gets 3.1. Why is the rule so close to random?
   <details><summary>Answer</summary>Its segments cover only about 2% of test prospects, since those markets were barely contacted, so 98% of the budget is filled in random order. The rule can't help on prospects it doesn't describe.</details>
2. Would you call `outreach_depth = 2` "confirmed" in a slide for leadership? How would you word it?
   <details><summary>Answer</summary>"Confirmed association": prospects who got a second message had about 5× more first calls in every period we checked. We don't yet know if the message causes it, and a simple randomised test would tell us.</details>
3. What one change to data collection would most improve the next iteration of this project?
   <details><summary>Answer</summary>Timestamp every outreach action, and randomise at least one decision (e.g. whether and when message 2 is sent). That turns associations into testable causal claims and gives any future RL or bandit approach the logged-action data it needs.</details>
