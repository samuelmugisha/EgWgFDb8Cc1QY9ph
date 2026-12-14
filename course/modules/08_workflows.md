# Module 08 — From a ranked list to a defensible shortlist

**Time:** ~2 h · **Pipeline step:** 08 · **Exercises:** [`exercises/08_workflows.ipynb`](../exercises/08_workflows.ipynb) · Prev: [07](07_agents.md) · Next: [09](09_evaluation.md)

## Why this module

An optimiser hands you a ranked list. Turning it into something a sales team can act on means attaching uncertainty,
checking stability on data the ranking didn't see, removing near-duplicates, grading confidence and stating what each
finding is (a target, a hypothesis, or an association), and then **freezing** it before the test split is opened.

## Learning objectives

- Run the two workflows: **targeting** (who to contact) and **activity** (what goes with conversion).
- Separate "is the training signal real?" from "did it hold on validation?".
- Detect near-duplicate segments by membership overlap.
- Apply an explicit shortlist rule that keeps untested hypotheses visible.
- Freeze definitions with checksums of their inputs.

## Read first

| What | Where |
|---|---|
| Workflows | [`src/sales_reinforcer/workflows.py`](../../src/sales_reinforcer/workflows.py): `load_workflow`, `rank_segments`, `shortlist`, `freeze`, `wilson` |
| Script | [`scripts/run_workflows.py`](../../scripts/run_workflows.py) |
| Frozen output | [`reports/segments/frozen_segments.json`](../../reports/segments/frozen_segments.json) and `*_ranked.csv` |
| Notebook | [`notebooks/08_workflows.ipynb`](../../notebooks/08_workflows.ipynb) |

## Core ideas

### 1. Three workflows, three kinds of claim

| Workflow | Question | Inputs | Outcome | What a result can mean |
|---|---|---|---|---|
| targeting | Who to contact | country, education | First call ≤ 180 d | A rule, *if* it replicates |
| activity | What goes with first calls | + outreach depth | First call ≤ 180 d | An association to investigate |
| subscription_activity | What goes with subscribing | first call, demo, depth, inbound | Subscribed | An association; steps on the path |

Segments are ranked **exactly** (exhaustive enumeration under the frozen reward). Module 07 showed every agent reaches the same list.

### 2. Flags and confidence

Each ranked segment gets train and validation counts, Wilson intervals, lift, and flags: *below base rate*, *small
segment (< 50 train rows)*, *train CI includes base rate*, *untestable on validation (< 30 rows)*, *defined by missing or
pooled values*, *near-duplicate of #k* (Jaccard ≥ 0.8 with a higher-ranked segment). Then:

| Confidence | Significant on train | Validation |
|---|---|---|
| high | yes | replicated, and validation CI above base |
| medium | yes | replicated |
| untested | yes | < 30 rows |
| low | otherwise | |

### 3. The shortlist keeps hypotheses visible

Shortlist = significant on train, not a near-duplicate, validation **not failed**, top 5. Untested segments stay on it,
labelled as such: they're exactly what a forward test should check.

### 4. Freeze

`freeze()` writes the definitions, statistics, thresholds and reward, plus SHA-256 prefixes of the processed-data manifest
and `configs/rl.json`, and states that the test split wasn't read. Module 09 refuses to evaluate if either checksum has changed.

## What the project found

- **Targeting: hypotheses only.** The top segments (India, UAE, South Africa / B12, B15, Saudi Arabia) are significant in
  training but have 0–8 validation rows: outreach to those markets had largely stopped. Checkable segments (education = Unknown,
  Germany, USA) did worse than the base rate on validation.
- **Activity: `outreach_depth = 2` is robust.** 36.6% first-call rate in training (8.6× lift), **7.4× on validation**, high
  confidence. `USA AND depth = 2` replicates too.
- **Subscription: first call and demo** ~25× and ~24× lift on train, 31× and 25× on validation. These are steps on the path,
  not independent levers: every subscriber had a first call.

## Pitfalls

- Presenting a ranked list without counts and intervals: rank 1 with 41 rows looks as solid as rank 5 with 3,000.
- Dropping "untested" segments, or worse, presenting them as recommendations.
- Recommending an activity as a lever because it has high lift.

## Exercises

[`exercises/08_workflows.ipynb`](../exercises/08_workflows.ipynb): near-duplicates by Jaccard · implement confidence grading ·
the shortlist rule · the activity workflow · why freeze.

## Check your understanding

1. Why measure near-duplication on *membership* rather than on segment labels?
   <details><summary>Answer</summary>Different labels can describe the same people (South Africa ≈ B12, 93 rows each and 89 in common). Two such entries look like independent confirmations but are one finding counted twice.</details>
2. A segment is significant on train and has 300 validation rows with a rate just under the validation base rate. What's its confidence, and is that fair?
   <details><summary>Answer</summary>"low" (validation failed). Fair as a screening rule: a real effect several times the base rate should show up above base with 300 rows. Module 09 also checks it on test.</details>
3. The freeze records checksums of inputs but not of the code. What could still change between freeze and evaluation, and how would you guard against it?
   <details><summary>Answer</summary>Code in <code>evaluation.py</code> or <code>preprocess.py</code> could change behaviour. Record the git commit in the freeze (the dashboard summary does), evaluate from that commit, and keep tests that pin evaluation behaviour.</details>
