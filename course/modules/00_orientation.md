# Module 00 — Orientation: the problem, the repo, the method

**Time:** ~1 h · **No exercises** · Next: [Module 01](01_audit.md)

## The business question

A sales team runs outbound campaigns: a prospect gets a first message, possibly a second and third, and the hoped-for
outcomes are a **first call** and, eventually, a **subscription**. The CRM export records countries, education codes,
outreach status and the dates of funnel events for about 11,000 prospects between March 2020 and April 2022.

Two questions were asked:

1. **Targeting:** *whom should we contact?* Which prospect groups, defined only by what we know *before* contacting
   them, convert better?
2. **Activity:** *what should we do?* Which recorded sales activities go with first calls and subscriptions?

A methodology document proposed answering them with **reinforcement learning**: an agent that searches over segment
definitions and is rewarded for finding high-converting, large, simple segments.

## Why this is a good case to learn from

Most tutorials end with a model that works. This project ends with three findings that are more useful in practice:

- **The most attractive targeting result didn't replicate.** `country = India` converted at 29% in training and 0 of 12
  on later prospects.
- **The activity findings did replicate.** A second outreach message goes with ~5× more first calls on held-out data,
  and first call and demo with 20–30× more subscriptions. They are still associations, not proven causes.
- **RL didn't beat simple search.** The search spaces have 449–1,799 candidates; exhaustive search finds the exact optimum in
  under 0.1 s, and every competent method returns the same list.

You'll reproduce each of these yourself and, more importantly, learn the engineering that makes them *trustworthy*:
fixed inputs, train-only fitting, chronological evaluation, a reward that is itself tested, a freeze before testing, and
a single read of the test split.

## The pipeline

```
SalesCRM.xlsx
   │  01 audit ─────────────── what's in the file, exactly as delivered      reports/audit/
   │  02 EDA ───────────────── rates, uncertainty, drift, missingness        notebooks/02_eda.ipynb
   ▼
data/processed/  ◄── 03 preprocessing: clean table, labels, chronological split, train-only pooling
   │  04 baselines ─────────── what plain supervised models achieve           reports/baselines/
   │  05 environments ──────── segment search as a Gymnasium MDP              reports/rl/mdp_specification.md
   │  06 reward tuning ──────── test the reward on later data; freeze it       configs/rl.json
   │  07 agents ────────────── Q-learning, DQN vs exhaustive/greedy/random     reports/rl/experiments/
   │  08 workflows ─────────── ranked lists, confidence, FREEZE                reports/segments/frozen_segments.json
   ▼
   09 evaluation ──────────── the only read of the test split                 reports/evaluation/
```

## Tour of the repository

| Path | What's there | You'll use it in |
|---|---|---|
| [`configs/preprocessing.json`](../../configs/preprocessing.json) | Every data decision, each marked *provisional* or *default*, with its rationale | 01, 03 |
| [`configs/rl.json`](../../configs/rl.json) | Workflows, environment settings and the frozen rewards | 05–08 |
| [`src/sales_reinforcer/raw.py`](../../src/sales_reinforcer/raw.py) | Loading the export; shared parsing rules for dates and countries | 01 |
| [`src/sales_reinforcer/preprocess.py`](../../src/sales_reinforcer/preprocess.py) | Clean table, datasets, splits, pooling, leakage checks | 02, 03 |
| [`src/sales_reinforcer/baselines.py`](../../src/sales_reinforcer/baselines.py) | Metrics and supervised baselines | 04 |
| [`src/sales_reinforcer/rl/`](../../src/sales_reinforcer/rl/) | Conditions, environments, rewards, reward tuning, agents, NumPy MLP | 05–07 |
| [`src/sales_reinforcer/workflows.py`](../../src/sales_reinforcer/workflows.py) | Ranking, flags, confidence, shortlist, freeze | 08 |
| [`src/sales_reinforcer/evaluation.py`](../../src/sales_reinforcer/evaluation.py) | The only test-split reader | 09 |
| [`scripts/`](../../scripts/) | One command per step | all |
| [`notebooks/`](../../notebooks/) | The project's own executed analysis, steps 02–09 | all, as the "answer key" |
| [`tests/`](../../tests/) | 105 tests: parsing, leakage, metrics, environments, rewards, agents, workflows, evaluation | all |

## Habits this course will train

1. **Read the data as delivered before cleaning it.** Every surprising value becomes a named decision in a config file.
2. **Decision time.** A feature may be used for a decision only if it's known when the decision is made.
3. **Fit on train, apply elsewhere.** This includes "harmless" steps like pooling rare categories.
4. **Evaluate the way you'll deploy.** Here that means on *later* prospects.
5. **Benchmarks before novelty.** Every RL result is compared with exhaustive, greedy and random search, and with supervised models.
6. **Test the objective, not just the optimiser.** A perfect optimiser of a bad reward gives a confident wrong answer.
7. **Freeze, then test once.** Make "we didn't peek" a checked property, not a promise.
8. **Association ≠ cause.** Say which you have, and propose the experiment that would tell them apart.

## Before Module 01

- Complete the [setup](../README.md#setup) and run the test suite.
- Skim the [README](../../README.md) and [`reports/audit/data_audit.md`](../../reports/audit/data_audit.md) §1–2.
- Open [`notebooks/02_eda.ipynb`](../../notebooks/02_eda.ipynb) and scroll through it, just to see the style of analysis.
