# Applied RL for Sales Analytics — a course built on *Sales Reinforcer*

> **Internal and confidential.** This course runs on the company's real CRM export. Don't share notebooks with
> outputs, the processed data or screenshots of prospect rows outside the team. See [Data rules](#data-rules).

This course teaches how to take a business question (*"whom should sales contact, and what should they do?"*) through a
full, honest machine-learning pipeline: audit, EDA, leakage-safe splits, baselines, an RL formulation, reward design,
agent training, a frozen hand-off and a single held-out evaluation. The vehicle is this repository's real project.

The project has an unusual and valuable ending: **the sophisticated method didn't win, and the most attractive finding
didn't replicate.** Learning to reach that conclusion rigorously, and to say it clearly, is the point.

## Who it's for

Data scientists and ML engineers who are comfortable with Python, pandas, NumPy and scikit-learn and know basic
supervised learning. No prior reinforcement learning is assumed; Modules 05 and 07 introduce MDPs and Q-learning from
the ground up.

## What you'll be able to do

1. Audit a raw business export and turn every data-quality problem into a documented, testable decision.
2. Build chronological, leakage-safe datasets, and prove they are leakage-safe with automated checks.
3. Evaluate rare-outcome models with metrics that respect imbalance and a business budget (PR-AUC, lift at K, tie-aware).
4. Formulate a combinatorial search problem as a Gymnasium MDP with action masking.
5. Design a reward, and **test the reward itself** on later data before training anything.
6. Implement masked tabular Q-learning, understand DQN, and benchmark RL against exhaustive, greedy and random search.
7. Freeze decisions before testing, evaluate once, separate association from causation, and write a recommendation a
   non-technical leader can act on.

## Syllabus

| # | Module | Pipeline step | Time | Exercises |
|---|---|---|---|---|
| 00 | [Orientation: the problem, the repo, the method](modules/00_orientation.md) | — | 1 h | — |
| 01 | [Auditing a raw CRM export](modules/01_audit.md) | 01 | 2 h | [01_audit](exercises/01_audit.ipynb) |
| 02 | [EDA with uncertainty](modules/02_eda.md) | 02 | 2 h | [02_eda](exercises/02_eda.ipynb) |
| 03 | [Leakage-safe preprocessing and splits](modules/03_preprocessing.md) | 03 | 2.5 h | [03_preprocessing](exercises/03_preprocessing.ipynb) |
| 04 | [Supervised baselines before any RL](modules/04_baselines.md) | 04 | 2.5 h | [04_baselines](exercises/04_baselines.ipynb) |
| 05 | [Segment search as an MDP](modules/05_rl_environment.md) | 05 | 2.5 h | [05_rl_environment](exercises/05_rl_environment.ipynb) |
| 06 | [Designing and testing a reward](modules/06_reward_design.md) | 06 | 3 h | [06_reward_design](exercises/06_reward_design.ipynb) |
| 07 | [Training agents, and asking whether RL helps](modules/07_agents.md) | 07 | 3 h | [07_agents](exercises/07_agents.ipynb) |
| 08 | [From a ranked list to a defensible shortlist](modules/08_workflows.md) | 08 | 2 h | [08_workflows](exercises/08_workflows.ipynb) |
| 09 | [Held-out evaluation and an honest recommendation](modules/09_evaluation.md) | 09 | 2.5 h | [09_evaluation](exercises/09_evaluation.ipynb) |
| 10 | [Capstone](modules/10_capstone.md) | — | 6–10 h | your own |

About 25 hours plus the capstone. A cohort can run it as two modules a week over five weeks, with the capstone in week six.

## Setup

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m ipykernel install --user --name sales-reinforcer --display-name "Python 3 (sales-reinforcer)"
```

Get the authorised export from the data owner and place it at `./SalesCRM.xlsx`, then build the data the exercises use:

```bash
.venv/bin/python scripts/audit_crm.py         # snapshots the export into data/raw/ (read-only, checksummed)
.venv/bin/python scripts/preprocess_crm.py    # writes data/processed/
.venv/bin/pytest -q tests                      # 105 tests should pass
```

The frozen artefacts that Modules 06–09 read (`configs/rl.json`, `reports/segments/frozen_segments.json`, …) are
already in the repository. **Don't re-run Steps 06–08** unless a module tells you to: it would change the freeze, and
Step 09 would refuse to evaluate until it's rebuilt.

## How to work through a module

1. Read the module guide in [`modules/`](modules/). Each lists the code to read first.
2. **Copy** the exercise notebook into your own working folder, which is git-ignored:
   ```bash
   mkdir -p course/work && cp course/exercises/03_preprocessing.ipynb course/work/
   ```
3. Open it with the *Python 3 (sales-reinforcer)* kernel. Fill in each `raise NotImplementedError("your code here")`
   or `...`, then run the check cell below it: ✅ means it matches the project's implementation; otherwise you get a hint.
4. Answer the questions in the markdown cells *before* opening the solution.
5. Compare with [`exercises/solutions/`](exercises/solutions/) and with the project's own notebook in [`notebooks/`](../notebooks/).

The checks in [`exercises/checks.py`](exercises/checks.py) compute the expected answer live from `src/sales_reinforcer/`,
so they stay correct if the data snapshot or a provisional decision changes.

## Data rules

- The raw export and anything row-level stay in `data/` and `models/`, which are git-ignored. Your working notebooks live in
  `course/work/`, which is git-ignored too.
- **Never commit a notebook with outputs.** The notebooks in `course/exercises/` are committed without outputs; keep it that way.
- Aggregates (counts per segment, rates, metrics) are fine to discuss inside the team. Individual prospect rows, IDs and
  free-text values are not.
- If you build something for the capstone that leaves this repository, it may only use aggregate results, like
  `reports/dashboard/sales_reinforcer_summary.json`.

## For instructors

- Exercise notebooks are generated from single-source files in [`exercises/src/`](exercises/src/), where solutions are marked
  `# BEGIN SOLUTION … # END SOLUTION`. Edit the source, then rebuild and verify every solution against the data:
  ```bash
  .venv/bin/python course/tools/build_exercises.py --execute
  ```
  Executed copies are never written into the repository; pass `--save-dir` with a path outside it to inspect outputs.
- Each module guide ends with a short quiz with answers in collapsible blocks; they make good discussion openers.
- Module 10 has a capstone rubric.
- A companion overview page is in [`site/index.html`](site/index.html). Open it locally in a browser.
