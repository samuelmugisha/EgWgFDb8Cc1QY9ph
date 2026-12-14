# Sales Reinforcer

**Confidential.** Reinforcement learning for customer segmentation and sales-funnel analysis on the company CRM, following the *Sales Reinforcer* implementation methodology (steps 01–09). The CRM data and anything row-level derived from it are kept out of Git (see `.gitignore`).

## Results in one paragraph

On the held-out test period (24 May – 30 Oct 2021; 1,615 outreach prospects, 31 first calls), **no pre-contact targeting segment replicated**. The top segment, `country = India` (29% first-call rate in training), had 0 of 12 on test, and the other top markets were not contacted after early 2021. The RL-found shortlist performed at chance. **Sales-activity findings replicated:** a second outreach message was associated with a 4.8× first-call lift on test (8.6× train, 7.4× validation), and first call and demo with 22× and 32× subscription lift. **RL did not beat simpler search.** The spaces are small, exhaustive and greedy search find the exact optimum in under 0.1 s, and every competent agent returns the same segments. Full report and recommendations: `reports/evaluation/09_evaluation.html`.

## Setup

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m ipykernel install --user --name sales-reinforcer --display-name "Python 3 (sales-reinforcer)"
```

Place the authorised export at `./SalesCRM.xlsx`. Step 01 snapshots it read-only into `data/raw/` with a SHA-256 manifest.

> The DQN is implemented in NumPy (`src/sales_reinforcer/rl/nn.py`) because PyTorch has no build for Python 3.13 on Intel macOS. It has the same architecture and settings as the methodology, and its gradients are verified in the tests.

## Interface

A local Streamlit app runs the pipeline from the browser. Run each step with a button and watch its log, then browse the results. They include the audit, the splits, the baselines, a step-through of an MDP episode, a reward explorer, agent learning curves, the frozen segments and the test verdicts.

```bash
.venv/bin/pip install -r app/requirements.txt
.venv/bin/streamlit run app/streamlit_app.py
```

It runs on this machine only and reads the confidential data directly. Steps that rewrite frozen artefacts (06–08) ask for confirmation first. Run history is kept in `app/.runs/` (git-ignored).

**Public results viewer.** `app/build_space.py` builds a read-only Hugging Face Space in `dist/hf_space/` (git-ignored). It runs the app with `SR_VIEWER=1`: aggregate outputs only, no Run buttons, and precomputed segment counts with cells under 20 rows suppressed. Prospect tables, record IDs and raw free-text values are removed from the reports, and the build fails if a final privacy scan finds any. Then upload it:

```bash
.venv/bin/python app/build_space.py
.venv/bin/hf auth login
.venv/bin/hf repo create sales-reinforcer --repo-type space --space_sdk docker
.venv/bin/hf upload <user>/sales-reinforcer dist/hf_space . --repo-type space
```

## Pipeline

| Step | Command | Notebook / report |
|---|---|---|
| 01 Audit | `.venv/bin/python scripts/audit_crm.py` | `reports/audit/data_audit.md`, `data_dictionary.csv` |
| 02 EDA | — | `notebooks/02_eda.ipynb` · `reports/eda/02_eda.html` |
| 03 Preprocessing and splits | `.venv/bin/python scripts/preprocess_crm.py` | `notebooks/03_preprocessing.ipynb` |
| 04 Supervised baselines | — | `notebooks/04_baselines.ipynb` · `reports/baselines/` |
| 05 MDP and Gymnasium environments | `.venv/bin/python scripts/write_mdp_spec.py` | `notebooks/05_rl_environment.ipynb` · `reports/rl/mdp_specification.md` |
| 06 Reward tuning (freezes `configs/rl.json`) | `.venv/bin/python scripts/tune_reward.py` | `notebooks/06_reward_design.ipynb` |
| 07 Agents (Q-learning, DQN, Double DQN vs random / greedy / exhaustive) | `.venv/bin/python scripts/train_agents.py` (~15 min) | `notebooks/07_agents.ipynb` · `reports/rl/experiments/` |
| 08 Targeting and activity workflows (freezes segments) | `.venv/bin/python scripts/run_workflows.py` | `notebooks/08_workflows.ipynb` · `reports/segments/` |
| 09 Held-out evaluation and recommendations | `.venv/bin/python scripts/evaluate_test.py` | `notebooks/09_evaluation.ipynb` · `reports/evaluation/` |

Tests (preprocessing, leakage, baselines, RL environments, rewards, agents, workflows, evaluation):

```bash
.venv/bin/pytest -q tests
```

## Layout

```
configs/        preprocessing.json (data decisions, country map) · rl.json (workflows, env, frozen rewards)
src/sales_reinforcer/
  raw.py, preprocess.py        steps 01/03: parsing rules, clean table, splits, train-only encoding
  baselines.py                 step 04
  rl/                          steps 05–07: conditions, envs, rewards, reward_tuning, agents, nn, spec
  workflows.py                 step 08
  evaluation.py                step 09 (the only module that scores the test split)
scripts/        one CLI per step
notebooks/      02–09, executed, kernel "Python 3 (sales-reinforcer)"
reports/        aggregate outputs only (no row-level data)
tests/          pytest suite
data/, models/  git-ignored (confidential)
```

## Reproducibility and leakage controls

- **Fixed inputs.** The raw snapshot is checksummed. Every provisional data decision is a named entry in `configs/preprocessing.json`, and the seeds are fixed.
- **Time-ordered evaluation.** The first-call dataset is split by contact day, and categories are fitted on training data only.
- **Test split read in one place.** `src/sales_reinforcer/evaluation.py` reads the test split only after verifying the checksums of the Step 08 freeze. A changed freeze is refused.
- **Pending decisions.** Several choices remain provisional until the business answers the questions in `reports/audit/data_audit.md` §10: the placeholder subscriber, the inbound definition, the 180-day window and the country mapping.

## Relationship to the dashboard

The marketing dashboard should only display the **aggregate results** of this pipeline. It does not run this analysis and does not hold the CRM data.
