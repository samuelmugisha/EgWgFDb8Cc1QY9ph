# Sales Reinforcer

**Reinforcement learning for customer segmentation and sales-funnel analysis, built end to end on a real CRM and evaluated honestly.**

![Python 3.13](https://img.shields.io/badge/python-3.13-3776AB?logo=python&logoColor=white)
![Tests: 105 passing](https://img.shields.io/badge/tests-105%20passing-2ea44f)
![Gymnasium](https://img.shields.io/badge/RL-Gymnasium-0081A5)
![scikit-learn](https://img.shields.io/badge/ML-scikit--learn%20%C2%B7%20CatBoost-F7931E)
![Streamlit](https://img.shields.io/badge/app-Streamlit-FF4B4B?logo=streamlit&logoColor=white)

A sales team asked two questions of its CRM (about 11,000 prospects, 2020–2022): **whom should we contact**, and **which
sales activities lead to calls and subscriptions?** A methodology proposed answering them with reinforcement learning. I
built the full pipeline, from a raw spreadsheet audit to a single, frozen, held-out evaluation, and tested whether
RL actually adds value over simpler methods.

---

## At a glance

| | |
|---|---|
| **Problem** | Find prospect segments that convert better, and sales activities associated with conversion, from a messy real-world CRM export with very rare outcomes (0.4% subscribe, 4% get a first call). |
| **Approach** | Segment search framed as a Markov decision process; reward design tested on later data; tabular Q-learning, DQN and Double DQN benchmarked against exhaustive, greedy and random search and against supervised models. |
| **Rigour** | Chronological splits, train-only preprocessing, automated leakage checks, multiple seeds, bootstrap intervals, and a checksum-verified freeze before the test data is read once. |
| **Outcome** | A clear, evidence-based recommendation, including a negative result that saved the business from deploying a targeting rule that would not have worked. |
| **Deliverables** | Python package + 9-step CLI pipeline · 105 tests · executed notebooks and reports · Streamlit control room · privacy-safe public viewer · an 11-module course built on the project. |

## Key findings

| Finding | Evidence (held-out test period, May–Oct 2021) | What it means |
|---|---|---|
| **The best-looking targeting segment did not replicate.** | `country = India`: 29% first-call rate in training → **0 of 12** on test (p = 0.016 if the training rate were real). Other strong markets were no longer being contacted. | Don't automate targeting from this data; run a small forward test if the markets matter. |
| **A second outreach message is strongly associated with first calls.** | Lift of **8.6×** (train) → **7.4×** (validation) → **4.8×** (test, 13 of 140). | The most robust signal. Still an association; a randomised test would establish cause. |
| **First call and demo go with subscription.** | **22×** and **32×** subscription lift on test; all 9 test subscribers had a first call. | Call and demo capacity is the subscription bottleneck. |
| **RL did not beat simpler search.** | Exhaustive search finds the exact optimum among 449 segments in **0.02 s**; Double DQN takes ~43 s to reach the same answer. Every competent method returns the same list. | Right-size the method: RL suits large or sequential problems, not this one. |
| **The models' apparent edge was a data artefact.** | Logistic regression's top 20% took 134 of the 136 prospects with *missing* country: 8% of the test set, but 10 of its 31 calls. | A record-keeping pattern, not a prospect trait. Fix data capture before modelling further. |

## Architecture

```mermaid
flowchart LR
    X[("CRM export<br/>(xlsx, confidential)")] --> A

    subgraph DATA["Data foundation"]
        A["01 Audit<br/>snapshot + SHA-256,<br/>parse every cell"] --> E["02 EDA<br/>rates, intervals,<br/>drift, missingness"]
        A --> P["03 Preprocess<br/>labels, censoring,<br/>chronological split,<br/>train-only encoding"]
    end

    subgraph MODEL["Modelling"]
        P --> B["04 Baselines<br/>LogReg · RF · CatBoost<br/>segment-rate lookup"]
        P --> M["05 MDP<br/>Gymnasium env,<br/>masked actions"]
        M --> R["06 Reward tuning<br/>forward folds,<br/>sanity + one-SE rule"]
        R --> G["07 Agents<br/>Q-learning · DQN · Double DQN<br/>vs exhaustive · greedy · random"]
    end

    subgraph DECIDE["Decision"]
        R --> W["08 Workflows<br/>ranked, flagged segments<br/>FREEZE (checksums)"]
        G -. "same top list" .-> W
        W --> V["09 Evaluation<br/>verify freeze,<br/>score test once"]
        B --> V
    end

    V --> O1["Reports and<br/>recommendations"]
    V --> O2["Aggregate JSON<br/>for dashboards"]
    V --> O3["Streamlit app<br/>+ public viewer"]

    classDef guard fill:#fde2ef,stroke:#d6127e,color:#13242e
    class P,W,V guard
```

*The pink steps enforce the guardrails: no future data in training, and no test data before the freeze.*

### How segment search becomes an RL problem

```mermaid
flowchart LR
    S0["State<br/>selected conditions<br/>+ steps left"] -->|"add / remove a condition<br/>(invalid actions masked)"| S1["New state<br/>e.g. country = India"]
    S1 -->|stop| T["Terminal reward<br/>R = 0.7·C + 0.3·V − 0.005·K"]
    T -.->|"C: lift-scaled conversion<br/>V: coverage<br/>K: number of conditions<br/>min support: else R = −1"| S0
```

| MDP element | Implementation |
|---|---|
| Items | `feature = value` conditions from train-fitted categories (41 for targeting, 44 for activity) |
| Actions | Add, remove or stop: `Discrete(2C + 1)`, with masks for invalid moves |
| Reward | Tuned on forward-chaining folds of development data; the methodology's initial reward preferred a below-average segment and was fixed |
| Agents | Tabular Q-learning, DQN and Double DQN (a NumPy MLP with gradient checks), benchmarked against exact enumeration |

## What this project demonstrates

- **Problem framing.** Separating *who to contact* (pre-contact features only) from *what activities go with conversion* (associations), so no feature is used before it would be known.
- **Leakage-safe ML.** Chronological splits by whole days, censoring for incomplete follow-up, preprocessing fitted on train only, and leakage checks that run in the pipeline and in the tests.
- **Evaluation under extreme imbalance.** PR-AUC, lift at a contact budget with correct handling of tied scores (a subtle bug that otherwise turns time order into fake skill), Wilson and bootstrap intervals.
- **Reinforcement learning from first principles.** A Gymnasium environment with action masking, potential-based reward shaping, masked Q-learning targets, a DQN written in NumPy with finite-difference gradient checks, and an ablation showing how a discount of 0.95 silently penalises longer segments.
- **Testing the objective, not just the optimiser.** The reward itself is evaluated on later prospects before any agent is trained.
- **Scientific honesty.** Benchmarks against simple baselines, multiple seeds, a frozen hand-off, a single read of the test set, and a clear statement of what the evidence does *not* support.
- **Engineering.** A typed Python package, a CLI per step, 105 pytest tests, config-driven decisions with provenance, and checksums tying every result to its inputs.
- **Communication and delivery.** An executive summary for sales leadership, a Streamlit app for running and exploring the pipeline, a privacy-scanned public viewer, and an 11-module course that teaches the method.

## Tech stack

| Area | Tools |
|---|---|
| Language | Python 3.13 |
| Data | pandas, NumPy, openpyxl |
| Statistics | SciPy (binomial and chi-square tests), Wilson intervals, stratified bootstrap |
| Machine learning | scikit-learn (logistic regression, decision tree, random forest), CatBoost, SHAP |
| Reinforcement learning | Gymnasium; Q-learning and (Double) DQN implemented from scratch in NumPy |
| Interface | Streamlit (local control room and read-only viewer), Docker for Hugging Face Spaces |
| Quality | pytest (105 tests), executed notebooks, nbclient |

## Explore it

### Streamlit control room

Run each pipeline step from the browser, watch its log, and explore the results: the audit, the splits, the baselines, an
**interactive MDP episode**, a **reward explorer**, agent learning curves, the frozen segments and the test verdicts.

```bash
.venv/bin/pip install -r app/requirements.txt
.venv/bin/streamlit run app/streamlit_app.py
```

It serves on `localhost` only, because it reads the confidential data. Steps that rewrite frozen results ask for confirmation first.

### Public results viewer

`app/build_space.py` packages a **read-only** version for Hugging Face Spaces. It holds aggregate outputs only: segment cells
under 20 rows are suppressed, prospect tables and record IDs are stripped from the reports, and the build **fails** if a
final privacy scan finds any of them.

```bash
.venv/bin/python app/build_space.py
.venv/bin/hf auth login
.venv/bin/hf repo create sales-reinforcer --repo-type space --space_sdk docker
.venv/bin/hf upload <user>/sales-reinforcer dist/hf_space . --repo-type space
```

### Course

The [`course`](../../tree/course) branch turns the project into an 11-module course for data scientists: module guides,
exercise notebooks with automatic self-checks, solutions and a capstone rubric.

## Quick start

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m ipykernel install --user --name sales-reinforcer --display-name "Python 3 (sales-reinforcer)"
.venv/bin/pytest -q tests          # 105 tests
```

The CRM export isn't in this repository. With authorised access, place it at `./SalesCRM.xlsx` and run the steps below in
order. Step 01 snapshots it read-only into `data/raw/` with a SHA-256 manifest.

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

> The DQN is implemented in NumPy (`src/sales_reinforcer/rl/nn.py`) because PyTorch has no build for Python 3.13 on Intel
> macOS. It follows the methodology's architecture (128 → 64, replay buffer, target network, Huber loss, Adam), and its
> gradients are verified against finite differences in the tests.

## Repository layout

```
configs/        preprocessing.json (data decisions, country map) · rl.json (workflows, env, frozen rewards)
src/sales_reinforcer/
  raw.py, preprocess.py        steps 01/03: parsing rules, clean table, splits, train-only encoding
  baselines.py                 step 04: metrics and supervised models
  rl/                          steps 05–07: conditions, envs, rewards, reward tuning, agents, NumPy MLP
  workflows.py                 step 08: ranking, flags, confidence, shortlist, freeze
  evaluation.py                step 09: the only module that scores the test split
scripts/        one CLI per step
notebooks/      steps 02–09, executed
reports/        aggregate outputs only (no row-level data)
app/            Streamlit control room, read-only viewer mode, Hugging Face Space builder
tests/          105 pytest tests
data/, models/  git-ignored (confidential)
```

## Reproducibility and leakage controls

- **Fixed inputs.** The raw snapshot is checksummed, every provisional data decision is a named entry in `configs/preprocessing.json`, and seeds are fixed.
- **Time-ordered evaluation.** The first-call dataset is split by contact day, and categories are fitted on training data only.
- **Test split read in one place.** `src/sales_reinforcer/evaluation.py` reads the test split only after verifying the checksums of the Step 08 freeze; a changed freeze is refused.
- **Re-runs reproduce the outputs.** Re-running a step with the same inputs changes only report timestamps.
- **Open questions are explicit.** Provisional choices (the placeholder subscriber, the inbound definition, the 180-day window, the country mapping) wait on the business questions in `reports/audit/data_audit.md` §10.

## Data and confidentiality

The CRM export and anything row-level derived from it are excluded from Git (see `.gitignore`); `reports/` holds aggregate
outputs only. Downstream dashboards should display only the aggregate summary in
`reports/dashboard/sales_reinforcer_summary.json`; they don't run this analysis or hold the CRM data.
