# Module 10 — Capstone

**Time:** 6–10 h · Prev: [09](09_evaluation.md)

Pick **one** project. Each extends the pipeline in a direction the main project couldn't take, and each has an honest
"it might not work" outcome. A well-argued negative result scores as well as a positive one.

## Ground rules

- Work on a branch, and keep code in `src/` or `scripts/` with tests in `tests/`. No logic only in notebooks.
- **Never read the test split** except through a freeze-and-evaluate step you build, like Module 09's. If your project needs a
  new freeze, write it to a new file. Don't overwrite `reports/segments/frozen_segments.json`.
- Any provisional decision you change goes into `configs/` with a rationale and status.
- Commit no notebook outputs and no row-level data. Your write-up uses aggregates only.

## Project options

### A. Power analysis and design for the second-message experiment

Module 08 found `outreach_depth = 2` associated with ~5–8× more first calls, but the CRM can't distinguish cause from
reverse causation. Design the randomised test that would.

- Define eligibility (who didn't respond to message 1), randomisation unit, treatment, outcome window and primary metric.
- Using the observed rates in the different periods as plausible effect sizes, compute the sample size for 80% power at α = 0.05,
  and how many weeks of current outreach volume that needs.
- Simulate the analysis on synthetic outcomes drawn from those rates (no real rows needed) and show the false-positive rate is ≈ 5%.
- **Deliverable:** a two-page design doc plus `scripts/power_second_message.py` with tests.

### B. Forward-test plan for the untested markets

India, South Africa, UAE and Saudi Arabia looked strong in training but were never contacted again.

- For each, compute the posterior for its first-call rate (Beta prior centred on the outreach base rate; justify its strength),
  including the test-period evidence where any exists (India 0/12).
- Propose a sequential test (e.g. Thompson sampling or a group-sequential design) for a fixed contact budget, and simulate it
  under "the training rate was real" vs "it was noise".
- **Deliverable:** a recommendation of which markets deserve budget, with the simulation and its assumptions.

### C. Does the conclusion survive the provisional decisions?

Several decisions are provisional: the 180-day window, the inbound definition, the placeholder subscriber, the country mapping.

- Build a sensitivity harness that re-runs Steps 03–08 under alternative values (e.g. 90/180/270-day windows) into separate
  output folders, without touching the committed freeze.
- Report which Step 08 conclusions (shortlist membership, confidence of `outreach_depth = 2`) change.
- **Deliverable:** a table of conclusions × decisions, and a paragraph on which business answer matters most.

### D. When would RL win? A synthetic benchmark

Module 07 concluded that RL doesn't help *here* because the space is small. Find out where the crossover is.

- Generate synthetic segment-search problems with more features, more values and longer conjunctions (synthetic data only).
- Compare exhaustive (while feasible), greedy, beam search, random, tabular Q-learning and DQN on evaluations-to-optimum and final quality.
- **Deliverable:** a chart of "evaluations needed vs space size" per method, and a recommendation for the methodology document.

### E. Your own proposal

Agree it with the instructor first. It must touch at least two pipeline steps and keep the freeze discipline.

## Rubric (100 points)

| Criterion | Points | What "excellent" looks like |
|---|---|---|
| Problem framing | 15 | A clear question, a decision it informs, and what result would change that decision |
| Leakage and evaluation discipline | 25 | Train-only fitting, chronological logic where relevant, no test peeking, freeze or equivalent |
| Correctness and tests | 20 | Code in the package with tests; results reproducible from a single command |
| Uncertainty | 15 | Intervals, multiple seeds or simulations; no single-number claims |
| Communication | 15 | A memo a non-technical reader can act on, plus a technical appendix |
| Honesty about limits | 10 | States what the analysis can't show, and what data would fix it |

## Presenting

15 minutes: 5 on the question and design, 5 on results with uncertainty, 5 on the recommendation and its limits. Bring one
chart and one table. No more.
