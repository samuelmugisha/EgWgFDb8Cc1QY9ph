# Sales Reinforcer — Step 05: MDP specification

Generated 2026-11-30T13:40:34+00:00 by `scripts/write_mdp_spec.py` from the live environments in `src/sales_reinforcer/rl/envs.py` (config `configs/rl.json`). All counts below are computed, not hand-written.

## 1. Segment-search MDP (`SegmentSearchEnv`)

Finds a conjunction of `feature = value` conditions (a customer segment). One condition per feature.

| Element | Definition |
|---|---|
| Conditions *C* | Every `feature = value` from the Step 03 **train-fitted** categories (incl. `Other`, `Unknown`) for the workflow's features |
| State *s* | Set of selected conditions (≤ one per feature, ≤ `max_conditions`), plus steps remaining |
| Observation | `Box[0,1]^(C+1)`: multi-hot over conditions + fraction of steps remaining |
| Initial state | ∅ (empty segment), step 0 |
| Actions *A* | `Discrete(2C+1)`: `0..C−1` add *c* · `C..2C−1` remove *c* · `2C` stop |
| Valid actions | add *c*: its feature unused and \|s\| < max_conditions · remove *c*: *c* ∈ s · stop: \|s\| ≥ min_conditions_to_stop |
| Invalid actions | Masked (`env.action_masks()`, `info['action_mask']`); stepping one raises (`invalid_action='raise'`) or returns the infeasible reward with state unchanged (`'penalize'`) |
| Transition *P* | Deterministic: add/remove updates the set; stop leaves it unchanged |
| Termination | `stop` → terminated · step limit → truncated (final segment is still scored) |
| Reward *R* | `terminal`: R(segment) on the final step, 0 otherwise · `incremental`: Φ(s′) − Φ(s), Φ(∅)=0, Φ(s)=R(s) (telescopes to R(final)) |
| R(segment) | w_C·C + w_V·V − w_K·K if K ≥ 1 and size ≥ min_support, else infeasible_reward |
| Discount γ | Agent parameter (methodology: 0.95); episodes are ≤ max_steps long |
| Data | Train split of `outreach_first_call` only; validation/test are never seen by the environment |

### Instances

| | targeting | activity |
|---|---|---|
| Features | country (17), education (24) | country (17), education (24), outreach_depth (3) |
| Conditions C | 41 | 44 |
| Actions 2C+1 | 83 | 89 |
| Observation dim C+1 | 42 | 45 |
| max_conditions / max_steps | 3 / 6 | 3 / 6 |
| Segments with K = 1, 2, 3 | 41 / 408 / 0 | 44 / 531 / 1224 |
| Total non-empty segments | 449 | 1,799 |
| Feasible (size ≥ min_support) | 74 | 121 |
| Train rows / positives | 4,880 / 209 | 4,880 / 209 |
| Reward C scale / prior | lift / 0 | lift / 0 |
| Reward w_C / w_V / w_K | 0.7 / 0.3 / 0.005 | 0.7 / 0.3 / 0.005 |
| min_support | 30 | 50 |

Rewards are per workflow, frozen in Step 06 (`scripts/tune_reward.py`, `reports/rl/reward_tuning.json`); the methodology's initial values are kept in `configs/rl.json` → `reward_initial`.

### Illustrative transitions (targeting)

| State | Action | Next state |
|---|---|---|
| ∅ | add country = USA | {country = USA} |
| {country = USA} | add education = B27 | {country = USA, education = B27} |
| {country = USA, education = B27} | remove country = USA | {education = B27} |
| {education = B27} | stop | {education = B27} — terminal |

## 2. Feature-selection MDP (`FeatureSelectionEnv`)

| Element | Definition |
|---|---|
| Items | n = 6 eligible features: country, education, outreach_depth, first_call, demo, is_inbound (dataset `all_subscribed`, train split) |
| State | Binary vector over the n features (2^n = 64 subsets) + steps remaining |
| Actions | `Discrete(2n+1)` = 13: add / remove feature *i*, stop (needs ≥ 1 feature) |
| Termination | stop, or 8 steps |
| Reward | Terminal: mean PR-AUC of class-weighted logistic regression under repeated stratified CV on train − 0.002·\|subset\|; cached per subset |

With only six eligible features the subset space is tiny (exhaustive search is trivial); the environment exists for completeness and to compare agents on a second reward shape. The scaling case the methodology reserves DQN for (hundreds of features) does not arise in this dataset.
