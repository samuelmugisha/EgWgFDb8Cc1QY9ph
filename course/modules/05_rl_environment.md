# Module 05 — Segment search as a Markov decision process

**Time:** ~2.5 h · **Pipeline step:** 05 · **Exercises:** [`exercises/05_rl_environment.ipynb`](../exercises/05_rl_environment.ipynb) · Prev: [04](04_baselines.md) · Next: [06](06_reward_design.md)

## Why this module

To use reinforcement learning you must first say precisely what the agent observes, what it can do, when an episode ends,
and what it's paid. Writing that down, as a Gymnasium environment with masks and tests, often reveals that the problem
is smaller or simpler than it looked. That happens here.

## Learning objectives

- Define states, actions, transitions, termination and rewards for a combinatorial search problem.
- Implement **action masking** and know why invalid actions shouldn't just be penalised.
- Measure the size of the search space and what it implies for evaluation.
- Verify that potential-based reward shaping preserves returns.
- Inspect a reward landscape before training anything.

## Read first

| What | Where |
|---|---|
| Environments | [`src/sales_reinforcer/rl/envs.py`](../../src/sales_reinforcer/rl/envs.py): `_SubsetMDP`, `SegmentSearchEnv`, `FeatureSelectionEnv`, `make_segment_env` |
| Conditions | [`src/sales_reinforcer/rl/conditions.py`](../../src/sales_reinforcer/rl/conditions.py): `Condition`, `ConditionMatrix`, `enumerate_segments`, `count_segments` |
| Rewards | [`src/sales_reinforcer/rl/rewards.py`](../../src/sales_reinforcer/rl/rewards.py) |
| Specification | [`reports/rl/mdp_specification.md`](../../reports/rl/mdp_specification.md) |
| Tests | [`tests/test_rl_env.py`](../../tests/test_rl_env.py) |

## Core ideas

### 1. The MDP

| Element | Segment search |
|---|---|
| Item | A condition `feature = value`, built from **train-fitted** categories (41 for targeting) |
| State | Multi-hot vector of selected conditions + fraction of steps remaining, a `Box[0,1]^(C+1)` |
| Actions | `0..C−1` add *c* · `C..2C−1` remove *c* · `2C` stop, i.e. `Discrete(2C+1)` = 83 |
| Valid | add: feature not yet used and K < 3 · remove: condition present · stop: K ≥ 1 |
| Transition | Deterministic |
| End | stop → *terminated*; 6 steps → *truncated* |
| Reward | **terminal**: R(segment) at the end, 0 before; or **incremental**: Φ(s′) − Φ(s) with Φ = R |

A second environment, `FeatureSelectionEnv`, uses the same mechanics to pick a subset of six features, scored by
cross-validated PR-AUC minus a size penalty.

### 2. Masks, not penalties

The environment exposes `action_masks()` (the sb3-contrib MaskablePPO convention) and `info["action_mask"]`. Stepping an
invalid action raises by default. Penalising invalid actions instead would make the agent spend its budget learning the rules,
and would distort value estimates. Module 07 shows masks must also apply in the learning **target**.

### 3. Size the space before choosing an algorithm

With 41 conditions over two features and at most three conditions, there are only **449** segments for targeting (1,799 for
activity, 63 feature subsets). Exhaustive search is instant, which gives the **exact optimum** as ground truth for every agent.
The methodology reserved DQN for large spaces; this space isn't large.

### 4. Reward shaping that can't change the answer

Incremental mode pays Φ(s′) − Φ(s) per step, which telescopes: the episode return equals R(final). That's
potential-based shaping, which leaves the optimal policy unchanged. You'll verify it numerically.

### 5. Look at the landscape first

Under the methodology's initial reward (w_C 0.7, w_V 0.3, w_K 0.005, raw conversion, min support 50), the highest-reward
targeting segment is **`country = USA`**, which converts *below* the base rate (lift ≈ 0.66). Raw C for a ~4% base rate is
tiny, so coverage dominates and the agent is paid for picking the biggest group. A perfect optimiser of this reward would
return a useless answer. That observation drives Module 06.

## Pitfalls

- Building conditions from all rows, so values that only exist later become actions (a leak through the action space).
- Forgetting the step counter in the state, which makes truncation non-Markov.
- Treating "the agent found the max-reward segment" as success without checking whether the reward measures what you want.

## Exercises

[`exercises/05_rl_environment.ipynb`](../exercises/05_rl_environment.ipynb): count the segments · drive an episode by hand
with masks · simulate a random policy · prove the shaping telescopes · find the flaw in the initial reward.

## Check your understanding

1. Why does the observation include "fraction of steps remaining"?
   <details><summary>Answer</summary>Without it the same selection could be at step 1 or step 6, with different futures (truncation). Including it keeps the state Markov. The tabular agent uses (selection, steps) as its key for the same reason.</details>
2. Why is the minimum segment support enforced as *infeasible* (R = −1) rather than as a soft penalty?
   <details><summary>Answer</summary>A segment of 5 prospects with 3 calls would otherwise have huge conversion and win. Support is a hard requirement for a usable, statistically meaningful segment, so the reward makes it a constraint, and the agent has to learn to respect it (≈ 84% of random episodes end infeasible).</details>
3. In what way is this "RL" different from the textbook setting where actions affect an external world?
   <details><summary>Answer</summary>The environment is a deterministic model the agent builds a <em>description</em> in; no prospect experiences the actions. It's combinatorial optimisation dressed as an MDP. Exploration costs nothing but compute, and exhaustive search is a legitimate competitor.</details>
