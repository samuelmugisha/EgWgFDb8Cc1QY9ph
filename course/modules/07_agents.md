# Module 07 — Training agents, and asking whether RL helps

**Time:** ~3 h · **Pipeline step:** 07 · **Exercises:** [`exercises/07_agents.ipynb`](../exercises/07_agents.ipynb) · Prev: [06](06_reward_design.md) · Next: [08](08_workflows.md)

## Why this module

This is where the RL happens, and where the project asks the question many RL write-ups avoid: **does it beat simpler
search on the same problem and budget?** You'll implement tabular Q-learning, see how DQN is assembled, and benchmark both
against exhaustive, greedy and random search.

## Learning objectives

- Implement ε-greedy, masked tabular Q-learning with a linear ε schedule.
- Explain the components of DQN: replay buffer, target network, Huber loss, Double DQN.
- Benchmark fairly: fresh environments per agent, several seeds, ground-truth optimum, evaluation counts, runtime.
- Diagnose the effect of the discount factor on terminal-reward episodic tasks.
- Decide when RL is, and isn't, the right tool.

## Read first

| What | Where |
|---|---|
| Agents | [`src/sales_reinforcer/rl/agents.py`](../../src/sales_reinforcer/rl/agents.py): `random_search`, `greedy_search`, `exhaustive`, `q_learning`, `dqn`, `mark_optimum` |
| NumPy MLP and Adam | [`src/sales_reinforcer/rl/nn.py`](../../src/sales_reinforcer/rl/nn.py) (gradient-checked in the tests) |
| Training script | [`scripts/train_agents.py`](../../scripts/train_agents.py) (~15 min for the full run) |
| Results | [`reports/rl/experiments/summary.csv`](../../reports/rl/experiments/summary.csv), `runs.jsonl` |
| Notebook | [`notebooks/07_agents.ipynb`](../../notebooks/07_agents.ipynb) |

## Core ideas

### 1. The line-up

| Agent | What it does | Role |
|---|---|---|
| `exhaustive` | Scores every feasible subset | **Exact optimum** (ground truth) |
| `greedy` | Forward stepwise: add the best-improving condition until no gain | Cheap classical heuristic |
| `random` | Uniform valid actions, same episode budget as RL | The floor RL must clear |
| `q_learning` | Tabular, state = (selection, steps), masked | RL baseline |
| `dqn` / `double_dqn` | MLP 128→64, replay 50k, target net every 250 steps, Huber, Adam | Methodology's proposal |

### 2. Masking in two places

Masks restrict **acting** (ε-greedy picks among valid actions) and **bootstrapping** (the target maxes over valid next
actions only). Without the second, un-updated Q-values of impossible actions (initialised to 0) can exceed every real value,
since feasible rewards are < 1 and infeasible ones are −1, and inflate estimates.

### 3. γ is not neutral

All reward is terminal and episodes are ≤ 6 steps. A K-condition segment's value from the start is γ^K · R. With γ = 0.95,
**20 pairs among the top 30 segments swap order**, always demoting the longer segment: an undeclared complexity penalty
stacked on w_K. The project uses **γ = 1.0** and keeps 0.95 only as an ablation.

### 4. What "found it" means

`mark_optimum` records three things per run: was the optimum ever **visited** (`found_optimum`)? Does the **learned greedy
policy** return it (`policy_is_optimum`, the stricter test)? And at which episode was it first reached (sample efficiency)?
Plus `evaluations`: distinct segments the environment had to score.

### 5. Why NumPy for DQN?

PyTorch had no build for Python 3.13 on Intel macOS, so `nn.py` implements the MLP, backprop and Adam directly. The tests
check gradients against finite differences. It's a useful exercise in its own right: read `MLP.backward` and `huber_grad`.

## What the project found

Mean over seeds (5 for tabular and random, 3 for DQN), from `summary.csv`:

| Targeting | found optimum | policy = optimum | first optimal episode | evaluations | runtime |
|---|---|---|---|---|---|
| exhaustive | ✔ | ✔ | — | 449 | 0.02 s |
| greedy | ✔ | ✔ | — | 65 | < 0.01 s |
| random | ✔ | — | ≈ 430 | 450 | ≈ 7 s |
| Q-learning | ✔ | 0 / 5 seeds | ≈ 660 | ≈ 430 | ≈ 4 s |
| Double DQN | ✔ | 3 / 3 seeds | ≈ 775 | ≈ 440 | ≈ 43 s |

- Every agent *visits* the optimum (`country = India` for targeting, `outreach_depth = 2` for activity). On targeting, no RL
  agent gets there sooner than random search on average. On activity, the DQN variants do (≈ 670 vs ≈ 1,580 episodes),
  but they still score ≈ 920 of the 1,799 segments to do it, while greedy needs 85 and exhaustive is exact.
- Exhaustive search is exact and ~2,000× faster than DQN. Greedy finds the optimum with 65–85 evaluations.
- The top lists of all competent agents are **identical**: the result comes from the data and the reward, not the algorithm.

## When RL *would* make sense in sales

- The space is too large to enumerate (many features, many values, long conjunctions), so exhaustive search is impossible.
- The decision is **sequential with state that matters**: which action to take next for *this* prospect given its history,
  where actions change what you observe next. That's a contextual bandit or full RL problem.
- You have **logged or experimental data on actions**: timestamps of messages, randomised variants. This CRM has neither,
  which limits any causal or policy-learning claim.

## Pitfalls

- Reusing one environment across agents, so cached evaluations make later agents look cheaper.
- Reporting a single seed.
- Comparing an RL agent only with another RL agent.

## Exercises

[`exercises/07_agents.ipynb`](../exercises/07_agents.ipynb): ground truth · implement masked Q-learning · count γ order flips ·
RL vs random across seeds · optional short DQN run.

## Check your understanding

1. Q-learning *visits* the optimum on every seed but its greedy policy returns it on none. How can both be true?
   <details><summary>Answer</summary>Visiting requires only exploration. Returning it requires the Q-values along the path to rank it highest. With 5,000 episodes, tabular values for rarely visited (selection, step) states are still noisy, especially for the small India segment, so the greedy rollout settles on a near-optimal segment.</details>
2. Why give random search the *same episode budget* as the RL agents?
   <details><summary>Answer</summary>To compare like with like: any advantage must come from learning, not from more evaluations. Evaluation counts are reported for the same reason.</details>
3. Your manager says "use DQN, it's state of the art". What do you answer, in one sentence?
   <details><summary>Answer</summary>On this problem exhaustive search gives the provably best segment in a fraction of a second, every method returns the same answer, and DQN adds 40 s, randomness and code to maintain, so the simpler method is the better engineering choice.</details>
