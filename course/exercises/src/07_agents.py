# %% [markdown]
# # Module 07 · Exercises — Training agents, and asking whether RL helps
#
# **Goal:** implement masked tabular Q-learning, train it on the segment-search MDP, and compare it **honestly** with
# exhaustive, greedy and random search on the same budget. You will also see how a "harmless" default (γ = 0.95) can
# change which answer an agent prefers.
#
# **Reference code:** `src/sales_reinforcer/rl/agents.py`, `rl/nn.py`, `scripts/train_agents.py`
# · **Results:** `reports/rl/experiments/` · **Notebook:** `notebooks/07_agents.ipynb`

# %%
import sys, warnings, time
from pathlib import Path
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "src" / "sales_reinforcer").is_dir())
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "course" / "exercises")]
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import checks
from sales_reinforcer.rl import agents as ag
from sales_reinforcer.rl.envs import make_segment_env

fresh = lambda: make_segment_env("targeting")   # a new env per agent, so evaluation counts are per agent

# %% [markdown]
# ## Task 1 — Ground truth first
#
# Run `ag.exhaustive` and `ag.greedy_search` on fresh environments. Record, for each: the best segment, its reward, the number
# of distinct segments it had to score (`run.evaluations`) and the runtime.

# %%
# BEGIN SOLUTION
env_ex, env_gr = fresh(), fresh()
ex, gr = ag.exhaustive(env_ex), ag.greedy_search(env_gr)
truth = pd.DataFrame([ex.summary(env_ex), gr.summary(env_gr)])[["agent", "best_subset", "best_reward", "evaluations", "runtime_s"]]
#> ex = ...   # exhaustive run
#> truth = ...
# END SOLUTION
optimum, best_reward = ex.best
truth

# %% [markdown]
# ## Task 2 — Masked tabular Q-learning
#
# Implement Q-learning over states `(selected_conditions, steps_taken)`:
#
# - ε-greedy: with probability ε pick a random **valid** action, otherwise the valid action with the highest Q
#   (use `ag.masked_argmax(q, mask, rng)`);
# - ε decays linearly from 1.0 to 0.05 over the first 80% of episodes (`ag.epsilon_at`);
# - update `Q[s][a] += α (target − Q[s][a])` with `target = r` at the end of an episode, else
#   `r + γ · max over VALID next actions of Q[s']`.
#
# Return the Q-table and the list of final segments, one per episode. α = 0.1, γ = 1.0.

# %%
def my_q_learning(env, episodes=5000, alpha=0.1, gamma=1.0, seed=0):
    rng = np.random.default_rng(seed)
    Q = {}
    q = lambda key: Q.setdefault(key, np.zeros(env.action_space.n))
    finals = []
    # BEGIN SOLUTION
    for ep in range(episodes):
        eps = ag.epsilon_at(ep, episodes, 1.0, 0.05, 0.8)
        _, info = env.reset(seed=int(rng.integers(2**31)))
        s, done = (info["selected"], info["steps"]), False
        while not done:
            mask = info["action_mask"]
            a = int(rng.choice(np.flatnonzero(mask))) if rng.random() < eps else ag.masked_argmax(q(s), mask, rng)
            _, r, term, trunc, info = env.step(a)
            s2 = (info["selected"], info["steps"])
            done = term or trunc
            target = r if done else r + gamma * np.where(info["action_mask"], q(s2), -np.inf).max()
            q(s)[a] += alpha * (target - q(s)[a])
            s = s2
        finals.append(info["selected"])
    # END SOLUTION
    return Q, finals

t0 = time.perf_counter()
env_q = fresh()
Q, finals = my_q_learning(env_q)
print(f"{time.perf_counter() - t0:.1f}s · {len(Q):,} states visited · {env_q.evaluations} segments scored")
reached = max({f for f in finals if f}, key=env_q.subset_value)
print("best segment reached:", env_q.subset_info(reached)["segment"], round(env_q.subset_value(reached), 4))

# %%
checks.close(env_q.subset_value(reached), best_reward, "best reward reached by your Q-learning", 1e-9,
             "if it is lower, check the masking in the target and the ε schedule.")
checks.that(len(finals) == 5000, "one final segment per episode")

# %% [markdown]
# **Question.** Why must the bootstrap target take the max over **valid** next actions only? What goes wrong otherwise?

# %% [markdown] solution
# *Model answer:* invalid actions are never taken, so their Q-values are never updated and stay at their initial value (0).
# Since every feasible reward here is below 1 and infeasible ones are −1, an un-updated 0 can be *larger* than every
# genuine value, and the max would bootstrap from an action that can't happen. That inflates value estimates and can
# steer the policy towards states whose "best" action is invalid. Masking must apply both when **acting** and in the
# **target**. `agents.py` does both, and `tests/test_agents.py` checks it.

# %% [markdown]
# ## Task 3 — The hidden cost of γ = 0.95
#
# All reward here is paid at the end. A segment with K conditions takes K adds plus a stop, i.e. K + 1 steps, so its value
# from the start is γ^K · R. Using the exhaustive ranking `ex.ranked` (top 30), count the **pairs of segments whose order
# flips** under γ = 0.95, i.e. R(a) > R(b) but γ^{K_a} R(a) < γ^{K_b} R(b).

# %%
top = [(s, r) for s, r in ex.ranked[:30]]
gamma = 0.95
# BEGIN SOLUTION
flips = [(a, b) for i, (a, ra) in enumerate(top) for (b, rb) in top[i + 1:]
         if ra > rb and gamma ** len(a) * ra < gamma ** len(b) * rb]
#> flips = ...
# END SOLUTION
print(f"{len(flips)} order flips among the top 30")
for a, b in flips[:5]:
    print(f"  {env_ex.subset_info(a)['segment']} (K={len(a)})  ⇄  {env_ex.subset_info(b)['segment']} (K={len(b)})")

# %%
checks.that(all(len(a) > len(b) for a, b in flips), "flips should always demote the segment with MORE conditions")
checks.ok("γ < 1 acts as a hidden complexity penalty on top of w_K")

# %% [markdown]
# **Question.** The methodology proposed γ = 0.95 "to tune experimentally". The project uses γ = 1.0. Why is that the right
# default for this MDP, and when would γ < 1 make sense?

# %% [markdown] solution
# *Model answer:* episodes are capped at a few steps and all reward is terminal, so discounting does nothing useful for
# convergence. It only adds an undeclared per-condition penalty, on top of the explicit w_K in the reward, which can make
# the reward-optimal segment non-optimal for the agent. If you want simpler segments, say so in the reward. γ < 1 matters
# for long or infinite horizons, or when earlier reward is genuinely worth more (e.g. revenue now vs later).

# %% [markdown]
# ## Task 4 — Did RL beat random search?
#
# Run `ag.random_search` and `ag.q_learning` (the project's implementation) for 5,000 episodes each on fresh environments,
# with seeds 0, 1 and 2. Use `ag.mark_optimum(run, optimum)` and collect `first_optimal_episode`, `found_optimum`,
# `policy_is_optimum` and `evaluations` into `compare`.

# %%
# BEGIN SOLUTION
rows = []
for seed in (0, 1, 2):
    for name, run_fn in [("random", lambda e: ag.random_search(e, 5000, seed)),
                         ("q_learning", lambda e: ag.q_learning(e, ag.QConfig(episodes=5000), seed))]:
        e = fresh()
        run = ag.mark_optimum(run_fn(e), optimum)
        rows.append({"agent": name, "seed": seed, "first_optimal_episode": run.first_optimal_episode,
                     "found_optimum": run.extra["found_optimum"], "policy_is_optimum": run.extra["policy_is_optimum"],
                     "evaluations": run.evaluations})
compare = pd.DataFrame(rows)
#> compare = ...
# END SOLUTION
compare.groupby("agent").mean(numeric_only=True)

# %% [markdown]
# **Question.** Compare with `reports/rl/experiments/summary.csv`, which also has DQN and Double DQN. What is the honest
# conclusion about RL for *this* problem, and what kind of sales problem *would* justify it?

# %% [markdown] solution
# *Model answer:* look at `evaluations` first. Both agents score ~430–450 distinct segments, i.e. almost the **whole space**
# of 449, which exhaustive search scores exactly in about 0.02 s. `first_optimal_episode` swings a lot between seeds: with
# seeds 0–2 Q-learning tends to get there sooner, but in the project's 5-seed run random search did (≈ 430 vs ≈ 660 episodes).
# Three seeds can't settle it either way. The greedy *policy* Q-learning ends with is often not the optimum. Every competent
# method returns the same top list.
#
# So with 449–1,799 candidates and a reward you can compute directly, RL adds cost and variance without benefit: the answer
# comes from the data and the reward, not the search algorithm.
#
# RL earns its keep when (a) the space is too large to enumerate or (b) decisions are **sequential with state**: e.g. choosing
# the next outreach action per prospect given its history, where actions change future observations. That's a contextual
# bandit or full RL problem, and it needs logged or experimental data on the actions, which this CRM doesn't have.

# %% [markdown]
# ## Task 5 (optional) — A short DQN run
#
# `ag.dqn` is a NumPy DQN (MLP 128 → 64, replay buffer, target network, Double DQN). Train it for 600 episodes and look
# at its learning curve. It won't converge in so few episodes; the point is to see the moving parts.

# %%
env_d = fresh()
run = ag.dqn(env_d, ag.DQNConfig(episodes=600), seed=0)
curve = pd.DataFrame(run.curve)
ax = curve.plot(x="episode", y="rolling_return", figsize=(7, 3), legend=False, title="DQN · rolling mean return (100 episodes)")
ax.axhline(best_reward, ls="--", color="#f47230"); ax.set_ylabel("return"); plt.show()
print(run.summary(env_d))
