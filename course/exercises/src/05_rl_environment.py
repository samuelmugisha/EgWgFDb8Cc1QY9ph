# %% [markdown]
# # Module 05 · Exercises — Segment search as a Markov decision process
#
# **Goal:** understand *exactly* what the RL agent sees and does: a state (the conditions chosen so far), actions
# (add / remove / stop), masks for invalid actions, a step limit and a reward. You will drive the environment by hand, measure
# its size, and check a property of reward shaping.
#
# **Reference code:** `src/sales_reinforcer/rl/envs.py`, `rl/conditions.py`, `rl/rewards.py` · **Spec:** `reports/rl/mdp_specification.md`
# · **Tests:** `tests/test_rl_env.py`

# %%
import sys, warnings
from pathlib import Path
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "src" / "sales_reinforcer").is_dir())
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "course" / "exercises")]
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import checks
from sales_reinforcer.rl.envs import make_segment_env
from sales_reinforcer.rl.conditions import enumerate_segments
from sales_reinforcer.rl.rewards import SegmentReward

env = make_segment_env("targeting")
print(f"{env.n_items} conditions · action space {env.action_space} · observation {env.observation_space.shape}")
print(f"max conditions {env.max_items} · max steps {env.max_steps} · reward {env.reward_fn}")
for c in env.conditions[:6]:
    print(" ", c.id, c.label)

# %% [markdown]
# ## Task 1 — How big is the search space?
#
# A segment is a set of `feature = value` conditions with **at most one value per feature** and at most `max_conditions`
# conditions. Count the non-empty segments for the targeting environment by enumerating them yourself (don't call
# `enumerate_segments` or `count_segments`).
#
# *Hint:* group condition ids by `c.feature`; a segment picks a subset of features and one value from each.

# %%
# BEGIN SOLUTION
from itertools import combinations
from math import prod
by_feature = {}
for c in env.conditions:
    by_feature.setdefault(c.feature, []).append(c.id)
sizes = [len(v) for v in by_feature.values()]
n_segments = sum(prod(combo) for k in range(1, env.max_items + 1) for combo in combinations(sizes, k))
#> n_segments = ...
# END SOLUTION
print(n_segments, "segments")

# %%
checks.segment_count(n_segments, env)

# %% [markdown]
# **Question.** With so few segments, what is the cheapest way to find the reward-maximising one? What does that mean for
# how we should *evaluate* an RL agent here?

# %% [markdown] solution
# *Model answer:* enumerate them all. Exhaustive search scores 449 segments in well under a second. That gives the **exact
# optimum**, so every agent can be scored against ground truth: did it find the optimum, and how many evaluations did it
# spend? In large spaces you can't do this. Here you can, and Module 07 uses it to test whether RL adds anything.

# %% [markdown]
# ## Task 2 — Drive an episode by hand
#
# Actions are integers: `0..C-1` add condition *c*, `C..2C-1` remove condition *c*, `2C` stop. Write `action_id(verb, label)`
# that maps e.g. `("add", "country = India")` to its integer. Then run this episode and record the reward of every step:
#
# 1. add `country = India`
# 2. **check** that adding `country = USA` is now masked (invalid), using `env.action_masks()`
# 3. add `education = Unknown`
# 4. remove `education = Unknown`
# 5. stop

# %%
def action_id(verb, label=None):
    # BEGIN SOLUTION
    if verb == "stop":
        return env.stop_action
    i = next(c.id for c in env.conditions if c.label == label)
    return i if verb == "add" else env.n_items + i
    # END SOLUTION

obs, info = env.reset(seed=0)
log = []
# BEGIN SOLUTION
for verb, label in [("add", "country = India"), (None, None), ("add", "education = Unknown"),
                    ("remove", "education = Unknown"), ("stop", None)]:
    if verb is None:
        usa_masked = not env.action_masks()[action_id("add", "country = USA")]
        continue
    obs, r, term, trunc, info = env.step(action_id(verb, label))
    log.append({"action": env.describe_action(action_id(verb, label)), "reward": r, "selected": info["selected"],
                "terminated": term, "truncated": trunc})
#> usa_masked = ...
#> # step through the episode, appending dicts with action, reward, selected, terminated, truncated to `log`
# END SOLUTION
pd.DataFrame(log)

# %%
checks.that(usa_masked, "adding a second country should be masked: one value per feature")
checks.that(len(log) == 4 and log[-1]["terminated"], "the episode should have 4 steps and end with stop")
checks.close(log[-1]["reward"], env.subset_value(log[-1]["selected"]), "terminal reward")
checks.that(all(l["reward"] == 0 for l in log[:-1]), "in 'terminal' mode every non-final step pays 0")
checks.ok("episode driven correctly")

# %% [markdown]
# ## Task 3 — What does a random policy experience?
#
# Write `random_episode(env, rng)` that picks uniformly among **valid** actions until the episode ends and returns
# `(final_segment, total_reward)`. Run 2,000 episodes and report the share that end with the infeasible reward −1
# (segments below the minimum support).

# %%
def random_episode(env, rng):
    # BEGIN SOLUTION
    env.reset(seed=int(rng.integers(2**31)))
    done, G, info = False, 0.0, {}
    while not done:
        a = int(rng.choice(np.flatnonzero(env.action_masks())))
        _, r, term, trunc, info = env.step(a)
        G += r
        done = term or trunc
    return info["selected"], G
    # END SOLUTION

rng = np.random.default_rng(42)
episodes = [random_episode(env, rng) for _ in range(2000)]
share_infeasible = np.mean([G == -1.0 for _, G in episodes])
print(f"{share_infeasible:.1%} of random episodes end infeasible · best reward seen {max(G for _, G in episodes):.4f}")

# %%
checks.that(0.2 < share_infeasible < 0.95, f"share infeasible {share_infeasible:.2f} looks implausible")
checks.ok("random policy simulated")

# %% [markdown]
# ## Task 4 — Reward shaping that doesn't change the optimum
#
# In `reward_mode="incremental"` the environment pays Φ(s') − Φ(s) at every step, where Φ(s) = R(s) and Φ(∅) = 0. Prove
# numerically that the **sum** of incremental rewards over an episode equals the terminal reward of the final segment, for
# 200 random episodes. Store the largest absolute difference in `max_gap`.

# %%
inc = make_segment_env("targeting", reward_mode="incremental")
term_env = make_segment_env("targeting")
rng = np.random.default_rng(7)
# BEGIN SOLUTION
gaps = []
for _ in range(200):
    final, G = random_episode(inc, rng)
    gaps.append(abs(G - term_env._final_value(final)))
max_gap = max(gaps)
#> max_gap = ...
# END SOLUTION
print(f"largest gap: {max_gap:.2e}")

# %%
checks.that(max_gap < 1e-9, f"returns differ by {max_gap}")
checks.ok("incremental rewards telescope to the terminal reward")

# %% [markdown]
# **Question.** If both modes give the same return, why offer the incremental one at all?

# %% [markdown] solution
# *Model answer:* **credit assignment.** With terminal rewards the agent only learns at the end of an episode; with
# potential-based shaping it gets feedback after every add or remove, which can speed up learning, and potential-based
# shaping is guaranteed not to change which policy is optimal (Ng, Harada & Russell, 1999). Here episodes are at most
# 6 steps long, so the gain is small. That's one reason the project keeps terminal rewards.

# %% [markdown]
# ## Task 5 — The reward landscape under the methodology's initial weights
#
# With `SegmentReward()` (the defaults: w_C = 0.7, w_V = 0.3, w_K = 0.005, raw conversion, minimum support 50), score every
# segment on the training data and find the top 5. For each, report its rate and its **lift** over the training base rate.
#
# *Hint:* `env.data` is the training `ConditionMatrix`: `env.data.counts(seg)` → `(size, positives)`; `r.components(...)` returns
# a dict with `reward`, `rate`, `lift`, `feasible`.

# %%
r = SegmentReward()
data = env.data
# BEGIN SOLUTION
scored = []
for seg in enumerate_segments(env.conditions, env.max_items):
    size, pos = data.counts(seg)
    comp = r.components(size, pos, len(seg), data.n, data.base_rate)
    if comp["feasible"]:
        scored.append({"segment": " AND ".join(env.conditions[i].label for i in seg), **comp})
top5 = pd.DataFrame(scored).sort_values("reward", ascending=False).head(5)[["segment", "reward", "size", "rate", "lift", "C", "V"]]
#> top5 = ...
# END SOLUTION
top5.round(4)

# %%
checks.that(top5.iloc[0].segment == "country = USA", "under the initial weights the top segment should be country = USA")
checks.that(top5.iloc[0].lift < 1, "…and it converts BELOW the base rate")
checks.ok("found the flaw: the 'best' segment is a large, below-average group")

# %% [markdown]
# **Question.** Why does the reward prefer a below-average segment? Use the numbers in the `C` and `V` columns.

# %% [markdown] solution
# *Model answer:* with a ≈ 4.3% base rate, raw conversion C lives in roughly 0–0.3, so 0.7·C is small for almost every
# segment, while coverage V for the USA is ≈ 0.6, so 0.3·V ≈ 0.18 dominates. The reward pays for *size*, not *quality*.
# A perfect optimiser of a badly scaled reward returns a useless answer. Module 06 fixes the scaling (lift-normalised C)
# and, more importantly, defines how to *test* a reward before trusting it.
