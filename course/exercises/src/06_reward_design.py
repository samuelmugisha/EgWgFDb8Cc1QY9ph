# %% [markdown]
# # Module 06 · Exercises — Designing and *testing* a reward
#
# **Goal:** an RL agent optimises whatever you pay it for. Learn to write the segment reward, to see how scaling changes
# what it prefers, and above all to **evaluate a reward against held-out outcomes** before any agent is trained, using
# forward-chaining folds, a sanity rule and the one-standard-error rule.
#
# **Reference code:** `src/sales_reinforcer/rl/rewards.py`, `rl/reward_tuning.py`, `scripts/tune_reward.py`
# · **Results:** `reports/rl/reward_tuning.json` · **Notebook:** `notebooks/06_reward_design.ipynb`

# %%
import sys, warnings, json
from pathlib import Path
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "src" / "sales_reinforcer").is_dir())
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "course" / "exercises")]
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
import checks
from sales_reinforcer.preprocess import load_dataset
from sales_reinforcer.rl import load_rl_config
from sales_reinforcer.rl import reward_tuning as rt
from sales_reinforcer.rl.conditions import enumerate_segments
from sales_reinforcer.rl.envs import segment_data
from sales_reinforcer.rl.rewards import SegmentReward

cfg = load_rl_config()
print(json.dumps(cfg["reward"]["targeting"], indent=1))

# %% [markdown]
# ## Task 1 — Write the reward
#
# $$R = w_C\,C + w_V\,V - w_K\,K \qquad\text{(feasible segments)}, \qquad R = -1 \text{ otherwise}$$
#
# - `V = size / n` (coverage), `K` = number of conditions; feasible means `K ≥ 1` **and** `size ≥ min_support`.
# - `scale="raw"`: `C = positives / size`.
# - `scale="lift"`: `C = ĉ / (ĉ + p₀)` where `ĉ = positives / size` and `p₀` is the base rate. This is 0.5 at the base rate,
#   → 1 for a segment far above it, → 0 far below.
#
# Use w_C = 0.7, w_V = 0.3, w_K = 0.005 (no shrinkage).

# %%
def reward(size, positives, k, n, p0, scale="raw", min_support=50, w_c=0.7, w_v=0.3, w_k=0.005):
    # BEGIN SOLUTION
    if k < 1 or size < min_support:
        return -1.0
    c_hat = positives / size
    C = c_hat if scale == "raw" else (c_hat / (c_hat + p0) if c_hat + p0 > 0 else 0.0)
    return w_c * C + w_v * size / n - w_k * k
    # END SOLUTION

# %%
checks.reward_fn(reward)

# %% [markdown]
# ## Task 2 — Same data, two rewards, two different "best segments"
#
# On the targeting training data, rank every segment under **(a)** raw C with minimum support 50 (the methodology's initial
# reward) and **(b)** lift-scaled C with minimum support 30 (the frozen Step 06 reward). Build `top_raw` and `top_lift`: the
# top 5 under each, with columns `segment, reward, size, lift`.

# %%
data = segment_data("targeting", "train")
segs = list(enumerate_segments(data.conditions, 3))
label = lambda s: " AND ".join(data.conditions[i].label for i in s)

def top5(scale, min_support):
    # BEGIN SOLUTION
    rows = []
    for s in segs:
        size, pos = data.counts(s)
        r = reward(size, pos, len(s), data.n, data.base_rate, scale, min_support)
        if r > -1:
            rows.append({"segment": label(s), "reward": r, "size": size, "lift": (pos / size) / data.base_rate})
    return pd.DataFrame(rows).sort_values("reward", ascending=False).head(5).reset_index(drop=True)
    # END SOLUTION

top_raw, top_lift = top5("raw", 50), top5("lift", 30)
display(top_raw.round(3)); display(top_lift.round(3))

# %%
checks.that(top_raw.segment[0] == "country = USA" and top_lift.segment[0] == "country = India",
            "raw/50 should lead with the USA; lift/30 with India")
checks.ok("rescaling C changes the leader from the biggest group to the highest-lift market")

# %% [markdown]
# ## Task 3 — Test a reward on *later* prospects
#
# A reward is good if the segments it ranks highly on **earlier** contacts contain **later** prospects who convert more.
# The project measures that with forward-chaining folds over the development data (train + validation, **never test**):
# fit segment statistics before an origin date, then score the following 42 days of prospects.
#
# Each later prospect's score is the **highest reward of any feasible segment that contains it**; prospects in no feasible
# segment get the infeasible value −1. Implement that, then compute each fold's PR-AUC divided by its base rate
# (1.0 = no better than random).

# %%
df, _ = load_dataset("outreach_first_call")
dev = df[df.split != "test"]
ORIGINS = ["2021-01-15", "2021-02-15", "2021-03-15", "2021-04-04"]
folds = rt.forward_folds(dev, cfg["workflows"]["targeting"]["features"], ORIGINS, horizon_days=42)
for f in folds:
    print(f"origin {f.origin.date()}: fit {f.fit.n:,} rows ({f.fit.positives} calls) → evaluate {len(f.y_eval):,} ({int(f.y_eval.sum())} calls)")

def prospect_scores(rewards, eval_masks, infeasible=-1.0):
    """rewards: (n_segments,), eval_masks: (n_prospects, n_segments) bool → (n_prospects,)"""
    # BEGIN SOLUTION
    feasible = rewards > infeasible
    vals = np.where(eval_masks[:, feasible], rewards[feasible], -np.inf).max(axis=1) if feasible.any() else np.full(len(eval_masks), -np.inf)
    return np.where(np.isfinite(vals), vals, infeasible)
    # END SOLUTION

# %%
def fold_scores(rew: SegmentReward):
    out = []
    for f in folds:
        R = rt.segment_rewards(rew, f)
        s = prospect_scores(R, f.eval_masks)
        checks.that(np.allclose(s, rt.prospect_scores(R, f.eval_masks, -1.0)), "prospect_scores differs from the reference")
        out.append(average_precision_score(f.y_eval, s) / f.eval_base)
    return np.round(out, 3)

initial = SegmentReward()                                     # raw, min support 50
frozen = SegmentReward.from_config(cfg["reward"]["targeting"])  # lift, min support 30
print("initial reward, PR-AUC ÷ base per fold:", fold_scores(initial))
print("frozen  reward, PR-AUC ÷ base per fold:", fold_scores(frozen))
checks.ok("prospect_scores matches the reference on every fold")

# %% [markdown]
# **Question.** Look at the per-fold numbers. Why does the project tune on four forward folds rather than on the single
# validation split?

# %% [markdown] solution
# *Model answer:* the validation window is seven weeks with 42 first calls, ~73% USA, and almost none of the strong training
# markets. Every reward scores close to 1.0 on it, so it can't tell rewards apart, and picking the "best" would select noise.
# Forward-chaining folds reuse the development period several times, always predicting *later* contacts from *earlier* ones,
# which mimics deployment and averages out some of the noise. Test stays untouched for Step 09.

# %% [markdown]
# ## Task 4 — The one-standard-error rule
#
# `reports/rl/reward_tuning.json` holds the full grid (216 configs per workflow) with each config's mean fold score, whether
# it passed the **sanity rule** (the top-ranked segments must not be clearly below average), and its distance from the
# methodology defaults. The bootstrap standard error of the best config is stored too.
#
# Implement `one_se_choice(results, se)`:
# 1. keep only sane configs;
# 2. find the best score; keep configs within `se` of it;
# 3. among those choose the one **closest to the defaults** (`distance_to_defaults`), breaking ties by higher score.

# %%
tuning = json.loads((ROOT / "reports/rl/reward_tuning.json").read_text())["workflows"]

def one_se_choice(results: pd.DataFrame, se: float) -> pd.Series:
    # BEGIN SOLUTION
    sane = results[results.sane]
    best = sane.score.max()
    within = sane[sane.score >= best - se]
    return within.sort_values(["distance_to_defaults", "score"], ascending=[True, False]).iloc[0]
    # END SOLUTION

keys = ["conversion_scale", "prior_strength", "w_conversion", "w_complexity", "min_support"]
for wf_name, t in tuning.items():
    res = pd.DataFrame(t["results"])
    mine = one_se_choice(res, t["selection"]["se"])
    print(f"{wf_name}: {mine[keys].to_dict()} · score {mine.score:.3f} · sane configs {res.sane.sum()} / {len(res)}")
    checks.that(all(mine[k] == t["selection"]["chosen"][k] for k in keys), f"{wf_name}: choice differs from the frozen one")
checks.ok("one-SE choice reproduces the frozen rewards for both workflows")

# %% [markdown]
# **Question.** Why not simply take the highest-scoring configuration? And why prefer the one "closest to the defaults"?

# %% [markdown] solution
# *Model answer:* with 216 configs and small, noisy folds, the top score is partly luck (the winner's curse). Configs within one
# SE of it are statistically indistinguishable from it. Among those, the one that changes the fewest parameters from a
# pre-registered default is the least tuned to noise and the easiest to explain. The **sanity rule** adds a product
# constraint the metric doesn't capture: a list shown to sales users must not lead with clearly below-average groups. Note
# that **no raw-scale config passes it for targeting**, so lift scaling isn't a tweak, it's required.
