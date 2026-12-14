# %% [markdown]
# # Module 04 · Exercises — Supervised baselines before any RL
#
# **Goal:** set the bar an RL agent must clear, using metrics that respect imbalance and a business framing
# ("if we can only call 10% of prospects…"). You will also see a subtle evaluation bug that makes a useless model look good.
#
# **Reference code:** `src/sales_reinforcer/baselines.py` · **Tests:** `tests/test_baselines.py` · **Notebook:** `notebooks/04_baselines.ipynb`

# %%
import sys, warnings
from pathlib import Path
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "src" / "sales_reinforcer").is_dir())
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "course" / "exercises")]
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
import checks
from sales_reinforcer import preprocess as pp, baselines as bl

df, manifest = pp.load_dataset("outreach_first_call")
fitted = manifest["fitted_categories"]
masks = {s: (df.split == s).to_numpy() for s in ("train", "validation", "test")}
y = df.label.astype(int).to_numpy()
print(df.groupby("split").label.agg(["size", "sum", "mean"]).reindex(["train", "validation", "test"]))

# %% [markdown]
# ## Task 1 — Precision, recall and lift at a contact budget
#
# The business question is: *if we can call only the top `share` of prospects by score, how many first calls do we get?*
# Implement `my_top_k(y, p, share)` returning `(precision, recall, lift)` where `k = max(1, round(share · n))`.
#
# **The catch: ties.** Many models give identical scores to many prospects (every "USA, education Unknown" prospect gets the
# same score). If the cut-off falls inside a tied group, take everything strictly above the cut-off score, then fill the
# remaining slots from the tied group at its **mean** outcome (the expected value of picking at random among ties).
#
# `lift = precision / base rate`.

# %%
def my_top_k(y, p, share):
    # BEGIN SOLUTION
    y, p = np.asarray(y, float), np.asarray(p, float)
    k = max(1, int(round(share * len(y))))
    cut = np.sort(p)[::-1][k - 1]
    above, tied = p > cut, p == cut
    hits = y[above].sum() + (k - above.sum()) * y[tied].mean()
    precision = hits / k
    return precision, hits / max(y.sum(), 1), precision / y.mean() if y.mean() > 0 else np.nan
    # END SOLUTION

# %%
X = bl.make_inputs(df, fitted, bl.FEATURE_SETS["targeting"])["onehot"]
lr = LogisticRegression(C=0.1, class_weight="balanced", max_iter=5000).fit(X[masks["train"]], y[masks["train"]])
p_test = lr.predict_proba(X[masks["test"]])[:, 1]
checks.top_k(my_top_k, y[masks["test"]], p_test)

# %% [markdown]
# ## Task 2 — The tie-breaking bug, demonstrated
#
# A naive implementation sorts by score and takes the first `k` rows, so ties are broken by **row order**. Implement that
# naive version, then evaluate a **constant** model (all scores 0) on the whole labelled dataset *sorted by first-contact
# date*. What lift does the naive version report at 10%? Then sort the rows in reverse date order and evaluate again.

# %%
def naive_top_k_lift(y, p, share):
    # BEGIN SOLUTION
    y = np.asarray(y, float)
    k = max(1, int(round(share * len(y))))
    top = np.argsort(-np.asarray(p, float), kind="stable")[:k]
    return y[top].mean() / y.mean()
    # END SOLUTION

te = df.sort_values("first_contact")
yt = te.label.astype(int).to_numpy()
const = np.zeros(len(yt))
print(f"naive lift, oldest first:  {naive_top_k_lift(yt, const, 0.10):.2f}")
print(f"naive lift, newest first:  {naive_top_k_lift(yt[::-1], const, 0.10):.2f}")
print(f"tie-aware lift (either):   {my_top_k(yt, const, 0.10)[2]:.2f}")

# %% [markdown]
# **Question.** Why is this bug especially dangerous on *this* dataset?

# %% [markdown] solution
# *Model answer:* because the data has strong **drift**. The file is ordered by contact date and earlier contacts convert
# more, so breaking ties by row order quietly rewards "contact the oldest prospects first", and a constant model shows lift ≠ 1.
# Any model with many tied scores (segment lookups, shallow trees, one-hot logistic regression with two features) inherits
# part of that fake skill. The project's `top_k_stats` docstring and `tests/test_baselines.py` pin this down: a constant
# model must give lift exactly 1.

# %% [markdown]
# ## Task 3 — The honest benchmark: targeting features only
#
# Using the logistic regression `lr` above (fitted on train, targeting features = country + education), compute PR-AUC
# on **validation** and **test**, and each split's base rate. Store them in `bench`, a DataFrame indexed by split with
# columns `pr_auc, base_rate, pr_auc_over_base, roc_auc`.

# %%
# BEGIN SOLUTION
rows = {}
for s in ("validation", "test"):
    p = lr.predict_proba(X[masks[s]])[:, 1]
    rows[s] = {"pr_auc": average_precision_score(y[masks[s]], p), "base_rate": y[masks[s]].mean(),
               "roc_auc": roc_auc_score(y[masks[s]], p)}
bench = pd.DataFrame(rows).T
bench["pr_auc_over_base"] = bench.pr_auc / bench.base_rate
#> bench = ...
# END SOLUTION
bench.round(3)

# %%
for s in ("validation", "test"):
    checks.close(bench.loc[s, "pr_auc"], average_precision_score(y[masks[s]], lr.predict_proba(X[masks[s]])[:, 1]), f"{s} PR-AUC")

# %% [markdown]
# ## Task 4 — Add an activity feature and watch the score jump
#
# Refit the same model with `bl.FEATURE_SETS["targeting+activity"]` (adds `outreach_depth`) and report test PR-AUC and ROC-AUC.

# %%
# BEGIN SOLUTION
Xa = bl.make_inputs(df, fitted, bl.FEATURE_SETS["targeting+activity"])["onehot"]
lra = LogisticRegression(C=0.1, class_weight="balanced", max_iter=5000).fit(Xa[masks["train"]], y[masks["train"]])
pa = lra.predict_proba(Xa[masks["test"]])[:, 1]
test_pr_activity, test_roc_activity = average_precision_score(y[masks["test"]], pa), roc_auc_score(y[masks["test"]], pa)
#> test_pr_activity, test_roc_activity = ..., ...
# END SOLUTION
print(f"test PR-AUC {test_pr_activity:.3f} · ROC-AUC {test_roc_activity:.3f}")

# %%
checks.that(test_pr_activity > 3 * bench.loc["test", "pr_auc"], "with outreach depth, test PR-AUC should be several times higher")
checks.ok("adding outreach_depth multiplies test PR-AUC")

# %% [markdown]
# **Question.** Why can't the sales team use this better model to decide whom to contact?

# %% [markdown] solution
# *Model answer:* `outreach_depth` is only known **after** outreach has happened, and a second message may itself be a reaction
# to the prospect replying. It isn't available at decision time, and part of its signal may be reverse causation. The
# model is a **diagnostic**: it says the predictability in this data lives in the sales activity, not in who the prospect is.
# That is why the project splits the problem into a *targeting* workflow (pre-contact features only) and an *activity* workflow
# (associations to investigate).

# %% [markdown]
# ## Task 5 — What does drift cost?
#
# `bl.random_split_check(df, fitted)` runs the same logistic regression under repeated stratified 5-fold CV over **all**
# labelled rows, ignoring time. Run it and compare its ROC-AUC with the chronological test ROC-AUC from Task 3.

# %%
rs = bl.random_split_check(df, fitted)
print(f"random-split ROC-AUC {rs['roc_auc_mean']:.3f} ± {rs['roc_auc_sd']:.3f}  vs  chronological test {bench.loc['test', 'roc_auc']:.3f}")
print(f"chronological validation ROC-AUC {bench.loc['validation', 'roc_auc']:.3f}")

# %% [markdown]
# **Question.** Validation is close to chance while test is modestly above it. Look at which countries appear in each split
# (`df.groupby('split').country.value_counts(normalize=True)`). What explains it, and what does it imply for anything that
# ranks *markets*?

# %% [markdown] solution
# *Model answer:* the markets that look strongest in training (India, South Africa, Saudi Arabia) were contacted almost only
# in the training period. Validation is ~73% USA and test ~80% USA, so the strong segments barely appear later and the
# model can't show its supposed advantage. Even ignoring time, ROC-AUC tops out around 0.64: weak signal. Any market ranking
# learned here is a set of **untested hypotheses** about markets the team stopped contacting. That is the exact result
# Modules 08–09 arrive at.
