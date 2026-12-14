# %% [markdown]
# # Module 08 · Exercises — From a ranked list to a defensible shortlist
#
# **Goal:** a ranked list of segments isn't a recommendation. Learn to attach uncertainty, check stability on validation,
# remove near-duplicates, grade confidence, and **freeze** the result before anyone looks at the test data.
#
# **Reference code:** `src/sales_reinforcer/workflows.py`, `scripts/run_workflows.py` · **Output:** `reports/segments/`
# · **Notebook:** `notebooks/08_workflows.ipynb`
#
# > Don't call `wf.freeze()` in this notebook: it would overwrite `reports/segments/frozen_segments.json`.

# %%
import sys, warnings
from pathlib import Path
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "src" / "sales_reinforcer").is_dir())
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "course" / "exercises")]
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import checks
from sales_reinforcer import workflows as wf

pd.set_option("display.width", 200); pd.set_option("display.max_colwidth", 70)
w = wf.load_workflow("targeting")
ranked = wf.rank_segments(w, top_n=20)
print(f"train base rate {w.train.base_rate:.2%} · validation base rate {w.validation.base_rate:.2%}")
ranked[["rank", "segment", "train_n", "train_positives", "train_lift", "val_n", "val_lift", "confidence"]].round(2)

# %% [markdown]
# ## Task 1 — Near-duplicates
#
# Two differently named segments can be (almost) the same people: `country = South Africa` and `education = B12` are a
# classic case. For each ranked segment, compare its **training membership** with every *higher-ranked* segment using
# Jaccard similarity |A ∩ B| / |A ∪ B|. If any is ≥ 0.8, record the rank of the **first** such higher-ranked segment.
# Build `dup_of`: a list with one entry per ranked segment (an int rank, or `None`).
#
# *Hint:* `w.train.mask(condition_ids)` gives the boolean membership. Convert each row's `conditions` back to ids with
# the `cond_ids` helper below.

# %%
lookup = {(c.feature, c.value): c.id for c in w.train.conditions}
cond_ids = lambda conds: [lookup[(c["feature"], c["value"])] for c in conds]

# BEGIN SOLUTION
masks, dup_of = [], []
for _, row in ranked.iterrows():
    m = w.train.mask(cond_ids(row.conditions))
    hit = None
    for rank, prev in masks:
        union = (m | prev).sum()
        if union and (m & prev).sum() / union >= wf.DUPLICATE_JACCARD:
            hit = rank
            break
    dup_of.append(hit)
    masks.append((row["rank"], m))
#> dup_of = ...
# END SOLUTION
[(r, d) for r, d in zip(ranked["rank"], dup_of) if d is not None]

# %%
want = [None if pd.isna(x) else int(x) for x in ranked.near_duplicate_of]
checks.that(dup_of == want, f"got {dup_of}, expected {want}")
checks.ok(f"{sum(d is not None for d in dup_of)} near-duplicates found")

# %% [markdown]
# ## Task 2 — Grade confidence
#
# The project asks two separate questions about each segment: **is the training signal real?** and **did it hold on validation?**
# Implement `confidence(train_ci_low, train_base, val_n, val_rate, val_ci_low, val_base)`:
#
# - `significant` = the Wilson lower bound on train is **above** the train base rate;
# - validation is `"untestable"` if `val_n < 30`, `"replicated"` if `val_rate ≥ val_base`, else `"failed"`;
# - confidence is `"high"` if significant, replicated **and** the validation lower bound is above the validation base rate;
#   `"medium"` if significant and replicated; `"untested"` if significant but untestable; `"low"` otherwise.

# %%
def confidence(train_ci_low, train_base, val_n, val_rate, val_ci_low, val_base):
    # BEGIN SOLUTION
    significant = train_ci_low > train_base
    validation = "untestable" if val_n < wf.MIN_VALIDATION else ("replicated" if val_rate >= val_base else "failed")
    if significant and validation == "replicated" and val_ci_low > val_base:
        return "high"
    if significant and validation == "replicated":
        return "medium"
    if significant and validation == "untestable":
        return "untested"
    return "low"
    # END SOLUTION

# %%
checks.confidence(confidence, ranked, w.train.base_rate, w.validation.base_rate)
ranked.confidence.value_counts()

# %% [markdown]
# **Question.** Most strong targeting segments are `untested`. Why can't the validation split check them, and why is that a
# fact about the *business*, not about the analysis?

# %% [markdown] solution
# *Model answer:* outreach to India, the UAE, South Africa and similar markets had largely stopped by April 2021, so they have
# 0–8 validation rows. Nothing the analysis does can create evidence about prospects nobody contacted. The honest output
# is "hypotheses worth a forward test", not "targets". The segments that *could* be checked (education = Unknown, Germany,
# USA) did not beat the validation base rate.

# %% [markdown]
# ## Task 3 — The shortlist rule
#
# Implement `my_shortlist(ranked, n=5)`: keep segments that are **significant on train**, **not a near-duplicate** and whose
# validation is **not "failed"** (untested segments stay: they're the hypotheses to test), then take the first `n`.

# %%
def my_shortlist(ranked, n=5):
    # BEGIN SOLUTION
    keep = ranked[ranked.train_significant & ranked.near_duplicate_of.isna() & (ranked.validation != "failed")]
    return keep.head(n)
    # END SOLUTION

mine = my_shortlist(ranked)
mine[["rank", "segment", "train_lift", "val_n", "confidence", "flags"]]

# %%
checks.that(mine["rank"].tolist() == wf.shortlist(ranked)["rank"].tolist(), "shortlist differs from wf.shortlist")
checks.ok(f"shortlist: {mine.segment.tolist()}")

# %% [markdown]
# ## Task 4 — The activity workflow
#
# Rank the `activity` workflow (adds `outreach_depth`) and show the top 5 with train and validation lift and confidence.

# %%
# BEGIN SOLUTION
wa = wf.load_workflow("activity")
ranked_a = wf.rank_segments(wa, top_n=20)
top_a = ranked_a.head(5)[["rank", "segment", "train_n", "train_lift", "val_n", "val_lift", "confidence"]]
#> ranked_a = ...
#> top_a = ...
# END SOLUTION
top_a.round(2)

# %%
checks.that(ranked_a.segment.iloc[0] == "outreach_depth = 2" and ranked_a.confidence.iloc[0] == "high",
            "the top activity segment should be outreach_depth = 2 with high confidence")
checks.ok("outreach_depth = 2 replicates on validation")

# %% [markdown]
# **Question.** `outreach_depth = 2` has ~8.6× lift on train and ~7.4× on validation. A sales manager concludes: "always send
# a second message". What are two alternative explanations, and what's the smallest experiment that would settle it?

# %% [markdown] solution
# *Model answer:* (1) **reverse causation**: the CRM doesn't timestamp the second message relative to the call, so a second
# message may be *sent because* the prospect replied or booked a call. (2) **selection**: reps may send second messages to
# prospects who already look promising. The data can't tell these apart from a causal effect.
#
# The smallest decisive test is **randomisation**: among prospects who didn't respond to message 1, randomly assign half to
# get message 2 on a fixed schedule, and compare first-call rates. Log the send time of every message from now on. A
# power calculation (Module 10) tells you how many prospects you need.

# %% [markdown]
# ## Task 5 — Why freeze?
#
# Open `reports/segments/frozen_segments.json` and read its `inputs` block. In two sentences: what does it record, and what
# would go wrong if Step 09 simply re-ran `rank_segments` on whatever data was current?

# %% [markdown] solution
# *Model answer:* it records SHA-256 prefixes of the processed-data manifest and of `configs/rl.json` at freeze time, plus the
# exact segment definitions and their train/validation statistics. Step 09 refuses to evaluate if either checksum changed.
# Without the freeze, anyone could tweak the data, reward or thresholds *after* seeing test results and re-rank, which is
# test-set overfitting by the back door. The freeze turns "we didn't peek" from a promise into a checked property.
