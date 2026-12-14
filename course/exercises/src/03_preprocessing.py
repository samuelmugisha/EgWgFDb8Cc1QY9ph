# %% [markdown]
# # Module 03 · Exercises — Leakage-safe preprocessing and splits
#
# **Goal:** turn the clean prospect table into modelling datasets **without letting the future leak into the past**:
# a chronological split by whole days, category pooling fitted on training data only, censoring, and automated leakage checks.
#
# **Reference code:** `src/sales_reinforcer/preprocess.py` · **Tests:** `tests/test_preprocess.py` · **Notebook:** `notebooks/03_preprocessing.ipynb`

# %%
import sys, warnings
from pathlib import Path
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "src" / "sales_reinforcer").is_dir())
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "course" / "exercises")]
warnings.filterwarnings("ignore")

import dataclasses
import numpy as np
import pandas as pd
import checks
from sales_reinforcer import raw, preprocess as pp

headers, rows, _ = raw.load_raw(ROOT / "data" / "raw" / "SalesCRM.xlsx")
clean = pp.build_clean(headers, rows)
ds = pp.make_outreach_first_call(clean)          # the project's primary dataset
lab = ds.frame
print(ds.meta)

# %% [markdown]
# ## Task 1 — A chronological split by whole days
#
# Implement `my_chronological_split(dates, fractions=(0.6, 0.2, 0.2))` returning `(split, bounds)`:
#
# - `split`: a Series of `"train" | "validation" | "test"` aligned with `dates`;
# - `bounds`: `{"train_end": "YYYY-MM-DD", "validation_end": "YYYY-MM-DD"}`, the **last day included** in train and in validation.
#
# Rules: every row with the same calendar day goes to the same split. The train boundary is the day whose **cumulative share
# of rows** is closest to 0.6, chosen so that at least two later days remain. The validation boundary is the later day closest
# to 0.8, leaving at least one day for test.
#
# *Hint:* `dates.dt.normalize().value_counts().sort_index()` gives rows per day; `np.argmin(np.abs(cum - target))` finds the closest.

# %%
def my_chronological_split(dates, fractions=(0.6, 0.2, 0.2)):
    # BEGIN SOLUTION
    days = dates.dt.normalize()
    per_day = days.value_counts().sort_index()
    cum = (per_day.cumsum() / per_day.sum()).to_numpy()
    i1 = int(np.argmin(np.abs(cum[:-2] - fractions[0])))
    i2 = i1 + 1 + int(np.argmin(np.abs(cum[i1 + 1:-1] - (fractions[0] + fractions[1]))))
    b1, b2 = per_day.index[i1], per_day.index[i2]
    split = pd.Series(np.where(days <= b1, "train", np.where(days <= b2, "validation", "test")), index=dates.index)
    return split, {"train_end": b1.date().isoformat(), "validation_end": b2.date().isoformat()}
    # END SOLUTION

# %%
checks.chronological_split(my_chronological_split, lab.first_contact)
print(pp.split_summary(ds))

# %% [markdown]
# **Question.** The first-call rate is ≈ 4.3% in train and ≈ 1.9% in test. Is that a bug in the split?

# %% [markdown] solution
# *Model answer:* no, it's the drift from Module 02, deliberately kept in the evaluation. A segment rule or model is only
# useful if it holds on **later** prospects. A random split would give every split the same ≈ 3.5% rate and hide the problem.

# %% [markdown]
# ## Task 2 — Category pooling, fitted on train only
#
# Rare categories make unstable features. Implement `my_fit_categories(train, columns, min_count)` returning
# `{column: {"kept": sorted list of values}}`: values with **≥ `min_count` training rows**, plus `"Unknown"` whenever it
# occurs in train (it is always kept). Everything else will later map to `"Other"`.

# %%
def my_fit_categories(train, columns, min_count):
    # BEGIN SOLUTION
    fitted = {}
    for col in columns:
        counts = train[col].value_counts()
        kept = set(counts[counts >= min_count].index) | ({"Unknown"} & set(counts.index))
        fitted[col] = {"kept": sorted(kept)}
    return fitted
    # END SOLUTION

# %%
# Rebuild the labelled frame BEFORE pooling, so we can fit on raw categories.
window = raw.decision("first_call_window_days")
pop = clean[~clean.is_inbound].copy()
pop = pop[pop.first_contact <= pp.observation_end(clean) - pd.Timedelta(days=window)]
pop["split"], _ = pp.chronological_split(pop.first_contact)
train_raw = pop[pop.split == "train"]
checks.fit_categories(my_fit_categories, train_raw)

# %% [markdown]
# ## Task 3 — See the leak you just avoided
#
# Fit the pooling twice with `min_count=30`: once on **train only**, once on **all rows** (train + validation + test).
# List the countries the all-rows fit would keep but the train-only fit would not, and for each one the number of rows it has
# in train and in test.

# %%
# BEGIN SOLUTION
train_only = set(my_fit_categories(train_raw, ["country"], 30)["country"]["kept"])
all_rows = set(my_fit_categories(pop, ["country"], 30)["country"]["kept"])
leaked = sorted(all_rows - train_only)
leak_tbl = pd.DataFrame({c: {"train_rows": int((train_raw.country == c).sum()),
                             "test_rows": int(((pop.split == "test") & (pop.country == c)).sum())} for c in leaked}).T
#> leaked = ...
#> leak_tbl = ...
# END SOLUTION
print("kept only when fitted on all rows:", leaked)
leak_tbl

# %% [markdown]
# **Question.** Why is fitting on all rows a leak, even though no label is used?

# %% [markdown] solution
# *Model answer:* the *choice of features* now depends on the future. Here Belgium, the Netherlands and Portugal have 20–28
# training rows, just under the threshold, and rows from the **validation** period push them over it. They would get their own
# columns only because of data the model is later evaluated on. With other data, a market that only becomes common in the
# test period would get a column the same way. The leak is small here, but it is structural. Any preprocessing
# that is *fitted* (pooling, scaling, imputation, target encoding) must be fitted on train and only *applied* to validation and test.
# The project stores the train-fitted categories in `data/processed/MANIFEST.json` so every later step reuses them.

# %% [markdown]
# ## Task 4 — Break it on purpose
#
# `pp.check_leakage(ds)` is run by the pipeline and the tests. Make a copy of the dataset spec that adds the leaky column
# `"stage"` to the **activity** features, and confirm `check_leakage` catches it. Then make one that puts `"first_call"` in
# the activity features of the first-call dataset.
#
# *Hint:* `dataclasses.replace(ds.spec, activity=(...))` and `dataclasses.replace(ds, spec=...)`.

# %%
# BEGIN SOLUTION
leaky1 = dataclasses.replace(ds, spec=dataclasses.replace(ds.spec, activity=(*ds.spec.activity, "stage")))
leaky2 = dataclasses.replace(ds, spec=dataclasses.replace(ds.spec, activity=(*ds.spec.activity, "first_call")))
problems1, problems2 = pp.check_leakage(leaky1), pp.check_leakage(leaky2)
#> problems1 = ...
#> problems2 = ...
# END SOLUTION
print(problems1); print(problems2)

# %%
checks.that(any("stage" in p for p in problems1), "check_leakage should flag 'stage'")
checks.that(any("first_call" in p for p in problems2), "check_leakage should flag 'first_call'")
checks.that(pp.check_leakage(ds) == [], "the real dataset should pass")
checks.ok("leakage checks catch both deliberate leaks, and the real dataset passes")

# %% [markdown]
# ## Task 5 — Censoring and the label window
#
# The label is "first call **within 180 days** of first contact", and prospects contacted less than 180 days before the end
# of the data are dropped (censored). Compute, on the outreach population with a first-contact date:
#
# 1. `n_censored`: rows dropped because they had less than 180 days of follow-up;
# 2. `lost_90`: first calls in the labelled rows that a **90-day** window would have turned into negatives.

# %%
end = pp.observation_end(clean)
outreach = clean[~clean.is_inbound]
# BEGIN SOLUTION
n_censored = int((outreach.first_contact > end - pd.Timedelta(days=180)).sum())
labelled = outreach[outreach.first_contact <= end - pd.Timedelta(days=180)]
lost_90 = int((labelled.first_call & (labelled.first_call_lag_days > 90) & (labelled.first_call_lag_days <= 180)).sum())
#> n_censored = ...
#> lost_90 = ...
# END SOLUTION
print(f"censored rows: {n_censored:,} · first calls lost with a 90-day window: {lost_90}")

# %%
checks.close(n_censored, ds.meta["rows_censored"], "rows censored")
checks.close(lost_90, int((lab.label & (lab.first_call_lag_days > 90)).sum()), "first calls between 91 and 180 days")

# %% [markdown]
# **Question.** The window is marked **provisional** in `configs/preprocessing.json`. What would you ask the business before
# fixing it, and what changes downstream if it moves?

# %% [markdown] solution
# *Model answer:* ask what "a first call" is worth commercially at different lags. Is a call after five months still a
# success of the original outreach, or a new campaign? A shorter window loses late positives and keeps more recent cohorts
# (less censoring); a longer one does the opposite. Changing it changes the labels, the split boundaries and the processed
# manifest. That changes its checksum, so the Step 08 freeze is refused in Step 09 until Steps 03–08 are re-run. The
# provenance chain makes that dependency explicit.
