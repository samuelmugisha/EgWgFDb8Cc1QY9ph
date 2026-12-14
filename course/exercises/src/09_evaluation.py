# %% [markdown]
# # Module 09 · Exercises — Held-out evaluation and an honest recommendation
#
# **Goal:** score the **frozen** segments once on the test period, compare them with the baselines on an equal contact budget,
# find out *where* any advantage comes from, and write a recommendation that says what the evidence does and doesn't support.
#
# **Reference code:** `src/sales_reinforcer/evaluation.py` (the only module that scores the test split), `scripts/evaluate_test.py`
# · **Results:** `reports/evaluation/` · **Notebook:** `notebooks/09_evaluation.ipynb`

# %%
import sys, warnings
from pathlib import Path
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "src" / "sales_reinforcer").is_dir())
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "course" / "exercises")]
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.stats import binom
from sklearn.linear_model import LogisticRegression
import checks
from sales_reinforcer import evaluation as ev, baselines as bl, preprocess as pp
from sales_reinforcer.workflows import wilson

pd.set_option("display.width", 200); pd.set_option("display.max_colwidth", 60)

# %% [markdown]
# ## Task 1 — Load the freeze, and prove nothing moved
#
# Load the frozen segments with `ev.load_frozen()`. Print `freeze_verified`, the freeze time, and how many segments and
# shortlisted ranks each workflow has.

# %%
# BEGIN SOLUTION
frozen = ev.load_frozen()
print("verified:", frozen["freeze_verified"], "· frozen at", frozen["frozen_at"])
for name, w in frozen["workflows"].items():
    print(f"  {name:22s} {len(w['segments'])} segments · shortlist ranks {w['shortlist_ranks']}")
#> frozen = ...
# END SOLUTION

# %%
checks.that(frozen["freeze_verified"], "the freeze should verify: re-run steps 03–08 if you changed data or config")
checks.ok("freeze verified")

# %% [markdown]
# ## Task 2 — A verdict per segment
#
# Implement `my_verdict(n, k, base)` for a segment with `n` test prospects and `k` positives, against the test base rate:
#
# | verdict | rule |
# |---|---|
# | `untestable` | `n < 30` |
# | `confirmed` | rate ≥ base **and** the Wilson lower bound > base |
# | `consistent (CI includes base)` | rate ≥ base, lower bound ≤ base |
# | `failed` | rate < base |

# %%
def my_verdict(n, k, base):
    # BEGIN SOLUTION
    if n < ev.MIN_TEST:
        return "untestable"
    rate, lo = k / n, wilson(k, n)[0]
    if rate >= base and lo > base:
        return "confirmed"
    return "consistent (CI includes base)" if rate >= base else "failed"
    # END SOLUTION

# %%
checks.verdict(my_verdict)

# %% [markdown]
# ## Task 3 — India: too small to estimate, big enough to reject
#
# `country = India` converted at 12/41 = 29% in training. On test it has 12 prospects and **0** first calls. With n = 12
# it's "untestable" by the rule above, yet 0/12 is still informative. Compute the probability of seeing **0 or fewer**
# calls in 12 prospects **if the training rate still held** (a binomial CDF).

# %%
seg = next(s for s in frozen["workflows"]["targeting"]["segments"] if s["segment"] == "country = India")
te = ev.test_frame("targeting")
m = ev.segment_mask(te, seg["conditions"])
n, k = int(m.sum()), int(te.label[m].sum())
# BEGIN SOLUTION
p_india = binom.cdf(k, n, seg["train_rate"])
#> p_india = ...
# END SOLUTION
print(f"India on test: {k}/{n} · P(≤{k} | train rate {seg['train_rate']:.0%}) = {p_india:.3f}")

# %%
checks.close(p_india, ev.train_rate_consistency(n, k, seg["train_rate"]), "P(observation | training rate held)")

# %% [markdown]
# ## Task 4 — All verdicts
#
# Use `ev.evaluate_segments(frozen, workflow)` for `targeting`, `activity` and `subscription_activity`. Build `verdicts`:
# a table of verdict counts per workflow (rows = workflows, columns = verdicts), and show the shortlisted segments of each.

# %%
# BEGIN SOLUTION
results = {name: ev.evaluate_segments(frozen, name) for name in frozen["workflows"]}
verdicts = pd.DataFrame({name: r.verdict.value_counts() for name, r in results.items()}).T.fillna(0).astype(int)
#> results = ...
#> verdicts = ...
# END SOLUTION
display(verdicts)
for name, r in results.items():
    display(r[r.shortlisted][["rank", "segment", "train_lift", "val_lift", "test_n", "test_positives", "test_lift", "verdict"]].round(2))

# %% [markdown]
# ## Task 5 — Equal contact budget
#
# The fair comparison is: *with the same number of calls (10% of test prospects), how many first calls does each method get?*
# Compare **(a)** the frozen targeting shortlist as a ranking (`ev.rule_scores`), **(b)** a logistic regression on targeting
# features fitted on train, and **(c)** random contact (expected value = 10% of all test positives). Use `ev.bootstrap_budget`
# for (a) and (b).

# %%
df, man = pp.load_dataset("outreach_first_call")
X = bl.make_inputs(df, man["fitted_categories"], bl.FEATURE_SETS["targeting"])["onehot"]
tr, tm = (df.split == "train").to_numpy(), (df.split == "test").to_numpy()
y_test = df.label[tm].astype(int).to_numpy()
short = [s for s in frozen["workflows"]["targeting"]["segments"] if s["rank"] in frozen["workflows"]["targeting"]["shortlist_ranks"]]
# BEGIN SOLUTION
lr = LogisticRegression(C=0.1, class_weight="balanced", max_iter=5000).fit(X[tr], df.label[tr].astype(int))
p_lr = lr.predict_proba(X[tm])[:, 1]
p_rule = ev.rule_scores(df[tm].reset_index(drop=True), short)
budget = pd.DataFrame({
    "shortlist rule": ev.bootstrap_budget(y_test, p_rule, 0.10),
    "logistic regression": ev.bootstrap_budget(y_test, p_lr, 0.10),
    "random": (0.10 * y_test.sum(),) * 3,
}, index=["expected_calls", "ci_low", "ci_high"]).T
#> budget = ...
# END SOLUTION
budget.round(1)

# %% [markdown]
# ## Task 6 — Where does the model's edge come from?
#
# Take the logistic regression's **top 20%** of test prospects. For two subgroups (country `Unknown` vs known) compute:
# the share of the subgroup selected, and the share of the subgroup's first calls that were selected (recall).

# %%
te_all = df[tm].reset_index(drop=True)
# exactly 20% of prospects; ties in score are broken at random (many prospects share a score)
k = int(round(0.20 * len(p_lr)))
order = np.lexsort((np.random.default_rng(0).random(len(p_lr)), -p_lr))
selected = np.zeros(len(p_lr), bool); selected[order[:k]] = True
groups = {"country = Unknown": (te_all.country == "Unknown").to_numpy(), "country known": (te_all.country != "Unknown").to_numpy()}
# BEGIN SOLUTION
sub = ev.subgroup_table(te_all, selected, groups)[["subgroup", "n", "positives", "selection_rate", "recall"]]
#> sub = ...
# END SOLUTION
sub.round(2)

# %% [markdown]
# **Question.** What is the model really ranking on, and would you deploy it?

# %% [markdown] solution
# *Model answer:* it ranks mostly on **missing data**. Prospects with unknown country are a small share of test but hold a
# large share of its first calls, and the model selects almost all of them. Among prospects with known attributes its
# advantage largely disappears. "Country is missing" is a property of how a record was created (list source, manual entry),
# not of the prospect, and it can change whenever the data-entry process changes. Don't deploy it as a targeting rule.
# If anything, investigate *why* records with missing country convert better.

# %% [markdown]
# ## Task 7 — Write the recommendation
#
# In the cell below, write a **one-page memo for the head of sales** (no jargon: no "PR-AUC", no "MDP"). It must contain:
#
# 1. one sentence on what was asked;
# 2. what the evidence **supports** (with one number each);
# 3. what it **doesn't** support, and why;
# 4. two concrete next steps, each with what it would cost and what it would tell us.
#
# Then compare with `reports/dashboard/sales_reinforcer_summary.json` → `recommendations`.

# %% [markdown] starter
# *Your memo here.*

# %% [markdown] solution
# **To:** Head of Sales · **Re:** Can data tell us whom to contact and what to do?
#
# **The question.** We tested whether past CRM records can pick out (a) the prospects most worth contacting and (b) the sales
# activities associated with getting a first call or a subscription, checking every finding on later prospects that the
# analysis never saw.
#
# **What holds up.** A **second outreach message** goes with about **5× more first calls** on the later prospects (13 calls from
# 140 prospects), and this held in every period. A **first call and a demo** go with roughly **20–30× higher subscription**:
# all 9 later subscribers had a first call, and 8 had a demo.
#
# **What doesn't.** **No country or education group reliably converts better.** The best-looking market, India (29% in early
# data), had 0 calls from 12 later prospects, and the other strong markets were barely contacted after early 2021, so they
# couldn't be checked. Prediction models appear to do a little better, but only because records with missing country happen
# to convert more. That's a data-entry pattern, not a targeting insight. The sophisticated search method (reinforcement
# learning) found nothing a simple sorted list didn't.
#
# **Next steps.**
# 1. **Test the second message properly** (≈ 6–8 weeks, no extra tools): for prospects who don't reply to message 1, randomly
#    send message 2 to half. This tells us whether the message *causes* more calls or just marks interested prospects.
#    Start logging the send time of every message.
# 2. **Small forward test of untested markets** (India, South Africa, UAE, Saudi Arabia), only if they are commercially
#    interesting: a few hundred contacts would show whether early results were real or luck.
#
# Until then, market choice stays a business decision; we shouldn't automate targeting from this data.
