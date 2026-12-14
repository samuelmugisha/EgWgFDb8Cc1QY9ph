# %% [markdown]
# # Module 02 · Exercises — EDA with uncertainty
#
# **Goal:** describe conversion by segment *honestly*: with counts, confidence intervals and effect sizes, and with an
# eye on the two things that will dominate everything later in this project: **extreme class imbalance** and **drift over time**.
#
# **Reference code:** `src/sales_reinforcer/preprocess.py::build_clean`, `src/sales_reinforcer/workflows.py::wilson`
# · **Notebook:** `notebooks/02_eda.ipynb`

# %%
import sys, warnings
from pathlib import Path
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "src" / "sales_reinforcer").is_dir())
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "course" / "exercises")]
warnings.filterwarnings("ignore")

import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import chi2_contingency
import checks
from sales_reinforcer import raw, preprocess as pp

headers, rows, _ = raw.load_raw(ROOT / "data" / "raw" / "SalesCRM.xlsx")
clean = pp.build_clean(headers, rows)          # one typed row per prospect (Module 03 explains how)
out = clean[~clean.is_inbound]                  # the outreach population
print(f"{len(clean):,} prospects · {len(out):,} outreach · first-call rate {out.first_call.mean():.2%} · "
      f"subscription rate {clean.subscribed.mean():.2%}")

# %% [markdown]
# ## Task 1 — How imbalanced is it?
#
# Compute the class ratios as "1 : N" for **subscription** (all prospects) and **first call** (outreach prospects), i.e.
# negatives per positive, rounded to the nearest integer.

# %%
# BEGIN SOLUTION
sub_ratio = round((~clean.subscribed).sum() / clean.subscribed.sum())
call_ratio = round((~out.first_call).sum() / out.first_call.sum())
#> sub_ratio = ...
#> call_ratio = ...
# END SOLUTION
print(f"subscription 1 : {sub_ratio} · first call 1 : {call_ratio}")

# %%
checks.close(sub_ratio, round((~clean.subscribed).sum() / clean.subscribed.sum()), "subscription ratio")
checks.close(call_ratio, round((~out.first_call).sum() / out.first_call.sum()), "first-call ratio")

# %% [markdown]
# **Question.** A classifier that always predicts "no subscription" is right 99.6% of the time. Name two metrics that would
# *not* be fooled by it, and say what value each gives for that constant classifier.

# %% [markdown] solution
# *Model answer:* **PR-AUC** (average precision) equals the base rate (≈ 0.0044) for a constant score, so it exposes the
# model immediately. **ROC-AUC** is 0.5. **Lift at a contact budget** (precision@K ÷ base rate) is 1.0. Accuracy is useless
# here, which is why the project reports PR-AUC, ROC-AUC and lift at 5/10/20% budgets throughout.

# %% [markdown]
# ## Task 2 — A confidence interval for a rate
#
# With 12 calls out of 41 prospects, is the true rate 29%? Not necessarily. Implement the **Wilson score interval** at 95%
# (z = 1.96):
#
# $$\text{centre} = \frac{\hat p + z^2/2n}{1 + z^2/n}, \qquad \text{half-width} = \frac{z\sqrt{\hat p(1-\hat p)/n + z^2/4n^2}}{1 + z^2/n}$$
#
# Return `(low, high)` clipped to [0, 1], and `(0.0, 1.0)` when `n == 0`.

# %%
def wilson(k, n, z=1.96):
    # BEGIN SOLUTION
    if n == 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)
    # END SOLUTION

# %%
checks.wilson(wilson)
print("12 / 41 →", tuple(round(x, 3) for x in wilson(12, 41)))

# %% [markdown]
# **Why Wilson and not p̂ ± 1.96·SE?** Try `k = 0, n = 12` with both. Which one gives a nonsensical interval?

# %% [markdown] solution
# *Model answer:* the normal ("Wald") interval for 0/12 is 0 ± 0, i.e. [0, 0], claiming certainty from 12 rows. Wilson gives
# about [0, 0.24]. Wald intervals also go below 0 or above 1 for small n and extreme rates, which is exactly the regime of
# small segments with rare outcomes.

# %% [markdown]
# ## Task 3 — Conversion by country, with uncertainty
#
# Build `country_tbl` for **outreach prospects** (`out`), indexed by country, with columns
# `n, calls, rate, ci_low, ci_high, lift`, where `lift = rate / overall outreach first-call rate`.
# Countries with **fewer than 30 rows** must be pooled into a single `"Other"` row *before* grouping.
# Sort by `n`, largest first.

# %%
# BEGIN SOLUTION
counts = out.country.value_counts()
group = out.country.where(out.country.map(counts) >= 30, "Other")
country_tbl = out.groupby(group).first_call.agg(n="size", calls="sum")
country_tbl["rate"] = country_tbl.calls / country_tbl.n
ci = [wilson(int(k), int(n)) for k, n in zip(country_tbl.calls, country_tbl.n)]
country_tbl["ci_low"] = [c[0] for c in ci]
country_tbl["ci_high"] = [c[1] for c in ci]
country_tbl["lift"] = country_tbl.rate / out.first_call.mean()
country_tbl = country_tbl.sort_values("n", ascending=False)
#> country_tbl = ...
# END SOLUTION
country_tbl.round(3)

# %%
checks.country_table(country_tbl, clean)

# %%
# A forest plot: each country's rate with its interval, against the overall rate.
t = country_tbl.sort_values("rate")
fig, ax = plt.subplots(figsize=(7, 0.32 * len(t) + 1))
ax.errorbar(t.rate, range(len(t)), xerr=[t.rate - t.ci_low, t.ci_high - t.rate], fmt="o", color="#257de0", ecolor="#9c9c9c")
ax.axvline(out.first_call.mean(), color="#f47230", ls="--", label="overall rate")
ax.set_yticks(range(len(t)), [f"{i} (n={n})" for i, n in zip(t.index, t.n)])
ax.set_xlabel("first-call rate"); ax.legend(); ax.set_title("First-call rate by country, 95% Wilson CI")
plt.show()

# %% [markdown]
# ## Task 4 — Is there any association at all?
#
# Compute **Cramér's V** between the pooled country and `first_call` on the outreach population:
# a chi-square test on the contingency table (`correction=False`), then
# $V = \sqrt{\chi^2 / (n\,(\min(r, c) - 1))}$.

# %%
# BEGIN SOLUTION
table = pd.crosstab(group, out.first_call)
chi2 = chi2_contingency(table, correction=False)[0]
v = math.sqrt(chi2 / (table.values.sum() * (min(table.shape) - 1)))
#> v = ...
# END SOLUTION
print(f"Cramér's V = {v:.3f}")

# %%
checks.cramers_v(v, clean)

# %% [markdown]
# **Question.** V is "small" (≈ 0.1) yet a few countries show 5–7× lift. How can both be true, and which matters for a
# targeting rule?

# %% [markdown] solution
# *Model answer:* V summarises the association over the **whole** population. Most prospects are in a few large countries
# that convert near the base rate, so the overall association is weak even if a handful of small countries convert far
# better. For a targeting rule the small high-lift groups are what matter, *if* they are real and *if* they will still be
# contacted. Modules 08–09 show that both conditions fail for the best-looking countries.

# %% [markdown]
# ## Task 5 — Drift
#
# Build `by_quarter` for outreach prospects **with a first-contact date**: index `contact_quarter`, columns `n, calls, rate`.
# Then plot the rate per quarter.

# %%
# BEGIN SOLUTION
d = out[out.first_contact.notna()]
by_quarter = d.groupby("contact_quarter").first_call.agg(n="size", calls="sum")
by_quarter["rate"] = by_quarter.calls / by_quarter.n
#> by_quarter = ...
# END SOLUTION
by_quarter

# %%
checks.quarter_table(by_quarter, clean)
ax = by_quarter.rate.plot(marker="o", color="#257de0", figsize=(7, 3), title="First-call rate by first-contact quarter")
ax.set_ylabel("rate"); plt.show()

# %% [markdown]
# **Question.** The rate falls steadily from late 2020. Two explanations compete: (a) **right-censoring**, where recent
# prospects haven't had time to be called yet, and (b) **real drift**, where the process or the lists changed. The median time from
# contact to first call is 9 days. Which explanation does that favour, and what must the train/validation/test split do as a result?

# %% [markdown] solution
# *Model answer:* with a 9-day median lag, cohorts from 2021 Q3–Q4 had months to convert, so censoring explains at most the
# last quarter. The decline is mostly **real drift**. The split must therefore be **chronological** (train on earlier
# contacts, test on later ones) so that evaluation faces the same drift deployment would. A random split would mix periods
# and overstate performance. Module 03 builds that split, and Module 04 measures how much drift costs.
