# %% [markdown]
# # Module 01 · Exercises — Auditing a raw CRM export
#
# **Goal:** learn to read a messy export *exactly as delivered* before cleaning anything, and to spot
# the problems that would silently break a model: placeholder values, drag-fill artefacts, "missing ≠ no",
# and target leakage.
#
# **Reference code:** `src/sales_reinforcer/raw.py`, `scripts/audit_crm.py` · **Report:** `reports/audit/data_audit.md`
#
# Work through the tasks in order. Each task ends with a check cell; run it to see ✅ or a hint.
#
# > **Confidential data.** This notebook reads the real CRM. Work on a copy in `course/work/` (git-ignored) and
# > never commit a notebook with outputs that show prospect rows.

# %%
import sys, warnings
from pathlib import Path
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "src" / "sales_reinforcer").is_dir())
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "course" / "exercises")]
warnings.filterwarnings("ignore")

from datetime import datetime
import numpy as np
import pandas as pd
import checks
from sales_reinforcer import raw

headers, rows, meta = raw.load_raw(ROOT / "data" / "raw" / "SalesCRM.xlsx")
print(f"{meta['physicalRows']:,} physical rows · {meta['blankRows']:,} blank · {len(rows):,} records · {len(headers)} columns")
print(headers)

# %% [markdown]
# ## Task 1 — Profile the date columns
#
# Excel stores a "date" cell in several ways: a real date, text that looks like a date, an error such as `#VALUE!`,
# a placeholder such as `0000-00-00`, or the word "no". `raw.parse_date(v)` returns `(datetime | None, status)`.
#
# Build `status_counts`: a DataFrame with **one row per date column** (`raw.DATE_COLUMNS`) and **one column per status**,
# holding how many cells of that column have that status.

# %%
# BEGIN SOLUTION
status_counts = pd.DataFrame({
    c: pd.Series([raw.parse_date(r[headers.index(c)])[1] for r in rows]).value_counts()
    for c in raw.DATE_COLUMNS
}).T.fillna(0).astype(int)
#> status_counts = ...
# END SOLUTION
status_counts

# %%
checks.status_counts(status_counts, headers, rows)

# %% [markdown]
# **Question.** Which column has the most `explicit_no` values, and what does that tell you about how the sales team
# used that column compared with the others?

# %% [markdown] solution
# *Model answer:* `Did sign up to the platform` is the only column with `explicit_no` values (127). The team typed "no" there,
# while every other event column is simply left empty when nothing happened. So an empty cell means different things in
# different columns, which is why parsing rules belong in one shared function (`raw.parse_date`) rather than being
# re-implemented in each notebook.

# %% [markdown]
# ## Task 2 — Write the date parser yourself
#
# Implement `my_parse_date(v)` so that it returns **exactly** what `raw.parse_date` returns on every raw date cell,
# without reading `raw.parse_date` first. The statuses are:
#
# | status | when |
# |---|---|
# | `empty` | `v is None` |
# | `valid` | `v` is already a `datetime` |
# | `excel_error` | the text is one of `raw.EXCEL_ERRORS` |
# | `placeholder` | the text is one of `raw.PLACEHOLDER_DATES` |
# | `explicit_no` | lower-cased text is one of `raw.NEGATIVE_TOKENS` |
# | `text_date` | text parses with `%d.%m.%Y`, `%Y-%m-%d` or `%d/%m/%Y` (try them in that order) |
# | `invalid` | anything else, e.g. `2021-13-12` |
#
# Strip whitespace from text before testing it. Return `(None, status)` for every status except `valid` and `text_date`.

# %%
def my_parse_date(v):
    # BEGIN SOLUTION
    if v is None:
        return None, "empty"
    if isinstance(v, datetime):
        return v, "valid"
    s = str(v).strip()
    if s in raw.EXCEL_ERRORS:
        return None, "excel_error"
    if s in raw.PLACEHOLDER_DATES:
        return None, "placeholder"
    if s.lower() in raw.NEGATIVE_TOKENS:
        return None, "explicit_no"
    for fmt in ("%d.%m.%Y", "%Y-%m-%d", "%d/%m/%Y"):
        try:
            return datetime.strptime(s, fmt), "text_date"
        except ValueError:
            pass
    return None, "invalid"
    # END SOLUTION

# %%
checks.parse_date(my_parse_date, headers, rows)

# %% [markdown]
# ## Task 3 — Find the drag-fill artefacts
#
# Some `Last Contact` cells hold text dates such as `06.01.2021, 06.01.2022 … 06.01.2042`: someone dragged a cell down
# in Excel and it auto-incremented the year. They parse as perfectly good `text_date`s, so the parser alone cannot catch them.
#
# The project's rule: a **text** date later than the **latest genuine Excel-typed date anywhere in the file** is implausible.
# Count how many cells (across all date columns) that rule flags. Use your `my_parse_date` or `raw.parse_date`.

# %%
# BEGIN SOLUTION
parsed = [[raw.parse_date(r[headers.index(c)]) for c in raw.DATE_COLUMNS] for r in rows]
ceiling = max(d for row in parsed for d, s in row if s == "valid")
n_implausible = sum(1 for row in parsed for d, s in row if s == "text_date" and d > ceiling)
print("latest genuine date:", ceiling.date(), "· implausible text dates:", n_implausible)
#> n_implausible = ...
# END SOLUTION

# %%
checks.implausible_count(n_implausible, headers, rows)

# %% [markdown]
# ## Task 4 — Missing does not mean "no"
#
# The natural reading of an empty `First Call` cell is "this prospect was never called". Test that reading: count prospects
# with **no First Call date** who nevertheless reached a **later** step: a demo, a survey or a platform sign-up.
#
# Use `raw.event_dates(headers, rows)`: per row, a dict `column → (date | None, status)`.

# %%
ev = raw.event_dates(headers, rows)
later = ["Signed up for a demo", "Filled in customer survey", "Did sign up to the platform"]
# BEGIN SOLUTION
n_missing_call = sum(e["First Call"][0] is None and any(e[c][0] is not None for c in later) for e in ev)
#> n_missing_call = ...
# END SOLUTION
n_missing_call

# %%
checks.missing_first_call(n_missing_call, headers, rows)

# %% [markdown]
# **Question.** If you trained a model with "First Call is empty" as the negative class, what exactly would it learn?
# How did the project label first calls instead (see `make_outreach_first_call` in `src/sales_reinforcer/preprocess.py`)?

# %% [markdown] solution
# *Model answer:* it would learn partly "was the call *recorded*" rather than "did a call happen", so any process that
# affects record-keeping (team, period, inbound vs outreach) leaks into the label. The project restricts the label to the
# **outreach** population, defines a positive as a call within a 180-day window of first contact, censors contacts too
# recent to have had 180 days of follow-up, and treats the funnel steps as independent recorded events, not a strict sequence.

# %% [markdown]
# ## Task 5 — Sniff out target leakage
#
# A column **leaks** the target if it is recorded at or after the outcome, or is a near-copy of it. For the subscription
# target, build `leak_table` with one row per candidate column and these columns:
#
# - `present`: number of prospects where the column has a value,
# - `p_subscribed_if_present`: subscription rate among them,
# - `share_of_subscribers_with_it`: share of all subscribers that have it.
#
# A prospect is a subscriber if `Subscribed` has a date **or** the placeholder `0000-00-00` (see `configs/preprocessing.json`).
# For `Stage`, "present" means the text is `subscribed already`.

# %%
sub = np.array([e["Subscribed"][0] is not None or e["Subscribed"][1] == "placeholder" for e in ev])
stage = np.array([r[headers.index("Stage")] == "subscribed already" for r in rows])
candidates = {
    "Stage = subscribed already": stage,
    "Account Manager assigned": np.array([e["Account Manager assigned"][0] is not None for e in ev]),
    "Did sign up to the platform": np.array([e["Did sign up to the platform"][0] is not None for e in ev]),
    "Signed up for a demo": np.array([e["Signed up for a demo"][0] is not None for e in ev]),
    "First Call": np.array([e["First Call"][0] is not None for e in ev]),
}
# BEGIN SOLUTION
leak_table = pd.DataFrame({
    name: {"present": int(m.sum()),
           "p_subscribed_if_present": sub[m].mean(),
           "share_of_subscribers_with_it": m[sub].mean()}
    for name, m in candidates.items()
}).T
#> leak_table = ...
# END SOLUTION
print(f"{sub.sum()} subscribers, base rate {sub.mean():.2%}")
leak_table.round(3)

# %%
for name, m in candidates.items():
    checks.close(leak_table.loc[name, "p_subscribed_if_present"], sub[m].mean(), f"P(subscribed | {name})")

# %% [markdown]
# **Question.** All five columns are strongly associated with subscribing. Which would you **exclude** from a model that
# predicts subscription, and which might you keep *as an activity to analyse* (not as a predictor)? Then compare your answer
# with `EXCLUDED` in `src/sales_reinforcer/preprocess.py`.

# %% [markdown] solution
# *Model answer:* exclude `Stage` (it literally contains the outcome), `Account Manager assigned` (assigned around or after
# subscription: post-outcome), and platform sign-up (precedes 96% of subscriptions: a near-duplicate of the target).
# First call and demo are earlier funnel steps; they are kept, but only in the **activity** workflow, analysed as
# associations, never as "who to contact" inputs. Every subscriber had a first call, so it is close to a precondition.
#
# The general test is **decision time**: a feature may be used for a decision only if it is known when the decision is made.
