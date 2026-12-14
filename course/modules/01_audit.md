# Module 01 — Auditing a raw CRM export

**Time:** ~2 h · **Pipeline step:** 01 · **Exercises:** [`exercises/01_audit.ipynb`](../exercises/01_audit.ipynb) · Prev: [00](00_orientation.md) · Next: [02](02_eda.md)

## Why this module

Every later number in this project depends on how a handful of ambiguous cells are read: a `0000-00-00`, a "no" in a date
column, a year that runs to 2042. An audit reads the file **exactly as delivered**, counts every oddity, and turns each one
into either a parsing rule or a question for the business. Nothing is cleaned here; cleaning without an audit hides problems.

## Learning objectives

- Load a spreadsheet without letting the loader silently "fix" values, and snapshot it immutably.
- Classify every cell of a date column into a small set of statuses, and know what each implies.
- Detect artefacts that pass type checks, like Excel drag-fill dates.
- Show that "missing" can mean "not recorded" rather than "no".
- Spot target leakage with simple conditional tables.

## Read first

| What | Where |
|---|---|
| Loader and parsing rules | [`src/sales_reinforcer/raw.py`](../../src/sales_reinforcer/raw.py): `load_raw`, `parse_date`, `event_dates`, `normalize_country` |
| The audit script | [`scripts/audit_crm.py`](../../scripts/audit_crm.py) |
| The audit report | [`reports/audit/data_audit.md`](../../reports/audit/data_audit.md), especially §2 *Key findings* and §10 *Questions for the business* |
| Decisions it produced | [`configs/preprocessing.json`](../../configs/preprocessing.json) |

## Core ideas

### 1. Snapshot, checksum, read-only

The audit copies the export to `data/raw/` and records its SHA-256 in a manifest. From then on every step reads the
snapshot, so "the data changed" is detectable rather than mysterious. This is the first link in a **provenance chain**
that ends in Module 09's checksum-verified freeze.

### 2. A status for every value

`parse_date` never returns just a date. It returns `(date | None, status)`, with the status one of
`valid · text_date · empty · placeholder · explicit_no · excel_error · invalid`. Counting statuses per column (Task 1) is the
fastest way to see how a column was actually used. For example, only *platform sign-up* contains the word "no": the team
recorded negatives there and nowhere else.

### 3. Artefacts that type-check

`Last Contact` contains text dates like `06.01.2021 … 06.01.2042`: someone dragged a cell down and Excel incremented
the year. They parse perfectly. The rule that catches them is semantic: **no text date may be later than the latest genuine
date in the file.** 42 cells are reclassified as `implausible` (Task 3).

### 4. Missing ≠ no

213 prospects have a demo, survey or platform sign-up but **no First Call date**. So an empty First Call means "no call
*recorded*". Treating it as "no call" would make the label partly about record-keeping. The project's response, in Module 03:
model the funnel steps as independent recorded events, and define the first-call label only on the outreach population,
within a window.

### 5. Leakage, found by asking "when is this known?"

| Column | Why it leaks |
|---|---|
| `Stage` | Literally contains "subscribed already" |
| `Account Manager assigned` | Assigned around or after subscription; present for 94% of subscribers |
| `Did sign up to the platform` | Precedes 96% of subscriptions, so it's a near-duplicate of the target |

These go into `EXCLUDED` in `preprocess.py`, with reasons, and a test asserts they never appear as features.

## What the project found

- 11,810 physical rows → **11,032 records** (778 blank rows dropped); 13 columns.
- **Subscription is very rare:** 47 valid dates (0.43%) plus one placeholder. First call: 441 (4.0%).
- Demo and survey were only collected **from 2021-08-31**: their absence before that is structural, not a negative.
- Rows with an **empty `Status`** convert at 3.1% vs 0.22%, which suggests a separate, likely inbound population.
- Country needed normalisation: 103 raw values → 77, plus an ambiguous `ca` (Canada or California?) sent to `Unknown`.
- Ten questions for the business (§10), e.g. what the placeholder subscriber is, how inbound is defined, and what follow-up window counts.

## Pitfalls

- Letting `pd.read_excel` coerce types and losing the distinction between a real date and text.
- Dropping "bad" rows during the audit: you lose the evidence for the decision.
- Writing a parsing rule in a notebook. Put it in `raw.py` so every step reads the data identically.

## Exercises

[`exercises/01_audit.ipynb`](../exercises/01_audit.ipynb):

1. Profile parse statuses per date column.
2. Re-implement `parse_date` to match exactly on all 88,256 date cells.
3. Detect the drag-fill artefacts.
4. Count "reached a later step without a recorded first call".
5. Build a leakage table and decide what to exclude.

## Check your understanding

1. Why is the placeholder subscriber treated as **positive** but flagged, rather than dropped?
   <details><summary>Answer</summary>The rest of the row (Stage "subscribed already", a first call) says they subscribed; only the date is unknown. Dropping them loses one of only 48 positives; counting them silently hides an assumption. The decision is marked <em>provisional</em> in <code>configs/preprocessing.json</code> and the row carries <code>subscribed_date_unknown</code>.</details>
2. The audit found that platform sign-up is dated *before* the first call in 57 of 237 rows. What does that imply for modelling the funnel as ordered stages?
   <details><summary>Answer</summary>The order isn't reliable, so "stage position" features would encode recording quirks. Treat steps as independent recorded events (flags), which is what Module 03 does.</details>
3. Name a check that would catch the drag-fill problem in a *future* export automatically.
   <details><summary>Answer</summary>Assert that no parsed date exceeds the latest Excel-typed date, or the export date. More generally: dates must fall inside the observation window, and event dates must be ≥ first contact, with violations counted and flagged.</details>

## Going further

- Read §6 *Observation window and censoring* of the audit report. It sets up the label window in Module 03.
- Look at `tests/test_preprocess.py`: several tests pin parsing behaviour on hand-made edge cases.
