# Sales Reinforcer — Step 01 data audit

Generated 2026-11-30T12:49:37+00:00 by `scripts/audit_crm.py` from the raw export. No cleaning is applied here; every number describes the file exactly as delivered.

## 1. Source and shape

| Item | Value |
|---|---|
| Raw snapshot | `data/raw/SalesCRM.xlsx` (read-only) |
| SHA-256 | `dec7111d75fd1d11a31bce8582323a907ef1e60d7a56b2db03ad8c35d321e403` |
| Sheets | CRM |
| Physical rows (excl. header) | 11,810 |
| Blank rows dropped | 778 |
| Rows shorter than header | 1 |
| **Records** | **11,032** |
| Columns | 13 |

Loader warnings: `Cell K355 is marked as a date but the serial value 6691845.0 is outside the limits for dates. The cell will be treated as an error.`

## 2. Key findings

1. **Subscription is rare: 47 valid dates in 11,032 records (0.43%)**, plus one `0000-00-00` placeholder. First call has 441 positives (4.0%).
2. **Missing First Call means 'not recorded', not 'no call'.** 213 rows reached a later step (demo, survey, platform) with no First Call date. The funnel is also not strictly ordered: platform sign-up is dated before the first call in 57 of 237 rows that have both.
3. **Demo and survey were only collected from 2021-08-31.** Earlier rows cannot have them, so their absence before that date is structural, not a negative signal.
4. **Empty `Status` rows convert at 3.1% vs 0.22%** for rows in the outreach sequence; only 217 of 803 have a First Contact date. These look like inbound or manually added customers, not outreach prospects.
5. **Leakage confirmed:** `Stage` contains 'subscribed already'; `Account Manager assigned` is dated after subscription in 11 of 44 cases and present for 94% of subscribers.
6. **Country needs normalisation:** 103 raw values → 77 (case variants of USA/UK, cities, demonyms, invalid entries).
7. **Observation window 2020-03-10 → 2022-04-28.** Median 129 days (p90 274) from first contact to subscription, but only 22 of 47 subscribers have a First Contact date. 2,472 contacts were made within that p90 of the end, so recent cohorts are right-censored.
8. **Date quality:** 778 blank rows; 31 dates stored as text; 42 implausible future text dates in `Last Contact` (Excel drag-fill runs such as 06.01.2021 … 06.01.2042, excluded); 2 impossible date(s) (`2021-13-12`); 1 `#VALUE!` error cell.

## 3. Targets

| Target | Column | Positives | Prevalence | Notes |
|---|---|---|---|---|
| Subscription (primary) | `Subscribed` | 47 valid dates (+1 placeholder) | 0.43% | Empty = not subscribed. Placeholder `0000-00-00` on ID 7889 (Stage 'subscribed already', has first call). |
| First call (secondary) | `First Call` | 441 | 4.00% | Empty = no call *recorded*; see §5. |

`Stage = subscribed already` agrees with a `Subscribed` value on 44 rows; 2 rows have the stage but no date, 4 have a date with another/empty stage.

## 4. Column profile

Full detail in `data_dictionary.csv`.

| Column | Non-null | Missing | Distinct | Issues |
|---|---|---|---|---|
| ID | 11,032 | 0.0% | 11032 | — |
| Country | 10,141 | 8.1% | 103 | 5 whitespace variants; 103 raw → 93 trimmed/lower-cased |
| Education | 7,429 | 32.7% | 30 | — |
| First Contact | 10,317 | 6.5% | 346 | invalid=1 |
| Last Contact | 10,722 | 2.8% | 450 | text_date=31, implausible=42, invalid=1 |
| Status | 10,229 | 7.3% | 3 | — |
| Stage | 944 | 91.4% | 6 | — |
| First Call | 441 | 96.0% | 242 | — |
| Signed up for a demo | 283 | 97.4% | 125 | — |
| Filled in customer survey | 184 | 98.3% | 97 | — |
| Did sign up to the platform | 423 | 96.2% | 189 | explicit_no=127, excel_error=1 |
| Account Manager assigned | 71 | 99.4% | 52 | — |
| Subscribed | 48 | 99.6% | 44 | placeholder=1 |

## 5. Funnel and event semantics

Share of rows that also have column *B*, given they have the step in the row:

| Has step ↓ / also has → | n | First Call | Demo | Survey | Platform | Acct mgr | Subscribed |
|---|---|---|---|---|---|---|---|
| First Call | 441 | — | 26% | 26% | 54% | 16% | 11% |
| Demo | 283 | 41% | — | 65% | 31% | 17% | 11% |
| Survey | 184 | 61% | 100% | — | 47% | 26% | 17% |
| Platform | 295 | 80% | 30% | 29% | — | 23% | 15% |
| Acct mgr | 71 | 97% | 66% | 66% | 97% | — | 62% |
| Subscribed | 47 | 100% | 68% | 68% | 96% | 94% | — |

Date ordering checks (rows with both dates):

| Expected order | Both dated | Out of order | Same day |
|---|---|---|---|
| First Contact → Last Contact | 10294 | 3 | 8586 |
| First Contact → First Call | 328 | 14 | 3 |
| Signed up for a demo → First Call | 115 | 10 | 9 |
| First Call → Did sign up to the platform | 237 | 57 | 151 |
| Did sign up to the platform → Subscribed | 45 | 0 | 2 |
| First Call → Subscribed | 47 | 1 | 0 |
| Filled in customer survey → Subscribed | 32 | 0 | 0 |
| Account Manager assigned → Subscribed | 44 | 11 | 3 |

**213 rows have a later funnel step but no First Call date** (Signed up for a demo: 96; Signed up for a demo + Filled in customer survey: 59; Did sign up to the platform: 44; Signed up for a demo + Filled in customer survey + Did sign up to the platform: 11; Signed up for a demo + Filled in customer survey + Did sign up to the platform + Account Manager assigned: 1; Signed up for a demo + Did sign up to the platform: 1; Did sign up to the platform + Account Manager assigned: 1).

First date recorded per column (columns that start late were not collected before that date):

| Column | First recorded |
|---|---|
| First Contact | 2020-03-10 |
| Last Contact | 2020-03-10 |
| First Call | 2020-06-19 |
| Signed up for a demo | 2021-08-31 |
| Filled in customer survey | 2021-09-01 |
| Did sign up to the platform | 2020-07-07 |
| Account Manager assigned | 2020-11-11 |
| Subscribed | 2020-09-15 |

By `Stage`:

| Stage | Rows | First call | Demo | Subscribed |
|---|---|---|---|---|
| (empty) | 10088 | 142 | 242 | 4 |
| not interested | 626 | 42 | 0 | 0 |
| interested | 141 | 127 | 2 | 0 |
| declined/canceled call | 65 | 43 | 7 | 0 |
| subscribed already | 46 | 46 | 30 | 44 |
| did not join the call | 38 | 37 | 2 | 0 |
| do not contact | 28 | 4 | 0 | 0 |

By `Status` (outreach sequence):

| Status | Rows | Has first contact | First call | Subscribed | Subscription rate |
|---|---|---|---|---|---|
| (empty) | 803 | 217 | 127 | 25 | 3.11% |
| 1st message | 8500 | 8409 | 85 | 10 | 0.12% |
| 2nd message | 908 | 892 | 177 | 11 | 1.21% |
| 3rd message | 821 | 798 | 52 | 2 | 0.24% |

## 6. Observation window and censoring

| Item | Value |
|---|---|
| All event dates | 2020-03-10 → 2022-04-28 |
| First contact | 2020-03-10 → 2022-04-21 |
| Subscribers with a First Contact date | 22 of 47 |
| Days first contact → subscription | n=22, median 129.0, p90 274, max 335, negative 1 |
| Days first contact → first call | n=328, median 9.0, p90 142, negative 14 |
| Contacts made within p90 of end (possibly not yet converted) | 2,472 |

By first-contact quarter:

| Cohort | Contacts | First calls | Subscribed | Sub. rate |
|---|---|---|---|---|
| 2020-Q1 | 25 | 0 | 0 | 0.00% |
| 2020-Q2 | 108 | 17 | 1 | 0.93% |
| 2020-Q3 | 7 | 0 | 0 | 0.00% |
| 2020-Q4 | 535 | 49 | 1 | 0.19% |
| 2021-Q1 | 4347 | 169 | 5 | 0.12% |
| 2021-Q2 | 2540 | 64 | 12 | 0.47% |
| 2021-Q3 | 622 | 11 | 1 | 0.16% |
| 2021-Q4 | 730 | 6 | 1 | 0.14% |
| 2022-Q1 | 1086 | 12 | 1 | 0.09% |
| 2022-Q2 | 316 | 0 | 0 | 0.00% |

## 7. Identifiers and duplicates

| Check | Result |
|---|---|
| Missing IDs | 0 |
| Non-integer IDs | 0 |
| Duplicate IDs | 0 |
| ID range | 1–11793 |
| Gaps in ID sequence | 761 |
| Rows identical to another on every non-ID column | 7,945 |

The file has no person-level identifier (name, email), so true duplicate prospects cannot be detected. Identical non-ID rows are expected: bulk outreach on the same day to e.g. `USA`, no education, `1st message` produces identical records. They are **not** treated as duplicates.

## 8. Country values

103 raw values → 77 after the proposed mapping (75 rows affected). 55 countries have fewer than 20 rows (223 rows in total). Proposed mapping (to confirm, applied in step 03):

| Raw value | Rows | Proposed action |
|---|---|---|
| `Usa` | 26 | → USA |
| `usa` | 10 | → USA |
| `-` | 10 | invalid → Unknown |
| `Czechia (Czech Republic)` | 3 | → Czechia |
| `Dubai` | 3 | → United Arab Emirates |
| `Uk` | 2 | → UK |
| `England` | 2 | → UK |
| `Full time` | 1 | invalid → Unknown |
| `Chuang` | 1 | invalid → Unknown |
| `Seoul` | 1 | → South Korea |
| `uSA` | 1 | → USA |
| `Singapore ` | 1 | trim whitespace → Singapore |
| `canada` | 1 | → Canada |
| `Nottingham` | 1 | → UK |
| `CA ` | 1 | ambiguous: Canada or California (USA)? — mapped to Unknown until confirmed |
| `CA` | 1 | ambiguous: Canada or California (USA)? — mapped to Unknown until confirmed |
| `Georgia ` | 1 | trim whitespace → Georgia |
| `Luxembourg ` | 1 | trim whitespace → Luxembourg |
| `Bulgaria & UK` | 1 | multiple countries → Unknown (or first listed) |
| `Australia ` | 1 | trim whitespace → Australia |
| `Greek` | 1 | → Greece |
| `California` | 1 | → USA |
| `Philadelphia` | 1 | → USA |
| `Russia&Ukraine` | 1 | multiple countries → Unknown (or first listed) |
| `Korea` | 1 | → South Korea |
| `Vietnamese` | 1 | → Vietnam |

## 9. Dashboard import check (`tawala.sqlite`)

| Quantity | Dashboard | Raw file |
|---|---|---|
| Rows | 11032 | 11032 |
| Subscribed | 48 | 47 dated (+ placeholder → 48) |
| Platform sign-up | 295 | 295 |
| First call | 441 | 441 |

- Import maps Stage/Status to dashboard status 'aceptada' for both 'interested' and 'subscribed already' — that status must never be used as a subscription target.

## 10. Questions for the business (blocking for step 03)

1. Is ID 7889 (`Subscribed = 0000-00-00`, Stage 'subscribed already') a real subscriber with an unknown date?
2. Does an empty `First Call` mean no call happened, or only that it was not logged? (Data suggests the latter for at least 213 rows.)
3. Who are the prospects with empty `Status` — inbound sign-ups, referrals, or manual entries? Should they be excluded from the outreach analysis?
4. Was the demo/survey step introduced in late August 2021? Should the activity analysis be limited to contacts after that date?
5. What is the intended stage order (call → demo → platform → subscribe)? Platform sign-up precedes the first call in about a quarter of the rows that have both.
6. Can the `Last Contact` drag-fill runs (e.g. 06.01.2021 … 06.01.2042) be corrected from the source CRM?
7. What do Education codes B1–B30 mean, and is any ordering between them meaningful?
8. Does `CA` mean Canada or California? Confirm the other proposed country mappings.
9. What observation window should define 'did not subscribe' (e.g. 90 days after first contact)?
10. Does `2021-13-12` (First Contact) mean 13 Dec 2021?
