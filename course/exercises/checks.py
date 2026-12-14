"""Self-checks for the Sales Reinforcer course exercises.

Every check compares your answer with the project's own implementation in
src/sales_reinforcer/, computed live on the same data, so the checks stay valid if
the data snapshot or a decision in configs/ changes. A passing check prints a line
starting with ✅; a failing one raises AssertionError with a hint.

You may read this file, but try the exercise first: the checks show *what* the
answer should be, not how to get there.
"""

from __future__ import annotations

import math
from typing import Callable

import numpy as np
import pandas as pd


# ── Generic helpers ──────────────────────────────────────────────────

def ok(msg: str) -> None:
    print(f"✅ {msg}")


def that(cond: bool, msg: str, hint: str = "") -> None:
    if not cond:
        raise AssertionError(f"{msg}" + (f"\n   Hint: {hint}" if hint else ""))


def close(got, want, name: str, tol: float = 1e-9, hint: str = "") -> None:
    that(got is not None, f"{name}: you returned None", hint)
    g, w = float(got), float(want)
    that((math.isnan(g) and math.isnan(w)) or abs(g - w) <= tol * max(1.0, abs(w)),
         f"{name}: got {g:.6g}, expected {w:.6g}", hint)
    ok(f"{name} = {g:.6g}")


def frame_equal(got: pd.DataFrame, want: pd.DataFrame, name: str, tol: float = 1e-9, hint: str = "") -> None:
    that(isinstance(got, pd.DataFrame), f"{name}: expected a DataFrame, got {type(got).__name__}", hint)
    missing = [c for c in want.columns if c not in got.columns]
    that(not missing, f"{name}: missing columns {missing}", hint)
    g = got[want.columns].sort_index()
    w = want.sort_index()
    that(list(map(str, g.index)) == list(map(str, w.index)),
         f"{name}: index differs.\n   got:      {list(g.index)[:12]}\n   expected: {list(w.index)[:12]}", hint)
    for c in w.columns:
        a, b = g[c].to_numpy(), w[c].to_numpy()
        if np.issubdtype(np.asarray(b).dtype, np.number):
            same = np.allclose(a.astype(float), b.astype(float), rtol=tol, atol=tol, equal_nan=True)
        else:
            same = (a == b).all()
        that(same, f"{name}: column '{c}' differs", hint)
    ok(f"{name}: {len(w)} rows × {len(w.columns)} columns match")


# ── Module 01: audit ─────────────────────────────────────────────────

def _raw_date_values(headers, rows):
    from sales_reinforcer.raw import DATE_COLUMNS
    idx = [headers.index(c) for c in DATE_COLUMNS]
    return [r[i] for r in rows for i in idx]


def parse_date(fn: Callable, headers, rows) -> None:
    from sales_reinforcer.raw import parse_date as ref
    values = _raw_date_values(headers, rows)
    bad = []
    for v in values:
        want, got = ref(v), fn(v)
        if tuple(got) != tuple(want):
            bad.append((v, got, want))
    that(not bad, f"{len(bad)} of {len(values):,} raw date cells parse differently. First few (value, yours, expected):\n   "
         + "\n   ".join(map(repr, bad[:5])), "check the order of the tests: error cells, placeholders, 'no' tokens, then text formats.")
    ok(f"all {len(values):,} raw date cells parse identically")


def status_counts(got: pd.DataFrame, headers, rows) -> None:
    from sales_reinforcer.raw import DATE_COLUMNS, parse_date as ref
    rec = {c: pd.Series([ref(r[headers.index(c)])[1] for r in rows]).value_counts() for c in DATE_COLUMNS}
    want = pd.DataFrame(rec).T.fillna(0).astype(int)
    frame_equal(got.fillna(0).astype(int), want, "status counts", hint="rows = date columns, columns = parse statuses")


def implausible_count(got: int, headers, rows) -> None:
    from sales_reinforcer.raw import event_dates
    want = sum(s == "implausible" for e in event_dates(headers, rows) for _, s in e.values())
    that(int(got) == want, f"got {got} implausible text dates, expected {want}",
         "the ceiling is the latest date among cells Excel stored as real dates (status 'valid') in ANY date column.")
    ok(f"{want} implausible drag-fill dates found")


def missing_first_call(got: int, headers, rows) -> None:
    from sales_reinforcer.raw import event_dates
    later = ["Signed up for a demo", "Filled in customer survey", "Did sign up to the platform"]
    want = sum(e["First Call"][0] is None and any(e[c][0] is not None for c in later) for e in event_dates(headers, rows))
    that(int(got) == want, f"got {got}, expected {want}", "use the parsed dates (None = no event), after event_dates().")
    ok(f"{want} prospects reached a later step with no First Call recorded")


# ── Module 02: EDA ───────────────────────────────────────────────────

def wilson(fn: Callable) -> None:
    from sales_reinforcer.workflows import wilson as ref
    for k, n in [(0, 10), (3, 10), (10, 10), (12, 41), (134, 366), (1, 1000), (0, 0)]:
        g, w = fn(k, n), ref(k, n)
        that(np.allclose(g, w), f"wilson({k}, {n}) = {g}, expected {w}",
             "n = 0 should return (0.0, 1.0); clip the bounds to [0, 1].")
    ok("wilson() matches on 7 cases, including k = 0, k = n and n = 0")


def segment_table(clean: pd.DataFrame, col: str, min_n: int = 30) -> pd.DataFrame:
    """Reference: first-call rate by `col` among outreach prospects, small groups pooled."""
    from sales_reinforcer.workflows import wilson as w
    d = clean[~clean.is_inbound]
    counts = d[col].value_counts()
    group = d[col].where(d[col].map(counts) >= min_n, "Other")
    g = d.groupby(group).first_call.agg(n="size", calls="sum")
    g["rate"] = g.calls / g.n
    ci = [w(int(k), int(n)) for k, n in zip(g.calls, g.n)]
    g["ci_low"], g["ci_high"] = [c[0] for c in ci], [c[1] for c in ci]
    g["lift"] = g.rate / d.first_call.mean()
    g.index.name = col
    return g.sort_values("n", ascending=False)


def country_table(got: pd.DataFrame, clean: pd.DataFrame) -> None:
    frame_equal(got, segment_table(clean, "country"), "country table",
                hint="outreach prospects only (~is_inbound); pool countries with < 30 rows into 'Other' BEFORE grouping.")


def cramers_v(got: float, clean: pd.DataFrame) -> None:
    from scipy.stats import chi2_contingency
    d = clean[~clean.is_inbound]
    counts = d.country.value_counts()
    grp = d.country.where(d.country.map(counts) >= 30, "Other")
    t = pd.crosstab(grp, d.first_call)
    chi2 = chi2_contingency(t, correction=False)[0]
    want = math.sqrt(chi2 / (t.values.sum() * (min(t.shape) - 1)))
    close(got, want, "Cramér's V (pooled country × first call)", 1e-6,
          "use chi2_contingency(table, correction=False); V = sqrt(chi2 / (n · (min(rows, cols) − 1))).")


def quarter_table(got: pd.DataFrame, clean: pd.DataFrame) -> None:
    d = clean[~clean.is_inbound & clean.first_contact.notna()]
    want = d.groupby("contact_quarter").first_call.agg(n="size", calls="sum")
    want["rate"] = want.calls / want.n
    frame_equal(got, want, "first-call rate by quarter", hint="outreach prospects with a first-contact date; index = contact_quarter.")


# ── Module 03: preprocessing ─────────────────────────────────────────

def chronological_split(fn: Callable, dates: pd.Series) -> None:
    from sales_reinforcer.preprocess import chronological_split as ref
    got, gb = fn(dates)
    want, wb = ref(dates)
    days = dates.dt.normalize()
    straddle = pd.DataFrame({"d": days, "s": got}).groupby("d").s.nunique().gt(1).sum()
    that(straddle == 0, f"{straddle} contact days appear in more than one split", "assign whole days, not rows.")
    that(dict(gb) == dict(wb), f"boundaries {gb}, expected {wb}",
         "boundary = the day whose cumulative share is closest to 0.6 (then 0.8), leaving at least one later day per split.")
    that((got.to_numpy() == want.to_numpy()).all(), "boundaries match but some rows are in the wrong split")
    ok(f"split matches: train ≤ {wb['train_end']} < validation ≤ {wb['validation_end']} < test")


def fit_categories(fn: Callable, train: pd.DataFrame) -> None:
    from sales_reinforcer.preprocess import fit_categories as ref
    for m in (5, 30, 100):
        g, w = fn(train, ["country", "education"], m), ref(train, ["country", "education"], m)
        for c in ("country", "education"):
            that(sorted(g[c]["kept"]) == w[c]["kept"], f"min_count={m}, {c}: kept {sorted(g[c]['kept'])[:8]}…, expected {w[c]['kept'][:8]}…",
                 "keep values with ≥ min_count TRAIN rows, and always keep 'Unknown' if it occurs.")
    ok("fit_categories() matches for min_count 5, 30 and 100")


# ── Module 04: baselines ─────────────────────────────────────────────

def top_k(fn: Callable, y, p) -> None:
    from sales_reinforcer.baselines import top_k_stats as ref
    rng = np.random.default_rng(0)
    cases = [(y, p), (y, np.zeros(len(y))), (y, np.round(p, 2)), (y, rng.random(len(y)))]
    for yy, pp in cases:
        for share in (0.05, 0.10, 0.20):
            that(np.allclose(fn(yy, pp, share), ref(yy, pp, share), equal_nan=True),
                 f"share={share}: got {fn(yy, pp, share)}, expected {ref(yy, pp, share)}",
                 "prospects tied at the cut-off score fill the remaining slots at their MEAN outcome.")
    const = fn(y, np.zeros(len(y)), 0.10)[2]
    that(abs(const - 1) < 1e-9, f"a constant model should have lift 1, got {const:.3f}")
    ok("top_k_stats() matches on real, rounded, random and constant scores; constant model lift = 1")


# ── Module 05: environments ──────────────────────────────────────────

def segment_count(got: int, env) -> None:
    from sales_reinforcer.rl.conditions import count_segments
    want = sum(v for k, v in count_segments(env.conditions, env.max_items).items() if k > 0)
    that(int(got) == want, f"got {got} segments, expected {want}",
         "a segment uses at most one value per feature and at most max_conditions conditions.")
    ok(f"{want} non-empty segments")


# ── Module 06: rewards ───────────────────────────────────────────────

def reward_fn(fn: Callable) -> None:
    from sales_reinforcer.rl.rewards import SegmentReward
    cases = [(41, 12, 1, 4880, 0.0428), (2900, 120, 1, 4880, 0.0428), (366, 134, 2, 4880, 0.0428),
             (20, 10, 1, 4880, 0.0428), (100, 0, 3, 4880, 0.0428)]
    for scale in ("raw", "lift"):
        for m in (30, 50):
            r = SegmentReward(conversion_scale=scale, min_support=m)
            for size, pos, k, n, p0 in cases:
                g, w = fn(size, pos, k, n, p0, scale=scale, min_support=m), r(size, pos, k, n, p0)
                that(abs(g - w) < 1e-9, f"scale={scale}, min_support={m}, segment (size={size}, pos={pos}, K={k}): got {g:.5f}, expected {w:.5f}",
                     "infeasible (size < min_support or K = 0) → −1; lift scale C = ĉ/(ĉ + p₀).")
    ok("reward() matches SegmentReward on 20 cases (raw/lift × min_support 30/50)")


# ── Module 08: workflows ─────────────────────────────────────────────

def confidence(fn: Callable, ranked: pd.DataFrame, train_base: float, val_base: float) -> None:
    bad = []
    for _, r in ranked.iterrows():
        g = fn(r.train_ci_low, train_base, r.val_n, r.val_rate, r.val_ci_low, val_base)
        if g != r.confidence:
            bad.append((r.segment, g, r.confidence))
    that(not bad, f"{len(bad)} segments get a different confidence (segment, yours, expected): {bad[:4]}",
         "significant = train CI low > base; validation is 'untestable' below 30 rows.")
    ok(f"confidence() matches on all {len(ranked)} ranked segments")


# ── Module 09: evaluation ────────────────────────────────────────────

def verdict(fn: Callable) -> None:
    from sales_reinforcer.evaluation import verdict as ref
    cases = [(12, 0, 0.019), (29, 5, 0.019), (140, 13, 0.019), (40, 1, 0.019), (40, 2, 0.019), (101, 9, 0.0041), (500, 9, 0.019)]
    for n, k, b in cases:
        that(fn(n, k, b) == ref(n, k, b), f"verdict(n={n}, k={k}, base={b}) = {fn(n, k, b)!r}, expected {ref(n, k, b)!r}",
             "untestable below 30 test rows; confirmed needs the Wilson lower bound above the base rate.")
    ok(f"verdict() matches on {len(cases)} cases")
