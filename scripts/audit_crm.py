#!/usr/bin/env python3
"""Sales Reinforcer — Step 01: data audit and data dictionary.

Reads the raw CRM export exactly as delivered (no cleaning), preserves an
immutable checksummed copy, and writes:

  reports/audit/data_audit.md        human-readable audit + open questions
  reports/audit/data_dictionary.csv  one row per column
  reports/audit/audit_summary.json   machine-readable findings

Optionally cross-checks the dashboard import (tawala.sqlite) against the raw file.

Usage:
  python scripts/audit_crm.py [--input SalesCRM.xlsx] [--out reports/audit]
                             [--raw-dir data/raw] [--db path/to/tawala.sqlite]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import sqlite3
import stat
import statistics
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

# Shared parsing rules (single source of truth for steps 01–03).
from sales_reinforcer.raw import (  # noqa: E402
    DATE_COLUMNS, EVENT_COLUMNS, EXCEL_ERRORS, NEGATIVE_TOKENS, PLACEHOLDER_DATES, SHEET,
    country_rules, decision, event_dates, kind_of, load_raw, normalize_country, parse_date,
)

_rules = country_rules()
COUNTRY_ALIASES = _rules["aliases"]
COUNTRY_AMBIGUOUS = _rules["ambiguous"]
COUNTRY_INVALID = _rules["invalid"]
COUNTRY_MULTI = _rules["multi"]


# ── Loading ──────────────────────────────────────────────────────────

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot_raw(src: Path, raw_dir: Path) -> dict:
    """Copy the export to data/raw once, read-only, with a checksum manifest.
    If a snapshot already exists it must match byte-for-byte (immutability)."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    dest = raw_dir / src.name
    manifest_path = raw_dir / "MANIFEST.json"
    digest = sha256(src)
    if dest.exists():
        if sha256(dest) != digest:
            raise SystemExit(
                f"Raw snapshot {dest} differs from {src}. The raw copy is immutable — "
                "archive it under a new name before auditing a new export."
            )
        manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    else:
        shutil.copy2(src, dest)
        os.chmod(dest, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)  # 0444
        manifest = {
            "file": dest.name,
            "sha256": digest,
            "bytes": dest.stat().st_size,
            "source": str(src.relative_to(ROOT) if src.is_relative_to(ROOT) else src),
            "snapshotAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return {"path": str(dest.relative_to(ROOT) if dest.is_relative_to(ROOT) else dest), **manifest}


# ── Value classification ─────────────────────────────────────────────

# ── Audit sections ───────────────────────────────────────────────────

def profile_columns(headers, rows, ev):
    n = len(rows)
    profiles = []
    for i, col in enumerate(headers):
        vals = [r[i] for r in rows]
        kinds = Counter(kind_of(v) for v in vals)
        nonnull = [v for v in vals if v is not None]
        p = {
            "column": col,
            "nonNull": len(nonnull),
            "missing": n - len(nonnull),
            "missingRate": (n - len(nonnull)) / n,
            "unique": len({str(v) for v in nonnull}),
            "kinds": dict(kinds),
        }
        if col in DATE_COLUMNS:
            parsed = [e[col] for e in ev]
            status = Counter(s for _, s in parsed)
            dates = [d for d, _ in parsed if d]
            p["dateStatus"] = dict(status)
            p["min"] = min(dates).date().isoformat() if dates else None
            p["max"] = max(dates).date().isoformat() if dates else None
            p["nonDateValues"] = Counter(
                str(v) for v, (_, s) in zip(vals, parsed) if s not in ("valid", "empty")
            ).most_common(10)
        elif kinds.get("text"):
            texts = [str(v) for v in nonnull if kind_of(v) == "text"]
            p["top"] = Counter(texts).most_common(10)
            stripped = {t.strip().lower() for t in texts}
            p["whitespaceVariants"] = sorted({t for t in texts if t != t.strip()})
            p["normalisedUnique"] = len(stripped)
        profiles.append(p)
    return profiles


def audit_identifier(headers, rows):
    ids = [r[headers.index("ID")] for r in rows]
    numeric = [i for i in ids if isinstance(i, (int, float))]
    ints = [int(i) for i in numeric if float(i).is_integer()]
    dupes = [k for k, c in Counter(ints).items() if c > 1]
    span = (max(ints) - min(ints) + 1) if ints else 0
    non_id = [tuple(r[1:]) for r in rows]
    identical = sum(c - 1 for c in Counter(non_id).values() if c > 1)
    return {
        "missing": sum(1 for i in ids if i is None),
        "nonInteger": len(ids) - len(ints),
        "duplicateIds": len(dupes),
        "min": min(ints) if ints else None,
        "max": max(ints) if ints else None,
        "gapsInSequence": span - len(set(ints)),
        "rowsWithIdenticalNonIdValues": identical,
    }


def audit_targets(headers, rows, ev):
    stage_i = headers.index("Stage")
    n = len(rows)
    sub_status = Counter(e["Subscribed"][1] for e in ev)
    sub_valid = sum(1 for e in ev if e["Subscribed"][0])
    sub_any = sum(1 for e in ev if e["Subscribed"][1] != "empty")
    placeholder_rows = [
        {"id": int(r[0]), "stage": r[stage_i], "firstCall": bool(e["First Call"][0])}
        for r, e in zip(rows, ev) if e["Subscribed"][1] == "placeholder"
    ]
    stage_sub = Counter(
        (r[stage_i] == "subscribed already", e["Subscribed"][1] != "empty") for r, e in zip(rows, ev)
    )
    fc_valid = sum(1 for e in ev if e["First Call"][0])
    return {
        "subscribed": {
            "column": "Subscribed",
            "encoding": "Date of subscription; empty = no subscription recorded",
            "validDates": sub_valid,
            "nonEmpty": sub_any,
            "statusCounts": dict(sub_status),
            "placeholderRows": placeholder_rows,
            "prevalenceValidDates": sub_valid / n,
            "prevalenceNonEmpty": sub_any / n,
            "stageAgreement": {
                "stageSubscribedAndDate": stage_sub[(True, True)],
                "stageSubscribedNoDate": stage_sub[(True, False)],
                "dateButOtherStage": stage_sub[(False, True)],
            },
        },
        "firstCall": {
            "column": "First Call",
            "encoding": "Date of first call; empty = no call recorded (not necessarily no call — see funnel)",
            "validDates": fc_valid,
            "prevalence": fc_valid / n,
            "statusCounts": dict(Counter(e["First Call"][1] for e in ev)),
        },
    }


def audit_funnel(headers, rows, ev):
    has = lambda e, c: e[c][0] is not None
    steps = EVENT_COLUMNS
    implication = {}
    for a in steps:
        rows_a = [e for e in ev if has(e, a)]
        implication[a] = {
            "n": len(rows_a),
            **{b: (sum(1 for e in rows_a if has(e, b)) / len(rows_a) if rows_a else None) for b in steps if b != a},
        }
    pairs = [
        ("First Contact", "Last Contact"),
        ("First Contact", "First Call"),
        ("Signed up for a demo", "First Call"),
        ("First Call", "Did sign up to the platform"),
        ("Did sign up to the platform", "Subscribed"),
        ("First Call", "Subscribed"),
        ("Filled in customer survey", "Subscribed"),
        ("Account Manager assigned", "Subscribed"),
    ]
    ordering = []
    for a, b in pairs:
        both = [e for e in ev if has(e, a) and has(e, b)]
        ordering.append({
            "earlier": a, "later": b, "both": len(both),
            "laterBeforeEarlier": sum(1 for e in both if e[b][0] < e[a][0]),
            "sameDay": sum(1 for e in both if e[b][0].date() == e[a][0].date()),
        })
    later_steps = ["Signed up for a demo", "Filled in customer survey", "Did sign up to the platform", "Account Manager assigned", "Subscribed"]
    no_call_but_later = [e for e in ev if not has(e, "First Call") and any(has(e, c) for c in later_steps)]
    stage_i, status_i = headers.index("Stage"), headers.index("Status")
    by_stage = {}
    for r, e in zip(rows, ev):
        k = r[stage_i] or "(empty)"
        d = by_stage.setdefault(k, {"n": 0, "firstCall": 0, "demo": 0, "subscribed": 0})
        d["n"] += 1
        d["firstCall"] += has(e, "First Call")
        d["demo"] += has(e, "Signed up for a demo")
        d["subscribed"] += e["Subscribed"][1] != "empty"
    by_status = {}
    for r, e in zip(rows, ev):
        k = r[status_i] or "(empty)"
        d = by_status.setdefault(k, {"n": 0, "firstCall": 0, "subscribed": 0, "hasFirstContact": 0})
        d["n"] += 1
        d["firstCall"] += has(e, "First Call")
        d["subscribed"] += e["Subscribed"][1] != "empty"
        d["hasFirstContact"] += has(e, "First Contact")
    first_recorded = {c: min((e[c][0] for e in ev if has(e, c)), default=None) for c in DATE_COLUMNS}
    return {
        "stepCounts": {c: sum(1 for e in ev if has(e, c)) for c in steps},
        "implication": implication,
        "ordering": ordering,
        "noFirstCallButLaterStep": len(no_call_but_later),
        "noFirstCallLaterStepBreakdown": Counter(
            " + ".join(c for c in later_steps if has(e, c)) for e in no_call_but_later
        ).most_common(8),
        "byStage": by_stage,
        "byStatus": by_status,
        "firstRecorded": {c: (d.date().isoformat() if d else None) for c, d in first_recorded.items()},
    }


def audit_window(ev):
    has = lambda e, c: e[c][0] is not None
    contact = [e["First Contact"][0] for e in ev if has(e, "First Contact")]
    all_dates = [e[c][0] for e in ev for c in DATE_COLUMNS if has(e, c)]
    obs_end = max(all_dates)
    lags = sorted(
        (e["Subscribed"][0] - e["First Contact"][0]).days
        for e in ev if has(e, "Subscribed") and has(e, "First Contact")
    )
    call_lags = sorted(
        (e["First Call"][0] - e["First Contact"][0]).days
        for e in ev if has(e, "First Call") and has(e, "First Contact")
    )
    q = lambda xs, p: xs[min(len(xs) - 1, int(p * len(xs)))] if xs else None
    cohorts = {}
    for e in ev:
        if not has(e, "First Contact"):
            continue
        d = e["First Contact"][0]
        key = f"{d.year}-Q{(d.month - 1) // 3 + 1}"
        c = cohorts.setdefault(key, {"n": 0, "firstCall": 0, "subscribed": 0})
        c["n"] += 1
        c["firstCall"] += has(e, "First Call")
        c["subscribed"] += has(e, "Subscribed")
    p90 = q(lags, 0.9)
    censored = sum(1 for d in contact if p90 is not None and (obs_end - d).days < p90)
    subs = [e for e in ev if has(e, "Subscribed")]
    return {
        "subscribersWithFirstContact": sum(1 for e in subs if has(e, "First Contact")),
        "subscribers": len(subs),
        "observationStart": min(all_dates).date().isoformat(),
        "observationEnd": obs_end.date().isoformat(),
        "firstContactRange": [min(contact).date().isoformat(), max(contact).date().isoformat()],
        "daysContactToSubscribe": {
            "n": len(lags), "min": lags[0] if lags else None, "median": statistics.median(lags) if lags else None,
            "p90": p90, "max": lags[-1] if lags else None, "negative": sum(1 for x in lags if x < 0),
        },
        "daysContactToFirstCall": {
            "n": len(call_lags), "median": statistics.median(call_lags) if call_lags else None,
            "p90": q(call_lags, 0.9), "negative": sum(1 for x in call_lags if x < 0),
        },
        "contactsWithinP90OfEnd": censored,
        "cohorts": dict(sorted(cohorts.items())),
    }


def audit_countries(headers, rows):
    i = headers.index("Country")
    raw = Counter(r[i] for r in rows if r[i] is not None)
    proposals = []
    for value, n in raw.items():
        s = str(value).strip()
        key = s.lower()
        if key in COUNTRY_INVALID:
            proposals.append({"raw": value, "n": n, "action": "invalid → Unknown"})
        elif key in COUNTRY_AMBIGUOUS:
            proposals.append({"raw": value, "n": n, "action": f"ambiguous: {COUNTRY_AMBIGUOUS[key]}"})
        elif COUNTRY_MULTI.search(s):
            proposals.append({"raw": value, "n": n, "action": "multiple countries → Unknown (or first listed)"})
        elif key in COUNTRY_ALIASES and COUNTRY_ALIASES[key] != value:
            proposals.append({"raw": value, "n": n, "action": f"→ {COUNTRY_ALIASES[key]}"})
        elif s != value:
            proposals.append({"raw": value, "n": n, "action": f"trim whitespace → {s}"})
    proposals.sort(key=lambda p: -p["n"])
    canonical = Counter()
    for value, n in raw.items():
        s = str(value).strip()
        k = s.lower()
        if k in COUNTRY_INVALID or k in COUNTRY_AMBIGUOUS or COUNTRY_MULTI.search(s):
            continue
        canonical[COUNTRY_ALIASES.get(k, s)] += n
    return {
        "rawDistinct": len(raw),
        "distinctAfterProposedMapping": len(canonical),
        "rowsAffected": sum(p["n"] for p in proposals),
        "proposals": proposals,
        "longTail": {
            "countriesWithUnder20Rows": sum(1 for c in canonical.values() if c < 20),
            "rowsInThoseCountries": sum(c for c in canonical.values() if c < 20),
        },
    }


def audit_import(db_path: Path, rows, headers, ev):
    """Compare the dashboard import (prospects notes) with the raw file."""
    if not db_path.exists():
        return {"available": False}
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        db_rows = con.execute("SELECT name, notes, status FROM prospects WHERE name LIKE 'CRM Lead%'").fetchall()
    finally:
        con.close()

    def note(notes, key):
        m = re.search(rf"^{re.escape(key)}:\s*(.*)$", notes or "", re.M)
        return m.group(1).strip() if m else None

    # Mirrors dashboard/server/lib/reinforcer/data.ts parseCrmNotes (rules from configs/preprocessing.json).
    placeholder_positive = decision("placeholder_subscription_is_positive")

    def present(v, field):
        if v is None:
            return False
        low = v.lower()
        if low in {"", "no", "false", "none", "null", "0", "n/a"} or v.upper() in EXCEL_ERRORS:
            return False
        if v in PLACEHOLDER_DATES:
            return field == "Subscribed" and placeholder_positive
        return True

    n_db = len(db_rows)
    sub_db = sum(present(note(nt, "Subscribed"), "Subscribed") for _, nt, _ in db_rows)
    platform_db = sum(present(note(nt, "Did sign up to the platform"), "x") for _, nt, _ in db_rows)
    fc_db = sum(present(note(nt, "First Call"), "x") for _, nt, _ in db_rows)
    sub_placeholder = sum(1 for e in ev if e["Subscribed"][1] == "placeholder")
    sub_raw_valid = sum(1 for e in ev if e["Subscribed"][0])
    sub_expected = sub_raw_valid + (sub_placeholder if placeholder_positive else 0)
    platform_raw_valid = sum(1 for e in ev if e["Did sign up to the platform"][0])
    country_i = headers.index("Country")
    db_countries = {normalize_country(note(nt, "Country")) for _, nt, _ in db_rows}
    raw_countries = {normalize_country(r[country_i]) for r in rows}
    issues = []
    if n_db != len(rows):
        issues.append(f"Row count differs: DB {n_db} vs raw {len(rows)}.")
    if sub_db != sub_expected:
        issues.append(f"Subscribed: dashboard parser counts {sub_db}, expected {sub_expected} under the configured placeholder rule.")
    if platform_db != platform_raw_valid:
        issues.append(f"Platform sign-up: dashboard parser counts {platform_db}, raw has {platform_raw_valid} valid dates.")
    if db_countries != raw_countries:
        issues.append(f"Country: {len(db_countries ^ raw_countries)} normalised values differ between DB and raw.")
    issues.append("Import maps Stage/Status to dashboard status 'aceptada' for both 'interested' and 'subscribed already' — that status must never be used as a subscription target.")
    return {
        "available": True,
        "db": str(db_path.relative_to(ROOT) if db_path.is_relative_to(ROOT) else db_path),
        "dbRows": n_db, "rawRows": len(rows),
        "subscribedDb": sub_db, "subscribedRawValid": sub_raw_valid, "subscribedExpected": sub_expected,
        "platformDb": platform_db, "platformRawValid": platform_raw_valid,
        "firstCallDb": fc_db, "firstCallRawValid": sum(1 for e in ev if e["First Call"][0]),
        "dbStatusCounts": dict(Counter(s for _, _, s in db_rows)),
        "issues": issues,
    }


# ── Data dictionary ──────────────────────────────────────────────────

DICTIONARY_NOTES = {
    "ID": ("identifier", "Row identifier.", "Exclude from modelling."),
    "Country": ("categorical (pre-contact)", "Prospect country, free text.", "Targeting feature after normalisation (see country proposals)."),
    "Education": ("categorical (pre-contact)", "Education level, anonymised codes B1–B30.", "Targeting feature; code meanings unknown."),
    "First Contact": ("date", "Date of first outreach message.", "Split/cohort key; not a feature."),
    "Last Contact": ("date", "Date of most recent outreach.", "Audit only; post-hoc relative to first contact."),
    "Status": ("ordinal (activity)", "Outreach sequence reached: 1st / 2nd / 3rd message.", "Activity feature; empty status is strongly associated with conversion (see findings)."),
    "Stage": ("categorical (outcome-like)", "Prospect response / pipeline outcome.", "EXCLUDE — contains 'subscribed already' (target leakage)."),
    "First Call": ("event date", "Date of first sales call.", "Secondary target; activity feature for the subscription target."),
    "Signed up for a demo": ("event date", "Date prospect booked a demo.", "Activity feature; only recorded from 2021-08-31."),
    "Filled in customer survey": ("event date", "Date prospect completed survey.", "Exclude — customer action; only recorded from 2021-09-01; always co-occurs with demo."),
    "Did sign up to the platform": ("event date / 'No'", "Date of platform sign-up; also contains explicit 'No'.", "Exclude — 96% of subscribers; near-duplicate of target."),
    "Account Manager assigned": ("event date", "Date an account manager was assigned.", "EXCLUDE — post-outcome leakage (often after subscription)."),
    "Subscribed": ("event date (target)", "Date of subscription.", "PRIMARY TARGET: valid date = subscribed."),
}


def build_dictionary(profiles, targets):
    out = []
    for p in profiles:
        role, meaning, use = DICTIONARY_NOTES.get(p["column"], ("unknown", "", ""))
        if p["column"] in DATE_COLUMNS:
            examples = f"{p.get('min')} → {p.get('max')}"
            issues = ", ".join(f"{k}={v}" for k, v in p["dateStatus"].items() if k not in ("valid", "empty"))
        else:
            examples = "; ".join(f"{v} ({n})" for v, n in (p.get("top") or [])[:5])
            issues = ""
            if p.get("whitespaceVariants"):
                issues = f"{len(p['whitespaceVariants'])} whitespace variants; {p['unique']} raw → {p['normalisedUnique']} trimmed/lower-cased"
        out.append({
            "column": p["column"], "role": role, "meaning": meaning,
            "stored_types": ", ".join(f"{k}:{v}" for k, v in p["kinds"].items()),
            "non_null": p["nonNull"], "missing_pct": round(100 * p["missingRate"], 1),
            "distinct": p["unique"], "range_or_top_values": examples,
            "data_issues": issues, "modelling_use": use,
        })
    return out


# ── Report ───────────────────────────────────────────────────────────

def pct(x, d=1):
    return f"{100 * x:.{d}f}%"


def md_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def render_report(s) -> str:
    t, f, w, ident, ctry, imp = s["targets"], s["funnel"], s["window"], s["identifier"], s["countries"], s["import"]
    n = s["shape"]["rows"]
    sub = t["subscribed"]
    L = []
    L.append("# Sales Reinforcer — Step 01 data audit\n")
    L.append(f"Generated {s['generatedAt']} by `scripts/audit_crm.py` from the raw export. No cleaning is applied here; "
             "every number describes the file exactly as delivered.\n")
    L.append("## 1. Source and shape\n")
    raw = s["raw"]
    L.append(md_table(["Item", "Value"], [
        ["Raw snapshot", f"`{raw['path']}` (read-only)"],
        ["SHA-256", f"`{raw['sha256']}`"],
        ["Sheets", ", ".join(s["sheet"]["sheets"])],
        ["Physical rows (excl. header)", f"{s['sheet']['physicalRows']:,}"],
        ["Blank rows dropped", f"{s['sheet']['blankRows']:,}"],
        ["Rows shorter than header", s["sheet"]["shortRows"]],
        ["**Records**", f"**{n:,}**"],
        ["Columns", s["shape"]["columns"]],
    ]))
    L.append("")
    if s["sheet"]["loaderWarnings"]:
        L.append("Loader warnings: " + "; ".join(f"`{x}`" for x in s["sheet"]["loaderWarnings"]) + "\n")

    L.append("## 2. Key findings\n")
    for i, k in enumerate(s["keyFindings"], 1):
        L.append(f"{i}. {k}")
    L.append("")

    L.append("## 3. Targets\n")
    L.append(md_table(["Target", "Column", "Positives", "Prevalence", "Notes"], [
        ["Subscription (primary)", "`Subscribed`", f"{sub['validDates']} valid dates (+{sub['nonEmpty'] - sub['validDates']} placeholder)",
         pct(sub["prevalenceValidDates"], 2), "Empty = not subscribed. Placeholder `0000-00-00` on ID "
         + ", ".join(str(r["id"]) for r in sub["placeholderRows"]) + " (Stage 'subscribed already', has first call)."],
        ["First call (secondary)", "`First Call`", f"{t['firstCall']['validDates']}", pct(t["firstCall"]["prevalence"], 2),
         "Empty = no call *recorded*; see §5."],
    ]))
    ag = sub["stageAgreement"]
    L.append(f"\n`Stage = subscribed already` agrees with a `Subscribed` value on {ag['stageSubscribedAndDate']} rows; "
             f"{ag['stageSubscribedNoDate']} rows have the stage but no date, {ag['dateButOtherStage']} have a date with another/empty stage.\n")

    L.append("## 4. Column profile\n")
    L.append("Full detail in `data_dictionary.csv`.\n")
    L.append(md_table(["Column", "Non-null", "Missing", "Distinct", "Issues"], [
        [d["column"], f"{d['non_null']:,}", f"{d['missing_pct']}%", d["distinct"], d["data_issues"] or "—"] for d in s["dictionary"]
    ]))
    L.append("")

    L.append("## 5. Funnel and event semantics\n")
    L.append("Share of rows that also have column *B*, given they have the step in the row:\n")
    steps = list(f["implication"].keys())
    short = {c: c.replace("Signed up for a demo", "Demo").replace("Filled in customer survey", "Survey")
             .replace("Did sign up to the platform", "Platform").replace("Account Manager assigned", "Acct mgr") for c in steps}
    L.append(md_table(["Has step ↓ / also has →", "n", *[short[c] for c in steps]], [
        [short[a], f["implication"][a]["n"], *["—" if a == b else pct(f["implication"][a][b], 0) for b in steps]] for a in steps
    ]))
    L.append("\nDate ordering checks (rows with both dates):\n")
    L.append(md_table(["Expected order", "Both dated", "Out of order", "Same day"], [
        [f"{o['earlier']} → {o['later']}", o["both"], o["laterBeforeEarlier"], o["sameDay"]] for o in f["ordering"]
    ]))
    L.append(f"\n**{f['noFirstCallButLaterStep']} rows have a later funnel step but no First Call date** "
             "(" + "; ".join(f"{k}: {v}" for k, v in f["noFirstCallLaterStepBreakdown"]) + ").\n")
    L.append("First date recorded per column (columns that start late were not collected before that date):\n")
    L.append(md_table(["Column", "First recorded"], [[c, d] for c, d in f["firstRecorded"].items()]))
    L.append("\nBy `Stage`:\n")
    L.append(md_table(["Stage", "Rows", "First call", "Demo", "Subscribed"], [
        [k, v["n"], v["firstCall"], v["demo"], v["subscribed"]] for k, v in sorted(f["byStage"].items(), key=lambda kv: -kv[1]["n"])
    ]))
    L.append("\nBy `Status` (outreach sequence):\n")
    L.append(md_table(["Status", "Rows", "Has first contact", "First call", "Subscribed", "Subscription rate"], [
        [k, v["n"], v["hasFirstContact"], v["firstCall"], v["subscribed"], pct(v["subscribed"] / v["n"], 2)]
        for k, v in sorted(f["byStatus"].items())
    ]))
    L.append("")

    L.append("## 6. Observation window and censoring\n")
    d, c = w["daysContactToSubscribe"], w["daysContactToFirstCall"]
    L.append(md_table(["Item", "Value"], [
        ["All event dates", f"{w['observationStart']} → {w['observationEnd']}"],
        ["First contact", f"{w['firstContactRange'][0]} → {w['firstContactRange'][1]}"],
        ["Subscribers with a First Contact date", f"{w['subscribersWithFirstContact']} of {w['subscribers']}"],
        ["Days first contact → subscription", f"n={d['n']}, median {d['median']}, p90 {d['p90']}, max {d['max']}, negative {d['negative']}"],
        ["Days first contact → first call", f"n={c['n']}, median {c['median']}, p90 {c['p90']}, negative {c['negative']}"],
        ["Contacts made within p90 of end (possibly not yet converted)", f"{w['contactsWithinP90OfEnd']:,}"],
    ]))
    L.append("\nBy first-contact quarter:\n")
    L.append(md_table(["Cohort", "Contacts", "First calls", "Subscribed", "Sub. rate"], [
        [k, v["n"], v["firstCall"], v["subscribed"], pct(v["subscribed"] / v["n"], 2)] for k, v in w["cohorts"].items()
    ]))
    L.append("")

    L.append("## 7. Identifiers and duplicates\n")
    L.append(md_table(["Check", "Result"], [
        ["Missing IDs", ident["missing"]], ["Non-integer IDs", ident["nonInteger"]],
        ["Duplicate IDs", ident["duplicateIds"]], ["ID range", f"{ident['min']}–{ident['max']}"],
        ["Gaps in ID sequence", ident["gapsInSequence"]],
        ["Rows identical to another on every non-ID column", f"{ident['rowsWithIdenticalNonIdValues']:,}"],
    ]))
    L.append("\nThe file has no person-level identifier (name, email), so true duplicate prospects cannot be detected. "
             "Identical non-ID rows are expected: bulk outreach on the same day to e.g. `USA`, no education, `1st message` "
             "produces identical records. They are **not** treated as duplicates.\n")

    L.append("## 8. Country values\n")
    L.append(f"{ctry['rawDistinct']} raw values → {ctry['distinctAfterProposedMapping']} after the proposed mapping "
             f"({ctry['rowsAffected']} rows affected). {ctry['longTail']['countriesWithUnder20Rows']} countries have fewer than 20 rows "
             f"({ctry['longTail']['rowsInThoseCountries']} rows in total). Proposed mapping (to confirm, applied in step 03):\n")
    L.append(md_table(["Raw value", "Rows", "Proposed action"], [[f"`{p['raw']}`", p["n"], p["action"]] for p in ctry["proposals"]]))
    L.append("")

    if imp.get("available"):
        L.append("## 9. Dashboard import check (`tawala.sqlite`)\n")
        L.append(md_table(["Quantity", "Dashboard", "Raw file"], [
            ["Rows", imp["dbRows"], imp["rawRows"]],
            ["Subscribed", imp["subscribedDb"], f'{imp["subscribedRawValid"]} dated (+ placeholder → {imp["subscribedExpected"]})'],
            ["Platform sign-up", imp["platformDb"], imp["platformRawValid"]],
            ["First call", imp["firstCallDb"], imp["firstCallRawValid"]],
        ]))
        L.append("")
        for x in imp["issues"]:
            L.append(f"- {x}")
        L.append("")

    L.append("## 10. Questions for the business (blocking for step 03)\n")
    for i, q in enumerate(s["openQuestions"], 1):
        L.append(f"{i}. {q}")
    L.append("")
    return "\n".join(L)


# ── Main ─────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default=None,
                    help="CRM export (default: ./SalesCRM.xlsx if present, else the data/raw snapshot)")
    ap.add_argument("--out", default=str(ROOT / "reports" / "audit"))
    ap.add_argument("--raw-dir", default=str(ROOT / "data" / "raw"))
    ap.add_argument("--db", default=None,
                    help="optional: Tawala dashboard SQLite to cross-check the dashboard import (§9)")
    args = ap.parse_args()

    if args.input is None:
        args.input = ROOT / "SalesCRM.xlsx" if (ROOT / "SalesCRM.xlsx").exists() else Path(args.raw_dir) / "SalesCRM.xlsx"
    src = Path(args.input).resolve()
    raw = snapshot_raw(src, Path(args.raw_dir).resolve())
    # Audit the immutable snapshot, not the working copy.
    headers, rows, sheet = load_raw(ROOT / raw["path"] if not Path(raw["path"]).is_absolute() else Path(raw["path"]))

    ev = event_dates(headers, rows)
    profiles = profile_columns(headers, rows, ev)
    targets = audit_targets(headers, rows, ev)
    funnel = audit_funnel(headers, rows, ev)
    window = audit_window(ev)
    identifier = audit_identifier(headers, rows)
    countries = audit_countries(headers, rows)
    imp = audit_import(Path(args.db).resolve(), rows, headers, ev) if args.db else {"available": False}
    dictionary = build_dictionary(profiles, targets)

    sub = targets["subscribed"]
    status_empty = funnel["byStatus"].get("(empty)", {"n": 0, "subscribed": 0})
    status_known_n = sum(v["n"] for k, v in funnel["byStatus"].items() if k != "(empty)")
    status_known_sub = sum(v["subscribed"] for k, v in funnel["byStatus"].items() if k != "(empty)")
    plat_vs_call = next(o for o in funnel["ordering"] if o["later"] == "Did sign up to the platform")
    am = next(o for o in funnel["ordering"] if o["earlier"] == "Account Manager assigned")
    date_status = Counter()
    for p in profiles:
        date_status.update(p.get("dateStatus", {}))
    key_findings = [
        f"**Subscription is rare: {sub['validDates']} valid dates in {len(rows):,} records ({pct(sub['prevalenceValidDates'], 2)})**, plus one "
        f"`0000-00-00` placeholder. First call has {targets['firstCall']['validDates']} positives ({pct(targets['firstCall']['prevalence'], 1)}).",
        f"**Missing First Call means 'not recorded', not 'no call'.** {funnel['noFirstCallButLaterStep']} rows reached a later step "
        f"(demo, survey, platform) with no First Call date. The funnel is also not strictly ordered: platform sign-up is dated before "
        f"the first call in {plat_vs_call['laterBeforeEarlier']} of {plat_vs_call['both']} rows that have both.",
        f"**Demo and survey were only collected from {funnel['firstRecorded']['Signed up for a demo']}.** Earlier rows cannot have them, "
        "so their absence before that date is structural, not a negative signal.",
        f"**Empty `Status` rows convert at {pct(status_empty['subscribed'] / max(status_empty['n'], 1), 1)} vs "
        f"{pct(status_known_sub / max(status_known_n, 1), 2)}** for rows in the outreach sequence; only "
        f"{status_empty.get('hasFirstContact', 0)} of {status_empty['n']} have a First Contact date. These look like inbound or "
        "manually added customers, not outreach prospects.",
        f"**Leakage confirmed:** `Stage` contains 'subscribed already'; `Account Manager assigned` is dated after subscription in "
        f"{am['laterBeforeEarlier']} of {am['both']} cases and present for {pct(targets and funnel['implication']['Subscribed']['Account Manager assigned'], 0)} of subscribers.",
        f"**Country needs normalisation:** {countries['rawDistinct']} raw values → {countries['distinctAfterProposedMapping']} "
        "(case variants of USA/UK, cities, demonyms, invalid entries).",
        f"**Observation window {window['observationStart']} → {window['observationEnd']}.** Median "
        f"{window['daysContactToSubscribe']['median']:.0f} days (p90 {window['daysContactToSubscribe']['p90']}) from first contact to "
        f"subscription, but only {window['subscribersWithFirstContact']} of {window['subscribers']} subscribers have a First Contact date. "
        f"{window['contactsWithinP90OfEnd']:,} contacts were made within that p90 of the end, so recent cohorts are right-censored.",
        f"**Date quality:** {sheet['blankRows']} blank rows; {date_status['text_date']} dates stored as text; "
        f"{date_status['implausible']} implausible future text dates in `Last Contact` (Excel drag-fill runs such as 06.01.2021 … 06.01.2042, excluded); "
        f"{date_status['invalid']} impossible date(s) (`2021-13-12`); {date_status['excel_error']} `#VALUE!` error cell.",
    ]
    open_questions = [
        f"Is ID {', '.join(str(r['id']) for r in sub['placeholderRows'])} (`Subscribed = 0000-00-00`, Stage 'subscribed already') a real subscriber with an unknown date?",
        "Does an empty `First Call` mean no call happened, or only that it was not logged? (Data suggests the latter for at least 213 rows.)",
        "Who are the prospects with empty `Status` — inbound sign-ups, referrals, or manual entries? Should they be excluded from the outreach analysis?",
        "Was the demo/survey step introduced in late August 2021? Should the activity analysis be limited to contacts after that date?",
        "What is the intended stage order (call → demo → platform → subscribe)? Platform sign-up precedes the first call in about a quarter of the rows that have both.",
        "Can the `Last Contact` drag-fill runs (e.g. 06.01.2021 … 06.01.2042) be corrected from the source CRM?",
        "What do Education codes B1–B30 mean, and is any ordering between them meaningful?",
        "Does `CA` mean Canada or California? Confirm the other proposed country mappings.",
        "What observation window should define 'did not subscribe' (e.g. 90 days after first contact)?",
        "Does `2021-13-12` (First Contact) mean 13 Dec 2021?",
    ]

    summary = {
        "generatedAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "raw": raw, "sheet": sheet,
        "shape": {"rows": len(rows), "columns": len(headers), "headers": headers},
        "targets": targets, "funnel": funnel, "window": window,
        "identifier": identifier, "countries": countries, "import": imp,
        "profiles": profiles, "dictionary": dictionary,
        "keyFindings": key_findings, "openQuestions": open_questions,
    }

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "audit_summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    with (out / "data_dictionary.csv").open("w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(dictionary[0].keys()))
        wr.writeheader()
        wr.writerows(dictionary)
    (out / "data_audit.md").write_text(render_report(summary))

    print(f"Audited {len(rows):,} records × {len(headers)} columns from {raw['path']} (sha256 {raw['sha256'][:12]}…)")
    print(f"Subscribed: {sub['validDates']} valid (+{sub['nonEmpty'] - sub['validDates']} placeholder) · First call: {targets['firstCall']['validDates']}")
    for issue in imp.get("issues", []):
        print(f"  import: {issue}")
    print(f"Wrote {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}/data_audit.md, data_dictionary.csv, audit_summary.json")


if __name__ == "__main__":
    main()
