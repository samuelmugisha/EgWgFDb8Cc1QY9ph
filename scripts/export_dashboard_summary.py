#!/usr/bin/env python3
"""Export an aggregate-only summary of the Sales Reinforcer results for the marketing dashboard.

Reads the Step 08 freeze and the Step 09 test results and writes ONE small JSON file
(schema "sales-reinforcer-summary/1") containing only segment-level aggregates —
no prospect rows, IDs or raw values. The dashboard loads it at runtime from a git-ignored path
(default reports/dashboard/sales_reinforcer_summary.json; override with --out).

Usage:
  .venv/bin/python scripts/export_dashboard_summary.py [--out PATH]
"""

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from sales_reinforcer import evaluation as ev  # noqa: E402

SCHEMA = "sales-reinforcer-summary/1"

RECOMMENDATIONS = [
    {"title": "Do not deploy an automated targeting rule",
     "detail": "No country/education segment replicated on later prospects; the models' apparent edge came from missing-data "
               "patterns. Keep market choice a business decision."},
    {"title": "Run a small randomised forward test for untested markets",
     "detail": "India, South Africa, UAE and Saudi Arabia looked strong in 2020–early 2021 but were barely contacted afterwards; "
               "India's 0/12 on test already argues against it."},
    {"title": "Test the second-message effect properly",
     "detail": "Log message and call timestamps, then randomise a second message to non-responders — the strongest, most "
               "consistent association (≈4.8× first-call lift on test)."},
    {"title": "Treat call and demo capacity as the subscription bottleneck",
     "detail": "Every test-period subscriber had a first call and 8 of 9 a demo."},
    {"title": "Fix data capture before the next analysis",
     "detail": "Record status and first-contact date for every prospect; keep missing country/education as missing; resolve the "
               "open audit questions."},
    {"title": "Investigate the overall decline",
     "detail": "First-call rate fell from ≈9% (late 2020) to ≈1% (late 2021) — larger than any segment effect."},
]

LIMITATIONS = [
    "Associations only — no finding establishes that an action causes a call or subscription.",
    "Small test counts (31 first calls, 9 subscribers): wide intervals.",
    "Test period is 80% USA; markets not contacted after early 2021 cannot be evaluated.",
    "Several data decisions are provisional pending business answers (inbound definition, 180-day window, country mapping).",
]


def git_commit() -> str | None:
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return None


def seg_rows(test_segments: list[dict], frozen_segments: list[dict], limit: int, only=None) -> list[dict]:
    by_seg = {s["segment"]: s for s in frozen_segments}
    out = []
    for t in test_segments:
        if only and not only(t):
            continue
        f = by_seg[t["segment"]]
        out.append({
            "rank": t["rank"], "segment": t["segment"], "shortlisted": bool(t["shortlisted"]),
            "train": {"n": f["train_n"], "positives": f["train_positives"], "rate": f["train_rate"], "lift": f["train_lift"]},
            "validation": {"n": f["val_n"], "positives": f["val_positives"],
                           "lift": None if f["val_lift"] != f["val_lift"] or f["val_lift"] is None else f["val_lift"]},
            "test": {"n": t["test_n"], "positives": t["test_positives"],
                     "lift": t["test_lift"] if t["test_n"] else None,
                     "ci_low": t["test_ci_low"] if t["test_n"] else None, "ci_high": t["test_ci_high"] if t["test_n"] else None},
            "verdict": t["verdict"],
            "p_if_train_rate_held": t["p_if_train_rate_held"] if t["test_n"] else None,
        })
        if len(out) >= limit:
            break
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "reports" / "dashboard" / "sales_reinforcer_summary.json"))
    args = ap.parse_args()

    frozen = ev.load_frozen()                                   # refuses a changed freeze
    res = json.loads((ROOT / "reports/evaluation/test_results.json").read_text())
    fw, rw = frozen["workflows"], res["workflows"]

    def verdict_counts(name):
        counts = {}
        for s in rw[name]["segments"]:
            counts[s["verdict"]] = counts.get(s["verdict"], 0) + 1
        return counts

    budget10 = [b for b in res["equal_budget"] if abs(b["budget"] - 0.10) < 1e-9]
    doc = {
        "schema": SCHEMA,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": {"repo": "samuelmugisha/EgWgFDb8Cc1QY9ph", "commit": git_commit(),
                   "frozen_at": frozen["frozen_at"], "evaluated_at": res["evaluated_at"]},
        "test_period": res["test_split"],
        "headline": {
            "targeting": "not_supported",
            "activity": "replicated",
            "subscription_activity": "replicated",
            "rl_vs_simpler_search": "no_improvement",
            "summary": ("No pre-contact targeting segment replicated on later prospects; the RL-found shortlist performed at "
                        "chance. A second outreach message (≈4.8× first-call lift on test) and first call + demo for "
                        "subscription replicated across train, validation and test. RL did not improve on exhaustive or "
                        "greedy search."),
        },
        "workflows": {
            "targeting": {
                "outcome": fw["targeting"]["outcome"], "verdict_counts": verdict_counts("targeting"),
                "segments": seg_rows(rw["targeting"]["segments"], fw["targeting"]["segments"], 8),
                "forward_test_markets": ["India", "South Africa", "United Arab Emirates", "Saudi Arabia"],
            },
            "activity": {
                "outcome": fw["activity"]["outcome"], "verdict_counts": verdict_counts("activity"),
                "segments": seg_rows(rw["activity"]["segments"], fw["activity"]["segments"], 5,
                                     only=lambda t: t["verdict"] == "confirmed"),
            },
            "subscription_activity": {
                "outcome": fw["subscription_activity"]["outcome"], "verdict_counts": verdict_counts("subscription_activity"),
                "segments": seg_rows(rw["subscription_activity"]["segments"], fw["subscription_activity"]["segments"], 3,
                                     only=lambda t: t["verdict"] == "confirmed"),
            },
        },
        "equal_budget_10pct": [{k: b[k] for k in ("method", "feature_set", "contacts", "expected_first_calls", "ci_low",
                                                  "ci_high", "at_random")} for b in budget10],
        "recommendations": RECOMMENDATIONS,
        "limitations": LIMITATIONS,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n")
    print(f"Wrote {out} ({out.stat().st_size / 1024:.1f} KB) — aggregates only, schema {SCHEMA}")


if __name__ == "__main__":
    main()
