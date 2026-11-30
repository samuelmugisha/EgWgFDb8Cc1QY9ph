#!/usr/bin/env python3
"""Sales Reinforcer — Step 08: build the ranked targeting / activity lists and freeze them.

Writes
  reports/segments/frozen_segments.json        frozen definitions + train/validation stats (input to Step 09)
  reports/segments/<workflow>_ranked.csv        human-readable ranked tables
The test split is never read.

Usage:  .venv-analysis/bin/python scripts/run_workflows.py [--top 20]
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from sales_reinforcer import workflows as wf  # noqa: E402

WORKFLOWS = ["targeting", "activity", "subscription_activity"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--top", type=int, default=20)
    args = ap.parse_args()
    results = {}
    out = ROOT / "reports" / "segments"
    out.mkdir(parents=True, exist_ok=True)
    for name in WORKFLOWS:
        w = wf.load_workflow(name)
        ranked = wf.rank_segments(w, args.top)
        results[name] = (w, ranked)
        table = ranked.drop(columns=["conditions"]).assign(flags=ranked["flags"].map("; ".join))
        table.to_csv(out / f"{name}_ranked.csv", index=False)
        short = wf.shortlist(ranked)
        print(f"{name}: {len(ranked)} ranked · confidence {ranked.confidence.value_counts().to_dict()} · "
              f"shortlist: {short.segment.tolist()}")
    wf.freeze(results)
    print("Froze reports/segments/frozen_segments.json")


if __name__ == "__main__":
    main()
