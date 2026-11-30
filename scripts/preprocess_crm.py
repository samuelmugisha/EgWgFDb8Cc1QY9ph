#!/usr/bin/env python3
"""Sales Reinforcer — Step 03: build the leakage-safe datasets and fixed splits.

Reads data/raw/SalesCRM.xlsx (the immutable Step 01 snapshot) and
configs/preprocessing.json, then writes to data/processed/:

  crm_clean.csv              one typed row per prospect, all quality flags
  outreach_first_call.csv    primary dataset (chronological split)
  all_subscribed.csv         secondary dataset (stratified split)
  MANIFEST.json              checksums, decisions, fitted categories, split counts

Usage:  .venv-analysis/bin/python scripts/preprocess_crm.py [--config configs/preprocessing.json]
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from sales_reinforcer.preprocess import run, split_summary  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    result = run(args.config)
    m = result["manifest"]
    print(f"raw {m['raw_sha256'][:12]}… · config {m['config_sha256'][:12]}… · {m['rows_raw']:,} prospects")
    for name, ds in result["datasets"].items():
        print(f"\n{name}: {len(ds.frame):,} rows, {int(ds.frame.label.sum())} positives — {ds.meta['label']}")
        print(split_summary(ds).to_string())
    print("\nLeakage checks passed. Wrote data/processed/")


if __name__ == "__main__":
    main()
