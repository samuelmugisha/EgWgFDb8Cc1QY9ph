#!/usr/bin/env python3
"""Sales Reinforcer — Step 06: tune and freeze the segment reward per workflow.

Uses forward-chaining folds over the development data (train + validation of
outreach_first_call; the test split is never read), selects each workflow's reward
with the one-standard-error rule, writes the frozen values into configs/rl.json
(reward.<workflow>, keeping reward_initial) and the full grid to
reports/rl/reward_tuning.json.

Usage:  .venv-analysis/bin/python scripts/tune_reward.py [--dry-run]
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from sales_reinforcer.preprocess import load_dataset  # noqa: E402
from sales_reinforcer.rl import RL_CONFIG_PATH, load_rl_config  # noqa: E402
from sales_reinforcer.rl.reward_tuning import DEFAULT_GRID, DEFAULTS, forward_folds, make_reward, tune  # noqa: E402

ORIGINS = ["2021-01-15", "2021-02-15", "2021-03-15", "2021-04-04"]
HORIZON_DAYS = 42


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="print the selection without writing files")
    args = ap.parse_args()

    config = load_rl_config()
    df, _ = load_dataset(config["dataset"])
    dev = df[df.split != "test"]
    report = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "protocol": {"development_data": "train + validation (test never read)", "origins": ORIGINS,
                           "horizon_days": HORIZON_DAYS, "metric": "fold-mean PR-AUC ÷ base rate",
                           "selection": "one-SE rule, closest to methodology defaults", "sanity_rule": "first min(5, #above-base) ranked segments have lift >= 0.9", "defaults": DEFAULTS,
                           "grid": DEFAULT_GRID},
              "workflows": {}}
    frozen = {}
    for wf, spec in config["workflows"].items():
        folds = forward_folds(dev, spec["features"], ORIGINS, HORIZON_DAYS, max_conditions=config["segment_env"]["max_conditions"])
        results, sel = tune(folds, seed=config["seed"])
        chosen = sel["chosen"]
        reward = make_reward({k: chosen[k] for k in DEFAULTS})
        frozen[wf] = {**reward.to_dict(), "status": "tuned in Step 06 (scripts/tune_reward.py)",
                      "dev_score": round(chosen["score"], 4), "dev_lift10": round(chosen["lift10"], 4)}
        report["workflows"][wf] = {
            "folds": [{"origin": str(f.origin.date()), "fit_rows": f.fit.n, "fit_positives": f.fit.positives,
                       "eval_rows": int(len(f.y_eval)), "eval_positives": int(f.y_eval.sum())} for f in folds],
            "selection": sel, "results": results.to_dict(orient="records")}
        print(f"{wf}: chosen {', '.join(f'{k}={chosen[k]}' for k in DEFAULTS)} — dev score {chosen['score']:.3f} "
              f"(best {sel['best']['score']:.3f}, SE {sel['se']:.3f}); defaults sane: "
              f"{bool(results.query('distance_to_defaults == 0').sane.iloc[0])}")

    if args.dry_run:
        return
    out = ROOT / "reports" / "rl"
    out.mkdir(parents=True, exist_ok=True)
    (out / "reward_tuning.json").write_text(json.dumps(report, indent=2, default=str) + "\n")
    raw = json.loads(RL_CONFIG_PATH.read_text())
    if "reward_initial" not in raw:
        raw["reward_initial"] = raw["reward"]
    raw["reward"] = frozen
    RL_CONFIG_PATH.write_text(json.dumps(raw, indent=2, ensure_ascii=False) + "\n")
    print("Froze reward.<workflow> in configs/rl.json; wrote reports/rl/reward_tuning.json")


if __name__ == "__main__":
    main()
