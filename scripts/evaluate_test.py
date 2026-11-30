#!/usr/bin/env python3
"""Sales Reinforcer — Step 09: held-out test evaluation of the frozen segments.

Verifies the Step 08 freeze, then — for the first time — scores the test split:
  • every frozen segment (verdict: confirmed / consistent / failed / untestable)
  • segment rules vs the Step 04 baselines at equal contact budgets (bootstrap CIs)
  • ranking + thresholded metrics (PR-AUC, ROC-AUC, precision, recall, F1, coverage, precision@K)
  • each RL agent's learned policy segment (Step 07)
  • subgroup / fairness checks
Writes reports/evaluation/test_results.json (+ CSVs). Deterministic: re-running with an
unchanged freeze reproduces the same numbers; a changed freeze is refused.

Usage:  .venv-analysis/bin/python scripts/evaluate_test.py
"""

import json
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

from sales_reinforcer import baselines as bl  # noqa: E402
from sales_reinforcer import evaluation as ev  # noqa: E402
from sales_reinforcer.preprocess import load_dataset  # noqa: E402

BOOT = 1000


def parse_policy(label: str) -> list[dict]:
    conds = []
    for part in label.split(" AND "):
        f, v = part.split(" = ", 1)
        conds.append({"feature": f, "value": int(v) if f in ("outreach_depth", "first_call", "demo", "is_inbound") else v})
    return conds


def main():
    frozen = ev.load_frozen()
    out = ROOT / "reports" / "evaluation"
    out.mkdir(parents=True, exist_ok=True)
    result = {"evaluated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "frozen_at": frozen["frozen_at"], "freeze_verified": frozen["freeze_verified"], "workflows": {}}

    # 1. Segment verdicts ------------------------------------------------------------
    for wfname in ev.DATASETS:
        te = ev.test_frame(wfname)
        seg = ev.evaluate_segments(frozen, wfname, te)
        seg.drop(columns=["test_lift_ci"]).to_csv(out / f"{wfname}_test_segments.csv", index=False)
        result["workflows"][wfname] = {"test_n": len(te), "test_positives": int(te.label.sum()),
                                      "test_base_rate": float(te.label.mean()),
                                      "segments": json.loads(seg.to_json(orient="records"))}
        print(f"{wfname}: {seg.verdict.value_counts().to_dict()}")

    # 2. Equal-budget comparison (outreach_first_call test split) --------------------
    df, man = load_dataset("outreach_first_call")
    fitted = man["fitted_categories"]
    te = df[df.split == "test"].reset_index(drop=True)
    y = te.label.astype(int).to_numpy()
    runs = {fs: bl.run_baselines(df, fitted, fs, seed=42, n_boot=200) for fs in bl.FEATURE_SETS}
    methods = {}
    for wfname, key in [("targeting", "targeting rule: shortlist"), ("targeting", "targeting rule: full frozen ranking"),
                        ("activity", "activity rule: full frozen ranking (diagnostic)")]:
        segs = frozen["workflows"][wfname]["segments"]
        short = set(frozen["workflows"][wfname]["shortlist_ranks"])
        use = [s for s in segs if s["rank"] in short] if "shortlist" in key else segs
        score = ev.rule_scores(te, use)
        methods[key] = {"score": score, "flagged": score > 0,
                        "kind": "segment rule", "feature_set": "targeting" if wfname == "targeting" else "targeting+activity"}
    for fs, run in runs.items():
        res = run.results.set_index("model")
        for model in ["prior", "segment_rate", "logistic_regression", "random_forest", "catboost"]:
            if fs == "targeting+activity" and model not in ("random_forest", "logistic_regression"):
                continue
            p = run.predictions[model]["test"]
            label = f"{fs} · {model}" + (" (diagnostic)" if fs != "targeting" else "")
            methods[label] = {"score": p, "flagged": p >= res.loc[model, "threshold"], "kind": "Step 04 model", "feature_set": fs}

    metrics, budgets = [], []
    for name, m in methods.items():
        met = ev.ranking_metrics(y, m["score"], m["flagged"])
        metrics.append({"method": name, "kind": m["kind"], "feature_set": m["feature_set"], **met})
        for s in bl.BUDGETS:
            pt, lo, hi = ev.bootstrap_budget(y, m["score"], s, BOOT, seed=7)
            budgets.append({"method": name, "feature_set": m["feature_set"], "budget": s, "contacts": int(round(s * len(y))),
                            "expected_first_calls": pt, "ci_low": lo, "ci_high": hi, "at_random": y.mean() * round(s * len(y))})
    metrics_df, budgets_df = pd.DataFrame(metrics), pd.DataFrame(budgets)
    metrics_df.to_csv(out / "test_method_metrics.csv", index=False)
    budgets_df.to_csv(out / "test_equal_budget.csv", index=False)
    result["methods"] = json.loads(metrics_df.to_json(orient="records"))
    result["equal_budget"] = json.loads(budgets_df.to_json(orient="records"))
    result["test_split"] = {"n": len(te), "positives": int(y.sum()), "base_rate": float(y.mean()),
                            "first_contact_from": str(te.first_contact.min().date()), "first_contact_to": str(te.first_contact.max().date()),
                            "usa_share": float((te.country == "USA").mean())}

    # 3. RL learned-policy segments on test -------------------------------------------
    lines = (ROOT / "reports/rl/experiments/runs.jsonl").read_text().splitlines()[1:]
    rl = pd.DataFrame([json.loads(l) for l in lines])
    rl = rl[rl.env.isin(["targeting", "activity"]) & rl.policy_subset.notna() & ~rl.agent.str.contains("g0.95")]
    base = y.mean()
    pol = []
    for (env, agent, policy), g in rl.groupby(["env", "agent", "policy_subset"]):
        m = ev.segment_mask(te, parse_policy(policy))
        n, k = int(m.sum()), int(te.label[m].sum())
        pol.append({"env": env, "agent": agent, "policy": policy, "seeds": len(g), "train_reward": float(g.policy_reward.mean()),
                    "test_n": n, "test_positives": k, "test_lift": (k / n) / base if n else None,
                    "verdict": ev.verdict(n, k, base)})
    result["rl_policies"] = pol
    pd.DataFrame(pol).to_csv(out / "test_rl_policies.csv", index=False)
    summ = pd.read_csv(ROOT / "reports/rl/experiments/summary.csv")
    result["search_cost"] = json.loads(summ.groupby(["env", "agent"]).agg(
        runs=("agent", "size"), mean_runtime_s=("runtime_s", "mean"), found_optimum=("found_optimum", "mean"),
        policy_is_optimum=("policy_is_optimum", "mean")).reset_index().to_json(orient="records"))

    # 4. Subgroups / fairness -----------------------------------------------------------
    groups = {"country = USA": (te.country == "USA").to_numpy(), "country ≠ USA (known)": ((te.country != "USA") & (te.country != "Unknown")).to_numpy(),
              "country Unknown": (te.country == "Unknown").to_numpy(), "education known": (te.education != "Unknown").to_numpy(),
              "education Unknown": (te.education == "Unknown").to_numpy()}
    for mth in sorted(te.first_contact.dt.to_period("M").unique()):
        groups[f"contacted {mth}"] = (te.first_contact.dt.to_period("M") == mth).to_numpy()
    sub = []
    for name in ["targeting rule: shortlist", "targeting · logistic_regression"]:
        m = methods[name]
        k20 = int(round(0.2 * len(y)))
        top20 = np.zeros(len(y), bool)
        top20[np.argsort(-m["score"], kind="stable")[:k20]] = True
        flagged = m["flagged"] if "rule" in name else top20
        t = ev.subgroup_table(te, flagged, groups).assign(method=name if "rule" in name else name + " (top 20%)")
        sub.append(t)
    sub_df = pd.concat(sub, ignore_index=True)
    sub_df.to_csv(out / "test_subgroups.csv", index=False)
    result["subgroups"] = json.loads(sub_df.to_json(orient="records"))

    (out / "test_results.json").write_text(json.dumps(result, indent=2, default=str, ensure_ascii=False) + "\n")
    print(metrics_df[["method", "pr_auc", "roc_auc", "lift@10%", "lift@20%", "flagged_share", "precision", "recall", "f1"]].round(3).to_string(index=False))
    print("Wrote reports/evaluation/test_results.json")


if __name__ == "__main__":
    main()
