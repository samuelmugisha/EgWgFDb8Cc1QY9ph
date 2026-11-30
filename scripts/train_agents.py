#!/usr/bin/env python3
"""Sales Reinforcer — Step 07: train and compare agents.

For each segment workflow (targeting, activity) and the feature-selection env:
exhaustive (exact optimum), greedy, random search, tabular Q-learning, DQN and
Double DQN — each with a fresh environment (so evaluation counts are per agent),
multiple seeds, and the frozen Step 06 rewards. Training data only.

Outputs
  reports/rl/experiments/runs.jsonl     one JSON line per run: config, summary, top-10 segments, curve (every 10th episode)
  reports/rl/experiments/summary.csv    one row per run ("evaluations" is shared for the feature env,
                                        whose CV cache is reused; use "distinct_terminals" there)
  models/rl/<env>/<agent>_seed<k>.pkl|.npz   trained Q-tables / DQN weights (git-ignored)

Usage:  .venv-analysis/bin/python scripts/train_agents.py [--episodes 5000] [--seeds 5] [--dqn-seeds 3] [--quick]
"""

import argparse
import json
import pickle
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from sales_reinforcer.rl import load_rl_config  # noqa: E402
from sales_reinforcer.rl import agents as ag  # noqa: E402
from sales_reinforcer.rl.envs import make_feature_env, make_segment_env  # noqa: E402


def log_run(fh, env_name, env, run, cfg, optimum):
    ag.mark_optimum(run, optimum)
    summary = run.summary(env)
    top = [{"subset": " AND ".join(env.item_label(i) for i in s), "reward": r} for s, r in run.ranked[:10]]
    curve = [{k: (list(v) if isinstance(v, tuple) else v) for k, v in p.items()} for p in run.curve[::10]]
    rec = {"env": env_name, **summary, "config": cfg, "top10": top, "curve": curve,
           "found_optimum": run.extra.get("found_optimum"), "policy_is_optimum": run.extra.get("policy_is_optimum")}
    fh.write(json.dumps(rec, default=str) + "\n")
    fh.flush()
    print(f"  {env_name:11s} {run.agent:11s} seed={run.seed!s:4s} best={summary['best_reward']!s:.6s} "
          f"found_opt={rec['found_optimum']!s:5s} policy_opt={rec['policy_is_optimum']!s:5s} "
          f"first_opt_ep={run.first_optimal_episode!s:5s} evals={run.evaluations:5d} {run.runtime_s:6.1f}s", flush=True)
    return rec


def save_model(env_name, run):
    out = ROOT / "models" / "rl" / env_name
    out.mkdir(parents=True, exist_ok=True)
    if "q_table" in run.extra:
        with open(out / f"{run.agent}_seed{run.seed}.pkl", "wb") as f:
            pickle.dump({k: v for k, v in run.extra["q_table"].items()}, f)
    if "network" in run.extra:
        np.savez(out / f"{run.agent}_seed{run.seed}.npz", **run.extra["network"].state())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", type=int, default=5000)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--dqn-seeds", type=int, default=3)
    ap.add_argument("--feature-episodes", type=int, default=1000)
    ap.add_argument("--quick", action="store_true", help="tiny run for smoke testing")
    args = ap.parse_args()
    if args.quick:
        args.episodes, args.seeds, args.dqn_seeds, args.feature_episodes = 300, 2, 1, 100

    config = load_rl_config()
    base_seed = config["seed"]
    out = ROOT / "reports" / "rl" / "experiments"
    out.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    qcfg = ag.QConfig(episodes=args.episodes)
    dcfg = ag.DQNConfig(episodes=args.episodes)
    records = []
    t0 = time.perf_counter()

    with open(out / "runs.jsonl", "w") as fh:
        fh.write(json.dumps({"meta": {"started": started, "episodes": args.episodes, "seeds": args.seeds,
                                      "dqn_seeds": args.dqn_seeds, "q_config": asdict(qcfg), "dqn_config": asdict(dcfg),
                                      "rewards": config["reward"]}}) + "\n")
        envs = {wf: (lambda wf=wf: make_segment_env(wf)) for wf in config["workflows"]}
        envs["feature"] = lambda: make_feature_env()
        for name, make in envs.items():
            episodes = args.feature_episodes if name == "feature" else args.episodes
            q_c = ag.QConfig(episodes=episodes)
            d_c = ag.DQNConfig(episodes=episodes, warmup_steps=min(500, episodes))
            print(f"\n== {name}")
            shared_feature_env = make() if name == "feature" else None   # share the expensive CV cache
            mk = (lambda: shared_feature_env) if name == "feature" else make
            ex_env = mk()
            ex = ag.exhaustive(ex_env)
            optimum = ex.best[0]
            records.append(log_run(fh, name, ex_env, ex, {}, optimum))
            g_env = mk()
            records.append(log_run(fh, name, g_env, ag.greedy_search(g_env), {}, optimum))
            for k in range(args.seeds):
                seed = base_seed + k
                e = mk(); records.append(log_run(fh, name, e, ag.random_search(e, episodes, seed), {"episodes": episodes}, optimum))
                e = mk(); run = ag.q_learning(e, q_c, seed); records.append(log_run(fh, name, e, run, asdict(q_c), optimum)); save_model(name, run)
            for k in range(args.dqn_seeds):
                seed = base_seed + k
                for double in (False, True):
                    cfg = ag.DQNConfig(**{**asdict(d_c), "double": double})
                    e = mk(); run = ag.dqn(e, cfg, seed); records.append(log_run(fh, name, e, run, asdict(cfg), optimum)); save_model(name, run)
            # Ablation: the methodology's proposed γ = 0.95 (segment workflows only).
            if name != "feature":
                for k in range(args.seeds):
                    seed = base_seed + k
                    cfg = ag.QConfig(**{**asdict(q_c), "gamma": 0.95})
                    e = mk(); run = ag.q_learning(e, cfg, seed); run.agent = "q_learning_g0.95"
                    records.append(log_run(fh, name, e, run, asdict(cfg), optimum))
                for k in range(args.dqn_seeds):
                    seed = base_seed + k
                    cfg = ag.DQNConfig(**{**asdict(d_c), "double": True, "gamma": 0.95})
                    e = mk(); run = ag.dqn(e, cfg, seed); run.agent = "double_dqn_g0.95"
                    records.append(log_run(fh, name, e, run, asdict(cfg), optimum))

    cols = ["env", "agent", "seed", "episodes", "best_reward", "best_subset", "policy_subset", "policy_reward",
            "found_optimum", "policy_is_optimum", "first_optimal_episode", "evaluations", "distinct_terminals", "runtime_s"]
    pd.DataFrame(records)[cols].to_csv(out / "summary.csv", index=False)
    print(f"\nDone in {time.perf_counter() - t0:.0f}s → reports/rl/experiments/runs.jsonl, summary.csv; models/rl/")


if __name__ == "__main__":
    main()
