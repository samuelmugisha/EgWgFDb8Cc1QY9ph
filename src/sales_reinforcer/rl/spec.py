"""Formal MDP specification generated from the live environments (methodology §05 deliverable)."""

from __future__ import annotations

from datetime import datetime, timezone

from .conditions import count_segments, enumerate_segments, feature_groups
from .envs import FeatureSelectionEnv, SegmentSearchEnv


def segment_spec(env: SegmentSearchEnv, name: str) -> dict:
    counts = count_segments(env.conditions, env.max_items)
    scored = [env.subset_info(s) for s in enumerate_segments(env.conditions, env.max_items)]
    groups = feature_groups(env.conditions)
    r = env.reward_fn
    return {
        "name": name,
        "data": {"split": "train", "rows": env.data.n, "positives": env.data.positives, "base_rate": env.data.base_rate},
        "features": {f: [str(env.conditions[i].value) for i in ids] for f, ids in groups.items()},
        "C": env.n_items, "n_actions": int(env.action_space.n), "obs_dim": int(env.observation_space.shape[0]),
        "max_conditions": env.max_items, "max_steps": env.max_steps, "min_conditions_to_stop": env.min_items_to_stop,
        "reward_mode": env.reward_mode, "invalid_action": env.invalid_action,
        "segments_by_k": counts, "segments_total": sum(v for k, v in counts.items() if k > 0),
        "feasible_segments": sum(s["feasible"] for s in scored),
        "reward": r.to_dict(),
    }


def feature_spec(env: FeatureSelectionEnv, name: str) -> dict:
    n = env.n_items
    return {"name": name, "features": env.features, "n": n, "n_actions": int(env.action_space.n),
            "obs_dim": int(env.observation_space.shape[0]), "subsets": 2 ** n, "max_steps": env.max_steps,
            "size_penalty": env.reward_fn.size_penalty}


def _example(env: SegmentSearchEnv) -> list[tuple[str, str, str]]:
    """Illustrative transitions like the methodology's table (state shown as condition labels)."""
    rows, s = [], ()
    plan = [c.id for c in env.conditions if (c.feature, c.value) in {("country", "USA"), ("education", "B27")}][:2]
    for a in [*plan, env.n_items + plan[0], env.stop_action]:
        nxt = env.transition(s, a)
        lab = lambda t: "{" + ", ".join(env.conditions[i].label for i in t) + "}" if t else "∅"
        rows.append((lab(s), env.describe_action(a), lab(nxt) + (" — terminal" if a == env.stop_action else "")))
        s = nxt
    return rows


def render_markdown(seg_specs: list[dict], feat_spec: dict, example_env: SegmentSearchEnv) -> str:
    L = ["# Sales Reinforcer — Step 05: MDP specification", "",
         f"Generated {datetime.now(timezone.utc).isoformat(timespec='seconds')} by `scripts/write_mdp_spec.py` "
         "from the live environments in `src/sales_reinforcer/rl/envs.py` (config `configs/rl.json`). "
         "All counts below are computed, not hand-written.", "",
         "## 1. Segment-search MDP (`SegmentSearchEnv`)", "",
         "Finds a conjunction of `feature = value` conditions (a customer segment). One condition per feature.", "",
         "| Element | Definition |", "|---|---|",
         "| Conditions *C* | Every `feature = value` from the Step 03 **train-fitted** categories (incl. `Other`, `Unknown`) for the workflow's features |",
         "| State *s* | Set of selected conditions (≤ one per feature, ≤ `max_conditions`), plus steps remaining |",
         "| Observation | `Box[0,1]^(C+1)`: multi-hot over conditions + fraction of steps remaining |",
         "| Initial state | ∅ (empty segment), step 0 |",
         "| Actions *A* | `Discrete(2C+1)`: `0..C−1` add *c* · `C..2C−1` remove *c* · `2C` stop |",
         "| Valid actions | add *c*: its feature unused and \\|s\\| < max_conditions · remove *c*: *c* ∈ s · stop: \\|s\\| ≥ min_conditions_to_stop |",
         "| Invalid actions | Masked (`env.action_masks()`, `info['action_mask']`); stepping one raises (`invalid_action='raise'`) or returns the infeasible reward with state unchanged (`'penalize'`) |",
         "| Transition *P* | Deterministic: add/remove updates the set; stop leaves it unchanged |",
         "| Termination | `stop` → terminated · step limit → truncated (final segment is still scored) |",
         "| Reward *R* | `terminal`: R(segment) on the final step, 0 otherwise · `incremental`: Φ(s′) − Φ(s), Φ(∅)=0, Φ(s)=R(s) (telescopes to R(final)) |",
         "| R(segment) | w_C·C + w_V·V − w_K·K if K ≥ 1 and size ≥ min_support, else infeasible_reward |",
         "| Discount γ | Agent parameter (methodology: 0.95); episodes are ≤ max_steps long |",
         "| Data | Train split of `outreach_first_call` only; validation/test are never seen by the environment |", ""]
    L += ["### Instances", "", "| | " + " | ".join(s["name"] for s in seg_specs) + " |",
          "|---|" + "---|" * len(seg_specs)]
    def row(label, fn):
        L.append(f"| {label} | " + " | ".join(str(fn(s)) for s in seg_specs) + " |")
    row("Features", lambda s: ", ".join(f"{f} ({len(v)})" for f, v in s["features"].items()))
    row("Conditions C", lambda s: s["C"])
    row("Actions 2C+1", lambda s: s["n_actions"])
    row("Observation dim C+1", lambda s: s["obs_dim"])
    row("max_conditions / max_steps", lambda s: f"{s['max_conditions']} / {s['max_steps']}")
    row("Segments with K = 1, 2, 3", lambda s: " / ".join(str(s["segments_by_k"].get(k, 0)) for k in (1, 2, 3)))
    row("Total non-empty segments", lambda s: f"{s['segments_total']:,}")
    row("Feasible (size ≥ min_support)", lambda s: s["feasible_segments"])
    row("Train rows / positives", lambda s: f"{s['data']['rows']:,} / {s['data']['positives']}")
    row("Reward C scale / prior", lambda s: f"{s['reward']['conversion_scale']} / {s['reward']['prior_strength']}")
    row("Reward w_C / w_V / w_K", lambda s: f"{s['reward']['w_conversion']} / {s['reward']['w_coverage']} / {s['reward']['w_complexity']}")
    row("min_support", lambda s: s["reward"]["min_support"])
    L += ["", "Rewards are per workflow, frozen in Step 06 (`scripts/tune_reward.py`, `reports/rl/reward_tuning.json`); "
          "the methodology's initial values are kept in `configs/rl.json` → `reward_initial`.", "",
          "### Illustrative transitions (targeting)", "", "| State | Action | Next state |", "|---|---|---|"]
    L += [f"| {a} | {b} | {c} |" for a, b, c in _example(example_env)]
    f = feat_spec
    L += ["", "## 2. Feature-selection MDP (`FeatureSelectionEnv`)", "",
          "| Element | Definition |", "|---|---|",
          f"| Items | n = {f['n']} eligible features: {', '.join(f['features'])} (dataset `all_subscribed`, train split) |",
          f"| State | Binary vector over the n features (2^n = {f['subsets']} subsets) + steps remaining |",
          f"| Actions | `Discrete(2n+1)` = {f['n_actions']}: add / remove feature *i*, stop (needs ≥ 1 feature) |",
          f"| Termination | stop, or {f['max_steps']} steps |",
          f"| Reward | Terminal: mean PR-AUC of class-weighted logistic regression under repeated stratified CV on train − {f['size_penalty']}·\\|subset\\|; cached per subset |",
          "", "With only six eligible features the subset space is tiny (exhaustive search is trivial); the environment "
          "exists for completeness and to compare agents on a second reward shape. The scaling case the methodology "
          "reserves DQN for (hundreds of features) does not arise in this dataset.", ""]
    return "\n".join(L)
