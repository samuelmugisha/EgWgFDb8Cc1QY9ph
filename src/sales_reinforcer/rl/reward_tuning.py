"""Sales Reinforcer — Step 06: tune the segment reward on development data.

Question a reward must answer well: *if prospects are ranked by the best reward of a
segment they belong to, do later prospects convert better?*

Protocol
  • Development data = train + validation (test is never touched).
  • Forward-chaining folds: fit segment statistics on contacts before an origin date,
    evaluate on the following `horizon_days` of contacts. Categories are re-fitted per fold.
  • Score of an evaluation prospect = max reward over feasible fit-segments containing it
    (prospects in no feasible segment rank last).
  • Metric = PR-AUC ÷ base rate (fold-normalised), averaged over folds; lift@10%/20% reported.
  • Sanity rule: the first min(5, #above-base) ranked segments must have lift ≥ 0.9 on the fit data
    (a ranked list shown to sales users must not lead with clearly below-average groups).
  • Selection = one-standard-error rule: among sane configs within one bootstrap SE of the
    best, choose the one closest to the methodology defaults.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from ..baselines import top_k_stats
from ..preprocess import apply_categories, fit_categories
from .conditions import ConditionMatrix, build_conditions, enumerate_segments
from .rewards import SegmentReward

DEFAULTS = {"conversion_scale": "raw", "prior_strength": 0, "w_conversion": 0.7, "w_complexity": 0.005, "min_support": 50}

DEFAULT_GRID = {
    "conversion_scale": ["raw", "lift"],
    "prior_strength": [0, 20, 50, 200],
    "w_conversion": [0.5, 0.7, 0.9],          # w_coverage = 1 − w_conversion
    "w_complexity": [0.0, 0.005, 0.02],
    "min_support": [30, 50, 100],
}


def grid_configs(grid: dict = DEFAULT_GRID) -> list[dict]:
    keys = list(grid)
    return [dict(zip(keys, vals)) for vals in itertools.product(*(grid[k] for k in keys))]


def make_reward(cfg: dict) -> SegmentReward:
    return SegmentReward(w_conversion=cfg["w_conversion"], w_coverage=round(1 - cfg["w_conversion"], 10),
                         w_complexity=cfg["w_complexity"], min_support=cfg["min_support"],
                         conversion_scale=cfg["conversion_scale"], prior_strength=cfg["prior_strength"])


# ── Folds ────────────────────────────────────────────────────────────

@dataclass
class Fold:
    origin: pd.Timestamp
    fit: ConditionMatrix
    segments: list[tuple[int, ...]]
    fit_counts: np.ndarray        # (n_segments, 2): size, positives on the fit rows
    eval_masks: np.ndarray        # (n_eval, n_segments) membership of evaluation prospects
    y_eval: np.ndarray

    @property
    def eval_base(self) -> float:
        return float(self.y_eval.mean())


def forward_folds(dev: pd.DataFrame, features, origins, horizon_days: int = 42, min_category_count: int = 30,
                  max_conditions: int = 3) -> list[Fold]:
    if (dev["split"] == "test").any():
        raise ValueError("development data must not contain the test split")
    folds = []
    for origin in pd.to_datetime(origins):
        fit_df = dev[dev["first_contact"] < origin]
        ev_df = dev[(dev["first_contact"] >= origin) & (dev["first_contact"] < origin + pd.Timedelta(days=horizon_days))]
        cats = [f for f in features if f in ("country", "education")]
        fitted = fit_categories(fit_df, cats, min_category_count)
        fit_df, ev_df = apply_categories(fit_df, fitted), apply_categories(ev_df, fitted)
        conds = build_conditions(fit_df, fitted, features)
        fit_m, ev_m = ConditionMatrix(fit_df, conds), ConditionMatrix(ev_df, conds)
        segs = list(enumerate_segments(conds, max_conditions))
        counts = np.array([fit_m.counts(s) for s in segs])
        masks = np.column_stack([ev_m.mask(s) for s in segs])
        folds.append(Fold(origin, fit_m, segs, counts, masks, ev_m.y))
    return folds


# ── Scoring ──────────────────────────────────────────────────────────

def segment_rewards(reward: SegmentReward, fold: Fold) -> np.ndarray:
    n, p0 = fold.fit.n, fold.fit.base_rate
    return np.array([reward(size, pos, len(s), n, p0) for (size, pos), s in zip(fold.fit_counts, fold.segments)])


def prospect_scores(rewards: np.ndarray, eval_masks: np.ndarray, infeasible: float) -> np.ndarray:
    """Max reward over feasible segments containing each prospect; others get `infeasible`."""
    feasible = rewards > infeasible
    if not feasible.any():
        return np.full(eval_masks.shape[0], infeasible)
    vals = np.where(eval_masks[:, feasible], rewards[feasible], -np.inf).max(axis=1)
    return np.where(np.isfinite(vals), vals, infeasible)


SANITY_TOP_K = 5
SANITY_MIN_LIFT = 0.9   # tolerance: near-average groups (noise) are fine; clearly worse ones are not


def evaluate_config(cfg: dict, folds: list[Fold], sanity_top_k: int = SANITY_TOP_K) -> dict:
    reward = make_reward(cfg)
    per_fold, sane, tops = [], True, []
    for f in folds:
        R = segment_rewards(reward, f)
        feasible = R > reward.infeasible_reward
        if feasible.any():
            order = [i for i in np.argsort(-np.where(feasible, R, -np.inf), kind="stable") if feasible[i]]
            lifts = (f.fit_counts[order, 1] / f.fit_counts[order, 0]) / f.fit.base_rate
            # The first min(k, #above-base) ranks must not be clearly below average
            # (lift < SANITY_MIN_LIFT); fails outright if no segment beats the base rate.
            k = min(sanity_top_k, int((lifts >= 1.0).sum()))
            sane &= k > 0 and bool((lifts[:k] >= SANITY_MIN_LIFT).all())
            tops.append(" AND ".join(f.fit.conditions[i].label for i in f.segments[order[0]]))
        else:
            sane = False
            tops.append(None)
        s = prospect_scores(R, f.eval_masks, reward.infeasible_reward)
        pr = average_precision_score(f.y_eval, s)
        per_fold.append({"pr_auc_norm": pr / f.eval_base, "lift10": top_k_stats(f.y_eval, s, 0.10)[2],
                         "lift20": top_k_stats(f.y_eval, s, 0.20)[2]})
    pf = pd.DataFrame(per_fold)
    return {**cfg, "score": float(pf.pr_auc_norm.mean()), "score_min_fold": float(pf.pr_auc_norm.min()),
            "lift10": float(pf.lift10.mean()), "lift20": float(pf.lift20.mean()),
            "last_fold_score": float(pf.pr_auc_norm.iloc[-1]), "sane": bool(sane),
            "top_segments": tops, "distance_to_defaults": sum(cfg[k] != v for k, v in DEFAULTS.items())}


def bootstrap_se(cfg: dict, folds: list[Fold], n: int = 300, seed: int = 0) -> float:
    """SE of the fold-mean normalised PR-AUC, resampling evaluation prospects (stratified) within each fold."""
    rng = np.random.default_rng(seed)
    reward = make_reward(cfg)
    scored = [(f.y_eval.astype(int), prospect_scores(segment_rewards(reward, f), f.eval_masks, reward.infeasible_reward))
              for f in folds]
    vals = []
    for _ in range(n):
        fold_vals = []
        for y, s in scored:
            pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
            idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
            fold_vals.append(average_precision_score(y[idx], s[idx]) / y.mean())
        vals.append(np.mean(fold_vals))
    return float(np.std(vals))


def tune(folds: list[Fold], grid: dict = DEFAULT_GRID, n_boot: int = 300, seed: int = 0,
         sanity_top_k: int = SANITY_TOP_K) -> tuple[pd.DataFrame, dict]:
    results = pd.DataFrame([evaluate_config(c, folds, sanity_top_k) for c in grid_configs(grid)])
    sane = results[results.sane]
    if sane.empty:
        raise RuntimeError("no configuration passes the sanity rule")
    best = sane.sort_values("score", ascending=False).iloc[0]
    se = bootstrap_se(best[list(DEFAULTS)].to_dict(), folds, n_boot, seed)
    within = sane[sane.score >= best.score - se]
    chosen = within.sort_values(["distance_to_defaults", "score"], ascending=[True, False]).iloc[0]
    selection = {"sanity_top_k": sanity_top_k, "best": best.to_dict(), "se": se, "threshold": float(best.score - se),
                 "n_within_one_se": int(len(within)), "chosen": chosen.to_dict()}
    return results, selection
