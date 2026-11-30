"""Sales Reinforcer — Step 09: held-out evaluation of the frozen segments (methodology §09).

The ONLY module that reads the test split for segment evaluation. Inputs are the frozen
Step 08 file (checksums verified) and the Step 04 baselines (re-fit deterministically:
train-fit, validation-selected — identical to Step 04).
"""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
from scipy.stats import binom
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

from . import ROOT
from .baselines import BUDGETS, top_k_stats
from .preprocess import load_dataset
from .workflows import FROZEN_PATH, MIN_VALIDATION, wilson

DATASETS = {"targeting": "outreach_first_call", "activity": "outreach_first_call", "subscription_activity": "all_subscribed"}
MIN_TEST = MIN_VALIDATION   # segments with fewer test rows are "untestable"


# ── Freeze ───────────────────────────────────────────────────────────

def _sha(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def load_frozen(path=FROZEN_PATH, strict: bool = True) -> dict:
    """Load the frozen segments and verify nothing they depend on changed since freezing."""
    doc = json.loads(path.read_text())
    now = {"processed_manifest_sha": _sha(ROOT / "data" / "processed" / "MANIFEST.json"),
           "rl_config_sha": _sha(ROOT / "configs" / "rl.json")}
    doc["freeze_verified"] = now == doc["inputs"]
    if strict and not doc["freeze_verified"]:
        raise RuntimeError(f"Inputs changed since segments were frozen: frozen {doc['inputs']} vs now {now}. "
                           "Re-run steps 06–08 before evaluating on test.")
    return doc


def test_frame(workflow: str) -> pd.DataFrame:
    df, _ = load_dataset(DATASETS[workflow])
    te = df[df.split == "test"].reset_index(drop=True)
    for c in ("first_call", "demo", "is_inbound"):
        if c in te and te[c].dtype == bool:
            te[c] = te[c].astype(int)
    return te


def segment_mask(df: pd.DataFrame, conditions: list[dict]) -> np.ndarray:
    m = np.ones(len(df), bool)
    for c in conditions:
        m &= df[c["feature"]].to_numpy() == c["value"]
    return m


# ── 1. Segment verdicts ──────────────────────────────────────────────

def verdict(n: int, k: int, base: float) -> str:
    if n < MIN_TEST:
        return "untestable"
    lo, _ = wilson(k, n)
    rate = k / n
    if rate >= base and lo > base:
        return "confirmed"
    if rate >= base:
        return "consistent (CI includes base)"
    return "failed"


def train_rate_consistency(n: int, k: int, train_rate: float) -> float:
    """P(observing ≤ k positives in n test rows) if the segment still converted at its training rate.
    Small values mean the training rate did NOT hold — informative even when n is too small to
    estimate a test rate (e.g. India: 0/12 vs 29% in training → p ≈ 0.016)."""
    return float(binom.cdf(k, n, train_rate)) if n else float("nan")


def evaluate_segments(frozen: dict, workflow: str, te: pd.DataFrame | None = None) -> pd.DataFrame:
    te = test_frame(workflow) if te is None else te
    base = float(te.label.mean())
    shortlist = set(frozen["workflows"][workflow]["shortlist_ranks"])
    rows = []
    for s in frozen["workflows"][workflow]["segments"]:
        m = segment_mask(te, s["conditions"])
        n, k = int(m.sum()), int(te.label[m].sum())
        lo, hi = wilson(k, n)
        rows.append({
            "rank": s["rank"], "segment": s["segment"], "shortlisted": s["rank"] in shortlist,
            "step08_confidence": s["confidence"],
            "train_lift": s["train_lift"], "val_lift": s["val_lift"], "val_n": s["val_n"],
            "test_n": n, "test_positives": k, "test_rate": k / n if n else np.nan,
            "test_ci_low": lo, "test_ci_high": hi if n else np.nan,
            "test_lift": (k / n) / base if n and base else np.nan,
            "test_lift_ci": (lo / base, hi / base) if n and base else (np.nan, np.nan),
            "test_coverage": n / len(te), "verdict": verdict(n, k, base),
            "p_if_train_rate_held": train_rate_consistency(n, k, s["train_rate"]),
        })
    return pd.DataFrame(rows)


# ── 2. Segment rules as prospect rankings ────────────────────────────

def rule_scores(te: pd.DataFrame, segments: list[dict]) -> np.ndarray:
    """Score = rank-based priority of the best frozen segment containing the prospect
    (higher = better); prospects in no listed segment score 0."""
    n_seg = len(segments)
    score = np.zeros(len(te))
    for s in segments:
        m = segment_mask(te, s["conditions"])
        score = np.where(m, np.maximum(score, n_seg + 1 - s["rank"]), score)
    return score


def bootstrap_budget(y: np.ndarray, p: np.ndarray, share: float, n: int = 1000, seed: int = 0) -> tuple[float, float, float]:
    """Expected first calls when contacting the top `share` of prospects (ties in expectation),
    with a 95% bootstrap interval over test prospects."""
    rng = np.random.default_rng(seed)
    k = max(1, int(round(share * len(y))))
    point = top_k_stats(y, p, share)[0] * k
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        vals.append(top_k_stats(y[idx], p[idx], share)[0] * k)
    return float(point), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def ranking_metrics(y: np.ndarray, p: np.ndarray, flagged: np.ndarray | None = None) -> dict:
    out = {"pr_auc": average_precision_score(y, p),
           "roc_auc": roc_auc_score(y, p) if 0 < y.sum() < len(y) else np.nan}
    for s in BUDGETS:
        prec, rec, lift = top_k_stats(y, p, s)
        out[f"precision@{int(s*100)}%"], out[f"recall@{int(s*100)}%"], out[f"lift@{int(s*100)}%"] = prec, rec, lift
    if flagged is not None:
        out.update({"flagged_share": float(flagged.mean()),
                    "precision": precision_score(y, flagged, zero_division=0),
                    "recall": recall_score(y, flagged, zero_division=0),
                    "f1": f1_score(y, flagged, zero_division=0)})
    return out


# ── 3. Subgroups / fairness ──────────────────────────────────────────

def subgroup_table(te: pd.DataFrame, flagged: np.ndarray, groups: dict[str, np.ndarray]) -> pd.DataFrame:
    """Per subgroup: size, base rate, share selected by the rule, and recall/precision among them."""
    y = te.label.to_numpy().astype(bool)
    rows = []
    for name, g in groups.items():
        g = np.asarray(g, bool)
        sel = flagged & g
        rows.append({"subgroup": name, "n": int(g.sum()), "positives": int(y[g].sum()),
                     "base_rate": y[g].mean() if g.any() else np.nan,
                     "selection_rate": sel.sum() / g.sum() if g.any() else np.nan,
                     "recall": (sel & y).sum() / y[g].sum() if y[g].any() else np.nan,
                     "precision": (sel & y).sum() / sel.sum() if sel.any() else np.nan})
    return pd.DataFrame(rows)
