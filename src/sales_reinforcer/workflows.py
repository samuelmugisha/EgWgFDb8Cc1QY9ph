"""Sales Reinforcer — Step 08: the two optimisation workflows (methodology §08).

  targeting   who to contact — pre-contact attributes only (country, education)
  activity    which recorded sales activities co-occur with the outcome — association only
              • first-call outcome (outreach_first_call): + outreach depth
              • subscription outcome (all_subscribed): first call, demo, outreach depth, inbound flag

Segments are ranked on the TRAIN split with the frozen Step 06 reward (the exact ranking —
Step 07 showed every agent reaches the same list), checked on VALIDATION for stability,
flagged, and written to a frozen file for Step 09. The test split is never read here.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import ROOT
from .preprocess import load_dataset
from .rl import load_rl_config
from .rl.conditions import ConditionMatrix, build_conditions, enumerate_segments
from .rl.envs import workflow_reward
from .rl.rewards import SegmentReward

FROZEN_PATH = ROOT / "reports" / "segments" / "frozen_segments.json"

SUBSCRIPTION_ACTIVITY = {
    "dataset": "all_subscribed",
    "features": ["first_call", "demo", "outreach_depth", "is_inbound"],
    "reward": SegmentReward(conversion_scale="lift", min_support=30),
    "max_conditions": 3,
}

# Thresholds for flags / confidence (documented in the notebook).
SMALL_TRAIN = 50          # train rows below this → "small segment"
MIN_VALIDATION = 30       # validation rows below this → cannot be checked on validation
DUPLICATE_JACCARD = 0.8   # membership overlap with a higher-ranked segment → near-duplicate


def wilson(k, n, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return float(max(0.0, c - h)), float(min(1.0, c + h))


@dataclass
class WorkflowData:
    name: str
    outcome: str
    train: ConditionMatrix
    validation: ConditionMatrix
    reward: SegmentReward
    max_conditions: int
    decision_note: str


def _bools_to_int(df: pd.DataFrame, cols) -> pd.DataFrame:
    df = df.copy()
    for c in cols:
        if c in df and df[c].dtype == bool:
            df[c] = df[c].astype(int)
    return df


def load_workflow(name: str) -> WorkflowData:
    cfg = load_rl_config()
    if name in cfg["workflows"]:
        df, man = load_dataset(cfg["dataset"])
        feats = cfg["workflows"][name]["features"]
        outcome = "first call within 180 days (outreach prospects)"
        reward, max_k = workflow_reward(name, cfg), cfg["segment_env"]["max_conditions"]
        note = ("pre-contact attributes only" if name == "targeting" else
                "outreach depth is recorded during outreach; its timing vs the first call is unknown — association only")
    elif name == "subscription_activity":
        spec = SUBSCRIPTION_ACTIVITY
        df, man = load_dataset(spec["dataset"])
        feats = spec["features"]
        df = _bools_to_int(df, feats)
        outcome = "subscribed (all prospects, incl. likely inbound)"
        reward, max_k = spec["reward"], spec["max_conditions"]
        note = ("first call and demo precede subscription but are themselves outcomes of sales effort and prospect "
                "interest — association only; is_inbound is a population flag, not an activity")
    else:
        raise ValueError(f"unknown workflow {name!r}")
    train = df[df.split == "train"]
    conds = build_conditions(train, man["fitted_categories"], feats)
    return WorkflowData(name, outcome, ConditionMatrix(train, conds), ConditionMatrix(df[df.split == "validation"], conds),
                        reward, max_k, note)


def rank_segments(w: WorkflowData, top_n: int = 20) -> pd.DataFrame:
    """Exact ranking of feasible segments by training reward, with train/validation statistics and flags."""
    tr, va, r = w.train, w.validation, w.reward
    rows = []
    for s in enumerate_segments(tr.conditions, w.max_conditions):
        size, pos = tr.counts(s)
        comp = r.components(size, pos, len(s), tr.n, tr.base_rate)
        if comp["feasible"]:
            rows.append((s, comp))
    rows.sort(key=lambda x: (-x[1]["reward"], x[0]))
    rows = rows[:top_n]

    out, kept_masks = [], []
    for rank, (s, comp) in enumerate(rows, 1):
        tr_mask = tr.mask(s)
        v_n, v_pos = va.counts(s)
        t_lo, t_hi = wilson(comp["positives"], comp["size"])
        v_rate = v_pos / v_n if v_n else np.nan
        v_lo, v_hi = wilson(v_pos, v_n) if v_n else (np.nan, np.nan)
        labels = [tr.conditions[i].label for i in s]
        flags = []
        if comp["rate"] < tr.base_rate:
            flags.append("below base rate on train")
        if comp["size"] < SMALL_TRAIN:
            flags.append(f"small segment (<{SMALL_TRAIN} train rows)")
        if t_lo <= tr.base_rate:
            flags.append("train CI includes base rate")
        if v_n < MIN_VALIDATION:
            flags.append(f"untestable on validation ({v_n} rows)")
        elif v_rate < va.base_rate:
            flags.append("below base rate on validation")
        if any(str(tr.conditions[i].value) in ("Unknown", "Other") for i in s):
            flags.append("defined by missing or pooled values")
        dup_of = None
        for j, m in kept_masks:
            inter = (tr_mask & m).sum()
            union = (tr_mask | m).sum()
            if union and inter / union >= DUPLICATE_JACCARD:
                dup_of = j
                flags.append(f"near-duplicate of #{j}")
                break
        kept_masks.append((rank, tr_mask))
        # Two separate questions: is the training signal real, and did it hold on validation?
        significant = t_lo > tr.base_rate
        if v_n < MIN_VALIDATION:
            validation = "untestable"
        elif v_rate >= va.base_rate:
            validation = "replicated"
        else:
            validation = "failed"
        if significant and validation == "replicated" and v_lo > va.base_rate:
            confidence = "high"
        elif significant and validation == "replicated":
            confidence = "medium"
        elif significant and validation == "untestable":
            confidence = "untested"
        else:
            confidence = "low"
        out.append({
            "rank": rank, "segment": " AND ".join(labels),
            "conditions": [{"feature": tr.conditions[i].feature, "value": _jsonable(tr.conditions[i].value)} for i in s],
            "K": len(s), "reward": comp["reward"],
            "train_n": comp["size"], "train_positives": comp["positives"], "train_rate": comp["rate"],
            "train_ci_low": t_lo, "train_ci_high": t_hi, "train_lift": comp["lift"], "coverage": comp["V"],
            "val_n": v_n, "val_positives": v_pos, "val_rate": v_rate, "val_ci_low": v_lo, "val_ci_high": v_hi,
            "val_lift": v_rate / va.base_rate if v_n and va.base_rate else np.nan,
            "train_significant": significant, "validation": validation,
            "near_duplicate_of": dup_of, "confidence": confidence, "flags": flags,
        })
    return pd.DataFrame(out)


def _jsonable(v):
    return v.item() if hasattr(v, "item") else v


def shortlist(ranked: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    """Recommended list: significant on train, not a near-duplicate, not a validation failure.
    Untested segments stay — they are the hypotheses Step 09 / a forward test must check."""
    keep = ranked[ranked["train_significant"] & ranked["near_duplicate_of"].isna() & (ranked["validation"] != "failed")]
    return keep.head(n)


def _sha(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def freeze(results: dict[str, tuple[WorkflowData, pd.DataFrame]], path=FROZEN_PATH) -> dict:
    """Write the frozen segment definitions Step 09 will evaluate on the test split."""
    manifest = ROOT / "data" / "processed" / "MANIFEST.json"
    doc = {
        "frozen_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "note": "Ranked on train, checked on validation. The test split was not read. Do not edit — re-run step 08.",
        "inputs": {"processed_manifest_sha": _sha(manifest), "rl_config_sha": _sha(ROOT / "configs" / "rl.json")},
        "thresholds": {"small_train": SMALL_TRAIN, "min_validation": MIN_VALIDATION, "duplicate_jaccard": DUPLICATE_JACCARD},
        "workflows": {},
    }
    for name, (w, ranked) in results.items():
        doc["workflows"][name] = {
            "outcome": w.outcome, "decision_time_note": w.decision_note, "reward": w.reward.to_dict(),
            "train": {"n": w.train.n, "positives": w.train.positives, "base_rate": w.train.base_rate},
            "validation": {"n": w.validation.n, "positives": w.validation.positives, "base_rate": w.validation.base_rate},
            "segments": json.loads(ranked.to_json(orient="records")),
            "shortlist_ranks": shortlist(ranked)["rank"].tolist(),
        }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n")
    return doc
