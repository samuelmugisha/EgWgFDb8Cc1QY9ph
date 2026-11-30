"""Tests for Step 08 workflows.  Run: .venv-analysis/bin/pytest -q"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from sales_reinforcer import workflows as wf  # noqa: E402
from sales_reinforcer.rl.conditions import ConditionMatrix, build_conditions  # noqa: E402
from sales_reinforcer.rl.rewards import SegmentReward  # noqa: E402


def make_workflow(val_country_k_rate=0.4, k_in_validation=True, seed=0):
    rng = np.random.default_rng(seed)
    def frame(n, k_rate, with_k=True):
        country = rng.choice(["USA", "K", "C"] if with_k else ["USA", "C"], n)
        edu = rng.choice(["B1", "B2"], n)
        y = rng.random(n) < np.where(country == "K", k_rate, 0.03)
        return pd.DataFrame({"country": country, "education": edu, "label": y})
    train, val = frame(3000, 0.4), frame(1000, val_country_k_rate, k_in_validation)
    fitted = {"country": {"kept": ["C", "K", "USA"]}, "education": {"kept": ["B1", "B2"]}}
    conds = build_conditions(train, fitted, ["country", "education"])
    return wf.WorkflowData("t", "y", ConditionMatrix(train, conds), ConditionMatrix(val, conds),
                           SegmentReward(conversion_scale="lift", min_support=30), 2, "test")


def test_wilson_interval():
    lo, hi = wf.wilson(10, 100)
    assert lo < 0.1 < hi and lo == pytest.approx(0.0552, abs=1e-3)
    assert wf.wilson(0, 0) == (0.0, 1.0)


def test_ranking_is_by_training_reward_and_reports_both_splits():
    r = wf.rank_segments(make_workflow(), 10)
    assert r["reward"].is_monotonic_decreasing
    top = r.iloc[0]
    assert "country = K" in top.segment and top.train_lift > 2 and top.val_n > 0
    assert top.confidence == "high" and top.validation == "replicated"


def test_validation_failure_lowers_confidence_and_leaves_shortlist():
    r = wf.rank_segments(make_workflow(val_country_k_rate=0.0), 10)
    k = r[r.segment == "country = K"].iloc[0]
    assert k.validation == "failed" and k.confidence == "low"
    assert "country = K" not in wf.shortlist(r).segment.tolist()


def test_untestable_segments_are_marked_untested_not_confident():
    r = wf.rank_segments(make_workflow(k_in_validation=False), 10)
    k = r[r.segment == "country = K"].iloc[0]
    assert k.validation == "untestable" and k.confidence == "untested"
    assert any("untestable on validation" in f for f in k["flags"])
    assert "country = K" in wf.shortlist(r).segment.tolist()          # kept as a hypothesis for Step 09


def test_near_duplicates_are_flagged_and_dropped_from_shortlist():
    r = wf.rank_segments(make_workflow(), 10)
    k_rank = int(r[r.segment == "country = K"]["rank"].iloc[0])
    dups = r[r.near_duplicate_of == k_rank]
    # 'K AND B1' covers ~half of K → not a duplicate at Jaccard 0.8; force one with a lower threshold
    old = wf.DUPLICATE_JACCARD
    try:
        wf.DUPLICATE_JACCARD = 0.4
        r2 = wf.rank_segments(make_workflow(), 10)
        assert (r2.near_duplicate_of.notna()).any()
        assert set(wf.shortlist(r2).segment) & set(r2[r2.near_duplicate_of.notna()].segment) == set()
    finally:
        wf.DUPLICATE_JACCARD = old
    assert len(dups) == 0


def test_below_base_segments_are_flagged():
    r = wf.rank_segments(make_workflow(), 20)
    below = r[r.train_lift < 1]
    assert all("below base rate on train" in f for f in below["flags"])
    assert set(below.segment) & set(wf.shortlist(r, 20).segment) == set()


PROCESSED = ROOT / "data/processed/MANIFEST.json"


@pytest.mark.skipif(not PROCESSED.exists(), reason="run scripts/preprocess_crm.py first")
def test_real_workflows_never_read_test_split():
    for name in ("targeting", "activity", "subscription_activity"):
        w = wf.load_workflow(name)
        from sales_reinforcer.preprocess import load_dataset
        ds = "all_subscribed" if name == "subscription_activity" else "outreach_first_call"
        df, _ = load_dataset(ds)
        assert w.train.n == (df.split == "train").sum() and w.validation.n == (df.split == "validation").sum()


@pytest.mark.skipif(not (ROOT / "reports/segments/frozen_segments.json").exists(), reason="run scripts/run_workflows.py")
def test_frozen_file_is_complete():
    doc = json.loads((ROOT / "reports/segments/frozen_segments.json").read_text())
    assert set(doc["workflows"]) == {"targeting", "activity", "subscription_activity"}
    for w in doc["workflows"].values():
        assert w["segments"] and all(s["conditions"] for s in w["segments"])
        assert "test" not in w
