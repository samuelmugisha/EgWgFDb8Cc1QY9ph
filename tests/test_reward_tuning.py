"""Tests for Step 06 reward tuning.  Run: .venv-analysis/bin/pytest -q"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from sales_reinforcer.rl import reward_tuning as rt  # noqa: E402
from sales_reinforcer.rl.rewards import SegmentReward  # noqa: E402


def dev_frame(n=3000, seed=0):
    """Synthetic development data over 2021 with a persistent good segment (country K)
    and a big below-average group (USA) that a coverage-heavy reward would favour."""
    rng = np.random.default_rng(seed)
    dates = pd.Timestamp("2021-01-01") + pd.to_timedelta(rng.integers(0, 150, n), unit="D")
    country = rng.choice(["USA", "K", "C"], n, p=[0.7, 0.1, 0.2])
    edu = rng.choice(["B1", "B2"], n)
    label = rng.random(n) < np.select([country == "K", country == "USA"], [0.25, 0.02], 0.05)
    return pd.DataFrame({"first_contact": dates, "country": country, "education": edu, "outreach_depth": 1,
                         "label": label, "split": "train"})


ORIGINS = ["2021-03-01", "2021-04-01"]


@pytest.fixture(scope="module")
def folds():
    return rt.forward_folds(dev_frame(), ["country", "education"], ORIGINS, horizon_days=30)


def test_folds_are_forward_and_never_include_test():
    df = dev_frame()
    with pytest.raises(ValueError):
        rt.forward_folds(df.assign(split="test"), ["country"], ORIGINS)
    fs = rt.forward_folds(df, ["country", "education"], ORIGINS, horizon_days=30)
    for f, origin in zip(fs, pd.to_datetime(ORIGINS)):
        assert f.fit.n == (df.first_contact < origin).sum()
        in_eval = (df.first_contact >= origin) & (df.first_contact < origin + pd.Timedelta(days=30))
        assert len(f.y_eval) == in_eval.sum()


def test_categories_are_refit_per_fold():
    df = dev_frame()
    late = df.first_contact >= "2021-04-01"
    df.loc[late & (df.country == "C"), "country"] = "NEW"          # value appears only after the origin
    f = rt.forward_folds(df, ["country"], ["2021-04-01"], horizon_days=30, min_category_count=1)[0]
    assert "NEW" not in [c.value for c in f.fit.conditions]


def test_prospect_scores_take_max_over_feasible_segments():
    masks = np.array([[1, 1, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0]], bool)
    rewards = np.array([0.5, 0.2, -1.0])                           # third segment infeasible
    assert rt.prospect_scores(rewards, masks, -1.0).tolist() == [0.5, 0.2, -1.0, -1.0]


def test_make_reward_keeps_weights_summing_to_one():
    r = rt.make_reward({"conversion_scale": "lift", "prior_strength": 20, "w_conversion": 0.9,
                        "w_complexity": 0.0, "min_support": 30})
    assert isinstance(r, SegmentReward) and r.w_coverage == pytest.approx(0.1)


def test_sanity_rule_flags_coverage_dominated_reward(folds):
    coverage_heavy = {"conversion_scale": "raw", "prior_strength": 0, "w_conversion": 0.5, "w_complexity": 0.0, "min_support": 30}
    res = rt.evaluate_config(coverage_heavy, folds)
    assert not res["sane"] and "USA" in res["top_segments"][0]
    lift = {**coverage_heavy, "conversion_scale": "lift", "w_conversion": 0.9}
    good = rt.evaluate_config(lift, folds)
    assert good["sane"] and good["score"] > 1.5 and "K" in good["top_segments"][0]


def test_tune_selects_sane_config_within_one_se(folds):
    grid = {"conversion_scale": ["raw", "lift"], "prior_strength": [0, 50], "w_conversion": [0.5, 0.9],
            "w_complexity": [0.005], "min_support": [30]}
    results, sel = rt.tune(folds, grid, n_boot=50)
    chosen = sel["chosen"]
    assert chosen["sane"]
    assert chosen["score"] >= sel["best"]["score"] - sel["se"] - 1e-12
    within = results[results.sane & (results.score >= sel["threshold"])]
    assert chosen["distance_to_defaults"] == within.distance_to_defaults.min()


def test_evaluation_is_deterministic(folds):
    cfg = {"conversion_scale": "lift", "prior_strength": 20, "w_conversion": 0.7, "w_complexity": 0.005, "min_support": 30}
    assert rt.evaluate_config(cfg, folds) == rt.evaluate_config(cfg, folds)


def test_frozen_config_is_per_workflow_and_sane():
    cfg = json.loads((ROOT / "configs/rl.json").read_text())
    if "reward_initial" not in cfg:
        pytest.skip("reward not tuned yet (run scripts/tune_reward.py)")
    from sales_reinforcer.rl.envs import workflow_reward
    for wf in cfg["workflows"]:
        r = workflow_reward(wf, cfg)
        assert r.w_conversion + r.w_coverage == pytest.approx(1.0)
        assert r.min_support >= 1


def test_top_k_sanity_rejects_below_base_segments_lower_in_the_list(folds):
    # With raw C and heavy coverage weight, USA (below base) appears in the top 5 even if #1 is fine.
    cfg = {"conversion_scale": "raw", "prior_strength": 0, "w_conversion": 0.7, "w_complexity": 0.0, "min_support": 30}
    assert rt.evaluate_config(cfg, folds, sanity_top_k=1)["sane"] != rt.evaluate_config(cfg, folds, sanity_top_k=5)["sane"] \
        or not rt.evaluate_config(cfg, folds, sanity_top_k=5)["sane"]
