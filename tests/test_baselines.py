"""Tests for Step 04 baselines.  Run: .venv-analysis/bin/pytest -q"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from sales_reinforcer import baselines as bl  # noqa: E402
from sales_reinforcer.preprocess import fit_categories  # noqa: E402


# ── Metrics ───────────────────────────────────────────────────────────

def test_constant_scores_have_lift_one_regardless_of_row_order():
    # Positives concentrated at the start: order-based tie-breaking would show fake lift.
    y = np.array([1] * 20 + [0] * 180)
    p = np.full(200, 0.3)
    prec, rec, lift = bl.top_k_stats(y, p, 0.10)
    assert prec == pytest.approx(0.10) and lift == pytest.approx(1.0) and rec == pytest.approx(0.10)


def test_top_k_perfect_ranking():
    y = np.array([1] * 10 + [0] * 90)
    p = np.linspace(1, 0, 100)
    prec, rec, lift = bl.top_k_stats(y, p, 0.10)
    assert prec == 1.0 and rec == 1.0 and lift == pytest.approx(10.0)


def test_top_k_partial_tie_at_cutoff():
    y = np.array([1, 0, 1, 0, 0, 0])
    p = np.array([0.9, 0.5, 0.5, 0.5, 0.1, 0.1])   # top-2: one certain hit + 1 of 3 tied (1/3 positive)
    prec, _, _ = bl.top_k_stats(y, p, 2 / 6)
    assert prec == pytest.approx((1 + 1 / 3) / 2)


def test_threshold_maximises_f1_on_given_data():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.4, 0.35, 0.8])
    assert bl.choose_threshold(y, p) == pytest.approx(0.35)


def test_bootstrap_ci_reproducible_and_brackets_point_estimate():
    rng = np.random.default_rng(0)
    y = (rng.random(500) < 0.1).astype(int)
    p = y * 0.3 + rng.random(500)
    a = bl.bootstrap_ci(y, p, average_precision_score, n=200, seed=1)
    assert a == bl.bootstrap_ci(y, p, average_precision_score, n=200, seed=1)
    assert a[0] <= average_precision_score(y, p) <= a[1]


# ── Models ────────────────────────────────────────────────────────────

def test_segment_rate_backs_off_to_prior_for_unseen_cells():
    X = pd.DataFrame({"country": ["A"] * 100 + ["B"] * 100})
    y = np.array([1] * 50 + [0] * 50 + [0] * 100)
    m = bl.SegmentRateModel(["country"], prior_strength=0).fit(X, y)
    p = m.predict_proba(pd.DataFrame({"country": ["A", "B", "Z"]}))[:, 1]
    assert p.tolist() == pytest.approx([0.5, 0.0, 0.25])


def planted(n=3000, seed=0):
    """Chronologically ordered synthetic data where country 'K' has a 30% rate."""
    rng = np.random.default_rng(seed)
    country = rng.choice(["USA", "K", "C"], n, p=[0.6, 0.15, 0.25])
    education = rng.choice(["B1", "B2"], n)
    label = rng.random(n) < np.where(country == "K", 0.3, 0.02)
    split = np.array(["train"] * int(n * 0.6) + ["validation"] * int(n * 0.2) + ["test"] * (n - int(n * 0.6) - int(n * 0.2)))
    df = pd.DataFrame({"country": country, "education": education, "outreach_depth": 1, "label": label, "split": split})
    fitted = fit_categories(df[df.split == "train"], ["country", "education"], 1)
    return df, fitted


def test_run_baselines_recovers_planted_signal():
    df, fitted = planted()
    run = bl.run_baselines(df, fitted, "targeting", n_boot=50)
    res = run.results.set_index("model")
    assert res.loc["prior", "test_roc_auc"] == pytest.approx(0.5)
    assert res.loc["prior", "test_lift@10%"] == pytest.approx(1.0)
    for m in ("segment_rate", "logistic_regression", "decision_tree", "random_forest", "catboost"):
        assert res.loc[m, "test_roc_auc"] > 0.8, m


def test_selection_never_looks_at_test_labels():
    df, fitted = planted()
    a = bl.run_baselines(df, fitted, "targeting", n_boot=20)
    shuffled = df.copy()
    te = shuffled.split == "test"
    shuffled.loc[te, "label"] = np.random.default_rng(5).permutation(shuffled.loc[te, "label"].to_numpy())
    b = bl.run_baselines(shuffled, fitted, "targeting", n_boot=20)
    assert a.results.params.tolist() == b.results.params.tolist()
    assert a.results.threshold.tolist() == pytest.approx(b.results.threshold.tolist())
    pd.testing.assert_frame_equal(a.selection.drop(columns="fit_seconds"), b.selection.drop(columns="fit_seconds"))


def test_targeting_feature_set_is_decision_time_only():
    assert set(bl.FEATURE_SETS["targeting"]) == {"country", "education"}
    assert "outreach_depth" not in bl.FEATURE_SETS["targeting"]
