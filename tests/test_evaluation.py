"""Tests for Step 09 evaluation.  Run: .venv-analysis/bin/pytest -q"""

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from sales_reinforcer import evaluation as ev  # noqa: E402


def frame():
    return pd.DataFrame({"country": ["USA", "K", "K", "C", "K", "USA"],
                         "outreach_depth": [1, 2, 1, 2, 2, 1],
                         "label": [0, 1, 0, 1, 1, 0]})


def test_segment_mask_matches_all_conditions():
    m = ev.segment_mask(frame(), [{"feature": "country", "value": "K"}, {"feature": "outreach_depth", "value": 2}])
    assert m.tolist() == [False, True, False, False, True, False]


def test_rule_scores_give_priority_to_best_ranked_segment():
    segs = [{"rank": 1, "conditions": [{"feature": "country", "value": "K"}]},
            {"rank": 2, "conditions": [{"feature": "outreach_depth", "value": 2}]}]
    s = ev.rule_scores(frame(), segs)
    assert s.tolist() == [0, 2, 2, 1, 2, 0]        # K rows get rank-1 priority even when also in rank 2


@pytest.mark.parametrize("n,k,base,expected", [
    (10, 5, 0.02, "untestable"), (200, 40, 0.02, "confirmed"), (100, 3, 0.02, "consistent (CI includes base)"),
    (500, 2, 0.02, "failed")])
def test_verdicts(n, k, base, expected):
    assert ev.verdict(n, k, base) == expected


def test_train_rate_consistency_flags_india_like_collapse():
    assert ev.train_rate_consistency(12, 0, 0.293) == pytest.approx(0.0157, abs=5e-4)
    assert ev.train_rate_consistency(12, 4, 0.293) > 0.5
    assert np.isnan(ev.train_rate_consistency(0, 0, 0.3))


def test_constant_scores_give_random_expectation_at_any_budget():
    y = np.array([1] * 10 + [0] * 190)
    pt, lo, hi = ev.bootstrap_budget(y, np.zeros(200), 0.10, n=200, seed=1)
    assert pt == pytest.approx(20 * 0.05) and lo <= pt <= hi


def test_perfect_scores_capture_all_positives():
    y = np.array([1] * 10 + [0] * 190)
    pt, _, _ = ev.bootstrap_budget(y, y.astype(float), 0.05, n=100)
    assert pt == pytest.approx(10)


def test_subgroup_table_rates():
    te = pd.DataFrame({"label": [1, 0, 1, 0, 0, 1]})
    flagged = np.array([True, True, False, False, True, False])
    t = ev.subgroup_table(te, flagged, {"A": np.array([1, 1, 1, 0, 0, 0], bool), "B": np.array([0, 0, 0, 1, 1, 1], bool)})
    a, b = t.set_index("subgroup").loc["A"], t.set_index("subgroup").loc["B"]
    assert a.selection_rate == pytest.approx(2 / 3) and a.recall == pytest.approx(0.5) and a.precision == pytest.approx(0.5)
    assert b.selection_rate == pytest.approx(1 / 3) and b.recall == 0 and b.precision == 0


FROZEN = ROOT / "reports/segments/frozen_segments.json"


@pytest.mark.skipif(not FROZEN.exists(), reason="run scripts/run_workflows.py first")
def test_changed_inputs_are_refused(tmp_path):
    doc = json.loads(FROZEN.read_text())
    doc["inputs"]["rl_config_sha"] = "0" * 16
    p = tmp_path / "frozen.json"
    p.write_text(json.dumps(doc))
    with pytest.raises(RuntimeError):
        ev.load_frozen(p)
    assert ev.load_frozen(p, strict=False)["freeze_verified"] is False
    assert ev.load_frozen(FROZEN)["freeze_verified"] is True
