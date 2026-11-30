"""Tests for Step 05 environments: transitions, action masks, termination, rewards.
Run: .venv-analysis/bin/pytest -q"""

import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from gymnasium.utils.env_checker import check_env

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from sales_reinforcer.rl.conditions import (  # noqa: E402
    ConditionMatrix, build_conditions, count_segments, enumerate_segments)
from sales_reinforcer.rl.envs import FeatureSelectionEnv, SegmentSearchEnv  # noqa: E402
from sales_reinforcer.rl.rewards import FeatureSubsetReward, SegmentReward  # noqa: E402


def frame(n=400, seed=0):
    rng = np.random.default_rng(seed)
    country = rng.choice(["USA", "K", "C"], n, p=[0.6, 0.2, 0.2])
    edu = rng.choice(["B1", "B2"], n)
    depth = rng.choice([1, 2], n)
    label = rng.random(n) < np.where((country == "K") & (edu == "B2"), 0.5, 0.03)
    return pd.DataFrame({"country": country, "education": edu, "outreach_depth": depth, "label": label})


FITTED = {"country": {"kept": ["C", "K", "USA"]}, "education": {"kept": ["B1", "B2"]}}


def env(features=("country", "education"), reward=None, **kw):
    df = frame()
    conds = build_conditions(df, FITTED, features)
    return SegmentSearchEnv(ConditionMatrix(df, conds), reward or SegmentReward(min_support=10), **kw)


def cid(e, feature, value):
    return next(c.id for c in e.conditions if c.feature == feature and c.value == value)


# ── Spaces & Gymnasium compliance ─────────────────────────────────────

def test_spaces_and_condition_set():
    e = env()
    labels = [c.label for c in e.conditions]
    assert labels == ["country = C", "country = K", "country = USA", "country = Other", "education = B1",
                      "education = B2", "education = Other"]
    assert e.action_space.n == 2 * 7 + 1
    assert e.observation_space.shape == (8,)


def test_gymnasium_env_checker_passes():
    check_env(env(invalid_action="penalize"), skip_render_check=True)


# ── Action masks ──────────────────────────────────────────────────────

def test_initial_mask_allows_only_additions():
    e = env()
    _, info = e.reset(seed=0)
    m = info["action_mask"]
    assert m[: e.n_items].all() and not m[e.n_items:].any()        # no remove, no stop on ∅


def test_same_feature_conditions_are_masked_after_adding_one():
    e = env()
    e.reset(seed=0)
    k = cid(e, "country", "K")
    e.step(k)
    m = e.action_masks()
    for c in e.conditions:
        if c.feature == "country":
            assert not m[c.id]
        else:
            assert m[c.id]
    assert m[e.n_items + k] and m[e.stop_action]
    assert m.sum() == 3 + 1 + 1                                       # 3 education adds, remove K, stop


def test_max_conditions_blocks_further_additions():
    e = env(features=("country", "education", "outreach_depth"), max_conditions=2, max_steps=5)
    e.reset(seed=0)
    e.step(cid(e, "country", "K")); e.step(cid(e, "education", "B2"))
    assert not e.action_masks()[: e.n_items].any()


def test_invalid_action_raises_by_default_and_penalizes_when_configured():
    e = env()
    e.reset(seed=0)
    with pytest.raises(ValueError):
        e.step(e.stop_action)                                         # stop on ∅ is invalid
    p = env(invalid_action="penalize")
    p.reset(seed=0)
    obs, r, term, trunc, info = p.step(p.stop_action)
    assert r == p.reward_fn.infeasible_reward and not term and info["invalid_action"] and info["selected"] == ()


# ── Transitions & termination ─────────────────────────────────────────

def test_transitions_match_methodology_table():
    e = env()
    a, b = cid(e, "country", "K"), cid(e, "education", "B2")
    assert e.transition((), a) == (a,)
    assert e.transition((a,), b) == tuple(sorted((a, b)))
    assert e.transition((a, b), e.n_items + a) == (b,)
    assert e.transition((a, b), e.stop_action) == tuple(sorted((a, b)))


def test_observation_encodes_selection_and_remaining_steps():
    e = env(max_steps=4)
    obs, _ = e.reset(seed=0)
    assert obs[-1] == 1.0 and obs[:-1].sum() == 0
    k = cid(e, "country", "K")
    obs, *_ = e.step(k)
    assert obs[k] == 1.0 and obs[:-1].sum() == 1 and obs[-1] == pytest.approx(0.75)


def test_stop_terminates_with_terminal_reward():
    e = env()
    e.reset(seed=0)
    k, b2 = cid(e, "country", "K"), cid(e, "education", "B2")
    _, r1, t1, _, _ = e.step(k)
    _, r2, t2, _, _ = e.step(b2)
    _, r3, t3, tr3, info = e.step(e.stop_action)
    assert (r1, r2, t1, t2) == (0.0, 0.0, False, False)
    assert t3 and not tr3 and r3 == pytest.approx(e.subset_value((k, b2)))
    assert info["final"]["segment"] == "country = K AND education = B2"


def test_step_limit_truncates_and_still_scores_segment():
    e = env(max_steps=3)
    e.reset(seed=0)
    k = cid(e, "country", "K")
    e.step(k); e.step(e.n_items + k)
    _, r, term, trunc, info = e.step(k)
    assert trunc and not term and r == pytest.approx(e.subset_value((k,)))


def test_truncation_on_empty_segment_is_infeasible():
    e = env(max_steps=2)
    e.reset(seed=0)
    k = cid(e, "country", "K")
    e.step(k)
    _, r, _, trunc, _ = e.step(e.n_items + k)
    assert trunc and r == e.reward_fn.infeasible_reward


def test_incremental_rewards_telescope_to_terminal_value():
    t, i = env(reward_mode="terminal"), env(reward_mode="incremental")
    k, b2, b1 = cid(t, "country", "K"), cid(t, "education", "B2"), cid(t, "education", "B1")
    plan = [k, b1, t.n_items + b1, b2, t.stop_action]
    totals = []
    for e in (t, i):
        e.reset(seed=0)
        totals.append(sum(e.step(a)[1] for a in plan))
    assert totals[0] == pytest.approx(totals[1])


# ── Rewards ───────────────────────────────────────────────────────────

def test_reward_formula_and_infeasibility():
    r = SegmentReward(w_conversion=0.7, w_coverage=0.3, w_complexity=0.005, min_support=50)
    assert r(100, 10, 2, 1000, 0.05) == pytest.approx(0.7 * 0.1 + 0.3 * 0.1 - 0.01)
    assert r(49, 10, 1, 1000, 0.05) == r.infeasible_reward           # below support
    assert r(50, 10, 1, 1000, 0.05) != r.infeasible_reward           # exactly at support
    assert r(1000, 50, 0, 1000, 0.05) == r.infeasible_reward         # empty segment


def test_lift_scale_and_shrinkage():
    r = SegmentReward(conversion_scale="lift", min_support=1)
    assert r.components(200, 10, 1, 1000, 0.05)["C"] == pytest.approx(0.5)     # at base rate
    s = SegmentReward(prior_strength=50, min_support=1)
    assert s.components(2, 2, 1, 1000, 0.05)["C"] < 0.1                         # tiny perfect segment shrunk
    with pytest.raises(ValueError):
        SegmentReward(conversion_scale="bogus").components(10, 1, 1, 100, 0.1)


def test_cache_counts_each_segment_once():
    e = env()
    for _ in range(3):
        e.subset_value((0,)); e.subset_value((0, 4)); e.subset_value((4, 0))
    assert e.evaluations == 2


def test_segment_counts_match_direct_computation():
    df = frame()
    e = env()
    k, b2 = cid(e, "country", "K"), cid(e, "education", "B2")
    info = e.subset_info((k, b2))
    sub = df[(df.country == "K") & (df.education == "B2")]
    assert info["size"] == len(sub) and info["positives"] == int(sub.label.sum())


def test_segment_enumeration_and_counting_agree():
    e = env(features=("country", "education", "outreach_depth"))
    segs = list(enumerate_segments(e.conditions, 3))
    counts = count_segments(e.conditions, 3)
    assert len(segs) == sum(v for k, v in counts.items() if k > 0) == len(set(segs))
    assert all(len({e.conditions[i].feature for i in s}) == len(s) for s in segs)


def test_condition_set_uses_train_categories_only():
    train = pd.DataFrame({"country": ["USA", "USA"], "label": [0, 1]})
    conds = build_conditions(train, {"country": {"kept": ["USA"]}}, ["country"])
    assert [c.value for c in conds] == ["USA", "Other"]


# ── Feature selection env ─────────────────────────────────────────────

def test_feature_env_rewards_and_masks():
    calls = []
    def scorer(subset):
        calls.append(subset)
        return 0.1 * len(subset) + (0.5 if "b" in subset else 0)
    fe = FeatureSelectionEnv(["a", "b", "c"], scorer, FeatureSubsetReward(size_penalty=0.01), max_steps=5)
    check_env(FeatureSelectionEnv(["a", "b", "c"], scorer, invalid_action="penalize"), skip_render_check=True)
    _, info = fe.reset(seed=0)
    assert info["action_mask"].tolist() == [True] * 3 + [False] * 4
    fe.step(1)
    _, r, term, _, info = fe.step(fe.stop_action)
    assert term and r == pytest.approx(0.6 - 0.01) and info["final"]["features"] == ["b"]
    best = max((fe.subset_value(s), s) for k in (1, 2, 3) for s in combinations(range(3), k))
    assert best[1] == (0, 1, 2)
    n_calls = len(calls)
    fe.subset_value((1,))
    assert len(calls) == n_calls                                      # cached


# ── Real processed data (skipped when absent) ─────────────────────────

PROCESSED = ROOT / "data/processed/MANIFEST.json"


@pytest.mark.skipif(not PROCESSED.exists(), reason="run scripts/preprocess_crm.py first")
def test_real_env_uses_train_split_only():
    from sales_reinforcer.preprocess import load_dataset
    from sales_reinforcer.rl.envs import make_segment_env
    df, _ = load_dataset("outreach_first_call")
    e = make_segment_env("targeting")
    assert e.data.n == (df.split == "train").sum()
    assert e.data.positives == df[df.split == "train"].label.sum()
    assert {c.feature for c in e.conditions} == {"country", "education"}
