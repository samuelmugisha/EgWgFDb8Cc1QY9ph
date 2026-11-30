"""Tests for Step 07 agents and the NumPy network.  Run: .venv-analysis/bin/pytest -q"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from sales_reinforcer.rl import agents as ag  # noqa: E402
from sales_reinforcer.rl.conditions import ConditionMatrix, build_conditions  # noqa: E402
from sales_reinforcer.rl.envs import SegmentSearchEnv  # noqa: E402
from sales_reinforcer.rl.nn import MLP, Adam, huber_grad  # noqa: E402
from sales_reinforcer.rl.rewards import SegmentReward  # noqa: E402


# ── Network ───────────────────────────────────────────────────────────

def test_mlp_gradients_match_finite_differences():
    rng = np.random.default_rng(0)
    net = MLP([5, 7, 4, 3], seed=1)
    x = rng.normal(size=(6, 5))
    w = rng.normal(size=(6, 3))                       # loss = sum(w * out)
    out, acts = net.forward(x, keep=True)
    grads = net.backward(acts, w)
    eps = 1e-6
    for pi, p in enumerate(net.params):
        idx = tuple(rng.integers(0, s) for s in p.shape)
        old = p[idx]
        p[idx] = old + eps; up = (w * net.forward(x)).sum()
        p[idx] = old - eps; down = (w * net.forward(x)).sum()
        p[idx] = old
        assert grads[pi][idx] == pytest.approx((up - down) / (2 * eps), rel=1e-4, abs=1e-6)


def test_adam_fits_a_simple_regression():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(256, 3))
    y = x @ np.array([[1.0], [-2.0], [0.5]])
    net = MLP([3, 16, 1], seed=0)
    opt = Adam(net.params, lr=1e-2)
    first = None
    for _ in range(400):
        out, acts = net.forward(x, keep=True)
        loss, g = huber_grad(out - y)
        first = first if first is not None else loss
        opt.step(net.params, net.backward(acts, g))
    assert loss < first * 0.05


def test_huber_gradient():
    loss, g = huber_grad(np.array([0.5, -3.0]))
    assert loss == pytest.approx((0.125 + 2.5) / 2)
    assert g.tolist() == pytest.approx([0.25, -0.5])


def test_masked_argmax_never_picks_invalid():
    q = np.array([10.0, 1.0, 5.0, 9.0])
    mask = np.array([False, True, True, False])
    assert ag.masked_argmax(q, mask) == 2
    rng = np.random.default_rng(0)
    assert {ag.masked_argmax(np.zeros(4), mask, rng) for _ in range(50)} == {1, 2}


def test_replay_is_circular():
    buf = ag.Replay(3, 2, 2)
    for i in range(5):
        buf.add(np.full(2, i), i % 2, float(i), np.zeros(2), np.ones(2, bool), False)
    assert len(buf) == 3 and sorted(buf.r.tolist()) == [2.0, 3.0, 4.0]


# ── Agents on a planted environment ───────────────────────────────────

def planted_env():
    """Optimum = {country=K, education=B2} (rate 60%); single conditions are mediocre."""
    rng = np.random.default_rng(0)
    n = 1200
    country = rng.choice(["USA", "K", "C"], n, p=[0.5, 0.25, 0.25])
    edu = rng.choice(["B1", "B2"], n)
    label = rng.random(n) < np.where((country == "K") & (edu == "B2"), 0.6, 0.03)
    df = pd.DataFrame({"country": country, "education": edu, "label": label})
    fitted = {"country": {"kept": ["C", "K", "USA"]}, "education": {"kept": ["B1", "B2"]}}
    conds = build_conditions(df, fitted, ["country", "education"])
    reward = SegmentReward(conversion_scale="lift", min_support=30)
    return lambda: SegmentSearchEnv(ConditionMatrix(df, conds), reward, max_conditions=2, max_steps=4)


@pytest.fixture(scope="module")
def make_env():
    return planted_env()


@pytest.fixture(scope="module")
def optimum(make_env):
    return ag.exhaustive(make_env()).best[0]


def label(env, s):
    return {env.item_label(i) for i in s}


def test_exhaustive_finds_planted_segment(make_env, optimum):
    assert label(make_env(), optimum) == {"country = K", "education = B2"}


def test_greedy_matches_optimum_here(make_env, optimum):
    run = ag.greedy_search(make_env())
    assert run.best[0] == optimum and run.policy_subset == optimum


def test_random_search_is_reproducible(make_env):
    a, b = ag.random_search(make_env(), 200, 3), ag.random_search(make_env(), 200, 3)
    assert a.ranked == b.ranked and [p["terminal"] for p in a.curve] == [p["terminal"] for p in b.curve]


def test_discounting_would_make_the_optimum_suboptimal(make_env, optimum):
    """Why γ = 1: with γ = 0.95 the 1-condition prefix of the optimum has the higher discounted value."""
    env = make_env()
    k = next(c.id for c in env.conditions if c.value == "K")
    r_opt, r_k = env.subset_value(optimum), env.subset_value((k,))
    assert r_opt > r_k                                   # undiscounted: the pair is better
    assert r_opt * 0.95 ** 2 < r_k * 0.95                # discounted: stopping early looks better
    assert ag.QConfig().gamma == ag.DQNConfig().gamma == 1.0


def test_q_learning_learns_optimal_policy(make_env, optimum):
    run = ag.mark_optimum(ag.q_learning(make_env(), ag.QConfig(episodes=1500), seed=1), optimum)
    assert run.extra["found_optimum"] and run.extra["policy_is_optimum"]
    early = np.mean([p["return"] for p in run.curve[:100]])
    late = np.mean([p["return"] for p in run.curve[-100:]])
    assert late > early


@pytest.mark.parametrize("double", [False, True])
def test_dqn_learns_optimal_policy(make_env, optimum, double):
    cfg = ag.DQNConfig(episodes=1500, warmup_steps=200, target_update_steps=100, double=double)
    run = ag.mark_optimum(ag.dqn(make_env(), cfg, seed=0), optimum)
    assert run.extra["found_optimum"] and run.extra["policy_is_optimum"]


def test_agents_only_take_valid_actions(make_env):
    env = make_env()                     # invalid_action="raise": any masked action would throw
    ag.q_learning(env, ag.QConfig(episodes=200), seed=1)
    ag.dqn(make_env(), ag.DQNConfig(episodes=200, warmup_steps=50), seed=1)


def test_epsilon_schedule():
    assert ag.epsilon_at(0, 100, 1.0, 0.05, 0.8) == 1.0
    assert ag.epsilon_at(80, 100, 1.0, 0.05, 0.8) == pytest.approx(0.05)
    assert ag.epsilon_at(99, 100, 1.0, 0.05, 0.8) == pytest.approx(0.05)
