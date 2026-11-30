"""Sales Reinforcer — Step 07: search agents over the Step 05 environments.

  random_search   uniformly random valid actions (same episode budget as the RL agents)
  greedy_search   forward stepwise: add the single best-improving item until no gain
  exhaustive      enumerate every feasible subset (the exact optimum — small spaces only)
  q_learning      tabular Q-learning, ε-greedy, invalid actions masked in selection AND targets
  dqn             DQN (NumPy MLP 128/64, replay, target network, optional Double DQN), masked likewise

Every agent returns an AgentRun with the segments it reached ranked by training reward,
its greedy-policy segment, learning curve, evaluation count and runtime.
"""

from __future__ import annotations

import itertools
import time
from collections import deque
from dataclasses import asdict, dataclass, field

import numpy as np

from .conditions import enumerate_segments
from .envs import SegmentSearchEnv, _SubsetMDP
from .nn import MLP, Adam, huber_grad


ARTIFACT_KEYS = {"q_table", "network"}   # saved as model files, not logged


@dataclass
class AgentRun:
    agent: str
    seed: int | None
    episodes: int
    runtime_s: float
    evaluations: int                          # distinct subsets the environment had to score
    ranked: list[tuple[tuple[int, ...], float]]  # reached subsets, best training reward first
    policy_subset: tuple[int, ...] | None     # greedy rollout of the learned policy (RL agents)
    curve: list[dict] = field(default_factory=list)
    first_optimal_episode: int | None = None   # filled by `mark_optimum`
    extra: dict = field(default_factory=dict)

    @property
    def best(self) -> tuple[tuple[int, ...], float] | None:
        return self.ranked[0] if self.ranked else None

    def summary(self, env: _SubsetMDP | None = None) -> dict:
        lab = (lambda s: " AND ".join(env.item_label(i) for i in s)) if env else str
        best = self.best
        return {"agent": self.agent, "seed": self.seed, "episodes": self.episodes, "runtime_s": round(self.runtime_s, 3),
                "evaluations": self.evaluations, "best_reward": best[1] if best else None,
                "best_subset": lab(best[0]) if best else None,
                "policy_subset": lab(self.policy_subset) if self.policy_subset else None,
                "policy_reward": env.subset_value(self.policy_subset) if env and self.policy_subset else None,
                "first_optimal_episode": self.first_optimal_episode,
                **{k: v for k, v in self.extra.items() if k not in ARTIFACT_KEYS}}


def _rank(env: _SubsetMDP, reached) -> list[tuple[tuple[int, ...], float]]:
    out = [(s, env.subset_value(s)) for s in set(reached) if s]
    out = [(s, r) for s, r in out if r > env._invalid_reward()]
    return sorted(out, key=lambda x: (-x[1], x[0]))


def _fresh_eval_count(env) -> int:
    """Distinct subsets the environment has scored (segment cache or feature-scorer cache)."""
    if hasattr(env, "_cache"):
        return len(env._cache)
    info = getattr(getattr(env, "scorer", None), "cache_info", None)
    return info().currsize if info else 0


def masked_argmax(q: np.ndarray, mask: np.ndarray, rng: np.random.Generator | None = None) -> int:
    """Argmax over valid actions; random tie-breaking when rng is given."""
    vals = np.where(mask, q, -np.inf)
    best = np.flatnonzero(vals == vals.max())
    return int(best[0] if rng is None or len(best) == 1 else rng.choice(best))


def _curve_point(ep, G, eps, window: deque, terminal=(), extra=None):
    window.append(G)
    return {"episode": ep, "return": G, "rolling_return": float(np.mean(window)), "epsilon": eps,
            "terminal": tuple(terminal), **(extra or {})}


def _greedy_rollout(env: _SubsetMDP, qfn) -> tuple[int, ...]:
    s: tuple[int, ...] = ()
    steps = 0
    while steps < env.max_steps:
        mask = env.mask_for(s)
        obs = np.append(np.isin(np.arange(env.n_items), s).astype(np.float32), (env.max_steps - steps) / env.max_steps)
        a = masked_argmax(qfn(s, obs), mask)
        if a == env.stop_action:
            break
        s = env.transition(s, a)
        steps += 1
    return s


# ── Non-learning baselines ───────────────────────────────────────────

def random_search(env: _SubsetMDP, episodes: int, seed: int) -> AgentRun:
    rng = np.random.default_rng(seed)
    t0, reached, curve, win = time.perf_counter(), [], [], deque(maxlen=100)
    for ep in range(episodes):
        env.reset(seed=int(rng.integers(2**31)))
        done, G = False, 0.0
        while not done:
            _, r, term, trunc, info = env.step(int(rng.choice(np.flatnonzero(env.action_masks()))))
            G += r
            done = term or trunc
        reached.append(info["selected"])
        curve.append(_curve_point(ep + 1, G, 1.0, win, info["selected"]))
    return AgentRun("random", seed, episodes, time.perf_counter() - t0, _fresh_eval_count(env), _rank(env, reached), None, curve)


def greedy_search(env: _SubsetMDP) -> AgentRun:
    t0 = time.perf_counter()
    s: tuple[int, ...] = ()
    best = env._invalid_reward()
    reached = []
    while True:
        mask = env.mask_for(s)
        cands = [env.transition(s, a) for a in np.flatnonzero(mask[: env.n_items])]
        reached += cands
        scored = [(env.subset_value(c), c) for c in cands]
        if not scored:
            break
        val, nxt = max(scored, key=lambda x: (x[0], [-i for i in x[1]]))
        if val <= best:
            break
        s, best = nxt, val
    return AgentRun("greedy", None, 0, time.perf_counter() - t0, _fresh_eval_count(env), _rank(env, reached), s or None)


def exhaustive(env: _SubsetMDP) -> AgentRun:
    t0 = time.perf_counter()
    if isinstance(env, SegmentSearchEnv):
        subsets = list(enumerate_segments(env.conditions, env.max_items))
    else:
        subsets = [c for k in range(1, env.max_items + 1) for c in itertools.combinations(range(env.n_items), k)]
    ranked = _rank(env, subsets)
    return AgentRun("exhaustive", None, 0, time.perf_counter() - t0, _fresh_eval_count(env), ranked,
                    ranked[0][0] if ranked else None, extra={"space": len(subsets)})


# ── Tabular Q-learning ───────────────────────────────────────────────

# Discount: γ = 1.0 (methodology proposes 0.95 "to tune experimentally"). Episodes are capped at
# max_steps and all reward is terminal, so γ < 1 only adds a hidden per-step penalty: under 0.95 a
# 2-condition segment worth more than a 1-condition one can have the LOWER discounted value, making
# the reward-optimal segment non-optimal for the agent. Shown in tests/test_agents.py and notebook 07.
@dataclass
class QConfig:
    episodes: int = 5000
    alpha: float = 0.1
    gamma: float = 1.0
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_fraction: float = 0.8   # ε decays linearly over this share of episodes


def epsilon_at(ep: int, episodes: int, start: float, end: float, frac: float) -> float:
    return max(end, start - (start - end) * ep / max(1, frac * episodes))


def q_learning(env: _SubsetMDP, cfg: QConfig = QConfig(), seed: int = 0) -> AgentRun:
    rng = np.random.default_rng(seed)
    Q: dict[tuple, np.ndarray] = {}
    qrow = lambda key: Q.setdefault(key, np.zeros(env.action_space.n))
    t0, reached, curve, win = time.perf_counter(), [], [], deque(maxlen=100)
    for ep in range(cfg.episodes):
        eps = epsilon_at(ep, cfg.episodes, cfg.eps_start, cfg.eps_end, cfg.eps_decay_fraction)
        _, info = env.reset(seed=int(rng.integers(2**31)))
        s, steps, done, G = (), 0, False, 0.0
        while not done:
            mask = info["action_mask"]
            key = (s, steps)
            a = int(rng.choice(np.flatnonzero(mask))) if rng.random() < eps else masked_argmax(qrow(key), mask, rng)
            _, r, term, trunc, info = env.step(a)
            s2, steps2 = info["selected"], info["steps"]
            done = term or trunc
            target = r if done else r + cfg.gamma * np.where(info["action_mask"], qrow((s2, steps2)), -np.inf).max()
            qrow(key)[a] += cfg.alpha * (target - qrow(key)[a])
            s, steps, G = s2, steps2, G + r
        reached.append(s)
        curve.append(_curve_point(ep + 1, G, eps, win, s))
    policy = _greedy_rollout(env, lambda s, obs: qrow((s, int(round((1 - obs[-1]) * env.max_steps)))))
    reached.append(policy)
    run = AgentRun("q_learning", seed, cfg.episodes, time.perf_counter() - t0, _fresh_eval_count(env),
                   _rank(env, reached), policy or None, curve, extra={"q_states": len(Q)})
    run.extra["q_table"] = Q
    return run


# ── DQN ──────────────────────────────────────────────────────────────

@dataclass
class DQNConfig:
    episodes: int = 5000
    hidden: tuple[int, ...] = (128, 64)
    lr: float = 1e-3
    gamma: float = 1.0
    replay_size: int = 50_000
    batch_size: int = 64
    warmup_steps: int = 500
    train_every: int = 1
    target_update_steps: int = 250
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_fraction: float = 0.8
    double: bool = True


class Replay:
    def __init__(self, capacity: int, obs_dim: int, n_actions: int):
        self.cap, self.i, self.full = capacity, 0, False
        self.o = np.zeros((capacity, obs_dim), np.float32)
        self.a = np.zeros(capacity, np.int64)
        self.r = np.zeros(capacity, np.float32)
        self.o2 = np.zeros((capacity, obs_dim), np.float32)
        self.m2 = np.zeros((capacity, n_actions), bool)
        self.d = np.zeros(capacity, bool)

    def __len__(self):
        return self.cap if self.full else self.i

    def add(self, o, a, r, o2, m2, d):
        j = self.i
        self.o[j], self.a[j], self.r[j], self.o2[j], self.m2[j], self.d[j] = o, a, r, o2, m2, d
        self.i = (self.i + 1) % self.cap
        self.full |= self.i == 0

    def sample(self, n, rng):
        idx = rng.integers(0, len(self), n)
        return self.o[idx], self.a[idx], self.r[idx], self.o2[idx], self.m2[idx], self.d[idx]


def dqn(env: _SubsetMDP, cfg: DQNConfig = DQNConfig(), seed: int = 0) -> AgentRun:
    rng = np.random.default_rng(seed)
    obs_dim, n_act = env.observation_space.shape[0], env.action_space.n
    online = MLP([obs_dim, *cfg.hidden, n_act], seed=seed)
    target = MLP([obs_dim, *cfg.hidden, n_act], seed=seed)
    target.copy_from(online)
    opt = Adam(online.params, lr=cfg.lr)
    buf = Replay(cfg.replay_size, obs_dim, n_act)
    t0, reached, curve, win, losses = time.perf_counter(), [], [], deque(maxlen=100), deque(maxlen=200)
    total_steps = 0
    for ep in range(cfg.episodes):
        eps = epsilon_at(ep, cfg.episodes, cfg.eps_start, cfg.eps_end, cfg.eps_decay_fraction)
        obs, info = env.reset(seed=int(rng.integers(2**31)))
        done, G = False, 0.0
        while not done:
            mask = info["action_mask"]
            a = int(rng.choice(np.flatnonzero(mask))) if rng.random() < eps else masked_argmax(online.forward(obs[None])[0], mask, rng)
            obs2, r, term, trunc, info = env.step(a)
            done = term or trunc
            # Truncation ends the episode with the final reward already paid, so no bootstrap either way.
            buf.add(obs, a, r, obs2, info["action_mask"], done)
            obs, G = obs2, G + r
            total_steps += 1
            if len(buf) >= max(cfg.warmup_steps, cfg.batch_size) and total_steps % cfg.train_every == 0:
                o, a_b, r_b, o2, m2, d = buf.sample(cfg.batch_size, rng)
                q_next_t = np.where(m2, target.forward(o2), -np.inf)            # mask invalid next actions
                if cfg.double:
                    a_star = np.where(m2, online.forward(o2), -np.inf).argmax(axis=1)
                    nxt = q_next_t[np.arange(len(a_star)), a_star]
                else:
                    nxt = q_next_t.max(axis=1)
                nxt = np.where(d | ~np.isfinite(nxt), 0.0, nxt)
                y = r_b + cfg.gamma * nxt
                q, acts = online.forward(o, keep=True)
                err = q[np.arange(len(a_b)), a_b] - y
                loss, g = huber_grad(err)
                grad_out = np.zeros_like(q)
                grad_out[np.arange(len(a_b)), a_b] = g
                opt.step(online.params, online.backward(acts, grad_out))
                losses.append(loss)
            if total_steps % cfg.target_update_steps == 0:
                target.copy_from(online)
        reached.append(info["selected"])
        curve.append(_curve_point(ep + 1, G, eps, win, info["selected"],
                                  {"loss": float(np.mean(losses)) if losses else None}))
    policy = _greedy_rollout(env, lambda s, o: online.forward(o[None])[0])
    reached.append(policy)
    name = "double_dqn" if cfg.double else "dqn"
    run = AgentRun(name, seed, cfg.episodes, time.perf_counter() - t0, _fresh_eval_count(env), _rank(env, reached),
                   policy or None, curve, extra={"train_steps": total_steps})
    run.extra["network"] = online
    return run


def mark_optimum(run: AgentRun, optimum: tuple[int, ...]) -> AgentRun:
    """Record the first episode whose terminal subset was the exact optimum, and whether the
    agent's best-found and greedy-policy subsets equal it."""
    opt = tuple(sorted(optimum))
    run.first_optimal_episode = next((p["episode"] for p in run.curve if p["terminal"] == opt), None)
    run.extra["found_optimum"] = bool(run.best and tuple(run.best[0]) == opt)
    run.extra["policy_is_optimum"] = bool(run.policy_subset and tuple(run.policy_subset) == opt)
    run.extra["distinct_terminals"] = len({p["terminal"] for p in run.curve}) if run.curve else len(run.ranked)
    return run


def config_dict(cfg) -> dict:
    return asdict(cfg)
