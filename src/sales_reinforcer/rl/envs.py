"""Gymnasium environments for the Sales Reinforcer (methodology §05).

SegmentSearchEnv — condition (feature = value) selection
  state        multi-hot over C conditions + fraction of steps remaining   Box[0,1]^(C+1)
  actions      0..C-1 add condition c · C..2C-1 remove condition c · 2C stop   Discrete(2C+1)
  validity     add: feature not yet used and K < max_conditions; remove: condition present;
               stop: K ≥ min_conditions_to_stop
  transition   deterministic
  termination  stop → terminated; step limit → truncated
  reward       "terminal": R(segment) on the final step, 0 before
               "incremental": Φ(s') − Φ(s) with Φ(∅)=0, Φ(s)=R(s) — telescopes to R(final)

FeatureSelectionEnv — the same MDP over a binary mask of n eligible features,
rewarded by cross-validated PR-AUC − size penalty (cached per subset).

Invalid actions are masked (`action_masks()` and info["action_mask"]); stepping one
raises by default, or with invalid_action="penalize" returns the infeasible reward
and leaves the state unchanged.
"""

from __future__ import annotations

from functools import lru_cache

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

from ..preprocess import load_dataset, one_hot
from . import load_rl_config
from .conditions import Condition, ConditionMatrix, build_conditions
from .rewards import FeatureSubsetReward, SegmentReward


class _SubsetMDP(gym.Env):
    """Shared add/remove/stop mechanics over `n_items` items with an optional
    'at most one item per group' compatibility rule."""

    metadata = {"render_modes": ["ansi"]}

    def __init__(self, n_items: int, groups: list[int], max_items: int, max_steps: int,
                 min_items_to_stop: int, reward_mode: str, invalid_action: str, render_mode=None):
        if reward_mode not in ("terminal", "incremental"):
            raise ValueError("reward_mode must be 'terminal' or 'incremental'")
        if invalid_action not in ("raise", "penalize"):
            raise ValueError("invalid_action must be 'raise' or 'penalize'")
        if max_steps < min_items_to_stop + 1:
            raise ValueError("max_steps too small to add the minimum items and then stop")
        self.n_items, self.groups = n_items, np.asarray(groups)
        self.max_items, self.max_steps = max_items, max_steps
        self.min_items_to_stop = min_items_to_stop
        self.reward_mode, self.invalid_action = reward_mode, invalid_action
        self.render_mode = render_mode
        self.stop_action = 2 * n_items
        self.action_space = spaces.Discrete(2 * n_items + 1)
        self.observation_space = spaces.Box(0.0, 1.0, shape=(n_items + 1,), dtype=np.float32)
        self._selected = np.zeros(n_items, bool)
        self._steps = 0

    # ── subclasses provide the value of a subset ──
    def subset_value(self, items: tuple[int, ...]) -> float:
        raise NotImplementedError

    def subset_info(self, items: tuple[int, ...]) -> dict:
        return {}

    # ── state helpers ──
    @property
    def selected(self) -> tuple[int, ...]:
        return tuple(int(i) for i in np.flatnonzero(self._selected))

    def _obs(self) -> np.ndarray:
        remaining = (self.max_steps - self._steps) / self.max_steps
        return np.append(self._selected.astype(np.float32), np.float32(remaining))

    def mask_for(self, selected: tuple[int, ...]) -> np.ndarray:
        mask = np.zeros(self.action_space.n, bool)
        chosen = np.zeros(self.n_items, bool)
        chosen[list(selected)] = True
        if len(selected) < self.max_items:
            used_groups = set(self.groups[list(selected)].tolist())
            mask[: self.n_items] = ~chosen & ~np.isin(self.groups, list(used_groups))
        mask[self.n_items: 2 * self.n_items] = chosen
        mask[self.stop_action] = len(selected) >= self.min_items_to_stop
        return mask

    def action_masks(self) -> np.ndarray:
        """Valid-action mask for the current state (sb3-contrib MaskablePPO convention)."""
        return self.mask_for(self.selected)

    def transition(self, selected: tuple[int, ...], action: int) -> tuple[int, ...]:
        """Pure, deterministic transition function (for planning, tabular agents and tests)."""
        s = set(selected)
        if action < self.n_items:
            s.add(action)
        elif action < 2 * self.n_items:
            s.discard(action - self.n_items)
        return tuple(sorted(s))

    def potential(self, selected: tuple[int, ...]) -> float:
        return 0.0 if not selected else self.subset_value(selected)

    def describe_action(self, action: int) -> str:
        if action == self.stop_action:
            return "stop"
        verb = "add" if action < self.n_items else "remove"
        return f"{verb} {self.item_label(action % self.n_items)}"

    def item_label(self, i: int) -> str:
        return str(i)

    # ── Gymnasium API ──
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._selected[:] = False
        self._steps = 0
        return self._obs(), self._info()

    def _info(self, **extra) -> dict:
        sel = self.selected
        return {"selected": sel, "action_mask": self.mask_for(sel), "steps": self._steps, **extra}

    def step(self, action):
        action = int(action)
        before = self.selected
        if not self.mask_for(before)[action]:
            if self.invalid_action == "raise":
                raise ValueError(f"invalid action {action} ({self.describe_action(action)}) in state {before}")
            # "penalize": state unchanged, the step is used up, reward = infeasible value.
            self._steps += 1
            truncated = self._steps >= self.max_steps
            info = self._info(invalid_action=True)
            if truncated:
                info["final"] = self.subset_info(before)
            return self._obs(), float(self._invalid_reward()), False, truncated, info
        after = self.transition(before, action)
        self._selected[:] = False
        self._selected[list(after)] = True
        self._steps += 1
        terminated = action == self.stop_action
        truncated = not terminated and self._steps >= self.max_steps
        if self.reward_mode == "terminal":
            reward = self._final_value(after) if (terminated or truncated) else 0.0
        else:
            reward = self.potential(after) - self.potential(before)
            if truncated and not after:      # ended empty: make the total equal the infeasible value
                reward += self._final_value(after)
        info = self._info()
        if terminated or truncated:
            info["final"] = self.subset_info(after)
        return self._obs(), float(reward), terminated, truncated, info

    def _final_value(self, selected) -> float:
        return self.subset_value(selected) if selected else self._invalid_reward()

    def _invalid_reward(self) -> float:
        return -1.0

    def render(self):
        if self.render_mode == "ansi":
            labels = [self.item_label(i) for i in self.selected] or ["∅"]
            return f"step {self._steps}/{self.max_steps}: " + " AND ".join(labels)
        return None


class SegmentSearchEnv(_SubsetMDP):
    """Search over compatible feature = value conditions (methodology §05, segment search)."""

    def __init__(self, data: ConditionMatrix, reward: SegmentReward | None = None, max_conditions: int = 3,
                 max_steps: int = 6, min_conditions_to_stop: int = 1, reward_mode: str = "terminal",
                 invalid_action: str = "raise", render_mode=None):
        self.data = data
        self.conditions: list[Condition] = data.conditions
        self.reward_fn = reward or SegmentReward()
        features = list(dict.fromkeys(c.feature for c in self.conditions))
        groups = [features.index(c.feature) for c in self.conditions]
        super().__init__(len(self.conditions), groups, max_conditions, max_steps, min_conditions_to_stop,
                         reward_mode, invalid_action, render_mode)
        self.features = features
        self._cache: dict[tuple[int, ...], dict] = {}

    def item_label(self, i: int) -> str:
        return self.conditions[i].label

    def _invalid_reward(self) -> float:
        return self.reward_fn.infeasible_reward

    def subset_info(self, items: tuple[int, ...]) -> dict:
        key = tuple(sorted(items))
        if key not in self._cache:
            size, pos = self.data.counts(key)
            comp = self.reward_fn.components(size, pos, len(key), self.data.n, self.data.base_rate)
            comp["segment"] = " AND ".join(self.conditions[i].label for i in key) or "∅"
            comp["conditions"] = key
            self._cache[key] = comp
        return self._cache[key]

    def subset_value(self, items: tuple[int, ...]) -> float:
        return self.subset_info(items)["reward"]

    @property
    def evaluations(self) -> int:
        return len(self._cache)


class FeatureSelectionEnv(_SubsetMDP):
    """Search over a binary mask of n eligible features (methodology §05, 2^n subsets)."""

    def __init__(self, features: list[str], scorer, reward: FeatureSubsetReward | None = None,
                 max_steps: int = 8, reward_mode: str = "terminal", invalid_action: str = "raise", render_mode=None):
        self.features = list(features)
        self.scorer = lru_cache(maxsize=None)(scorer)
        self.reward_fn = reward or FeatureSubsetReward()
        n = len(self.features)
        super().__init__(n, list(range(n)), n, max_steps, 1, reward_mode, invalid_action, render_mode)

    def item_label(self, i: int) -> str:
        return self.features[i]

    def _invalid_reward(self) -> float:
        return self.reward_fn.infeasible_reward

    def subset_info(self, items):
        key = tuple(sorted(items))
        score = self.scorer(tuple(self.features[i] for i in key)) if key else float("nan")
        return {"features": [self.features[i] for i in key], "score": score,
                "reward": self.reward_fn(score, len(key)) if key else self.reward_fn.infeasible_reward}

    def subset_value(self, items):
        return self.subset_info(items)["reward"]


# ── Scorers and factories ────────────────────────────────────────────

def cv_pr_auc_scorer(train: pd.DataFrame, fitted: dict, folds: int = 5, repeats: int = 2, seed: int = 0,
                     target: str = "label"):
    """Returns subset → mean PR-AUC of a class-weighted logistic regression under
    repeated stratified CV on the TRAIN rows only."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score
    from sklearn.model_selection import RepeatedStratifiedKFold

    y = train[target].astype(int).to_numpy()
    splits = list(RepeatedStratifiedKFold(n_splits=folds, n_repeats=repeats, random_state=seed).split(train, y))

    def score(subset: tuple[str, ...]) -> float:
        cats = {f: fitted[f] for f in subset if f in fitted}
        nums = [f for f in subset if f not in fitted]
        X = one_hot(train, cats, numeric=nums).to_numpy(float)
        vals = []
        for tr, te in splits:
            m = LogisticRegression(C=0.1, class_weight="balanced", max_iter=5000).fit(X[tr], y[tr])
            vals.append(average_precision_score(y[te], m.predict_proba(X[te])[:, 1]))
        return float(np.mean(vals))

    return score


def segment_data(workflow: str = "targeting", split: str = "train", config: dict | None = None):
    """Condition matrix for one split. Conditions are ALWAYS built from the train split."""
    config = config or load_rl_config()
    df, man = load_dataset(config["dataset"])
    features = config["workflows"][workflow]["features"]
    train = df[df.split == "train"]
    conds = build_conditions(train, man["fitted_categories"], features, config["segment_env"]["exclude_values"])
    return ConditionMatrix(df[df.split == split], conds)


def workflow_reward(workflow: str, config: dict | None = None) -> SegmentReward:
    """Frozen per-workflow reward from Step 06 (configs/rl.json → reward.<workflow>);
    falls back to a single shared reward block for older configs."""
    config = config or load_rl_config()
    block = config["reward"]
    return SegmentReward.from_config(block[workflow] if workflow in block else block)


def make_segment_env(workflow: str = "targeting", config: dict | None = None, reward: SegmentReward | None = None,
                     **overrides) -> SegmentSearchEnv:
    """The environment always trains on the train split (methodology §03/§09)."""
    config = config or load_rl_config()
    env_cfg = {**config["segment_env"], **overrides}
    env_cfg.pop("exclude_values", None)
    return SegmentSearchEnv(segment_data(workflow, "train", config),
                            reward or workflow_reward(workflow, config),
                            max_conditions=env_cfg["max_conditions"], max_steps=env_cfg["max_steps"],
                            min_conditions_to_stop=env_cfg["min_conditions_to_stop"],
                            reward_mode=env_cfg["reward_mode"], invalid_action=env_cfg["invalid_action"],
                            render_mode=env_cfg.get("render_mode"))


def make_feature_env(config: dict | None = None, **overrides) -> FeatureSelectionEnv:
    config = config or load_rl_config()
    fc = {**config["feature_env"], **overrides}
    df, man = load_dataset(fc["dataset"])
    train = df[df.split == "train"].copy()
    for f in fc["features"]:
        if train[f].dtype == bool:
            train[f] = train[f].astype(int)
    scorer = cv_pr_auc_scorer(train, man["fitted_categories"], fc["cv_folds"], fc["cv_repeats"], config["seed"])
    return FeatureSelectionEnv(fc["features"], scorer, FeatureSubsetReward(fc["size_penalty"]),
                               max_steps=fc["max_steps"], reward_mode=fc.get("reward_mode", "terminal"),
                               invalid_action=fc.get("invalid_action", "raise"), render_mode=fc.get("render_mode"))
