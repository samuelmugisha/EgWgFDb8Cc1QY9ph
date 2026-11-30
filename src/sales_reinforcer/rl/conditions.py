"""Feature = value conditions and fast segment counting.

A *condition* is one `feature = value` test (e.g. country = India). A *segment*
is a conjunction of conditions on distinct features. The condition set is built
from the Step 03 train-fitted categories, so it never contains a value that only
appears in validation/test.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Condition:
    id: int
    feature: str
    value: object

    @property
    def label(self) -> str:
        return f"{self.feature} = {self.value}"


def build_conditions(train: pd.DataFrame, fitted: dict, features, exclude_values=()) -> list[Condition]:
    """Categorical features use the fitted kept values + 'Other'; other features use
    the distinct values observed in TRAIN. Ordered by feature, then value."""
    conds: list[Condition] = []
    for f in features:
        if f in fitted:
            values = [*fitted[f]["kept"], "Other"]
        else:
            values = sorted(pd.unique(train[f]).tolist())
        for v in values:
            if v in exclude_values:
                continue
            conds.append(Condition(len(conds), f, v))
    return conds


class ConditionMatrix:
    """Boolean matrix rows × conditions for one data split, plus the binary target."""

    def __init__(self, frame: pd.DataFrame, conditions: list[Condition], target: str = "label"):
        self.conditions = conditions
        self.n = len(frame)
        self.y = frame[target].astype(bool).to_numpy()
        self.positives = int(self.y.sum())
        cols = [frame[c.feature].to_numpy() == c.value for c in conditions]
        self.matrix = np.column_stack(cols) if cols else np.zeros((self.n, 0), bool)

    @property
    def base_rate(self) -> float:
        return self.positives / self.n if self.n else 0.0

    def mask(self, condition_ids) -> np.ndarray:
        ids = list(condition_ids)
        if not ids:
            return np.ones(self.n, bool)
        return self.matrix[:, ids].all(axis=1)

    def counts(self, condition_ids) -> tuple[int, int]:
        m = self.mask(condition_ids)
        return int(m.sum()), int(self.y[m].sum())


def feature_groups(conditions: list[Condition]) -> dict[str, list[int]]:
    groups: dict[str, list[int]] = {}
    for c in conditions:
        groups.setdefault(c.feature, []).append(c.id)
    return groups


def count_segments(conditions: list[Condition], max_conditions: int) -> dict[int, int]:
    """Number of distinct compatible segments of each size k ≤ max_conditions
    (elementary symmetric polynomials of the per-feature value counts)."""
    sizes = [len(v) for v in feature_groups(conditions).values()]
    out = {0: 1}
    for k in range(1, max_conditions + 1):
        out[k] = int(sum(np.prod(c) for c in combinations(sizes, k))) if k <= len(sizes) else 0
    return out


def enumerate_segments(conditions: list[Condition], max_conditions: int):
    """Yield every compatible non-empty segment (sorted condition-id tuples)."""
    groups = list(feature_groups(conditions).values())
    def walk(start, chosen):
        if chosen:
            yield tuple(chosen)
        if len(chosen) == max_conditions:
            return
        for g in range(start, len(groups)):
            for cid in groups[g]:
                yield from walk(g + 1, chosen + [cid])
    yield from walk(0, [])
