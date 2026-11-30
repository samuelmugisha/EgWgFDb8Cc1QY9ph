"""Reward functions for the Sales Reinforcer environments (methodology §06).

Segment reward:   R = w_C·C + w_V·V − w_K·K
  C = conversion of the segment (raw, or optionally lift-normalised / shrunk)
  V = coverage = segment size / eligible prospects
  K = number of conditions
Segments below `min_support` training rows, and the empty segment, are infeasible.

Step 05 ships the methodology's initial values; Step 06 tunes them.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class SegmentReward:
    w_conversion: float = 0.7
    w_coverage: float = 0.3
    w_complexity: float = 0.005
    min_support: int = 50
    conversion_scale: str = "raw"      # "raw" | "lift"  (lift: C = Ĉ / (Ĉ + p₀), 0.5 at base rate)
    prior_strength: float = 0.0        # Beta-prior pseudo-rows at the base rate (0 = no shrinkage)
    infeasible_reward: float = -1.0

    @classmethod
    def from_config(cls, cfg: dict) -> "SegmentReward":
        keys = cls.__dataclass_fields__.keys()
        return cls(**{k: v for k, v in cfg.items() if k in keys})

    def components(self, size: int, positives: int, k: int, n: int, base_rate: float) -> dict:
        rate = positives / size if size else 0.0
        shrunk = (positives + self.prior_strength * base_rate) / (size + self.prior_strength) if size + self.prior_strength else 0.0
        if self.conversion_scale == "raw":
            C = shrunk
        elif self.conversion_scale == "lift":
            C = shrunk / (shrunk + base_rate) if shrunk + base_rate > 0 else 0.0
        else:
            raise ValueError(f"unknown conversion_scale {self.conversion_scale!r}")
        V = size / n if n else 0.0
        feasible = k >= 1 and size >= self.min_support
        value = self.w_conversion * C + self.w_coverage * V - self.w_complexity * k if feasible else self.infeasible_reward
        return {"reward": float(value), "feasible": feasible, "C": float(C), "V": float(V), "K": k,
                "size": size, "positives": positives, "rate": rate,
                "lift": rate / base_rate if base_rate else np.nan}

    def __call__(self, size, positives, k, n, base_rate) -> float:
        return self.components(size, positives, k, n, base_rate)["reward"]

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class FeatureSubsetReward:
    """R = score(subset) − size_penalty·|subset|; empty subset infeasible."""
    size_penalty: float = 0.002
    infeasible_reward: float = -1.0

    def __call__(self, score: float, n_selected: int) -> float:
        if n_selected == 0:
            return self.infeasible_reward
        return float(score - self.size_penalty * n_selected)
