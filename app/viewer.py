"""Aggregate stand-ins for the row-level data, used by the read-only viewer (SR_VIEWER=1).

The episode demo and reward explorer need, for every candidate segment, its number of
training rows and first calls. `export_counts()` precomputes exactly that from the real
training split; `CountsMatrix` serves it back with the interface `SegmentSearchEnv`
expects, so the viewer runs the project's real environment and reward code without any
prospect rows.

Privacy: segments with fewer than SMALL_CELL training rows are suppressed (stored as
size -1). Every reward used by the app requires at least 20 rows, so suppression never
changes a feasible result.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COUNTS_PATH = ROOT / "app" / "viewer_counts.json"
SMALL_CELL = 20
VIEWER = os.environ.get("SR_VIEWER") == "1"


class _Cond:
    def __init__(self, id, feature, value):
        self.id, self.feature, self.value = id, feature, value

    @property
    def label(self) -> str:
        return f"{self.feature} = {self.value}"


class CountsMatrix:
    """Duck-types rl.conditions.ConditionMatrix for counting (no row masks)."""

    def __init__(self, doc: dict):
        self.conditions = [_Cond(i, f, v) for i, (f, v) in enumerate(doc["conditions"])]
        self.n, self.positives = doc["n"], doc["positives"]
        self._counts = {tuple(int(x) for x in k.split(",")): tuple(v) for k, v in doc["counts"].items()}

    @property
    def base_rate(self) -> float:
        return self.positives / self.n if self.n else 0.0

    def counts(self, condition_ids) -> tuple[int, int]:
        key = tuple(sorted(int(i) for i in condition_ids))
        if not key:
            return self.n, self.positives
        return self._counts.get(key, (-1, 0))     # -1 = suppressed (fewer than SMALL_CELL rows)

    def mask(self, condition_ids):
        raise RuntimeError("row masks are not available in the aggregate viewer")


def load_counts(workflow: str) -> CountsMatrix:
    return CountsMatrix(json.loads(COUNTS_PATH.read_text())[workflow])


def export_counts(path: Path = COUNTS_PATH) -> dict:
    """Run on a machine with the processed data: write segment counts for both segment workflows."""
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from sales_reinforcer.rl import load_rl_config
    from sales_reinforcer.rl.conditions import enumerate_segments
    from sales_reinforcer.rl.envs import segment_data

    cfg = load_rl_config()
    out = {}
    for wf in cfg["workflows"]:
        data = segment_data(wf, "train", cfg)
        counts = {}
        for seg in enumerate_segments(data.conditions, cfg["segment_env"]["max_conditions"]):
            size, pos = data.counts(seg)
            counts[",".join(map(str, seg))] = [size, pos] if size >= SMALL_CELL else [-1, 0]
        out[wf] = {"n": data.n, "positives": data.positives,
                   "conditions": [[c.feature, c.value.item() if hasattr(c.value, "item") else c.value] for c in data.conditions],
                   "counts": counts, "small_cell": SMALL_CELL}
    path.write_text(json.dumps(out, separators=(",", ":")))
    return out


if __name__ == "__main__":
    doc = export_counts()
    print({k: len(v["counts"]) for k, v in doc.items()}, "segments →", COUNTS_PATH.relative_to(ROOT))
