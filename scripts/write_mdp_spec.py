#!/usr/bin/env python3
"""Sales Reinforcer — Step 05: write the formal MDP specification.

Builds the environments from configs/rl.json and data/processed/ (run
scripts/preprocess_crm.py first) and writes reports/rl/mdp_specification.md
plus a machine-readable reports/rl/mdp_specification.json.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from sales_reinforcer.rl.envs import make_feature_env, make_segment_env  # noqa: E402
from sales_reinforcer.rl.spec import feature_spec, render_markdown, segment_spec  # noqa: E402


def main():
    envs = {wf: make_segment_env(wf) for wf in ("targeting", "activity")}
    seg = [segment_spec(env, wf) for wf, env in envs.items()]
    feat = feature_spec(make_feature_env(), "feature_selection")
    out = ROOT / "reports" / "rl"
    out.mkdir(parents=True, exist_ok=True)
    (out / "mdp_specification.md").write_text(render_markdown(seg, feat, envs["targeting"]))
    (out / "mdp_specification.json").write_text(json.dumps({"segment": seg, "feature": feat}, indent=2, default=str) + "\n")
    for s in seg:
        print(f"{s['name']}: C={s['C']} |A|={s['n_actions']} segments={s['segments_total']} feasible={s['feasible_segments']}")
    print(f"feature_selection: n={feat['n']} |A|={feat['n_actions']} subsets={feat['subsets']}")
    print("Wrote reports/rl/mdp_specification.md")


if __name__ == "__main__":
    main()
