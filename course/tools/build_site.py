#!/usr/bin/env python3
"""Build the course overview page, course/site/index.html, from course/tools/site_template.html.

Injects aggregate data only:
  • targeting segments on the TRAIN split (rows and first calls per segment, ≥ 20 rows) for the reward explorer;
  • train/validation/test lift of two frozen segments, from reports/dashboard/sales_reinforcer_summary.json.

The page is confidential like the rest of the course (it shows segment-level counts of company data):
keep it inside the team.

Usage:  .venv/bin/python course/tools/build_site.py
"""

import json
import re
import sys
from pathlib import Path

COURSE = Path(__file__).resolve().parents[1]
ROOT = COURSE.parent
sys.path.insert(0, str(ROOT / "src"))

from sales_reinforcer.rl.conditions import enumerate_segments  # noqa: E402
from sales_reinforcer.rl.envs import segment_data  # noqa: E402

MIN_ROWS = 20   # segments smaller than this are infeasible at every support level the page offers anyway


LINK = re.compile(r"\[([^\]]+)\]\(([^)\s]+)\)")


def page_markdown(md: str) -> str:
    """Module guide for the single-page site: links to other modules become in-page links (#module-NN);
    links into the repository become plain text, since the page can't open repository files."""
    def repl(m):
        text, href = m.group(1), m.group(2)
        if href.startswith(("http://", "https://", "#")):
            return m.group(0)
        mod = re.match(r"(?:\.\./modules/|\./)?(\d\d)_[\w]+\.md(#.*)?$", href)
        if mod:
            return f"[{text}](#module-{mod.group(1)})"
        return text
    return LINK.sub(repl, md)


def main():
    data = segment_data("targeting", "train")
    segs = []
    for s in enumerate_segments(data.conditions, 3):
        n, k = data.counts(s)
        if n >= MIN_ROWS:
            segs.append({"label": " AND ".join(data.conditions[i].label for i in s), "n": n, "k": k, "K": len(s)})

    summary = json.loads((ROOT / "reports/dashboard/sales_reinforcer_summary.json").read_text())
    def rungs(workflow, name):
        seg = next(s for s in summary["workflows"][workflow]["segments"] if s["segment"] == name)
        return [{"split": sp, "n": seg[key]["n"], "k": seg[key]["positives"], "lift": seg[key]["lift"]}
                for sp, key in (("train", "train"), ("validation", "validation"), ("test", "test"))]
    rep = [
        {"label": "Targeting: country = India", "note": "Ranked first in training. No validation rows: outreach there had stopped.",
         "rungs": rungs("targeting", "country = India")},
        {"label": "Activity: a second outreach message", "note": "outreach_depth = 2. Replicated in every period. Still an association.",
         "rungs": rungs("activity", "outreach_depth = 2")},
    ]
    modules = {p.name[:2]: page_markdown(p.read_text()) for p in sorted((COURSE / "modules").glob("[0-9][0-9]_*.md"))}
    payload = {"N": data.n, "p0": data.base_rate, "segs": segs, "rep": rep, "modules": modules}

    html = (COURSE / "tools" / "site_template.html").read_text()
    assert "/*DATA*/null" in html
    out = COURSE / "site" / "index.html"
    out.parent.mkdir(exist_ok=True)
    out.write_text(html.replace("/*DATA*/null", json.dumps(payload, separators=(",", ":"))))
    print(f"wrote {out.relative_to(ROOT)} · {len(segs)} segments · {out.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
