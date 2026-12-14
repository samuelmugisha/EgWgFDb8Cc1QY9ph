#!/usr/bin/env python3
"""Build the public, read-only Hugging Face Space for the Sales Reinforcer viewer.

Writes dist/hf_space/ (git-ignored), a self-contained Docker Space:

  app/            streamlit_app.py, pipeline.py, viewer.py + viewer_counts.json (aggregate segment counts)
  src/            the sales_reinforcer package (the viewer uses the real environment and reward code)
  configs/        rl.json (byte-identical: the freeze check hashes it), preprocessing.json (redacted)
  data/processed/MANIFEST.json   byte-identical copy (aggregate; the freeze check hashes it). No row data.
  reports/        aggregate outputs, sanitised (see SANITISE below)
  Dockerfile, requirements.txt, README.md (Space card), .streamlit/config.toml

What is removed or redacted, because the Space is public:
  • notebook-report tables that list individual prospects (an `id` column, e.g. df.head());
  • record IDs mentioned in text ("ID 7889" → "one record");
  • the audit's table of raw free-text country values (§8) and raw values in audit_summary.json;
  • segment counts below 20 training rows (suppressed in viewer_counts.json).
The build fails if a final scan still finds any of these, or any spreadsheet / row-level file.

Usage:  .venv/bin/python app/build_space.py
"""

from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "dist" / "hf_space"
sys.path.insert(0, str(ROOT / "app"))

import viewer  # noqa: E402

ID_TEXT = re.compile(r"\bID\s?=?\s?\d{3,6}\b")
RAW_TOKENS = ("chuang",)   # free-text raw values that could identify a person
REQUIREMENTS = """streamlit==1.68.0
pandas==3.0.5
numpy==2.4.4
scipy==1.18.0
scikit-learn==1.9.1
gymnasium==1.4.0
openpyxl==3.1.5
matplotlib==3.11.2
"""
DOCKERFILE = """FROM python:3.13-slim
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH SR_VIEWER=1 PYTHONUNBUFFERED=1
WORKDIR /home/user/app
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt
COPY --chown=user . .
EXPOSE 7860
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.port=7860", "--server.address=0.0.0.0", "--server.headless=true"]
"""
CARD = """---
title: Sales Reinforcer
emoji: 🧭
colorFrom: pink
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
short_description: Read-only results of an RL segmentation and sales-funnel study
---

# Sales Reinforcer: results viewer

A read-only viewer of a reinforcement-learning study on customer segmentation and sales-funnel analysis: data
audit, leakage-safe splits, supervised baselines, an MDP formulation, reward tuning, agents (Q-learning, DQN)
against exhaustive, greedy and random search, frozen segment lists and a single held-out evaluation.

**Aggregate results only.** This Space contains no prospect records and cannot re-run the pipeline. Segments
with fewer than 20 training rows are suppressed, and record identifiers and raw free-text values are redacted.
"""
STREAMLIT_CONFIG = """[server]
headless = true

[browser]
gatherUsageStats = false
"""


def _redact(text: str) -> str:
    text = ID_TEXT.sub("one record", text)
    for tok in RAW_TOKENS:
        text = re.sub(re.escape(tok), "[redacted]", text, flags=re.I)
    return text


def _sanitise_html(html: str) -> str:
    """Drop any output table whose header row has an `id` column (individual prospects)."""
    def repl(m):
        heads = [re.sub(r"<.*?>", "", h).strip().lower() for h in re.findall(r"<th[^>]*>(.*?)</th>", m.group(0), re.S)[:20]]
        return "<p><em>Output removed in the public viewer: it listed individual prospects.</em></p>" if "id" in heads else m.group(0)
    return _redact(re.sub(r"<table.*?</table>", repl, html, flags=re.S))


def _sanitise_audit_md(md: str) -> str:
    md = re.sub(r"(## 8\. Country values\n\n.*?\n\n)\| Raw value.*?(?=\n## 9\.)",
                r"\1*The table of raw country values is omitted in the public viewer.*\n", md, flags=re.S)
    return _redact(md)


def _audit_summary(src: dict) -> dict:
    t = src["targets"]
    return {"generatedAt": src["generatedAt"], "raw": {"sha256": src["raw"]["sha256"]},
            "sheet": {"physicalRows": src["sheet"]["physicalRows"], "blankRows": src["sheet"]["blankRows"]},
            "shape": {"rows": src["shape"]["rows"], "columns": src["shape"]["columns"]},
            "targets": {"subscribed": {"validDates": t["subscribed"]["validDates"],
                                       "prevalenceValidDates": t["subscribed"]["prevalenceValidDates"]},
                        "firstCall": {"validDates": t["firstCall"]["validDates"], "prevalence": t["firstCall"]["prevalence"]}}}


def build() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "app").mkdir(parents=True)

    for f in ("streamlit_app.py", "pipeline.py", "viewer.py"):
        shutil.copy2(ROOT / "app" / f, OUT / "app" / f)
    viewer.export_counts(OUT / "app" / "viewer_counts.json")
    shutil.copytree(ROOT / "src", OUT / "src", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))

    (OUT / "configs").mkdir()
    shutil.copy2(ROOT / "configs" / "rl.json", OUT / "configs" / "rl.json")
    (OUT / "configs" / "preprocessing.json").write_text(_redact((ROOT / "configs" / "preprocessing.json").read_text()))
    (OUT / "data" / "processed").mkdir(parents=True)
    shutil.copy2(ROOT / "data" / "processed" / "MANIFEST.json", OUT / "data" / "processed" / "MANIFEST.json")

    for src in (ROOT / "reports").rglob("*"):
        if src.is_dir():
            continue
        rel = src.relative_to(ROOT)
        dst = OUT / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if rel.as_posix() == "reports/audit/data_audit.md":
            dst.write_text(_sanitise_audit_md(src.read_text()))
        elif rel.as_posix() == "reports/audit/audit_summary.json":
            dst.write_text(json.dumps(_audit_summary(json.loads(src.read_text())), indent=2))
        elif src.suffix == ".html":
            dst.write_text(_sanitise_html(src.read_text()))
        elif src.suffix in (".md", ".json", ".jsonl", ".csv"):
            dst.write_text(_redact(src.read_text()))
        else:
            shutil.copy2(src, dst)

    (OUT / "requirements.txt").write_text(REQUIREMENTS)
    (OUT / "Dockerfile").write_text(DOCKERFILE)
    (OUT / "README.md").write_text(CARD)
    (OUT / ".streamlit").mkdir()
    (OUT / ".streamlit" / "config.toml").write_text(STREAMLIT_CONFIG)


def privacy_scan() -> list[str]:
    problems = []
    for f in OUT.rglob("*"):
        if f.is_dir():
            continue
        rel = f.relative_to(OUT).as_posix()
        if f.suffix.lower() in (".xlsx", ".xls", ".sqlite", ".db", ".pkl", ".npz") or (rel.startswith("data/") and rel != "data/processed/MANIFEST.json"):
            problems.append(f"row-level or binary data file: {rel}")
            continue
        if f.suffix not in (".py", ".json", ".jsonl", ".md", ".csv", ".html", ".txt", ".toml", "") and f.name != "Dockerfile":
            continue
        text = f.read_text(errors="ignore")
        if rel.startswith("src/") or rel.startswith("app/") and f.suffix == ".py":
            continue      # code, not data
        if ID_TEXT.search(text):
            problems.append(f"record ID in {rel}: {ID_TEXT.search(text).group(0)}")
        if any(t in text.lower() for t in RAW_TOKENS):
            problems.append(f"raw free-text value in {rel}")
        if f.suffix == ".html":
            for t in re.findall(r"<table.*?</table>", text, re.S):
                heads = [re.sub(r"<.*?>", "", h).strip().lower() for h in re.findall(r"<th[^>]*>(.*?)</th>", t, re.S)[:20]]
                if "id" in heads:
                    problems.append(f"prospect table in {rel}")
    counts = json.loads((OUT / "app" / "viewer_counts.json").read_text())
    for wf, d in counts.items():
        small = [k for k, (n, _) in d["counts"].items() if 0 <= n < viewer.SMALL_CELL]
        if small:
            problems.append(f"{wf}: {len(small)} unsuppressed small cells")
    return problems


def main():
    build()
    problems = privacy_scan()
    files = [f for f in OUT.rglob("*") if f.is_file()]
    size = sum(f.stat().st_size for f in files) / 1e6
    if problems:
        sys.exit("Privacy scan FAILED — do not upload:\n  " + "\n  ".join(problems))
    print(f"built {OUT.relative_to(ROOT)}: {len(files)} files, {size:.1f} MB · privacy scan passed")


if __name__ == "__main__":
    main()
