"""Pipeline registry, status and runners for the Sales Reinforcer app.

Every step runs the project's own entry point (a script in scripts/, or for the two
notebook-only steps an executed copy of the notebook), so the app never duplicates
pipeline logic. Runs stream their log line by line and are recorded in app/.runs/
(git-ignored).
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Iterator

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "app" / ".runs"
PY = sys.executable


@dataclass(frozen=True)
class Option:
    flag: str            # e.g. "--quick"
    label: str
    kind: str            # "bool" | "int"
    default: object = None
    help: str = ""


@dataclass(frozen=True)
class Step:
    id: str
    name: str
    question: str                          # what this step answers, in one line
    script: str | None = None              # scripts/... entry point
    notebook: str | None = None            # notebook-only step: executed copy → HTML report
    report_html: str | None = None         # the step's executed-notebook report
    outputs: tuple[str, ...] = ()          # files the step writes (status = all exist)
    needs: tuple[str, ...] = ()            # files it requires
    minutes: str = "< 1 min"
    options: tuple[Option, ...] = ()
    caution: str = ""                      # shown with a confirmation box before running
    tracked: bool = True                   # outputs are tracked in git


STEPS: list[Step] = [
    Step("01", "Data audit", "What is in the export, exactly as delivered?",
         script="scripts/audit_crm.py",
         outputs=("data/raw/MANIFEST.json", "reports/audit/data_audit.md", "reports/audit/audit_summary.json",
                  "reports/audit/data_dictionary.csv"),
         needs=("SalesCRM.xlsx|data/raw/SalesCRM.xlsx",)),
    Step("02", "Exploratory analysis", "Rates, uncertainty, drift and missingness.",
         notebook="notebooks/02_eda.ipynb", report_html="reports/eda/02_eda.html",
         outputs=("reports/eda/02_eda.html",), needs=("data/raw/SalesCRM.xlsx",), minutes="~1 min"),
    Step("03", "Preprocessing and splits", "Leakage-safe datasets with a chronological split.",
         script="scripts/preprocess_crm.py", report_html="reports/preprocessing/03_preprocessing.html",
         outputs=("data/processed/MANIFEST.json", "data/processed/outreach_first_call.csv",
                  "data/processed/all_subscribed.csv", "data/processed/crm_clean.csv"),
         needs=("data/raw/SalesCRM.xlsx",), tracked=False,
         caution="If the processed data changes, its checksum changes and Step 09 will refuse the Step 08 freeze "
                 "until Steps 06–08 are re-run. With unchanged inputs and config the output is identical."),
    Step("04", "Supervised baselines", "How much signal is there before any RL?",
         notebook="notebooks/04_baselines.ipynb", report_html="reports/baselines/04_baselines.html",
         outputs=("reports/baselines/baseline_results.json", "reports/baselines/04_baselines.html"),
         needs=("data/processed/MANIFEST.json",), minutes="~3 min"),
    Step("05", "MDP specification", "Segment search as a Gymnasium environment.",
         script="scripts/write_mdp_spec.py", report_html="reports/rl/05_rl_environment.html",
         outputs=("reports/rl/mdp_specification.md", "reports/rl/mdp_specification.json"),
         needs=("data/processed/MANIFEST.json",)),
    Step("06", "Reward tuning", "Test the reward on later prospects, then freeze it.",
         script="scripts/tune_reward.py", report_html="reports/rl/06_reward_design.html",
         outputs=("reports/rl/reward_tuning.json", "configs/rl.json"),
         needs=("data/processed/MANIFEST.json",), minutes="~2 min",
         options=(Option("--dry-run", "Dry run (print the selection, write nothing)", "bool", True),),
         caution="Without dry run this rewrites configs/rl.json. If the chosen reward changes, the Step 08 freeze "
                 "no longer verifies and Steps 07–09 must be re-run."),
    Step("07", "Train agents", "Does RL beat exhaustive, greedy and random search?",
         script="scripts/train_agents.py", report_html="reports/rl/07_agents.html",
         outputs=("reports/rl/experiments/summary.csv", "reports/rl/experiments/runs.jsonl"),
         needs=("data/processed/MANIFEST.json",), minutes="~15 min full · ~1 min quick",
         options=(Option("--quick", "Quick smoke run (tiny budgets)", "bool", True),
                  Option("--episodes", "Episodes per RL run", "int", 5000),
                  Option("--seeds", "Seeds (tabular / random)", "int", 5),
                  Option("--dqn-seeds", "Seeds (DQN)", "int", 3)),
         caution="Overwrites reports/rl/experiments/ (tracked). A quick run replaces the full results with tiny ones: "
                 "restore them with `git checkout reports/rl/experiments` or re-run without quick."),
    Step("08", "Workflows and freeze", "Ranked, flagged segment lists, frozen for evaluation.",
         script="scripts/run_workflows.py", report_html="reports/segments/08_workflows.html",
         outputs=("reports/segments/frozen_segments.json", "reports/segments/targeting_ranked.csv",
                  "reports/segments/activity_ranked.csv", "reports/segments/subscription_activity_ranked.csv"),
         needs=("data/processed/MANIFEST.json", "configs/rl.json"),
         options=(Option("--top", "Segments per workflow", "int", 20),),
         caution="Re-freezes the segments (new timestamp). Do this only before evaluating, never after looking at test results."),
    Step("09", "Held-out evaluation", "Score the frozen segments once on the test period.",
         script="scripts/evaluate_test.py", report_html="reports/evaluation/09_evaluation.html",
         outputs=("reports/evaluation/test_results.json", "reports/evaluation/test_method_metrics.csv",
                  "reports/evaluation/test_equal_budget.csv"),
         needs=("reports/segments/frozen_segments.json",), minutes="~2 min"),
    Step("10", "Dashboard export", "Aggregate-only summary for the marketing dashboard.",
         script="scripts/export_dashboard_summary.py",
         outputs=("reports/dashboard/sales_reinforcer_summary.json",),
         needs=("reports/evaluation/test_results.json",)),
]
BY_ID = {s.id: s for s in STEPS}


# ── Status ───────────────────────────────────────────────────────────

def _exists(spec: str) -> bool:
    return any((ROOT / p).exists() for p in spec.split("|"))


def _viewer() -> bool:
    import os
    return os.environ.get("SR_VIEWER") == "1"


def status(step: Step) -> dict:
    outputs = step.outputs
    if _viewer():   # the viewer ships aggregate outputs only (no data/ files except the processed manifest)
        outputs = tuple(p for p in outputs if not p.startswith("data/")) or ("data/processed/MANIFEST.json",)
    present = [p for p in outputs if (ROOT / p).exists()]
    mtimes = [(ROOT / p).stat().st_mtime for p in present]
    missing_inputs = [] if _viewer() else [n.split("|")[-1] for n in step.needs if not _exists(n)]
    return {
        "done": len(present) == len(outputs),
        "updated": datetime.fromtimestamp(max(mtimes)) if mtimes else None,
        "missing_inputs": missing_inputs,
        "last_run": last_run(step.id),
    }


def freeze_status() -> dict:
    """Does the Step 08 freeze still match the processed data and RL config? (Step 09's own check.)"""
    sys.path.insert(0, str(ROOT / "src"))
    try:
        from sales_reinforcer.evaluation import load_frozen
        doc = load_frozen(strict=False)
        return {"ok": bool(doc["freeze_verified"]), "frozen_at": doc.get("frozen_at"), "error": None}
    except Exception as e:  # noqa: BLE001 — missing files etc.
        return {"ok": False, "frozen_at": None, "error": str(e)}


# ── Runs ─────────────────────────────────────────────────────────────

def command(step: Step, values: dict) -> list[str]:
    cmd = [PY, str(ROOT / step.script)]
    for o in step.options:
        v = values.get(o.flag, o.default)
        if o.kind == "bool" and v:
            cmd.append(o.flag)
        elif o.kind == "int" and v is not None and v != o.default:
            cmd += [o.flag, str(int(v))]
    return cmd


def run_script(step: Step, values: dict) -> Iterator[str]:
    """Run the step's script, yielding output lines; the last item is a summary line."""
    cmd = command(step, values)
    yield "$ python " + " ".join([step.script, *cmd[2:]])
    t0 = time.time()
    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                            env={**_env(), "PYTHONUNBUFFERED": "1"})
    lines = []
    for line in proc.stdout:
        lines.append(line.rstrip("\n"))
        yield lines[-1]
    code = proc.wait()
    yield _finish(step, code, time.time() - t0, lines, " ".join(cmd[1:]))


def run_notebook(step: Step) -> Iterator[str]:
    """Execute a COPY of the step's notebook (the committed one is not modified) and write its HTML report."""
    import nbformat
    from nbclient import NotebookClient
    from nbconvert import HTMLExporter

    src = ROOT / step.notebook
    yield f"$ execute {step.notebook} → {step.report_html}"
    t0, lines = time.time(), []
    nb = nbformat.read(src, as_version=4)
    client = NotebookClient(nb, timeout=1800, kernel_name=nb.metadata.get("kernelspec", {}).get("name", "python3"),
                            resources={"metadata": {"path": str(src.parent)}})
    code = 0
    try:
        with client.setup_kernel():
            n = len(nb.cells)
            for i, cell in enumerate(nb.cells):
                if cell.cell_type != "code":
                    continue
                client.execute_cell(cell, i)
                msg = f"[{i + 1}/{n}] ran cell"
                lines.append(msg)
                yield msg
        html, _ = HTMLExporter().from_notebook_node(nb)
        out = ROOT / step.report_html
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(html)
        lines.append(f"wrote {step.report_html}")
        yield lines[-1]
    except Exception as e:  # noqa: BLE001
        code = 1
        lines.append(f"ERROR: {e}")
        yield lines[-1]
    yield _finish(step, code, time.time() - t0, lines, f"execute {step.notebook}")


def _env() -> dict:
    import os
    return {**os.environ, "PYTHONPATH": str(ROOT / "src")}


def _finish(step: Step, code: int, seconds: float, lines: list[str], cmd: str) -> str:
    RUNS.mkdir(parents=True, exist_ok=True)
    rec = {"step": step.id, "at": datetime.now().isoformat(timespec="seconds"), "ok": code == 0,
           "exit_code": code, "seconds": round(seconds, 1), "command": cmd}
    with (RUNS / "history.jsonl").open("a") as fh:
        fh.write(json.dumps(rec) + "\n")
    (RUNS / f"step{step.id}.log").write_text("\n".join(lines) + "\n")
    return f"{'✔ finished' if code == 0 else '✘ failed'} in {seconds:.1f}s (exit code {code})"


def last_run(step_id: str) -> dict | None:
    f = RUNS / "history.jsonl"
    if not f.exists():
        return None
    runs = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
    runs = [r for r in runs if r["step"] == step_id]
    return runs[-1] if runs else None


def last_log(step_id: str) -> str | None:
    f = RUNS / f"step{step_id}.log"
    return f.read_text() if f.exists() else None


def git_changes() -> list[str]:
    """Tracked files the pipeline has modified (so the user can review or restore them)."""
    try:
        out = subprocess.run(["git", "status", "--porcelain", "--", "reports", "configs"], cwd=ROOT,
                             capture_output=True, text=True, timeout=10).stdout
        return [l[3:] for l in out.splitlines() if l.strip()]
    except Exception:  # noqa: BLE001
        return []
