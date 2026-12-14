"""Sales Reinforcer — pipeline control room.

Run each step of the pipeline from the browser, watch its log, and browse what it produced.
Start with:  .venv/bin/streamlit run app/streamlit_app.py

Runs locally on the confidential data; nothing leaves this machine.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline as pl  # noqa: E402
import viewer as vw  # noqa: E402

ROOT = pl.ROOT
VIEWER = vw.VIEWER   # read-only, aggregate-data deployment (SR_VIEWER=1)
sys.path.insert(0, str(ROOT / "src"))

st.set_page_config(page_title="Sales Reinforcer", page_icon="🧭", layout="wide")


# ── File helpers (cached on path + modification time) ────────────────

def _mtime(rel: str) -> float:
    p = ROOT / rel
    return p.stat().st_mtime if p.exists() else 0.0


@st.cache_data(show_spinner=False)
def _read_json(rel: str, mtime: float):
    return json.loads((ROOT / rel).read_text())


@st.cache_data(show_spinner=False)
def _read_csv(rel: str, mtime: float):
    return pd.read_csv(ROOT / rel)


@st.cache_data(show_spinner=False)
def _read_text(rel: str, mtime: float):
    return (ROOT / rel).read_text()


@st.cache_data(show_spinner=False)
def _read_jsonl(rel: str, mtime: float):
    return [json.loads(l) for l in (ROOT / rel).read_text().splitlines() if l.strip()]


def jread(rel):
    return _read_json(rel, _mtime(rel)) if (ROOT / rel).exists() else None


def cread(rel):
    return _read_csv(rel, _mtime(rel)) if (ROOT / rel).exists() else None


def tread(rel):
    return _read_text(rel, _mtime(rel)) if (ROOT / rel).exists() else None


def missing(rel):
    st.info(f"`{rel}` doesn't exist yet: run this step first.")


def pct(x):
    return f"{x:.1%}" if x is not None and not pd.isna(x) else "–"


# ── Navigation ───────────────────────────────────────────────────────

PAGES = ["Overview"] + [f"{s.id} · {s.name}" for s in pl.STEPS]
if "page" not in st.session_state:
    st.session_state.page = "Overview"


def goto(page: str):
    st.session_state.page = page


with st.sidebar:
    st.title("Sales Reinforcer")
    st.caption("Read-only results viewer · aggregate data only" if VIEWER
               else "Pipeline control room · local, confidential data")
    for p in PAGES:
        sid = p[:2]
        icon = ""
        if p != "Overview":
            stt = pl.status(pl.BY_ID[sid])
            icon = "✅ " if stt["done"] else "⬜ "
        st.button(icon + p, key=f"nav-{p}", on_click=goto, args=(p,), width="stretch",
                  type="primary" if st.session_state.page == p else "secondary")
    fz = pl.freeze_status()
    st.divider()
    if fz["ok"]:
        st.success(f"Freeze verified\n\n{fz['frozen_at']}")
    else:
        st.warning("Freeze not verified: Step 09 will refuse to evaluate until Steps 06–08 are re-run."
                   + (f"\n\n{fz['error'][:160]}" if fz["error"] else ""))


# ── Overview ─────────────────────────────────────────────────────────

def overview():
    st.header("From a raw CRM export to a held-out verdict")
    if VIEWER:
        st.info("Read-only viewer of the project's results. It holds aggregate outputs only: no prospect rows, "
                "and the pipeline can't be re-run here. Segments with fewer than 20 training rows are suppressed.")
        st.write("Each step feeds the next. Pick a step to browse what it produced.")
    else:
        st.write("Each step runs the project's own script or notebook, writes its outputs, and feeds the next. "
                 "Pick a step to run it or to browse its results.")
    summ = jread("reports/dashboard/sales_reinforcer_summary.json")
    if summ:
        h = summ["headline"]
        c = st.columns(4)
        c[0].metric("Targeting rule", h["targeting"].replace("_", " "))
        c[1].metric("Activity findings", h["activity"])
        c[2].metric("RL vs simpler search", h["rl_vs_simpler_search"].replace("_", " "))
        tp = summ["test_period"]
        c[3].metric("Test period", f"{tp['n']:,} prospects", f"{tp['positives']} first calls", delta_color="off")
        st.caption(h["summary"])

    rows = []
    for s in pl.STEPS:
        stt = pl.status(s)
        lr = stt["last_run"]
        rows.append({"Step": f"{s.id} · {s.name}", "Answers": s.question,
                     "Status": "done" if stt["done"] else ("blocked" if stt["missing_inputs"] else "not run"),
                     "Outputs updated": stt["updated"].strftime("%Y-%m-%d %H:%M") if stt["updated"] else "–",
                     **({} if VIEWER else {"Last run here": (("✔ " if lr["ok"] else "✘ ") + lr["at"].replace("T", " ")) if lr else "–",
                                           "Takes": s.minutes})})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    cols = st.columns(len(pl.STEPS))
    for c, s in zip(cols, pl.STEPS):
        c.button(s.id, key=f"go-{s.id}", on_click=goto, args=(f"{s.id} · {s.name}",), width="stretch",
                 help=s.name)

    changed = pl.git_changes()
    if changed:
        with st.expander(f"{len(changed)} tracked report/config file(s) differ from git"):
            st.write("Runs rewrite tracked outputs. Review with `git diff`, keep with a commit, or restore with "
                     "`git checkout -- <file>`.")
            st.code("\n".join(changed))


# ── Run panel ────────────────────────────────────────────────────────

def run_panel(step: pl.Step):
    stt = pl.status(step)
    if stt["missing_inputs"]:
        st.error("Needs " + ", ".join(f"`{m}`" for m in stt["missing_inputs"]) + " — run the earlier steps first.")
        if step.id == "01":
            st.write("Place the authorised export at `./SalesCRM.xlsx`.")
        return
    values = {}
    if step.options:
        cols = st.columns(min(4, len(step.options)))
        for c, o in zip(cols, step.options):
            if o.kind == "bool":
                values[o.flag] = c.checkbox(o.label, value=o.default, key=f"{step.id}{o.flag}")
            else:
                values[o.flag] = c.number_input(o.label, value=int(o.default), min_value=1, step=1, key=f"{step.id}{o.flag}")
    ok = True
    if step.caution and not (step.id == "06" and values.get("--dry-run")):
        st.warning(step.caution)
        ok = st.checkbox("I understand, run it", key=f"ack-{step.id}")
    what = step.script or f"{step.notebook} (an executed copy; the committed notebook isn't changed)"
    st.caption(f"Runs `{what}` · usually {step.minutes}")
    if st.button(f"Run step {step.id}", type="primary", disabled=not ok, key=f"run-{step.id}"):
        box = st.empty()
        lines, last = [], 0.0
        gen = pl.run_script(step, values) if step.script else pl.run_notebook(step)
        with st.spinner(f"Running step {step.id}…"):
            for line in gen:
                lines.append(line)
                if time.time() - last > 0.25:
                    box.code("\n".join(lines[-400:]), language="text")
                    last = time.time()
        box.code("\n".join(lines[-400:]), language="text")
        (st.success if lines[-1].startswith("✔") else st.error)(lines[-1])
        st.cache_data.clear()
        st.button("Refresh results", key=f"refresh-{step.id}")
    elif (log := pl.last_log(step.id)):
        lr = stt["last_run"]
        with st.expander(f"Last run from this app: {'✔' if lr and lr['ok'] else '✘'} {lr['at'] if lr else ''}"):
            st.code(log[-20000:], language="text")


# ── Results per step ─────────────────────────────────────────────────

def results_01():
    a = jread("reports/audit/audit_summary.json")
    if not a:
        return missing("reports/audit/audit_summary.json")
    t = a["targets"]
    c = st.columns(4)
    c[0].metric("Records", f"{a['shape']['rows']:,}", f"{a['sheet']['blankRows']} blank rows dropped", delta_color="off")
    c[1].metric("Columns", a["shape"]["columns"])
    c[2].metric("Subscribed", t["subscribed"]["validDates"], pct(t["subscribed"]["prevalenceValidDates"]), delta_color="off")
    c[3].metric("First call", t["firstCall"]["validDates"], pct(t["firstCall"]["prevalence"]), delta_color="off")
    st.caption(f"Snapshot SHA-256 `{a['raw']['sha256'][:16]}…` · generated {a['generatedAt']}")
    tab1, tab2 = st.tabs(["Audit report", "Data dictionary"])
    with tab1:
        st.markdown(tread("reports/audit/data_audit.md"))
    with tab2:
        d = cread("reports/audit/data_dictionary.csv")
        st.dataframe(d, hide_index=True, width="stretch") if d is not None else missing("reports/audit/data_dictionary.csv")


def results_03():
    m = jread("data/processed/MANIFEST.json")
    if not m:
        return missing("data/processed/MANIFEST.json")
    st.caption(f"Raw SHA `{m['raw_sha256'][:16]}…` · config SHA `{m['config_sha256'][:16]}…` · "
               f"{m['rows_raw']:,} records")
    for name, d in m["datasets"].items():
        st.subheader(name)
        st.write(d["meta"].get("population", ""), "·", d["meta"].get("label", ""), "·", d["meta"].get("split_method", ""))
        sp = pd.DataFrame(d["splits"]).T
        sp["rate"] = sp.positives / sp.rows
        c1, c2 = st.columns([1, 1])
        c1.dataframe(sp.style.format({"rate": "{:.2%}", "rows": "{:,}"}), width="stretch")
        c2.bar_chart(sp["rate"], height=200)
        st.write("Features:", ", ".join(f"**{g}**: {', '.join(v) or '–'}" for g, v in d["features"].items()))
    st.subheader("Decisions in force")
    st.dataframe(pd.DataFrame(m["decisions"]).T, width="stretch")
    with st.expander("Excluded columns and why"):
        st.dataframe(pd.Series(m["excluded_columns"], name="reason"), width="stretch")


def results_04():
    b = jread("reports/baselines/baseline_results.json")
    if not b:
        return missing("reports/baselines/baseline_results.json")
    r = pd.DataFrame(b["results"])
    cols = ["feature_set", "model", "val_pr_auc", "test_pr_auc", "test_roc_auc", "test_lift@10%", "test_base_rate"]
    st.write(f"Frozen targeting model (chosen on validation): **{b['frozen_targeting_model']}**")
    st.dataframe(r[cols].style.format({c: "{:.3f}" for c in cols[2:]}), hide_index=True, width="stretch")
    t = r[r.feature_set == "targeting"].set_index("model")
    st.write("Test PR-AUC, targeting features only. The base rate is what a useless model scores.")
    st.bar_chart(t[["test_pr_auc", "test_base_rate"]], height=260, stack=False)
    rs = b["random_split_check"]
    st.info(f"Ignoring time (random-split CV), the same logistic regression reaches ROC-AUC "
            f"{rs['roc_auc_mean']:.3f} ± {rs['roc_auc_sd']:.3f}. The chronological split is what deployment would face.")


def results_05():
    md = tread("reports/rl/mdp_specification.md")
    tab1, tab2 = st.tabs(["Try an episode", "Specification"])
    with tab1:
        episode_demo()
    with tab2:
        st.markdown(md) if md else missing("reports/rl/mdp_specification.md")


def train_matrix(wfname):
    """Training-split segment counts: from the processed data, or the viewer's aggregate counts."""
    if VIEWER:
        return vw.load_counts(wfname)
    from sales_reinforcer.rl.envs import segment_data
    return segment_data(wfname, "train")


def segment_env(wfname):
    """The project's real SegmentSearchEnv over the training split (row-level or aggregate counts)."""
    from sales_reinforcer.rl import load_rl_config
    from sales_reinforcer.rl.envs import SegmentSearchEnv, make_segment_env, workflow_reward
    if not VIEWER:
        return make_segment_env(wfname)
    cfg = load_rl_config()
    e = cfg["segment_env"]
    return SegmentSearchEnv(train_matrix(wfname), workflow_reward(wfname, cfg), max_conditions=e["max_conditions"],
                            max_steps=e["max_steps"], min_conditions_to_stop=e["min_conditions_to_stop"],
                            reward_mode=e["reward_mode"], invalid_action=e["invalid_action"])


def episode_demo():
    if not VIEWER and not (ROOT / "data/processed/MANIFEST.json").exists():
        return missing("data/processed/MANIFEST.json")
    wfname = st.radio("Workflow", ["targeting", "activity"], horizontal=True, key="ep-wf")
    key = f"env-{wfname}"
    if key not in st.session_state or st.button("Reset episode"):
        env = segment_env(wfname)
        env.reset(seed=0)
        st.session_state[key] = {"env": env, "log": [], "done": False}
    S = st.session_state[key]
    env = S["env"]
    sel = env.selected
    st.write(f"{env.n_items} conditions · {env.action_space.n} actions · at most {env.max_items} conditions, "
             f"{env.max_steps} steps · reward: `{env.reward_fn.conversion_scale}` C, min support {env.reward_fn.min_support}")
    st.markdown("**Current segment:** " + (" AND ".join(env.item_label(i) for i in sel) or "∅ (empty)")
                + f" · step {env._steps}/{env.max_steps}")
    if sel and env.subset_info(sel)["size"] < 0:
        st.warning(f"Fewer than {vw.SMALL_CELL} training rows: counts suppressed in this viewer, and the segment is "
                   "infeasible under every reward used here (stopping now pays −1).")
    elif sel:
        info = env.subset_info(sel)
        c = st.columns(4)
        c[0].metric("Training rows", f"{info['size']:,}")
        c[1].metric("Rate", pct(info["rate"]))
        c[2].metric("Lift", f"{info['lift']:.2f}×")
        c[3].metric("Reward if you stop now", f"{info['reward']:.4f}", "infeasible" if not info["feasible"] else None,
                    delta_color="inverse")
    if not S["done"]:
        valid = np.flatnonzero(env.action_masks())
        actions = {env.describe_action(int(a)): int(a) for a in valid}
        choice = st.selectbox(f"Valid actions ({len(valid)} of {env.action_space.n}; the rest are masked)",
                              list(actions), key=f"act-{wfname}-{env._steps}-{len(S['log'])}")
        if st.button("Take action", type="primary"):
            _, r, term, trunc, info = env.step(actions[choice])
            S["log"].append({"step": env._steps, "action": choice, "reward": r,
                             "segment": " AND ".join(env.item_label(i) for i in info["selected"]) or "∅",
                             "end": "stop" if term else ("step limit" if trunc else "")})
            S["done"] = term or trunc
            st.rerun()
    else:
        st.success(f"Episode over. Return = {sum(l['reward'] for l in S['log']):.4f}. The exhaustive optimum for this "
                   "workflow is in Step 07; can you match it?")
    if S["log"]:
        st.dataframe(pd.DataFrame(S["log"]), hide_index=True, width="stretch")


def results_06():
    t = jread("reports/rl/reward_tuning.json")
    cfg = jread("configs/rl.json")
    tab1, tab2 = st.tabs(["Reward explorer", "Tuning results"])
    with tab1:
        reward_explorer(cfg)
    with tab2:
        if not t:
            return missing("reports/rl/reward_tuning.json")
        st.write(f"Folds from {', '.join(t['protocol']['origins'])} · metric: {t['protocol']['metric']} · "
                 f"selection: {t['protocol']['selection']}")
        for name, w in t["workflows"].items():
            sel = w["selection"]
            ch = sel["chosen"]
            st.subheader(name)
            c = st.columns(4)
            c[0].metric("Chosen score", f"{ch['score']:.3f}", f"best {sel['best']['score']:.3f} ± {sel['se']:.3f}", delta_color="off")
            c[1].metric("Scale", ch["conversion_scale"])
            c[2].metric("Min support", ch["min_support"])
            c[3].metric("Sane configs", f"{sum(r['sane'] for r in w['results'])} / {len(w['results'])}")
            res = pd.DataFrame(w["results"])
            only = st.checkbox("Only configs that pass the sanity rule", value=True, key=f"sane-{name}")
            view = res[res.sane] if only else res
            st.dataframe(view.drop(columns=["top_segments"]).sort_values("score", ascending=False),
                         hide_index=True, width="stretch", height=280)


def reward_explorer(cfg):
    if not VIEWER and not (ROOT / "data/processed/MANIFEST.json").exists():
        return missing("data/processed/MANIFEST.json")
    from sales_reinforcer.rl.conditions import enumerate_segments
    from sales_reinforcer.rl.rewards import SegmentReward

    st.write("Score every segment on the **training** data under a reward you choose. The frozen reward from "
             "`configs/rl.json` is preselected.")
    wfname = st.radio("Workflow", ["targeting", "activity"], horizontal=True, key="rx-wf")
    frozen = (cfg or {}).get("reward", {}).get(wfname, {})
    c = st.columns(4)
    scale = c[0].radio("Conversion scale", ["raw", "lift"], index=1 if frozen.get("conversion_scale") == "lift" else 0, key=f"rx-s-{wfname}")
    wc = c[1].slider("w_C (w_V = 1 − w_C)", 0.5, 0.9, float(frozen.get("w_conversion", 0.7)), 0.05, key=f"rx-w-{wfname}")
    ms = c[2].select_slider("Min support", [20, 30, 50, 100, 200], int(frozen.get("min_support", 50)), key=f"rx-m-{wfname}")
    wk = c[3].select_slider("w_K", [0.0, 0.005, 0.02, 0.05], float(frozen.get("w_complexity", 0.005)), key=f"rx-k-{wfname}")
    data = train_matrix(wfname)
    r = SegmentReward(w_conversion=wc, w_coverage=round(1 - wc, 10), w_complexity=wk, min_support=ms, conversion_scale=scale)
    rows = []
    for s in enumerate_segments(data.conditions, 3):
        size, pos = data.counts(s)
        if size < 0:          # suppressed small cell (viewer): infeasible at every support offered
            continue
        comp = r.components(size, pos, len(s), data.n, data.base_rate)
        if comp["feasible"]:
            rows.append({"segment": " AND ".join(data.conditions[i].label for i in s), "reward": comp["reward"],
                         "rows": size, "first calls": pos, "rate": comp["rate"], "lift": comp["lift"]})
    top = pd.DataFrame(rows).sort_values("reward", ascending=False).head(12).reset_index(drop=True)
    lead = top.iloc[0]
    (st.error if lead.lift < 1 else st.success)(
        f"An optimal agent returns **{lead.segment}**: {lead.rows:,} rows, lift {lead.lift:.2f}×"
        + (". It converts below the base rate: coverage dominates." if lead.lift < 1 else "."))
    st.dataframe(top.style.format({"reward": "{:.4f}", "rate": "{:.1%}", "lift": "{:.2f}×", "rows": "{:,}"})
                 .background_gradient(subset=["lift"], cmap="RdPu"), hide_index=True, width="stretch")
    st.caption(f"{len(rows)} feasible segments of the workflow, train base rate {data.base_rate:.2%}. "
               "Whether a reward is *good* is tested on later prospects in Step 06, not by eye.")


def results_07():
    s = cread("reports/rl/experiments/summary.csv")
    if s is None:
        return missing("reports/rl/experiments/summary.csv")
    env = st.radio("Environment", list(dict.fromkeys(s.env)), horizontal=True, key="ag-env")
    g = s[s.env == env].groupby("agent").agg(runs=("agent", "size"), found_optimum=("found_optimum", "mean"),
                                             policy_is_optimum=("policy_is_optimum", "mean"),
                                             first_optimal_episode=("first_optimal_episode", "mean"),
                                             evaluations=("evaluations", "mean"), runtime_s=("runtime_s", "mean"),
                                             best_subset=("best_subset", "first"))
    st.dataframe(g.style.format({"found_optimum": "{:.0%}", "policy_is_optimum": "{:.0%}", "first_optimal_episode": "{:.0f}",
                                 "evaluations": "{:.0f}", "runtime_s": "{:.2f}"}, na_rep="–"), width="stretch")
    c1, c2 = st.columns(2)
    c1.write("Mean runtime (s)")
    c1.bar_chart(g["runtime_s"], height=240)
    c2.write("Distinct segments scored")
    c2.bar_chart(g["evaluations"], height=240)
    runs = pd.DataFrame(_read_jsonl("reports/rl/experiments/runs.jsonl", _mtime("reports/rl/experiments/runs.jsonl"))[1:])
    runs = runs[(runs.env == env) & runs.curve.map(bool)]
    if len(runs):
        pts = [{"agent": r.agent, "episode": p["episode"], "rolling_return": p["rolling_return"]}
               for r in runs.itertuples() for p in r.curve]
        curve = pd.DataFrame(pts).groupby(["episode", "agent"]).rolling_return.mean().unstack()
        st.write("Learning curves: rolling 100-episode mean return, averaged over seeds")
        st.line_chart(curve, height=300)
    st.caption("Exhaustive search gives the exact optimum. RL is only worth it if it gets there with fewer evaluations.")


def results_08():
    f = jread("reports/segments/frozen_segments.json")
    if not f:
        return missing("reports/segments/frozen_segments.json")
    st.write(f"Frozen {f['frozen_at']} · {f['note']}")
    tabs = st.tabs(list(f["workflows"]))
    for tab, (name, w) in zip(tabs, f["workflows"].items()):
        with tab:
            st.write(f"Outcome: **{w['outcome']}** · {w['decision_time_note']}")
            c = st.columns(3)
            c[0].metric("Train base rate", pct(w["train"]["base_rate"]), f"n = {w['train']['n']:,}", delta_color="off")
            c[1].metric("Validation base rate", pct(w["validation"]["base_rate"]), f"n = {w['validation']['n']:,}", delta_color="off")
            seg = pd.DataFrame(w["segments"])
            c[2].metric("Confidence", ", ".join(f"{k} {v}" for k, v in seg.confidence.value_counts().items()))
            seg["shortlisted"] = seg["rank"].isin(w["shortlist_ranks"])
            seg["flags"] = seg["flags"].map("; ".join)
            cols = ["rank", "shortlisted", "segment", "train_n", "train_positives", "train_lift", "val_n", "val_lift", "confidence", "flags"]
            st.dataframe(seg[cols].style.format({"train_lift": "{:.2f}", "val_lift": "{:.2f}"}, na_rep="–"),
                         hide_index=True, width="stretch", height=420)


def results_09():
    r = jread("reports/evaluation/test_results.json")
    if not r:
        return missing("reports/evaluation/test_results.json")
    tsp = r["test_split"]
    c = st.columns(4)
    c[0].metric("Test prospects", f"{tsp['n']:,}", f"{tsp['first_contact_from']} → {tsp['first_contact_to']}", delta_color="off")
    c[1].metric("First calls", tsp["positives"], pct(tsp["base_rate"]), delta_color="off")
    c[2].metric("USA share", pct(tsp["usa_share"]))
    c[3].metric("Freeze verified at evaluation", "yes" if r["freeze_verified"] else "NO")
    verdicts = pd.DataFrame({k: pd.Series([s["verdict"] for s in w["segments"]]).value_counts()
                             for k, w in r["workflows"].items()}).T.fillna(0).astype(int)
    st.subheader("Verdicts on the test period")
    st.bar_chart(verdicts, height=260, horizontal=True)
    wf = st.radio("Segments", list(r["workflows"]), horizontal=True, key="ev-wf")
    seg = pd.DataFrame(r["workflows"][wf]["segments"])
    cols = [c for c in ["rank", "shortlisted", "segment", "train_lift", "val_lift", "test_n", "test_positives",
                        "test_lift", "verdict", "p_if_train_rate_held"] if c in seg]
    st.dataframe(seg[cols].style.format({"train_lift": "{:.2f}", "val_lift": "{:.2f}", "test_lift": "{:.2f}",
                                         "p_if_train_rate_held": "{:.3f}"}, na_rep="–"), hide_index=True, width="stretch")
    st.subheader("Equal contact budget")
    eb = pd.DataFrame(r["equal_budget"])
    b = st.select_slider("Budget (share of test prospects contacted)", sorted(eb.budget.unique()), 0.1,
                         format_func=lambda x: f"{x:.0%}")
    v = eb[eb.budget == b].set_index("method")
    st.bar_chart(v[["expected_first_calls", "at_random"]], height=320, horizontal=True, stack=False)
    st.caption(f"{int(v.contacts.iloc[0])} contacts. Intervals in `reports/evaluation/test_equal_budget.csv`.")
    with st.expander("All ranking metrics"):
        st.dataframe(pd.DataFrame(r["methods"]), hide_index=True, width="stretch")


def results_10():
    d = jread("reports/dashboard/sales_reinforcer_summary.json")
    if not d:
        return missing("reports/dashboard/sales_reinforcer_summary.json")
    st.write(d["headline"]["summary"])
    st.subheader("Recommendations")
    for rec in d["recommendations"]:
        st.markdown(f"**{rec['title']}.** {rec['detail']}")
    st.subheader("Limitations")
    for l in d["limitations"]:
        st.markdown(f"- {l}")
    with st.expander("Raw JSON (aggregate only)"):
        st.json(d)


RESULTS = {"01": results_01, "03": results_03, "04": results_04, "05": results_05, "06": results_06,
           "07": results_07, "08": results_08, "09": results_09, "10": results_10}


def step_page(step: pl.Step):
    stt = pl.status(step)
    st.header(f"{step.id} · {step.name}")
    st.write(step.question)
    st.caption(("✅ outputs present" if stt["done"] else "⬜ not run yet")
               + (f" · updated {stt['updated']:%Y-%m-%d %H:%M}" if stt["updated"] else ""))
    names = ["Results"] + ([] if VIEWER else ["Run"]) + (["Notebook report"] if step.report_html else [])
    tabs = dict(zip(names, st.tabs(names)))
    with tabs["Results"]:
        if step.id in RESULTS:
            RESULTS[step.id]()
        else:
            st.write("This step's output is its notebook report: see the *Notebook report* tab.")
    if not VIEWER:
        with tabs["Run"]:
            run_panel(step)
    if step.report_html:
        with tabs["Notebook report"]:
            if (ROOT / step.report_html).exists():
                st.caption(f"`{step.report_html}`, the project's executed notebook")
                st.iframe(ROOT / step.report_html, height=900)
            else:
                missing(step.report_html)


page = st.session_state.page
if page == "Overview":
    overview()
else:
    step_page(pl.BY_ID[page[:2]])
