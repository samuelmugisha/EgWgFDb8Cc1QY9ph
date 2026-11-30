"""Sales Reinforcer — Step 03: leakage-safe preprocessing and fixed splits.

Pipeline:
  raw snapshot ──► clean prospect table (one row per prospect, typed, flagged)
                 ├─► outreach_first_call  (primary)   chronological 60/20/20
                 └─► all_subscribed       (secondary) stratified 60/20/20
Category pooling ("Other") is fitted on each dataset's TRAIN split only and
saved, so later steps apply exactly the same transform to validation/test.
Every provisional choice comes from configs/preprocessing.json.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from . import ROOT
from .raw import decision, event_dates, load_config, load_raw, normalize_country

# ── Feature groups (decision-time availability, methodology §03/§08) ──

@dataclass(frozen=True)
class DatasetSpec:
    name: str
    target: str
    targeting: tuple[str, ...]          # known before contact — usable for "who to contact"
    activity: tuple[str, ...] = ()      # recorded sales activity — association analysis only
    context: tuple[str, ...] = ()       # population / time context — not a targeting lever
    categorical: tuple[str, ...] = ()   # columns that get train-fitted "Other" pooling
    notes: dict = field(default_factory=dict)


OUTREACH_FIRST_CALL = DatasetSpec(
    name="outreach_first_call",
    target="label",
    targeting=("country", "education"),
    activity=("outreach_depth",),
    context=("contact_quarter",),
    categorical=("country", "education"),
    notes={
        "outreach_depth": "Message sequence reached (1–3). Its timing relative to the first call is not recorded, "
                          "so it may partly be a consequence of engagement — never use it for targeting.",
        "contact_quarter": "Captures the strong drift in first-call rate over time; for analysis, not targeting.",
    },
)

ALL_SUBSCRIBED = DatasetSpec(
    name="all_subscribed",
    target="label",
    targeting=("country", "education"),
    activity=("outreach_depth", "first_call", "demo"),
    context=("is_inbound",),
    categorical=("country", "education"),
    notes={
        "is_inbound": "Population flag (no outreach status or first-contact date); inbound rows convert ~15x more.",
        "first_call": "Every subscriber had a first call — a near-precondition, not an independent lever.",
    },
)

SPECS = {s.name: s for s in (OUTREACH_FIRST_CALL, ALL_SUBSCRIBED)}

# Columns that must never appear as model inputs (identifier, leakage, post-outcome).
EXCLUDED = {
    "id": "Identifier.",
    "stage": "Contains 'subscribed already' — target leakage.",
    "acct_mgr": "Assigned around/after subscription — post-outcome leakage.",
    "platform": "Platform sign-up precedes 96% of subscriptions — near-duplicate of the target.",
    "survey": "Customer action; always co-occurs with demo.",
    "last_contact": "Post-hoc outreach date; 42 drag-fill artefacts.",
    "subscribed": "Target (all_subscribed) / outcome after the first call (outreach_first_call).",
    "first_call_date": "Defines the first-call label.",
    "first_call_lag_days": "Defines the first-call label.",
    "subscribed_date": "Outcome date.",
}

DEPTH = {"1st message": 1, "2nd message": 2, "3rd message": 3}


# ── 1. Clean prospect table ──────────────────────────────────────────

def build_clean(headers, rows, config: dict | None = None) -> pd.DataFrame:
    """One typed row per prospect; no rows dropped. Quality issues become flags."""
    config = config or load_config()
    ev = event_dates(headers, rows)
    ix = {h: i for i, h in enumerate(headers)}
    placeholder_positive = decision("placeholder_subscription_is_positive", config)
    recs = []
    for r, e in zip(rows, ev):
        status = r[ix["Status"]]
        fc, fc_status = e["First Contact"]
        sub_date, sub_status = e["Subscribed"]
        call = e["First Call"][0]
        recs.append({
            "id": int(r[ix["ID"]]),
            "country_raw": r[ix["Country"]],
            "country": normalize_country(r[ix["Country"]], config),
            "education": (str(r[ix["Education"]]).strip() or "Unknown") if r[ix["Education"]] is not None else "Unknown",
            "outreach_status": status or "Unknown",
            "outreach_depth": DEPTH.get(status, 0),          # 0 = not recorded
            "stage": r[ix["Stage"]] or "Unknown",
            "first_contact": fc,
            "first_contact_invalid": fc_status == "invalid",
            "last_contact": e["Last Contact"][0],
            "first_call": call is not None,
            "first_call_date": call,
            "first_call_lag_days": (call - fc).days if call and fc else np.nan,
            "demo": e["Signed up for a demo"][0] is not None,
            "survey": e["Filled in customer survey"][0] is not None,
            "platform": e["Did sign up to the platform"][0] is not None,
            "acct_mgr": e["Account Manager assigned"][0] is not None,
            "subscribed": sub_date is not None or (placeholder_positive and sub_status == "placeholder"),
            "subscribed_date": sub_date,
            "subscribed_date_unknown": sub_status == "placeholder",
        })
    df = pd.DataFrame(recs)
    for c in ("first_contact", "last_contact", "first_call_date", "subscribed_date"):
        df[c] = pd.to_datetime(df[c])

    inbound_rule = decision("inbound_definition", config)
    if inbound_rule != "missing_status_or_first_contact":
        raise ValueError(f"Unknown inbound_definition: {inbound_rule}")
    df["is_inbound"] = (df["outreach_depth"] == 0) | df["first_contact"].isna()
    df["contact_quarter"] = df["first_contact"].dt.to_period("Q").astype("string").fillna("Unknown")
    df["negative_call_lag"] = df["first_call_lag_days"] < 0
    return df


def observation_end(df: pd.DataFrame) -> pd.Timestamp:
    cols = ["first_contact", "last_contact", "first_call_date", "subscribed_date"]
    return max(df[c].max() for c in cols)


# ── 2. Splits ────────────────────────────────────────────────────────

def chronological_split(dates: pd.Series, fractions=(0.6, 0.2, 0.2)) -> tuple[pd.Series, dict]:
    """Assign train/validation/test by whole days so no date straddles two splits.
    Each boundary is the day whose cumulative share is closest to the target
    fraction; every split is guaranteed at least one day."""
    if dates.isna().any():
        raise ValueError("chronological_split requires a date for every row")
    days = dates.dt.normalize()
    per_day = days.value_counts().sort_index()
    if len(per_day) < 3:
        raise ValueError("chronological_split needs at least three distinct days")
    cum = (per_day.cumsum() / per_day.sum()).to_numpy()
    i1 = int(np.argmin(np.abs(cum[:-2] - fractions[0])))                           # leave ≥ 2 days after train
    i2 = i1 + 1 + int(np.argmin(np.abs(cum[i1 + 1:-1] - (fractions[0] + fractions[1]))))  # leave ≥ 1 day for test
    b1, b2 = per_day.index[i1], per_day.index[i2]
    # b1/b2 are the last days *included* in train / validation.
    split = pd.Series(np.where(days <= b1, "train", np.where(days <= b2, "validation", "test")), index=dates.index)
    return split, {"train_end": b1.date().isoformat(), "validation_end": b2.date().isoformat()}


def stratified_split(y: pd.Series, seed: int, fractions=(0.6, 0.2, 0.2)) -> pd.Series:
    rng = np.random.default_rng(seed)
    split = pd.Series("test", index=y.index, dtype="object")
    for cls in (True, False):
        idx = rng.permutation(y.index[y == cls].to_numpy())
        n_tr = round(len(idx) * fractions[0])
        n_va = round(len(idx) * fractions[1])
        split.loc[idx[:n_tr]] = "train"
        split.loc[idx[n_tr:n_tr + n_va]] = "validation"
    return split


# ── 3. Train-only category pooling and encoding ──────────────────────

KEEP_ALWAYS = {"Unknown"}


def fit_categories(train: pd.DataFrame, columns, min_count: int) -> dict:
    """Values with ≥ min_count TRAIN rows are kept; everything else becomes 'Other'."""
    fitted = {}
    for col in columns:
        counts = train[col].value_counts()
        kept = sorted(set(counts[counts >= min_count].index) | (KEEP_ALWAYS & set(counts.index)))
        fitted[col] = {"kept": kept, "min_count": min_count, "train_rows": int(len(train))}
    return fitted


def apply_categories(df: pd.DataFrame, fitted: dict) -> pd.DataFrame:
    out = df.copy()
    for col, f in fitted.items():
        kept = set(f["kept"])
        out[col] = out[col].where(out[col].isin(kept), "Other")
    return out


def one_hot(df: pd.DataFrame, fitted: dict, numeric=()) -> pd.DataFrame:
    """Model matrix with a stable column order defined by the fitted categories
    (so train/validation/test always have identical columns)."""
    cols = {}
    for col, f in fitted.items():
        for v in [*f["kept"], "Other"]:
            cols[f"{col}={v}"] = (df[col] == v).astype("int8")
    for c in numeric:
        cols[c] = df[c].astype(float)
    return pd.DataFrame(cols, index=df.index)


# ── 4. Datasets ──────────────────────────────────────────────────────

@dataclass
class Dataset:
    spec: DatasetSpec
    frame: pd.DataFrame
    fitted: dict
    meta: dict

    @property
    def features(self) -> list[str]:
        return [*self.spec.targeting, *self.spec.activity, *self.spec.context]


def make_outreach_first_call(clean: pd.DataFrame, config: dict | None = None) -> Dataset:
    config = config or load_config()
    spec = OUTREACH_FIRST_CALL
    window = int(decision("first_call_window_days", config))
    end = observation_end(clean)
    cutoff = end - timedelta(days=window)

    pop = clean[~clean.is_inbound].copy()
    censored = pop.first_contact > cutoff
    lab = pop[~censored].copy()
    # Positive = a first call within the window. A call dated before first contact
    # (13 rows) is kept positive and flagged — it is a recording error, not "no call".
    lab["label"] = lab.first_call & (lab.first_call_lag_days <= window)
    late = lab.first_call & ~lab["label"]
    lab["split"], bounds = chronological_split(lab.first_contact, decision("chronological_fractions", config))

    fitted = fit_categories(lab[lab.split == "train"], spec.categorical, int(decision("min_category_count", config)))
    lab = apply_categories(lab, fitted)
    meta = {
        "population": "Outreach prospects (status and first-contact date recorded)",
        "label": f"First call within {window} days of first contact",
        "observation_end": end.date().isoformat(),
        "censoring_cutoff": cutoff.date().isoformat(),
        "rows_in_population": int(len(pop)),
        "rows_censored": int(censored.sum()),
        "positives_censored": int(pop[censored].first_call.sum()),
        "positives_after_window": int(late.sum()),
        "negative_lag_positives": int((lab["label"] & lab.negative_call_lag).sum()),
        "split_method": "chronological by first-contact day",
        **bounds,
    }
    return Dataset(spec, lab, fitted, meta)


def make_all_subscribed(clean: pd.DataFrame, config: dict | None = None) -> Dataset:
    config = config or load_config()
    spec = ALL_SUBSCRIBED
    df = clean.copy()
    df["label"] = df.subscribed
    df["split"] = stratified_split(df.label, int(config["seed"]), decision("random_fractions", config))
    fitted = fit_categories(df[df.split == "train"], spec.categorical, int(decision("min_category_count", config)))
    df = apply_categories(df, fitted)
    meta = {
        "population": "All prospects (outreach + likely inbound)",
        "label": "Subscribed (valid date" + (", or placeholder" if decision("placeholder_subscription_is_positive", config) else "") + ")",
        "split_method": f"stratified random, seed {config['seed']} (inbound rows have no dates)",
        "inbound_rows": int(df.is_inbound.sum()),
        "inbound_positives": int((df.is_inbound & df.label).sum()),
    }
    return Dataset(spec, df, fitted, meta)


def split_summary(ds: Dataset) -> pd.DataFrame:
    f = ds.frame
    g = f.groupby("split").agg(rows=("label", "size"), positives=("label", "sum"))
    if "first_contact" in f and f.first_contact.notna().any():
        g["first_contact_from"] = f.groupby("split").first_contact.min().dt.date
        g["first_contact_to"] = f.groupby("split").first_contact.max().dt.date
    g = g.reindex(["train", "validation", "test"])
    g["rate"] = g.positives / g.rows
    return g


# ── 5. Leakage checks (also asserted in tests) ───────────────────────

def check_leakage(ds: Dataset) -> list[str]:
    problems = []
    for col in ds.features:
        if col in EXCLUDED:
            problems.append(f"{ds.spec.name}: excluded column '{col}' used as a feature")
    if ds.spec.name == "outreach_first_call" and "first_call" in ds.features:
        problems.append("first_call cannot be a feature when it is the target")
    # Train-only fitting: every kept value must be present in train.
    train = ds.frame[ds.frame.split == "train"]
    for col, f in ds.fitted.items():
        unseen = set(f["kept"]) - set(train[col])
        if unseen:
            problems.append(f"{col}: kept values not present in train: {sorted(unseen)}")
    if ds.meta.get("split_method", "").startswith("chronological"):
        tr_max = ds.frame.loc[ds.frame.split == "train", "first_contact"].max()
        va = ds.frame.loc[ds.frame.split == "validation", "first_contact"]
        te = ds.frame.loc[ds.frame.split == "test", "first_contact"]
        if (va.min() <= tr_max) or (te.min() <= va.max()):
            problems.append("chronological splits overlap in time")
    return problems


# ── 6. Run + persist ─────────────────────────────────────────────────

OUTPUT_COLUMNS = {
    "outreach_first_call": ["id", "split", "label", "country", "education", "outreach_depth", "contact_quarter",
                            "first_contact", "first_call_lag_days", "negative_call_lag"],
    "all_subscribed": ["id", "split", "label", "country", "education", "outreach_depth", "first_call", "demo",
                       "is_inbound", "first_contact", "subscribed_date_unknown"],
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(config_path: str | None = None, write: bool = True) -> dict:
    config = load_config(config_path)
    raw_path = ROOT / config["raw_file"]
    headers, rows, sheet = load_raw(raw_path)
    clean = build_clean(headers, rows, config)
    datasets = {"outreach_first_call": make_outreach_first_call(clean, config),
                "all_subscribed": make_all_subscribed(clean, config)}

    problems = [p for ds in datasets.values() for p in check_leakage(ds)]
    if problems:
        raise AssertionError("Leakage checks failed:\n" + "\n".join(problems))

    manifest = {
        "raw_file": config["raw_file"],
        "raw_sha256": _sha256(raw_path),
        "config_sha256": _sha256(Path(config_path) if config_path else ROOT / "configs/preprocessing.json"),
        "rows_raw": len(rows),
        "blank_rows_dropped": sheet["blankRows"],
        "decisions": {k: {"value": v["value"], "status": v["status"]} for k, v in config["decisions"].items()},
        "datasets": {},
    }
    for name, ds in datasets.items():
        summary = split_summary(ds)
        manifest["datasets"][name] = {
            "file": f"{name}.csv",
            "rows": int(len(ds.frame)),
            "positives": int(ds.frame.label.sum()),
            "features": {"targeting": list(ds.spec.targeting), "activity": list(ds.spec.activity),
                         "context": list(ds.spec.context)},
            "feature_notes": ds.spec.notes,
            "fitted_categories": ds.fitted,
            "meta": ds.meta,
            "splits": {s: {"rows": int(r.rows), "positives": int(r.positives)} for s, r in summary.iterrows()},
        }
    manifest["excluded_columns"] = EXCLUDED

    if write:
        out = ROOT / config["processed_dir"]
        out.mkdir(parents=True, exist_ok=True)
        clean.to_csv(out / "crm_clean.csv", index=False)
        for name, ds in datasets.items():
            ds.frame[OUTPUT_COLUMNS[name]].to_csv(out / f"{name}.csv", index=False)
        (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=2, default=str) + "\n")

    return {"clean": clean, "datasets": datasets, "manifest": manifest}


def load_dataset(name: str, config_path: str | None = None) -> tuple[pd.DataFrame, dict]:
    """Load a processed dataset and its manifest entry (for steps 04+)."""
    config = load_config(config_path)
    out = ROOT / config["processed_dir"]
    manifest = json.loads((out / "MANIFEST.json").read_text())
    df = pd.read_csv(out / f"{name}.csv", parse_dates=["first_contact"])
    return df, manifest["datasets"][name]
