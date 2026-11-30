"""Tests for Step 01/03 parsing and preprocessing.  Run: .venv-analysis/bin/pytest -q"""

import copy
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from sales_reinforcer import preprocess as pp  # noqa: E402
from sales_reinforcer.raw import event_dates, load_config, normalize_country, parse_date  # noqa: E402

HEADERS = ["ID", "Country", "Education", "First Contact", "Last Contact", "Status", "Stage", "First Call",
           "Signed up for a demo", "Filled in customer survey", "Did sign up to the platform",
           "Account Manager assigned", "Subscribed"]


def row(i, country="USA", edu="B1", fc=datetime(2021, 1, 1), status="1st message", call=None,
        sub=None, stage=None, platform=None, last=None):
    return (float(i), country, edu, fc, last or fc, status, stage, call, None, None, platform, None, sub)


@pytest.fixture
def config():
    return copy.deepcopy(load_config())


# ── Parsing (Step 01 rules) ───────────────────────────────────────────

@pytest.mark.parametrize("value,expected", [
    (datetime(2021, 5, 1), "valid"), (None, "empty"), ("27.12.2021", "text_date"),
    ("0000-00-00", "placeholder"), ("No", "explicit_no"), ("#VALUE!", "excel_error"), ("2021-13-12", "invalid"),
])
def test_parse_date_statuses(value, expected):
    assert parse_date(value)[1] == expected


def test_drag_fill_future_text_dates_are_implausible():
    # Latest genuine (Excel-typed) date in the file is 2021-06-01.
    rows = [row(1, last="06.01.2042"), row(2, last="06.01.2021"), row(3, call=datetime(2021, 6, 1))]
    ev = event_dates(HEADERS, rows)
    assert ev[0]["Last Contact"] == (None, "implausible")
    assert ev[1]["Last Contact"][1] == "text_date"


@pytest.mark.parametrize("raw,expected", [
    ("USA", "USA"), ("usa", "USA"), ("uSA", "USA"), (" Australia ", "Australia"), ("England", "UK"),
    ("California", "USA"), ("Dubai", "United Arab Emirates"), ("CA", "Unknown"), ("Russia&Ukraine", "Unknown"),
    ("Full time", "Unknown"), ("-", "Unknown"), (None, "Unknown"), ("", "Unknown"),
])
def test_normalize_country(raw, expected):
    assert normalize_country(raw) == expected


# ── Clean table ───────────────────────────────────────────────────────

def test_placeholder_subscription_follows_config(config):
    rows = [row(1, sub="0000-00-00", stage="subscribed already"), row(2, sub=datetime(2021, 6, 1)), row(3)]
    clean = pp.build_clean(HEADERS, rows, config)
    assert clean.subscribed.tolist() == [True, True, False]
    assert clean.subscribed_date_unknown.tolist() == [True, False, False]
    config["decisions"]["placeholder_subscription_is_positive"]["value"] = False
    assert pp.build_clean(HEADERS, rows, config).subscribed.tolist() == [False, True, False]


def test_platform_error_cell_is_not_a_signup(config):
    clean = pp.build_clean(HEADERS, [row(1, platform="#VALUE!"), row(2, platform="No"),
                                     row(3, platform=datetime(2021, 2, 1))], config)
    assert clean.platform.tolist() == [False, False, True]


def test_inbound_flag(config):
    rows = [row(1), row(2, status=None), row(3, fc=None), row(4, status="2nd message")]
    clean = pp.build_clean(HEADERS, rows, config)
    assert clean.is_inbound.tolist() == [False, True, True, False]
    assert clean.outreach_depth.tolist() == [1, 0, 1, 2]


# ── Splits ────────────────────────────────────────────────────────────

def test_chronological_split_never_straddles_a_day():
    dates = pd.Series(pd.to_datetime(["2021-01-01"] * 5 + ["2021-01-02"] * 5 + ["2021-01-03"] * 5 + ["2021-01-04"] * 5))
    split, bounds = pp.chronological_split(dates, (0.6, 0.2, 0.2))
    per_day = pd.DataFrame({"d": dates, "s": split}).groupby("d").s.nunique()
    assert (per_day == 1).all()
    assert list(split.unique()) == ["train", "validation", "test"]            # no empty split
    assert bounds == {"train_end": "2021-01-02", "validation_end": "2021-01-03"}  # closest to 60% / 80%
    assert (dates[split == "train"].max() < dates[split == "validation"].min()
            <= dates[split == "validation"].max() < dates[split == "test"].min())


def test_chronological_split_rejects_missing_dates():
    with pytest.raises(ValueError):
        pp.chronological_split(pd.Series(pd.to_datetime(["2021-01-01", None])))


def test_stratified_split_preserves_positives_and_is_deterministic():
    y = pd.Series([True] * 50 + [False] * 950)
    a, b = pp.stratified_split(y, 7), pp.stratified_split(y, 7)
    assert a.equals(b)
    assert y[a == "train"].sum() == 30 and y[a == "validation"].sum() == 10 and y[a == "test"].sum() == 10
    assert not pp.stratified_split(y, 8).equals(a)


# ── Train-only fitting ────────────────────────────────────────────────

def test_categories_fitted_on_train_only():
    df = pd.DataFrame({"country": ["USA"] * 40 + ["Kenya"] * 5 + ["Unknown"] * 2 + ["Kenya"] * 50,
                       "split": ["train"] * 47 + ["test"] * 50})
    fitted = pp.fit_categories(df[df.split == "train"], ["country"], min_count=30)
    assert fitted["country"]["kept"] == ["USA", "Unknown"]          # Kenya common only in test
    out = pp.apply_categories(df, fitted)
    assert set(out.loc[out.split == "test", "country"]) == {"Other"}


def test_one_hot_columns_are_stable_across_splits():
    fitted = {"country": {"kept": ["USA", "Unknown"], "min_count": 1, "train_rows": 1}}
    a = pp.one_hot(pd.DataFrame({"country": ["USA"]}), fitted)
    b = pp.one_hot(pd.DataFrame({"country": ["Other", "Unknown"]}), fitted)
    assert list(a.columns) == list(b.columns) == ["country=USA", "country=Unknown", "country=Other"]
    assert b.sum(axis=1).tolist() == [1, 1]


# ── Datasets & leakage ────────────────────────────────────────────────

def synthetic_rows(n=600, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        fc = datetime(2020, 6, 1) + pd.Timedelta(days=int(rng.integers(0, 600)))
        call = fc + pd.Timedelta(days=int(rng.integers(1, 300))) if rng.random() < 0.1 else None
        status = None if rng.random() < 0.05 else "1st message"
        out.append(row(i, country=rng.choice(["USA", "Canada", "Kenya"]), fc=fc, status=status, call=call,
                       last=fc + pd.Timedelta(days=700)))
    return out


def test_first_call_label_window_and_censoring(config):
    config["decisions"]["first_call_window_days"]["value"] = 180
    clean = pp.build_clean(HEADERS, synthetic_rows(), config)
    ds = pp.make_outreach_first_call(clean, config)
    end = pp.observation_end(clean)
    assert (ds.frame.first_contact <= end - pd.Timedelta(days=180)).all()     # censored rows removed
    assert not ds.frame.is_inbound.any()
    lagged = ds.frame[ds.frame.first_call_lag_days > 180]
    assert not lagged.label.any()                                             # calls after the window are negative
    assert ds.frame.label.sum() == (ds.frame.first_call & (ds.frame.first_call_lag_days <= 180)).sum()


@pytest.mark.parametrize("make", [pp.make_outreach_first_call, pp.make_all_subscribed])
def test_no_leakage_in_datasets(make, config):
    clean = pp.build_clean(HEADERS, synthetic_rows(), config)
    ds = make(clean, config)
    assert pp.check_leakage(ds) == []
    for col in ds.features:
        assert col not in pp.EXCLUDED
    assert set(ds.spec.targeting) == {"country", "education"}                 # pre-contact only


def test_check_leakage_detects_overlapping_chronological_splits(config):
    clean = pp.build_clean(HEADERS, synthetic_rows(), config)
    ds = pp.make_outreach_first_call(clean, config)
    ds.frame.loc[ds.frame.index[0], "split"] = "test"                          # earliest row moved to test
    assert any("overlap" in p for p in pp.check_leakage(ds))


# ── Real data (skipped when the confidential snapshot is absent) ──────

RAW = ROOT / "data/raw/SalesCRM.xlsx"


@pytest.mark.skipif(not RAW.exists(), reason="confidential raw snapshot not present")
def test_pipeline_on_real_snapshot_matches_audit():
    result = pp.run(write=False)
    clean, m = result["clean"], result["manifest"]
    assert len(clean) == 11032
    assert clean.subscribed.sum() == 48 and clean.subscribed_date_unknown.sum() == 1
    assert clean.first_call.sum() == 441
    assert clean.platform.sum() == 295
    ofc = m["datasets"]["outreach_first_call"]
    assert sum(s["rows"] for s in ofc["splits"].values()) == ofc["rows"]
    assert ofc["meta"]["train_end"] < ofc["meta"]["validation_end"]
