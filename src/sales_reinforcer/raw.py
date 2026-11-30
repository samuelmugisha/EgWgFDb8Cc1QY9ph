"""Reading the raw CRM export exactly as delivered, plus the shared parsing rules.

Used by the Step 01 audit, the Step 02 EDA notebook and the Step 03 pipeline, so
every step interprets dates, placeholders and countries identically.
"""

from __future__ import annotations

import json
import re
import warnings
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import openpyxl

from . import ROOT

SHEET = "CRM"
CONFIG_PATH = ROOT / "configs" / "preprocessing.json"

EVENT_COLUMNS = [
    "First Call", "Signed up for a demo", "Filled in customer survey",
    "Did sign up to the platform", "Account Manager assigned", "Subscribed",
]
DATE_COLUMNS = ["First Contact", "Last Contact", *EVENT_COLUMNS]

PLACEHOLDER_DATES = {"0000-00-00"}
EXCEL_ERRORS = {"#VALUE!", "#REF!", "#N/A", "#DIV/0!", "#NAME?", "#NUM!", "#NULL!"}
NEGATIVE_TOKENS = {"no", "false", "n", "none"}


@lru_cache(maxsize=None)
def load_config(path: str | None = None) -> dict:
    return json.loads(Path(path or CONFIG_PATH).read_text())


def decision(name: str, config: dict | None = None):
    """Value of a documented preprocessing decision from configs/preprocessing.json."""
    return (config or load_config())["decisions"][name]["value"]


# ── Loading ──────────────────────────────────────────────────────────

def load_raw(path: Path):
    """Return (headers, rows, sheet_meta). Values are exactly what Excel stores:
    datetimes, numbers, strings, and error cells as their '#...' text.
    Blank rows are dropped; short rows are padded to the header width."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        ws = wb[SHEET]
        all_rows = list(ws.iter_rows(values_only=True))
    headers = [str(h).strip() if h is not None else "" for h in all_rows[0]]
    width = len(headers)
    short_rows = sum(1 for r in all_rows[1:] if len(r) < width)
    padded = [tuple(r) + (None,) * (width - len(r)) for r in all_rows[1:]]
    blank = sum(1 for r in padded if all(v is None for v in r))
    rows = [r for r in padded if any(v is not None for v in r)]
    meta = {
        "sheets": wb.sheetnames,
        "sheet": SHEET,
        "physicalRows": len(all_rows) - 1,
        "blankRows": blank,
        "shortRows": short_rows,
        "loaderWarnings": sorted({str(w.message) for w in caught}),
    }
    return headers, rows, meta


# ── Value classification ─────────────────────────────────────────────

def kind_of(v) -> str:
    if v is None:
        return "empty"
    if isinstance(v, datetime):
        return "datetime"
    if isinstance(v, bool):
        return "bool"
    if isinstance(v, (int, float)):
        return "number"
    return "excel_error" if str(v) in EXCEL_ERRORS else "text"


def parse_date(v):
    """Return (datetime | None, status) where status ∈
    {valid, empty, text_date, placeholder, explicit_no, excel_error, invalid}."""
    if v is None:
        return None, "empty"
    if isinstance(v, datetime):
        return v, "valid"
    s = str(v).strip()
    if s in EXCEL_ERRORS:
        return None, "excel_error"
    if s in PLACEHOLDER_DATES:
        return None, "placeholder"
    if s.lower() in NEGATIVE_TOKENS:
        return None, "explicit_no"
    for fmt in ("%d.%m.%Y", "%Y-%m-%d", "%d/%m/%Y"):
        try:
            return datetime.strptime(s, fmt), "text_date"
        except ValueError:
            pass
    return None, "invalid"


def event_dates(headers, rows):
    """Per row: dict column → (date | None, status).

    Text dates later than the latest genuine (Excel-typed) date anywhere in the
    file are reclassified as 'implausible': the export contains drag-fill runs
    such as 06.01.2021, 06.01.2022 … 06.01.2042 in Last Contact."""
    idx = {c: headers.index(c) for c in DATE_COLUMNS}
    ev = [{c: parse_date(r[idx[c]]) for c in DATE_COLUMNS} for r in rows]
    ceiling = max(d for e in ev for d, s in e.values() if s == "valid")
    for e in ev:
        for c, (d, s) in e.items():
            if s == "text_date" and d > ceiling:
                e[c] = (None, "implausible")
    return ev


# ── Country normalisation (rules live in configs/preprocessing.json) ──

def country_rules(config: dict | None = None):
    c = (config or load_config())["country"]
    return {
        "aliases": c["aliases"],
        "invalid": set(c["invalid"]),
        "ambiguous": c["ambiguous"],
        "multi": re.compile(c["multi_pattern"], re.I),
    }


def normalize_country(value, config: dict | None = None) -> str:
    """Trim, fix case, merge aliases; invalid/ambiguous/multi-country → 'Unknown'."""
    if value is None:
        return "Unknown"
    rules = country_rules(config)
    s = str(value).strip()
    key = s.lower()
    if not s or key in rules["invalid"] or key in rules["ambiguous"] or rules["multi"].search(s):
        return "Unknown"
    return rules["aliases"].get(key, s)
