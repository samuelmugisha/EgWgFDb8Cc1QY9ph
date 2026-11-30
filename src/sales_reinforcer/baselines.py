"""Sales Reinforcer — Step 04: supervised baselines.

Protocol (methodology §04/§09):
  • fit on TRAIN; choose hyper-parameters and the decision threshold on VALIDATION;
  • score TEST once, with bootstrap 95% CIs;
  • class weights for the ~1:23 imbalance; PR-AUC is the headline metric.
Feature sets:
  • "targeting"            — country, education (known before contact; the honest benchmark)
  • "targeting+activity"   — adds outreach_depth (NOT available at decision time; diagnostic only)
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.tree import DecisionTreeClassifier

from .preprocess import one_hot

CATEGORICAL = ("country", "education")
FEATURE_SETS = {
    "targeting": ("country", "education"),
    "targeting+activity": ("country", "education", "outreach_depth"),
}
BUDGETS = (0.05, 0.10, 0.20)   # share of prospects contacted, for precision@K / lift


# ── Metrics ──────────────────────────────────────────────────────────

def top_k_stats(y: np.ndarray, p: np.ndarray, share: float) -> tuple[float, float, float]:
    """Precision, recall and lift when contacting the top `share` of prospects by score.

    Scores tied at the cut-off are filled at random, so hits are the *expected* value:
    everything strictly above the cut-off score, plus the tied group's mean outcome
    for the remaining slots. (Breaking ties by row order would let file order — here,
    contact date — masquerade as model skill; a constant model must give lift 1.)"""
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    k = max(1, int(round(share * len(y))))
    cut = np.sort(p)[::-1][k - 1]
    above = p > cut
    tied = p == cut
    hits = y[above].sum() + (k - above.sum()) * y[tied].mean()
    precision = hits / k
    recall = hits / max(y.sum(), 1)
    return precision, recall, precision / y.mean() if y.mean() > 0 else np.nan


def choose_threshold(y_val: np.ndarray, p_val: np.ndarray) -> float:
    """Threshold maximising F1 on validation (never on test)."""
    cands = np.unique(p_val)
    best_t, best_f1 = 0.5, -1.0
    for t in cands:
        f1 = f1_score(y_val, p_val >= t, zero_division=0)
        if f1 > best_f1:
            best_t, best_f1 = float(t), f1
    return best_t


def evaluate(y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    y = np.asarray(y).astype(int)
    out = {
        "pr_auc": average_precision_score(y, p),
        "roc_auc": roc_auc_score(y, p) if 0 < y.sum() < len(y) else np.nan,
        "precision": precision_score(y, p >= threshold, zero_division=0),
        "recall": recall_score(y, p >= threshold, zero_division=0),
        "f1": f1_score(y, p >= threshold, zero_division=0),
        "flagged_share": float((p >= threshold).mean()),
        "base_rate": float(y.mean()),
    }
    for s in BUDGETS:
        prec, rec, lift = top_k_stats(y, p, s)
        out[f"precision@{int(s*100)}%"] = prec
        out[f"recall@{int(s*100)}%"] = rec
        out[f"lift@{int(s*100)}%"] = lift
    return out


def bootstrap_ci(y: np.ndarray, p: np.ndarray, metric, n: int = 1000, seed: int = 0) -> tuple[float, float]:
    """Stratified bootstrap (resample positives and negatives separately) 95% CI."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y).astype(int)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    vals = []
    for _ in range(n):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        vals.append(metric(y[idx], p[idx]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


# ── Models ───────────────────────────────────────────────────────────

class PriorModel:
    """Constant score = training base rate. PR-AUC equals the base rate, ROC-AUC 0.5."""
    def fit(self, X, y):
        self.p_ = float(np.mean(y)); return self
    def predict_proba(self, X):
        n = len(X); return np.column_stack([np.full(n, 1 - self.p_), np.full(n, self.p_)])


class SegmentRateModel:
    """Smoothed training rate of each feature-value cell, backing off to the base rate.
    The simplest 'segment targeting' rule — the RL agent must beat this too."""
    def __init__(self, columns, prior_strength: float = 50.0):
        self.columns, self.m = list(columns), prior_strength
    def fit(self, X: pd.DataFrame, y):
        d = X[self.columns].astype(str).agg("|".join, axis=1)
        self.p0_ = float(np.mean(y))
        g = pd.DataFrame({"cell": d.values, "y": np.asarray(y)}).groupby("cell").y.agg(["sum", "size"])
        self.rate_ = ((g["sum"] + self.m * self.p0_) / (g["size"] + self.m)).to_dict()
        return self
    def predict_proba(self, X: pd.DataFrame):
        d = X[self.columns].astype(str).agg("|".join, axis=1)
        p = d.map(self.rate_).fillna(self.p0_).to_numpy(float)
        return np.column_stack([1 - p, p])


def _catboost(params, seed):
    from catboost import CatBoostClassifier
    return CatBoostClassifier(iterations=300, learning_rate=0.05, auto_class_weights="Balanced", verbose=0,
                              random_seed=seed, thread_count=1, allow_writing_files=False, **params)


@dataclass
class ModelSpec:
    name: str
    inputs: str                       # "onehot" | "native"
    make: callable
    grid: list = field(default_factory=lambda: [{}])


def model_specs(seed: int) -> list[ModelSpec]:
    return [
        ModelSpec("prior", "native", lambda p: PriorModel()),
        ModelSpec("segment_rate", "native", lambda p: SegmentRateModel(p["columns"], p.get("m", 50)),
                  grid=[{"m": m} for m in (10, 50, 200)]),
        ModelSpec("logistic_regression", "onehot",
                  lambda p: LogisticRegression(C=p["C"], class_weight="balanced", max_iter=5000),
                  grid=[{"C": c} for c in (0.01, 0.1, 1.0)]),
        ModelSpec("decision_tree", "onehot",
                  lambda p: DecisionTreeClassifier(max_depth=p["max_depth"], min_samples_leaf=50,
                                                   class_weight="balanced", random_state=seed),
                  grid=[{"max_depth": d} for d in (2, 3, 4, 6)]),
        ModelSpec("random_forest", "onehot",
                  lambda p: RandomForestClassifier(n_estimators=300, min_samples_leaf=p["min_samples_leaf"],
                                                   max_features="sqrt", class_weight="balanced_subsample",
                                                   random_state=seed, n_jobs=-1),
                  grid=[{"min_samples_leaf": m} for m in (10, 30, 100)]),
        ModelSpec("catboost", "native", lambda p: _catboost({"depth": p["depth"]}, seed),
                  grid=[{"depth": d} for d in (2, 4, 6)]),
    ]


# ── Inputs ───────────────────────────────────────────────────────────

def make_inputs(df: pd.DataFrame, fitted: dict, features) -> dict:
    cats = [c for c in features if c in CATEGORICAL]
    nums = [c for c in features if c not in CATEGORICAL]
    return {
        "onehot": one_hot(df, {c: fitted[c] for c in cats}, numeric=nums),
        "native": df[list(features)].copy(),
    }


def _fit_predict(spec: ModelSpec, params: dict, X_tr, y_tr, X_eval, features):
    params = {**params, "columns": list(features)}
    model = spec.make(params)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if spec.name == "catboost":
            cat_idx = [i for i, c in enumerate(X_tr.columns) if c in CATEGORICAL]
            model.fit(X_tr, y_tr, cat_features=cat_idx)
        else:
            model.fit(X_tr, y_tr)
    return model, {k: model.predict_proba(v)[:, 1] for k, v in X_eval.items()}


# ── Main protocol ────────────────────────────────────────────────────

@dataclass
class BaselineRun:
    feature_set: str
    results: pd.DataFrame              # one row per model, validation + test metrics
    predictions: dict                  # model → {"validation": p, "test": p}
    models: dict                       # model → fitted estimator (trained on train)
    selection: pd.DataFrame            # every grid point's validation PR-AUC


def run_baselines(df: pd.DataFrame, fitted: dict, feature_set: str = "targeting", seed: int = 42,
                  n_boot: int = 1000) -> BaselineRun:
    features = FEATURE_SETS[feature_set]
    inputs = make_inputs(df, fitted, features)
    y = df["label"].astype(int).to_numpy()
    masks = {s: (df["split"] == s).to_numpy() for s in ("train", "validation", "test")}

    rows, preds, models, sel = [], {}, {}, []
    for spec in model_specs(seed):
        X = inputs[spec.inputs]
        X_tr, y_tr = X[masks["train"]], y[masks["train"]]
        # 1) hyper-parameters chosen on validation PR-AUC only
        best = None
        for params in spec.grid:
            t0 = time.perf_counter()
            _, p = _fit_predict(spec, params, X_tr, y_tr, {"validation": X[masks["validation"]]}, features)
            score = average_precision_score(y[masks["validation"]], p["validation"])
            sel.append({"model": spec.name, "params": params, "validation_pr_auc": score,
                        "fit_seconds": time.perf_counter() - t0})
            if best is None or score > best[0] + 1e-12:
                best = (score, params)
        # 2) refit with chosen params, predict validation + test
        model, p = _fit_predict(spec, best[1], X_tr, y_tr,
                                {"validation": X[masks["validation"]], "test": X[masks["test"]]}, features)
        thr = choose_threshold(y[masks["validation"]], p["validation"])
        val_m = evaluate(y[masks["validation"]], p["validation"], thr)
        test_m = evaluate(y[masks["test"]], p["test"], thr)
        yt, pt = y[masks["test"]], p["test"]
        pr_lo, pr_hi = bootstrap_ci(yt, pt, average_precision_score, n_boot, seed)
        roc_lo, roc_hi = bootstrap_ci(yt, pt, roc_auc_score, n_boot, seed)
        rows.append({
            "feature_set": feature_set, "model": spec.name, "params": best[1], "threshold": thr,
            **{f"val_{k}": v for k, v in val_m.items()},
            **{f"test_{k}": v for k, v in test_m.items()},
            "test_pr_auc_ci": (pr_lo, pr_hi), "test_roc_auc_ci": (roc_lo, roc_hi),
        })
        preds[spec.name], models[spec.name] = p, model
    return BaselineRun(feature_set, pd.DataFrame(rows), preds, models, pd.DataFrame(sel))


def random_split_check(df: pd.DataFrame, fitted: dict, feature_set: str = "targeting", seed: int = 42,
                       n_splits: int = 5, n_repeats: int = 3) -> dict:
    """Logistic regression under repeated stratified CV over ALL labelled rows, ignoring time.
    Comparing this with the chronological result measures how much drift costs."""
    X = make_inputs(df, fitted, FEATURE_SETS[feature_set])["onehot"].to_numpy()
    y = df["label"].astype(int).to_numpy()
    rocs, prs = [], []
    for tr, te in RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed).split(X, y):
        m = LogisticRegression(C=0.1, class_weight="balanced", max_iter=5000).fit(X[tr], y[tr])
        p = m.predict_proba(X[te])[:, 1]
        rocs.append(roc_auc_score(y[te], p)); prs.append(average_precision_score(y[te], p))
    return {"roc_auc_mean": float(np.mean(rocs)), "roc_auc_sd": float(np.std(rocs)),
            "pr_auc_mean": float(np.mean(prs)), "pr_auc_sd": float(np.std(prs)), "base_rate": float(y.mean()),
            "folds": n_splits * n_repeats}


def subscription_cv(df: pd.DataFrame, columns, seed: int = 42, n_splits: int = 5, n_repeats: int = 10) -> dict:
    """Is subscription predictable at all? Repeated stratified CV on all prospects (48 positives),
    with train-fold-only category pooling (min 30 rows)."""
    from .preprocess import fit_categories, apply_categories
    y = df["label"].astype(int).to_numpy()
    rocs, prs = [], []
    cats = [c for c in columns if c in CATEGORICAL]
    nums = [c for c in columns if c not in CATEGORICAL]
    for tr, te in RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed).split(df, y):
        fit = fit_categories(df.iloc[tr], cats, 30)
        d = apply_categories(df, fit)
        X = one_hot(d, fit, numeric=nums).to_numpy()
        m = LogisticRegression(C=0.1, class_weight="balanced", max_iter=5000).fit(X[tr], y[tr])
        p = m.predict_proba(X[te])[:, 1]
        rocs.append(roc_auc_score(y[te], p)); prs.append(average_precision_score(y[te], p))
    return {"columns": list(columns), "roc_auc_mean": float(np.mean(rocs)), "roc_auc_sd": float(np.std(rocs)),
            "pr_auc_mean": float(np.mean(prs)), "pr_auc_sd": float(np.std(prs)), "base_rate": float(y.mean()),
            "folds": n_splits * n_repeats}


# ── Interpretation ───────────────────────────────────────────────────

INPUT_KIND = {s.name: s.inputs for s in model_specs(0)}


def predict(model_name: str, model, df: pd.DataFrame, fitted: dict, features) -> np.ndarray:
    X = make_inputs(df, fitted, features)[INPUT_KIND[model_name]]
    return model.predict_proba(X)[:, 1]


def permutation_importance_grouped(run: BaselineRun, df: pd.DataFrame, fitted: dict, split: str = "validation",
                                   repeats: int = 20, seed: int = 0) -> pd.DataFrame:
    """Drop in PR-AUC when one ORIGINAL feature is shuffled (all its one-hot columns move together).
    Computed on validation so the frozen test split stays untouched. Association, not causation."""
    rng = np.random.default_rng(seed)
    features = FEATURE_SETS[run.feature_set]
    part = df[df["split"] == split].reset_index(drop=True)
    y = part["label"].astype(int).to_numpy()
    rows = []
    for name, model in run.models.items():
        if name == "prior":
            continue
        base = average_precision_score(y, predict(name, model, part, fitted, features))
        for f in features:
            drops = []
            for _ in range(repeats):
                shuffled = part.copy()
                shuffled[f] = rng.permutation(shuffled[f].to_numpy())
                drops.append(base - average_precision_score(y, predict(name, model, shuffled, fitted, features)))
            rows.append({"model": name, "feature": f, "pr_auc_drop": float(np.mean(drops)),
                         "sd": float(np.std(drops)), "baseline_pr_auc": base})
    return pd.DataFrame(rows)
