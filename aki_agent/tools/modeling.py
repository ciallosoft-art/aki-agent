"""Server-side model training — the only source of models the SHAP tools will load.

Loading a user-supplied joblib/pickle executes arbitrary code, so the agent never
does it. Instead ``train_model`` fits a scikit-learn Pipeline on a workspace table,
saves it under ``models/`` and records its SHA-256 in ``models/registry.json``;
``load_trusted_model`` refuses anything that is not in that registry or whose hash
no longer matches.

Hyper-parameters are fixed (no tuning), so the reported cross-validated metrics are
an honest out-of-fold estimate for that fixed configuration — internal validation
only, not external validation.
"""
from __future__ import annotations

import hashlib
import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (GradientBoostingClassifier, GradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             brier_score_loss, f1_score, mean_absolute_error, mean_squared_error,
                             r2_score, roc_auc_score)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .common.data import read_table
from .workspace import Workspace, WorkspaceError, sanitize_name

MODEL_KINDS = ("gbdt", "rf", "linear")
TASK_TYPES = ("classification", "regression")
REGISTRY_FILE = "registry.json"
MAX_ROWS = 100_000


def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _estimator(kind: str, task: str, seed: int):
    if task == "classification":
        return {
            "gbdt": GradientBoostingClassifier(n_estimators=100, max_depth=2, learning_rate=0.1,
                                               min_samples_leaf=5, random_state=seed),
            "rf": RandomForestClassifier(n_estimators=400, min_samples_leaf=5, max_features="sqrt",
                                         class_weight="balanced", random_state=seed, n_jobs=1),
            "linear": LogisticRegression(C=1.0, max_iter=5000),
        }[kind]
    return {
        "gbdt": GradientBoostingRegressor(n_estimators=100, max_depth=2, learning_rate=0.1,
                                          min_samples_leaf=5, random_state=seed),
        "rf": RandomForestRegressor(n_estimators=400, min_samples_leaf=5, random_state=seed, n_jobs=1),
        "linear": Ridge(alpha=1.0),
    }[kind]


def build_pipeline(features: list[str], kind: str, task: str, seed: int) -> Pipeline:
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if kind == "linear":
        num_steps.append(("scaler", StandardScaler()))
    pre = ColumnTransformer([("num", Pipeline(num_steps), features)], remainder="drop",
                            verbose_feature_names_out=False)
    return Pipeline([("preprocess", pre), ("model", _estimator(kind, task, seed))])


def _classification_metrics(y, proba, classes) -> dict:
    pred = classes[np.argmax(proba, axis=1)]
    m = {"accuracy": accuracy_score(y, pred), "balanced_accuracy": balanced_accuracy_score(y, pred),
         "f1_macro": f1_score(y, pred, average="macro")}
    if len(classes) == 2:
        pos = classes[1]
        p1 = proba[:, 1]
        yb = (np.asarray(y) == pos).astype(int)
        predb = (p1 >= 0.5).astype(int)
        tp = int(((predb == 1) & (yb == 1)).sum()); tn = int(((predb == 0) & (yb == 0)).sum())
        fp = int(((predb == 1) & (yb == 0)).sum()); fn = int(((predb == 0) & (yb == 1)).sum())
        m.update({"positive_class": pos.item() if hasattr(pos, "item") else pos,
                  "auroc": roc_auc_score(yb, p1), "average_precision": average_precision_score(yb, p1),
                  "brier": brier_score_loss(yb, p1), "f1": f1_score(yb, predb, zero_division=0),
                  "sensitivity": tp / (tp + fn) if tp + fn else 0.0,
                  "specificity": tn / (tn + fp) if tn + fp else 0.0,
                  "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp}, "threshold": 0.5})
    else:
        m["auroc_ovr_macro"] = roc_auc_score(y, proba, multi_class="ovr", average="macro", labels=classes)
    return {k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in m.items()}


def train_model(ws: Workspace, data_path: str, target: str, features: list[str] | None = None,
                model: str = "gbdt", task_type: str = "classification", cv_folds: int = 5,
                seed: int = 42, name: str = "") -> dict:
    if model not in MODEL_KINDS:
        raise ValueError(f"model must be one of {MODEL_KINDS}")
    if task_type not in TASK_TYPES:
        raise ValueError(f"task_type must be one of {TASK_TYPES}")
    if not 2 <= int(cv_folds) <= 10:
        raise ValueError("cv_folds must be between 2 and 10")
    src = ws.resolve(data_path)
    df = read_table(str(src))
    if len(df) > MAX_ROWS:
        raise ValueError(f"table has {len(df)} rows (> {MAX_ROWS}); sample it first")
    if target not in df.columns:
        raise ValueError(f"target {target!r} not in columns: {list(df.columns)}")
    df = df[df[target].notna()]
    requested = [c for c in (features or df.columns) if c != target]
    missing = [c for c in requested if c not in df.columns]
    if missing:
        raise ValueError(f"unknown feature columns: {missing}")
    numeric = [c for c in requested if pd.api.types.is_numeric_dtype(df[c])]
    skipped = [c for c in requested if c not in numeric]
    if not numeric:
        raise ValueError("no numeric feature columns to train on (encode categoricals first)")
    X, y = df[numeric], df[target]

    if task_type == "classification":
        counts = y.value_counts()
        if len(counts) < 2:
            raise ValueError("classification target needs at least 2 classes")
        if counts.min() < cv_folds:
            raise ValueError(f"smallest class has {counts.min()} rows (< cv_folds={cv_folds})")
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    else:
        cv = KFold(n_splits=cv_folds, shuffle=True, random_state=seed)

    pipe = build_pipeline(numeric, model, task_type, seed)
    t0 = time.time()
    if task_type == "classification":
        oof = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba")
        classes = np.array(sorted(y.unique()))
        metrics = _classification_metrics(y.to_numpy(), oof, classes)
        oof_df = pd.DataFrame(oof, columns=[f"prob_{c}" for c in classes], index=df.index)
    else:
        oof = cross_val_predict(pipe, X, y, cv=cv)
        rmse = float(np.sqrt(mean_squared_error(y, oof)))
        metrics = {"r2": round(float(r2_score(y, oof)), 4), "mae": round(float(mean_absolute_error(y, oof)), 4),
                   "rmse": round(rmse, 4)}
        oof_df = pd.DataFrame({"pred": oof}, index=df.index)
    pipe.fit(X, y)

    stem = sanitize_name(name or f"{model}_{target}", "model")
    mdir = ws.models_dir()
    model_file = mdir / f"{stem}.joblib"
    joblib.dump(pipe, model_file)
    oof_df.insert(0, target, y.to_numpy())
    oof_path = ws.output_dir("train_model") / f"{stem}_oof.csv"
    oof_df.to_csv(oof_path, index_label="row")

    meta = {
        "name": stem, "model": model, "task_type": task_type, "target": target,
        "features": numeric, "skipped_non_numeric": skipped, "n_rows": int(len(df)),
        "data_path": ws.rel(src), "cv_folds": cv_folds, "seed": seed,
        "cv_metrics_out_of_fold": metrics,
        "note": "Fixed hyper-parameters; metrics are out-of-fold (internal validation only).",
        "model_file": ws.rel(model_file), "oof_predictions": ws.rel(oof_path),
        "sha256": _sha256(model_file), "fit_seconds": round(time.time() - t0, 2),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    (mdir / f"{stem}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    reg_path = mdir / REGISTRY_FILE
    reg = json.loads(reg_path.read_text(encoding="utf-8")) if reg_path.exists() else {}
    reg[stem] = {"file": f"{stem}.joblib", "sha256": meta["sha256"], "meta": f"{stem}.json"}
    reg_path.write_text(json.dumps(reg, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def load_trusted_model(ws: Workspace, name: str):
    """Load a model trained by train_model in this workspace (hash-checked). Returns (pipeline, meta)."""
    stem = sanitize_name(name, "")
    if not stem or stem != str(name).strip():
        raise WorkspaceError(f"invalid model name {name!r}; use the 'name' returned by train_model")
    mdir = ws.models_dir()
    reg_path = mdir / REGISTRY_FILE
    reg = json.loads(reg_path.read_text(encoding="utf-8")) if reg_path.exists() else {}
    if stem not in reg:
        raise WorkspaceError(f"model {stem!r} was not trained in this workspace; available: {sorted(reg)}. "
                             "Only models created by train_model can be loaded (uploaded model files are never "
                             "loaded because unpickling executes code).")
    entry = reg[stem]
    model_file = mdir / entry["file"]
    if not model_file.is_file() or _sha256(model_file) != entry["sha256"]:
        raise WorkspaceError(f"model file for {stem!r} is missing or was modified; retrain it")
    meta = json.loads((mdir / entry["meta"]).read_text(encoding="utf-8"))
    return joblib.load(model_file), meta
