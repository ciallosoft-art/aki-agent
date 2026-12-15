"""Tool catalogue exposed to the LLM (single source of truth for the MCP server).

21 tools:
* files      : list_files, read_text
* EDA (作业2) : profile_types, preview_table, viz_balance_ratio, viz_feature_importance,
               viz_feature_importance_subtasks, viz_correlation, viz_distribution_grid,
               viz_grouped_box, viz_regression_scatter, viz_normality_tests,
               viz_group_difference_tests, missingness_matrix, littles_mcar
* modelling  : train_model
* SHAP (作业2): viz_shap_bar, viz_shap_beeswarm, viz_shap_heatmap, viz_shap_waterfall,
               viz_shap_dependence

Every tool:
* resolves paths through the workspace sandbox (relative paths only);
* writes outputs to outputs/<tool>/ (the caller only picks a file-name stem);
* runs under one process-wide lock (matplotlib's pyplot is global state and pi may
  call tools in parallel) and inside a per-call ``plt.rc_context`` style;
* returns JSON-serialisable dicts with workspace-relative paths.
"""
from __future__ import annotations

import math
import os
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from . import eda_plotting, modeling, shap_plotting
from .common.data import load_target_series, read_table, require_numeric_columns, resolve_y
from .common.plot import _CJK_FONTS, apply_publication_style, plt
from .eda_core import DataProfiler
from .workspace import Workspace, sanitize_name

_LOCK = threading.RLock()
_WS: Workspace | None = None
_PROFILER = DataProfiler()
SHAP_RC = {"font.family": "sans-serif",
           "font.sans-serif": ["Arial", "DejaVu Sans", *_CJK_FONTS, "sans-serif"],
           "axes.unicode_minus": True}
TEXT_EXTS = (".txt", ".md", ".json", ".csv", ".tsv", ".log")


def set_workspace(root: str | os.PathLike) -> Workspace:
    global _WS
    _WS = Workspace(root)
    return _WS


def ws() -> Workspace:
    if _WS is None:
        set_workspace(os.environ.get("AKI_WORKSPACE") or os.getcwd())
    return _WS


@dataclass
class ToolSpec:
    name: str
    fn: Callable
    description: str
    read_only: bool


TOOLS: list[ToolSpec] = []


def tool(name: str, description: str, read_only: bool = False):
    def deco(fn):
        TOOLS.append(ToolSpec(name, fn, description.strip(), read_only))
        return fn
    return deco


# ----------------------------------------------------------------------------- helpers

@contextmanager
def _eda_style():
    with _LOCK, plt.rc_context():
        apply_publication_style()
        yield
        plt.close("all")


@contextmanager
def _shap_style():
    with _LOCK, plt.rc_context(SHAP_RC):
        yield
        plt.close("all")


def _clean(obj):
    """Make results JSON-safe (numpy scalars, NaN) and workspace-relative."""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    return ws().relativize(obj) if isinstance(obj, str) else obj


def _formats(value: str, default=("png",)) -> tuple:
    fm = tuple(p.strip().lower() for p in str(value or "").split(",") if p.strip()) or tuple(default)
    bad = [f for f in fm if f not in ("png", "pdf", "svg")]
    if bad:
        raise ValueError(f"unsupported formats {bad}; use png, pdf, svg")
    return fm if "png" in fm else ("png",) + fm


def _cols(value) -> list[str] | None:
    if value is None or value == "" or value == []:
        return None
    if isinstance(value, (list, tuple)):
        return [str(c).strip() for c in value if str(c).strip()]
    return [c.strip() for c in str(value).split(",") if c.strip()]


def _select(X: pd.DataFrame, features) -> pd.DataFrame:
    cols = _cols(features)
    if not cols:
        return X
    missing = [c for c in cols if c not in X.columns]
    if missing:
        raise ValueError(f"unknown columns {missing}; available: {list(X.columns)}")
    return X[cols]


def _load_x(X_path: str, features="") -> pd.DataFrame:
    X = _select(read_table(str(ws().resolve(X_path))), features)
    require_numeric_columns(X, ctx="feature matrix")
    return X


def _load_xy(X_path: str, y_path: str, separate_y, y_col: str, features=""):
    xp = str(ws().resolve(X_path))
    use_separate = bool(y_path) if separate_y is None else bool(separate_y)
    if use_separate:
        if not y_path:
            raise ValueError("y_path is required when separate_y=true")
        X = read_table(xp)
        y = load_target_series(str(ws().resolve(y_path)))
    else:
        if not y_col:
            raise ValueError("pass y_col (target column inside X_path) or y_path (separate target file)")
        X, y = resolve_y(xp, y_col)
    X = _select(X, features)
    require_numeric_columns(X, ctx="feature matrix")
    return X, y


def _out(tool_name: str) -> str:
    return str(ws().output_dir(tool_name))


def _stem(name: str, default: str) -> str:
    return sanitize_name(name, default)


# ============================================================================ files

@tool("list_files", "列出工作区中的文件（uploads/ 为用户上传的数据，outputs/ 为工具生成的图表，"
      "models/ 为 train_model 训练的模型）。参数 subdir 可选，如 'uploads'。开始分析前先调用它。", read_only=True)
def list_files(subdir: str = "") -> dict:
    return {"files": ws().list_files(subdir), "note": "Paths are relative to the workspace."}


@tool("read_text", "读取工作区中的小型文本文件（.txt .md .json .csv .tsv .log），最多 max_chars 个字符。"
      "表格请优先用 preview_table。", read_only=True)
def read_text(path: str, max_chars: int = 20000) -> dict:
    p = ws().resolve(path)
    if not p.name.lower().endswith(TEXT_EXTS):
        raise ValueError(f"read_text only reads {TEXT_EXTS}")
    max_chars = max(1, min(int(max_chars), 100_000))
    text = p.read_text(encoding="utf-8", errors="replace")
    return {"path": ws().rel(p), "chars": len(text), "truncated": len(text) > max_chars, "text": text[:max_chars]}


# ============================================================================ EDA (作业2)

@tool("profile_types", "逐列数据类型剖析：数值/字符串/混合/空列，字符串取值分布；plot=true 时输出类型一致性条形图。"
      "data_path 为工作区相对路径；columns 为可选列名（逗号分隔）。", read_only=False)
def profile_types(data_path: str, columns: str = "", max_string_values: int = 50, plot: bool = False,
                  formats: str = "png") -> dict:
    src = ws().resolve(data_path)
    out_dir = str(ws().output_dir("profile_types") / _stem(src.stem, "data"))
    with _eda_style():
        report = _PROFILER.profile_types(data_path=str(src), columns=_cols(columns), out_dir=out_dir,
                                         max_string_values=int(max_string_values))
        if plot:
            fig = eda_plotting.type_bar(str(src), out_dir, _formats(formats))
            if fig:
                report["figure"] = {"name": "type_bar", "paths": fig}
    return _clean(report)


@tool("preview_table", "快速查看表格：列名、行数、前 n_preview 行（不加载整表）。支持 csv/csv.gz/xlsx/xls。", read_only=True)
def preview_table(data_path: str, n_preview: int = 5) -> dict:
    src = ws().resolve(data_path)
    return _clean(_PROFILER.preview_table(data_path=str(src), n_preview=max(1, min(int(n_preview), 50))))


@tool("viz_balance_ratio", "目标变量分布 / 类别平衡图。target_path 为数据文件；若目标是该表中的一列，传 y_col；"
      "若目标在单独文件（第一列），传 separate_y=true。task_type: classification|regression。")
def viz_balance_ratio(target_path: str, task_type: str = "classification", separate_y: bool | None = None,
                      y_col: str = "", name: str = "balance_ratio", x_scale: str = "linear",
                      y_scale: str = "linear", cdf: bool = False, title: str = "", xlabel: str = "Value",
                      color: str = "#4472C4") -> dict:
    if x_scale not in ("linear", "log") or y_scale not in ("linear", "log"):
        raise ValueError("x_scale / y_scale must be 'linear' or 'log'")
    src = str(ws().resolve(target_path))
    use_separate = (not y_col) if separate_y is None else bool(separate_y)
    if use_separate:
        s = load_target_series(src)
    else:
        if not y_col:
            raise ValueError("y_col is required when separate_y=false")
        s = read_table(src)[y_col]
    with _eda_style():
        r = eda_plotting.plot_balance_ratio(s, task_type, _out("viz_balance_ratio"), _stem(name, "balance_ratio"),
                                            x_scale=x_scale, y_scale=y_scale, cdf=cdf, title=title,
                                            xlabel=xlabel, color=color)
    return _clean(r)


_XY_DOC = ("X_path 为特征表（工作区相对路径）；目标二选一：y_col=表中目标列名，或 y_path=单独的目标文件（第一列）。"
           "features 可选，逗号分隔的特征列（特征必须为数值型）。")


@tool("viz_feature_importance", "互信息（mutual information）特征重要性排序图，取前 top_n。" + _XY_DOC)
def viz_feature_importance(X_path: str, y_path: str = "", task_type: str = "classification",
                           separate_y: bool | None = None, y_col: str = "", features: str = "", top_n: int = 10,
                           random_state: int = 1412, name: str = "feature_importance", title: str = "",
                           formats: str = "png") -> dict:
    X, y = _load_xy(X_path, y_path, separate_y, y_col, features)
    with _eda_style():
        r = eda_plotting.plot_feature_importance(X, y, task_type, int(top_n), int(random_state),
                                                 _out("viz_feature_importance"), _stem(name, "feature_importance"),
                                                 title=title, formats=_formats(formats))
    return _clean(r)


@tool("viz_feature_importance_subtasks", "多个子任务目标列（subtask_glob 匹配列名，如 'target_*'）的互信息重要性汇总。"
      "feature_cols 为逗号分隔的特征列。")
def viz_feature_importance_subtasks(data_path: str, feature_cols: str, subtask_glob: str,
                                    task_type: str = "classification", top_n: int = 10,
                                    random_state: int = 1412, exclude_zero_target: bool = False,
                                    aggregate: str = "mean", name: str = "feature_importance_subtasks",
                                    title: str = "", formats: str = "png,pdf,svg") -> dict:
    data = read_table(str(ws().resolve(data_path)))
    with _eda_style():
        r = eda_plotting.plot_feature_importance_subtasks(
            data, _cols(feature_cols) or [], subtask_glob, task_type, int(top_n), int(random_state),
            bool(exclude_zero_target), aggregate, _out("viz_feature_importance_subtasks"),
            _stem(name, "feature_importance_subtasks"), title=title, formats=_formats(formats))
    return _clean(r)


@tool("viz_correlation", "数值特征相关性热图（下三角）。method: pearson|spearman|kendall。features 可选（逗号分隔）。")
def viz_correlation(X_path: str, features: str = "", name: str = "correlation", method: str = "pearson",
                    formats: str = "png") -> dict:
    X = _load_x(X_path, features)
    with _eda_style():
        r = eda_plotting.plot_correlation(X, _out("viz_correlation"), _stem(name, "correlation"), method,
                                          _formats(formats))
    return _clean(r)


@tool("viz_distribution_grid", "数值特征分布小多图。kind: hist|kde|box；max_features 限制特征数；features 可选。")
def viz_distribution_grid(X_path: str, features: str = "", name: str = "dist_grid", kind: str = "hist",
                          max_features: int = 20, formats: str = "png") -> dict:
    X = _load_x(X_path, features)
    with _eda_style():
        r = eda_plotting.plot_distribution_grid(X, _out("viz_distribution_grid"), _stem(name, "dist_grid"), kind,
                                                int(max_features), _formats(formats))
    return _clean(r)


@tool("viz_grouped_box", "按类别分组的特征箱线图/小提琴图（按互信息取 top_n 个特征）。kind: box|violin。" + _XY_DOC)
def viz_grouped_box(X_path: str, y_path: str = "", separate_y: bool | None = None, y_col: str = "",
                    features: str = "", top_n: int = 6, kind: str = "box", name: str = "grouped_box",
                    formats: str = "png") -> dict:
    X, y = _load_xy(X_path, y_path, separate_y, y_col, features)
    with _eda_style():
        r = eda_plotting.plot_grouped_box(X, y, _out("viz_grouped_box"), _stem(name, "grouped_box"), int(top_n),
                                          kind, _formats(formats))
    return _clean(r)


@tool("viz_regression_scatter", "回归任务：特征与连续目标的散点 + 拟合线（top_n 个特征）。" + _XY_DOC)
def viz_regression_scatter(X_path: str, y_path: str = "", separate_y: bool | None = None, y_col: str = "",
                           features: str = "", top_n: int = 6, name: str = "reg_scatter",
                           formats: str = "png") -> dict:
    X, y = _load_xy(X_path, y_path, separate_y, y_col, features)
    with _eda_style():
        r = eda_plotting.plot_regression_scatter(X, y, _out("viz_regression_scatter"), _stem(name, "reg_scatter"),
                                                 int(top_n), _formats(formats))
    return _clean(r)


@tool("viz_normality_tests", "数值特征正态性检验（Shapiro/D'Agostino）+ Q-Q 图，并输出统计表。features 可选。")
def viz_normality_tests(X_path: str, features: str = "", name: str = "normality", max_features: int = 20,
                        formats: str = "png") -> dict:
    X = _load_x(X_path, features)
    with _eda_style():
        r = eda_plotting.plot_normality_tests(X, _out("viz_normality_tests"), _stem(name, "normality"),
                                              int(max_features), _formats(formats))
    return _clean(r)


@tool("viz_group_difference_tests", "组间差异检验（t/ANOVA/Kruskal 等，method=auto 自动选择）并输出统计表与图。" + _XY_DOC)
def viz_group_difference_tests(X_path: str, y_path: str = "", separate_y: bool | None = None, y_col: str = "",
                               features: str = "", method: str = "auto", name: str = "group_diff",
                               formats: str = "png") -> dict:
    X, y = _load_xy(X_path, y_path, separate_y, y_col, features)
    with _eda_style():
        r = eda_plotting.plot_group_difference_tests(X, y, _out("viz_group_difference_tests"),
                                                     _stem(name, "group_diff"), method, _formats(formats))
    return _clean(r)


@tool("missingness_matrix", "缺失值诊断：缺失指示矩阵、各列缺失率，以及缺失是否可被其他列预测（MAR 信号，AUC）。")
def missingness_matrix(data_path: str, columns: str = "", compute_predictability: bool = True) -> dict:
    src = ws().resolve(data_path)
    out_dir = str(ws().output_dir("missingness_matrix") / _stem(src.stem, "data"))
    with _eda_style():
        r = _PROFILER.missingness_matrix(data_path=str(src), columns=_cols(columns), out_dir=out_dir,
                                         compute_predictability=bool(compute_predictability))
    return _clean(r)


@tool("littles_mcar", "Little's MCAR 检验：判断缺失是否完全随机（仅数值列中含部分缺失的列）。", read_only=True)
def littles_mcar(data_path: str, numeric_only: bool = True) -> dict:
    src = ws().resolve(data_path)
    with _LOCK:
        return _clean(_PROFILER.littles_mcar(data_path=str(src), numeric_only=bool(numeric_only)))


# ============================================================================ modelling

@tool("train_model", "在工作区表格上训练模型（固定超参数，分层 K 折交叉验证给出样本外指标），保存为可信模型供 SHAP 工具使用。"
      "target=目标列名；features 可选（逗号分隔，默认用所有数值列）；model: gbdt|rf|linear；"
      "task_type: classification|regression。返回的 name 即 SHAP 工具的 model 参数。")
def train_model(data_path: str, target: str, features: str = "", model: str = "gbdt",
                task_type: str = "classification", cv_folds: int = 5, seed: int = 42, name: str = "") -> dict:
    with _LOCK:
        return _clean(modeling.train_model(ws(), data_path, target, _cols(features), model=model,
                                           task_type=task_type, cv_folds=int(cv_folds), seed=int(seed), name=name))


# ============================================================================ SHAP (作业2)

def _shap_inputs(model: str, X_path: str, max_samples: int):
    pipe, meta = modeling.load_trusted_model(ws(), model)
    df = read_table(str(ws().resolve(X_path or meta["data_path"])))
    missing = [f for f in meta["features"] if f not in df.columns]
    if missing:
        raise ValueError(f"data is missing model features {missing}")
    df = df[df[meta["target"]].notna()] if meta["target"] in df.columns else df
    max_samples = max(10, min(int(max_samples), 5000))
    if len(df) > max_samples:
        df = df.sample(n=max_samples, random_state=0)
    X_raw = df[meta["features"]]
    y = df[meta["target"]] if meta["target"] in df.columns else None
    pre, est = pipe.named_steps["preprocess"], pipe.named_steps["model"]
    # Split the Pipeline so TreeExplainer / LinearExplainer get the bare estimator (作业2 lesson).
    Xt = pd.DataFrame(pre.transform(X_raw), columns=list(pre.get_feature_names_out()), index=X_raw.index)
    return est, Xt, y, meta


_SHAP_DOC = ("model = train_model 返回的模型名；X_path 可选（默认用训练数据）；"
             "max_samples 为计算 SHAP 的最大样本数（随机抽样，默认 500）。")


def _shap_result(paths, meta, n):
    return _clean({"figures": paths, "model": meta["name"], "task_type": meta["task_type"], "n_samples": n,
                   "note": "SHAP values from the model fitted on all training rows (in-sample explanation)."})


@tool("viz_shap_bar", "SHAP 全局特征重要性条形图（按 mean|SHAP| 降序）。cluster=true 时按特征冗余聚类"
      "（作业2 原始样式，特征多时会把许多特征合并成一条，默认关闭）。" + _SHAP_DOC)
def viz_shap_bar(model: str, X_path: str = "", max_display: int = 15, max_samples: int = 500,
                 name: str = "bar", cluster: bool = False) -> dict:
    est, X, y, meta = _shap_inputs(model, X_path, max_samples)
    with _shap_style():
        paths = shap_plotting.plot_shap_bar(est, X, y, meta["task_type"], int(max_display), _out("viz_shap_bar"),
                                            _stem(name, "bar"), cluster=bool(cluster))
    return _shap_result(paths, meta, len(X))


@tool("viz_shap_beeswarm", "SHAP 蜂群图：特征取值高低对预测方向的影响。" + _SHAP_DOC)
def viz_shap_beeswarm(model: str, X_path: str = "", max_display: int = 15, max_samples: int = 500,
                      name: str = "beeswarm") -> dict:
    est, X, y, meta = _shap_inputs(model, X_path, max_samples)
    with _shap_style():
        paths = shap_plotting.plot_shap_beeswarm(est, X, y, meta["task_type"], int(max_display),
                                                 _out("viz_shap_beeswarm"), _stem(name, "beeswarm"))
    return _shap_result(paths, meta, len(X))


@tool("viz_shap_heatmap", "SHAP 热图：样本 × 特征的贡献矩阵。" + _SHAP_DOC)
def viz_shap_heatmap(model: str, X_path: str = "", max_display: int = 15, max_samples: int = 500,
                     name: str = "heatmap") -> dict:
    est, X, y, meta = _shap_inputs(model, X_path, max_samples)
    with _shap_style():
        paths = shap_plotting.plot_shap_heatmap(est, X, y, meta["task_type"], int(max_display),
                                                _out("viz_shap_heatmap"), _stem(name, "heatmap"))
    return _shap_result(paths, meta, len(X))


@tool("viz_shap_waterfall", "SHAP 瀑布图：单个样本（sample_index，0 起，在抽样后的数据中计数）的预测分解。" + _SHAP_DOC)
def viz_shap_waterfall(model: str, X_path: str = "", sample_index: int = 0, max_display: int = 15,
                       max_samples: int = 500, name: str = "waterfall") -> dict:
    est, X, y, meta = _shap_inputs(model, X_path, max_samples)
    with _shap_style():
        paths = shap_plotting.plot_shap_waterfall(est, X, y, meta["task_type"], int(max_display),
                                                  max(0, int(sample_index)), _out("viz_shap_waterfall"),
                                                  _stem(name, "waterfall"))
    return _shap_result(paths, meta, len(X))


@tool("viz_shap_dependence", "SHAP 依赖散点图：单个特征 feature 的取值与其 SHAP 值；interaction 可选，用第二个特征着色。"
      + _SHAP_DOC)
def viz_shap_dependence(model: str, feature: str, X_path: str = "", interaction: str = "",
                        max_samples: int = 500, name: str = "dependence") -> dict:
    est, X, y, meta = _shap_inputs(model, X_path, max_samples)
    if feature not in X.columns:
        raise ValueError(f"feature {feature!r} is not a model feature: {list(X.columns)}")
    if interaction and interaction not in X.columns:
        raise ValueError(f"interaction {interaction!r} is not a model feature")
    with _shap_style():
        paths = shap_plotting.plot_shap_dependence(est, X, y, feature, interaction, meta["task_type"],
                                                   _out("viz_shap_dependence"), _stem(name, "dependence"))
    return _shap_result(paths, meta, len(X))
