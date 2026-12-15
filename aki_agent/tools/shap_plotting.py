"""SHAP interpretability plotting — bar, beeswarm, heatmap, waterfall.

Migrated from ``pna/utils/data_visualization.py``. Each function takes a
*fitted* estimator + the explanation data and returns a **list** of absolute
PNG paths (multi-class models emit one figure per class).

Headless-friendly: matplotlib uses the Agg backend.
"""

import warnings

import os

import numpy as np
import pandas as pd
from .common.plot import plt, save_figure
import shap
from sklearn.base import BaseEstimator

warnings.filterwarnings("ignore", category=FutureWarning, module="shap")
warnings.filterwarnings("ignore", category=FutureWarning,
                        message="The NumPy global RNG was seeded by calling `np.random.seed`")

# Global rcParams mutation removed (it grew font.family on every load and clashed with the
# EDA style); aki_agent.tools.registry applies SHAP_RC inside plt.rc_context per call.


def _compute_shap(model, X, y, task_type):
    """Return (shap_output, is_tree_model).

    Order: TreeExplainer (exact, fast) -> LinearExplainer (exact for linear models;
    returns an Explanation just like the tree path) -> KernelExplainer (slow fallback).
    ``is_tree_model`` really means "output is a shap.Explanation".
    """
    try:
        explainer = shap.TreeExplainer(model)
        return explainer(X), True
    except Exception:
        pass
    try:
        explainer = shap.LinearExplainer(model, X)
        return explainer(X), True
    except Exception:
        background = shap.sample(X, min(100, len(X)))
        predict_func = model.predict if task_type == "regression" else model.predict_proba
        explainer = shap.KernelExplainer(predict_func, background)
        shap_output = explainer.shap_values(X)
        is_tree_model = False
    return shap_output, is_tree_model


def _iter_class_slices(shap_output, is_tree_model, task_type, X):
    """Yield (exp_data, suffix) for each class slice of the SHAP output."""
    if task_type == "classification":
        if is_tree_model:
            if hasattr(shap_output, "shape") and len(shap_output.shape) == 3:
                n_classes = shap_output.shape[2]
                for cls in range(n_classes):
                    yield shap_output[:, :, cls], f"Class_{cls}"
            else:
                yield shap_output, ""
        else:
            if isinstance(shap_output, list):
                n_classes = len(shap_output)
                for cls in range(n_classes):
                    class_shap = np.asarray(shap_output[cls])
                    if class_shap.ndim == 2 and class_shap.shape[1] == X.shape[1]:
                        yield class_shap, f"Class_{cls}"
            else:
                class_shap = np.asarray(shap_output)
                if class_shap.ndim == 3:
                    for cls in range(class_shap.shape[2]):
                        yield class_shap[:, :, cls], f"Class_{cls}"
                else:
                    yield class_shap, ""
    else:  # regression
        if is_tree_model:
            yield shap_output, ""
        else:
            reg_shap = np.asarray(shap_output[0]) if isinstance(shap_output, list) else np.asarray(shap_output)
            if reg_shap.ndim == 1:
                reg_shap = reg_shap.reshape(-1, 1)
            yield reg_shap, ""


def _safe_exp(exp_data, X):
    if not isinstance(exp_data, shap.Explanation):
        exp_data = shap.Explanation(values=np.asarray(exp_data), data=X,
                                    feature_names=list(X.columns))
    return exp_data


def _bar(shap_output, is_tree_model, X, y, task_type, max_display, out_dir, name, cluster=False):
    """Global importance bar chart, sorted by mean |SHAP|.

    ``cluster=True`` reproduces the original 作业2 chart (feature clustering with
    clustering_cutoff=1). With many features that setting merges most of them into
    one bar ("X_9 + 34 other features"), so it is off by default.
    """
    paths = []
    clust = None
    if cluster:
        # With a target, shap clusters by xgboost-based redundancy distances; xgboost is optional.
        try:
            if y is None:
                raise ImportError
            import xgboost  # noqa: F401
            clust = shap.utils.hclust(X, y, linkage="single")
        except ImportError:
            clust = shap.utils.hclust(X, linkage="single")

    def _safe_plot(exp_data, title_suffix=""):
        exp_data = _safe_exp(exp_data, X)
        if clust is not None:
            shap.plots.bar(exp_data, clustering=clust, clustering_cutoff=1,
                           max_display=max_display, show=False)
        else:
            shap.plots.bar(exp_data, max_display=max_display, show=False)
        plt.title(f"Feature SHAP Value Distribution {title_suffix}", fontsize=12)
        suffix = f"_{title_suffix}" if title_suffix else ""
        paths.append(save_figure(plt.gcf(), out_dir, f"{name}{suffix}"))

    for exp_data, suffix in _iter_class_slices(shap_output, is_tree_model, task_type, X):
        _safe_plot(exp_data, suffix)
    return paths


def _beeswarm(shap_output, is_tree_model, X, y, task_type, max_display, out_dir, name):
    paths = []

    def _safe_plot(exp_data, title_suffix=""):
        exp_data = _safe_exp(exp_data, X)
        shap.plots.beeswarm(exp_data, max_display=max_display, show=False)
        plt.title(f"Feature SHAP Value Distribution {title_suffix}", fontsize=12)
        suffix = f"_{title_suffix}" if title_suffix else ""
        paths.append(save_figure(plt.gcf(), out_dir, f"{name}{suffix}"))

    for exp_data, suffix in _iter_class_slices(shap_output, is_tree_model, task_type, X):
        _safe_plot(exp_data, suffix)
    return paths


def _heatmap(shap_output, is_tree_model, X, y, task_type, max_display, out_dir, name):
    paths = []

    def _safe_plot(exp_data, title_suffix=""):
        exp_data = _safe_exp(exp_data, X)
        shap.plots.heatmap(exp_data, max_display=max_display, show=False)
        plt.title(f"Feature SHAP Value Distribution {title_suffix}", fontsize=12)
        suffix = f"_{title_suffix}" if title_suffix else ""
        paths.append(save_figure(plt.gcf(), out_dir, f"{name}{suffix}"))

    for exp_data, suffix in _iter_class_slices(shap_output, is_tree_model, task_type, X):
        _safe_plot(exp_data, suffix)
    return paths


def _waterfall(shap_output, is_tree_model, X, y, task_type, max_display, sample_index, out_dir, name):
    paths = []
    sample_index = min(sample_index, len(X) - 1)

    def _safe_plot(exp_data, title_suffix=""):
        exp_data = _safe_exp(exp_data, X)
        sample_exp = exp_data[sample_index]
        shap.plots.waterfall(sample_exp, max_display=max_display, show=False)
        plt.title(f"Sample {sample_index} SHAP Contribution {title_suffix}", fontsize=12)
        suffix = f"_{title_suffix}" if title_suffix else ""
        paths.append(save_figure(plt.gcf(), out_dir, f"{name}{suffix}"))

    for exp_data, suffix in _iter_class_slices(shap_output, is_tree_model, task_type, X):
        _safe_plot(exp_data, suffix)
    return paths


def _dependence(shap_output, is_tree_model, X, feature, interaction, out_dir, name,
                task_type="classification"):
    """Single-feature dependence scatter (SHAP value vs. feature value)."""
    paths = []
    if feature not in X.columns:
        raise ValueError(f"feature {feature!r} not in X; choose from {list(X.columns)}")
    for exp_data, suffix in _iter_class_slices(shap_output, is_tree_model, task_type, X):
        exp_data = _safe_exp(exp_data, X)
        idx = list(X.columns).index(feature)
        vals = np.asarray(exp_data.values)[:, :, idx] if np.asarray(exp_data.values).ndim == 3 \
            else np.asarray(exp_data.values)[:, idx]
        shap.plots.scatter(exp_data[:, idx], color=exp_data[:, interaction] if interaction else None,
                           show=False)
        plt.title(f"SHAP dependence: {feature}{(' x ' + interaction) if interaction else ''} {suffix}",
                  fontsize=12)
        s = f"_{suffix}" if suffix else ""
        paths.append(save_figure(plt.gcf(), out_dir, f"{name}_{feature}{s}"))
    return paths


def plot_shap_dependence(model: BaseEstimator, X: pd.DataFrame, y: pd.Series,
                         feature: str, interaction: str = "", task_type: str = "classification",
                         save_figure_dir: str = "output/figures/", save_figure_name: str = "dependence") -> list:
    os.makedirs(save_figure_dir, exist_ok=True)
    shap_output, is_tree_model = _compute_shap(model, X, y, task_type)
    return _dependence(shap_output, is_tree_model, X, feature, interaction,
                       save_figure_dir, save_figure_name, task_type)


def plot_shap_bar(model: BaseEstimator, X: pd.DataFrame, y: pd.Series,
                  task_type: str, max_display: int = 15,
                  save_figure_dir: str = "output/figures/", save_figure_name: str = "bar",
                  cluster: bool = False) -> list:
    os.makedirs(save_figure_dir, exist_ok=True)
    max_display = min(max_display, X.shape[1])
    shap_output, is_tree_model = _compute_shap(model, X, y, task_type)
    return _bar(shap_output, is_tree_model, X, y, task_type, max_display, save_figure_dir, save_figure_name,
                cluster=cluster)


def plot_shap_beeswarm(model: BaseEstimator, X: pd.DataFrame, y: pd.Series,
                       task_type: str, max_display: int = 15,
                       save_figure_dir: str = "output/figures/", save_figure_name: str = "beeswarm") -> list:
    os.makedirs(save_figure_dir, exist_ok=True)
    max_display = min(max_display, X.shape[1])
    shap_output, is_tree_model = _compute_shap(model, X, y, task_type)
    return _beeswarm(shap_output, is_tree_model, X, y, task_type, max_display, save_figure_dir, save_figure_name)


def plot_shap_heatmap(model: BaseEstimator, X: pd.DataFrame, y: pd.Series,
                      task_type: str, max_display: int = 15,
                      save_figure_dir: str = "output/figures/", save_figure_name: str = "heatmap") -> list:
    os.makedirs(save_figure_dir, exist_ok=True)
    max_display = min(max_display, X.shape[1])
    shap_output, is_tree_model = _compute_shap(model, X, y, task_type)
    return _heatmap(shap_output, is_tree_model, X, y, task_type, max_display, save_figure_dir, save_figure_name)


def plot_shap_waterfall(model: BaseEstimator, X: pd.DataFrame, y: pd.Series,
                        task_type: str, max_display: int = 15, sample_index: int = 0,
                        save_figure_dir: str = "output/figures/", save_figure_name: str = "waterfall") -> list:
    os.makedirs(save_figure_dir, exist_ok=True)
    max_display = min(max_display, X.shape[1])
    sample_index = min(sample_index, len(X) - 1)
    shap_output, is_tree_model = _compute_shap(model, X, y, task_type)
    return _waterfall(shap_output, is_tree_model, X, y, task_type, max_display,
                     sample_index, save_figure_dir, save_figure_name)


# Public entry-point map (used by aki_agent.tools.registry).
_plot = {
    "bar": plot_shap_bar,
    "beeswarm": plot_shap_beeswarm,
    "heatmap": plot_shap_heatmap,
    "waterfall": plot_shap_waterfall,
    "dependence": plot_shap_dependence,
}
