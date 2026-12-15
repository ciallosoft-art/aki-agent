"""Data-exploration plotting — publication-grade EDA for ML datasets.

All functions take in-memory pandas objects and return a dict of output paths
(``figure`` / ``pdf`` / ``svg`` / ``table`` as applicable), so they can be
called both directly (in-process) and behind the file-based ``server.py`` glue.

Headless-friendly: matplotlib uses the Agg backend (no display needed). Style
follows bioinformatics-journal conventions (clean sans-serif, colorblind-safe
Okabe-Ito palette, 300 DPI) via ``utils.plot.apply_publication_style``.
"""

import os
from math import ceil

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from .common.data import read_table
from .common.plot import (
    plt,
    save_figure,
    save_figures,
    CB_PALETTE,
    apply_publication_style,
    sanitize_label,
)
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression

# Apply a clean, journal-friendly matplotlib style once at import.
# (style is applied per call inside plt.rc_context by aki_agent.tools.registry)

# Report-style palette — aligned with the ProtNanoAgent deck so class-balance
# and regression-target charts share one look (font size, accent colors, grid).
ACCENT_BLUE = "#4472C4"
ACCENT_ORANGE = "#ED7D31"
DEEP_BLUE = "#2E4A62"
GRID_COLOR = "#E3E8EF"
TEXT_DARK = "#333333"
MUTED = "#666666"


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _as_result(paths: dict) -> dict:
    """Turn a ``{fmt: path}`` map into a result dict (always with ``figure``)."""
    r = {"figure": paths.get("png") or next(iter(paths.values()))}
    for k in ("pdf", "svg"):
        if k in paths:
            r[k] = paths[k]
    return r


def _top_features(X: pd.DataFrame, y: pd.Series, task_type: str, top_n: int):
    """Rank feature columns by mutual information with the target."""
    if task_type == "classification":
        imp = mutual_info_classif(X, y, random_state=1412)
    else:
        imp = mutual_info_regression(X, y)
    order = np.argsort(imp)[::-1]
    cols = list(X.columns)
    return [cols[i] for i in order[:top_n]]


def _grid(n: int, ncols_default: int = 4):
    ncols = min(ncols_default, max(1, n))
    nrows = ceil(n / ncols)
    return ncols, nrows


def _hist_distribution(ax, series, color, title, xlabel,
                       x_scale="linear", y_scale="linear", cdf=False):
    """Render a clean single-column value distribution (regression target / metric).

    Matches the ProtNanoAgent deck style: a histogram with white edges, a dashed
    mean line + inline label, and an n/median stats box — or, when ``cdf=True``,
    the empirical cumulative distribution (percent of values ``<= x``).

    Axis transforms for zero-inflated / right-skewed data:
      - ``x_scale="log"`` : log-spaced bins on a log x-axis; non-positive values
                            are dropped (noted in the stats box).
      - ``y_scale="log"`` : log count axis (bars rest on a 0.1 floor) so a
                            dominant zero-spike and a long tail are both visible.

    Shared by the regression branch of ``plot_balance_ratio``.
    """
    s = pd.Series(series).dropna()
    vals = s.to_numpy(dtype=float)
    if vals.size == 0:
        raise ValueError("series contains no finite values after dropping NaN")
    n_total = vals.size

    # ---- Empirical CDF (no binning; reads percentiles directly) ----
    if cdf:
        xs = np.sort(vals)
        ys = np.arange(1, len(xs) + 1) / len(xs) * 100.0
        ax.step(xs, ys, where="post", color=color, linewidth=1.8)
        ax.set_ylim(0, 105)
        ax.set_ylabel("Cumulative %  (≤ x)", fontsize=11)
        ax.grid(axis="y", color=GRID_COLOR, linewidth=0.8)
        ax.set_axisbelow(True)
        median = float(np.median(vals))
        ax.axvline(median, color=DEEP_BLUE, linestyle="--", linewidth=1.6)
        ax.text(median, 92, f" median={median:.2f}", color=DEEP_BLUE,
                fontsize=10, va="top")
        if x_scale == "log":
            pos = vals[vals > 0]
            if pos.size == 0:
                raise ValueError("cdf with x_scale='log' requires positive "
                                 "values; all values are <= 0")
            ax.set_xscale("log")
        ax.set_title(title, fontsize=13, color=DEEP_BLUE, fontweight="bold", pad=8)
        ax.set_xlabel(xlabel + (" (log scale)" if x_scale == "log" else ""),
                      fontsize=11)
        ax.text(0.98, 0.96, f"n={n_total}", transform=ax.transAxes, ha="right",
                va="top", fontsize=9, color=MUTED,
                bbox=dict(boxstyle="round,pad=0.3", fc="#F5F7FA", ec="#CFD8E3"))
        return

    # ---- Histogram (optionally log-x / log-y) ----
    if x_scale == "log":
        pos = vals[vals > 0]
        if pos.size == 0:
            raise ValueError("x_scale='log' requires positive values; this "
                             "series has none (all <= 0)")
        vals = pos
        lo, hi = vals.min(), vals.max()
        bins = np.logspace(np.log10(lo), np.log10(hi), 30)
        xlabel_extra = " (log scale)"
    else:
        bins = 24
        xlabel_extra = ""

    hist_kwargs = dict(color=color, edgecolor="white", alpha=0.9)
    if y_scale == "log":
        hist_kwargs["bottom"] = 0.1
    ax.hist(vals, bins=bins, **hist_kwargs)

    if x_scale == "log":
        ax.set_xscale("log")
    if y_scale == "log":
        ax.set_yscale("log")
        ax.set_ylim(bottom=0.1)

    mean = float(np.mean(vals))
    median = float(np.median(vals))
    ax.axvline(mean, color=DEEP_BLUE, linestyle="--", linewidth=1.6)
    ax.text(mean, ax.get_ylim()[1] * 0.92, f" mean={mean:.2f}", color=DEEP_BLUE,
            fontsize=10, va="top")
    ax.set_title(title, fontsize=13, color=DEEP_BLUE, fontweight="bold", pad=8)
    ax.set_xlabel(xlabel + xlabel_extra, fontsize=11)
    ax.set_ylabel("count", fontsize=11)
    ax.grid(axis="y", color=GRID_COLOR, linewidth=0.8)
    ax.set_axisbelow(True)

    n_dropped = n_total - vals.size
    note = f"n={vals.size}"
    if n_dropped > 0:
        note += f"\n({n_dropped} zeros/neg\nexcluded)"
    note += f"\nmedian={median:.2f}"
    # On a log-x axis the peak shifts to the centre and the right tail rises,
    # so the top-right corner overlaps the bars -> anchor the box top-left there.
    if x_scale == "log":
        nx, nha = 0.02, "left"
    else:
        nx, nha = 0.98, "right"
    ax.text(nx, 0.96, note, transform=ax.transAxes, ha=nha, va="top",
            fontsize=9, color=MUTED,
            bbox=dict(boxstyle="round,pad=0.3", fc="#F5F7FA", ec="#CFD8E3"))


# ---------------------------------------------------------------------------
# Original EDA plots (kept, now return dicts + optional vector export)
# ---------------------------------------------------------------------------

def plot_balance_ratio(series: pd.Series, task_type: str,
                       save_figure_dir: str = "output/figures/",
                       save_figure_name: str = "balance_ratio",
                       labels: dict | None = None,
                       formats: tuple = ("png", "pdf", "svg"),
                       x_scale: str = "linear",
                       y_scale: str = "linear",
                       cdf: bool = False,
                       title: str = "", xlabel: str = "Value",
                       color: str = ACCENT_BLUE) -> dict:
    """Plot class balance (classification) or value distribution (regression).

    Regression mode accepts custom title/xlabel/color for polished output.
    """
    if task_type == "classification":
        if pd.api.types.is_bool_dtype(series):
            series = series.astype(int)
        counts = series.value_counts().sort_values(ascending=False)
        total = int(counts.sum())
        vals = counts.values.astype(int)
        pct = vals / total * 100.0

        if labels:
            cats = []
            for c in counts.index:
                key = c if c in labels else str(c)
                cats.append(labels.get(key, str(c)))
        else:
            cats = [str(c) for c in counts.index]

        n_colors = len(CB_PALETTE)
        colors = [CB_PALETTE[i % n_colors] for i in range(len(cats))]

        fig, ax = plt.subplots(figsize=(6.0, 2.9))
        ypos = np.arange(len(cats))[::-1]
        ax.barh(ypos, vals, color=colors, edgecolor="white",
                linewidth=0.8, height=0.52)
        ax.set_yticks(ypos)
        ax.set_yticklabels(cats, fontsize=12)
        ax.set_xlabel("Count", fontsize=11, color=MUTED)
        ax.set_xlim(0, max(vals) * 1.22)
        for yi, v, p in zip(ypos, vals, pct):
            ax.text(v + max(vals) * 0.015, yi, f"{v}  ({p:.1f}%)",
                    va="center", fontsize=11, color=TEXT_DARK)
        ax.grid(axis="x", color=GRID_COLOR, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_title(f"Class Balance  (N = {total})", fontsize=13,
                     fontweight="bold", color=DEEP_BLUE, loc="left", pad=10)
        plt.tight_layout()
    elif task_type == "regression":
        fig, ax = plt.subplots(figsize=(4.2, 3.0))
        _hist_distribution(ax, series, color,
                           title or "Value Distribution (Regression)", xlabel,
                           x_scale=x_scale, y_scale=y_scale, cdf=cdf)
        plt.tight_layout()
    else:
        raise ValueError(f"Unsupported task type '{task_type}'")

    paths = save_figures(fig, save_figure_dir, save_figure_name, formats)
    return _as_result(paths)


def plot_feature_importance(X: pd.DataFrame, y: pd.Series, task_type: str,
                            top_n: int = 10, random_state: int = 1412,
                            save_figure_dir: str = "output/figures/",
                            save_figure_name: str = "feature_importance",
                            title: str = "",
                            formats: tuple = ("png",)) -> dict:
    """Plot top-N feature importance via mutual information.

    ``title`` overrides the default ``"Top N Features by <method>"`` label.
    When omitted an automatic title is built from *task_type* and *top_n*.
    Long titles are automatically wrapped to avoid truncation.
    """
    if task_type == "classification":
        feature_selection_method = "mutual_info_classif"
        importance_vals = mutual_info_classif(X, y, random_state=random_state)
    elif task_type == "regression":
        feature_selection_method = "mutual_info_regression"
        importance_vals = mutual_info_regression(X, y)
    else:
        raise ValueError(f"Unsupported task type '{task_type}'")

    feature_importance = pd.DataFrame({
        "feature": X.columns,
        "importance": importance_vals,
    }).sort_values("importance", ascending=False)

    fig, ax = plt.subplots(figsize=(7, max(3, 0.45 * top_n)))
    sns.barplot(x="importance", y="feature", hue="feature",
                data=feature_importance.head(top_n),
                palette="viridis", ax=ax, legend=False)
    _title = title or f"Top {top_n} Features by {feature_selection_method}"
    ax.set_title(_title, fontsize=12, fontweight="bold", wrap=True)
    ax.set_xlabel(feature_selection_method, fontsize=10)
    ax.set_ylabel("Feature", fontsize=10)
    ax.tick_params(labelsize=10)
    fig.subplots_adjust(bottom=0.15)
    paths = save_figures(fig, save_figure_dir, save_figure_name, formats)

    os.makedirs(save_figure_dir, exist_ok=True)
    csv_path = os.path.join(save_figure_dir, f"{save_figure_name}.csv")
    feature_importance.to_csv(csv_path, index=False)

    r = _as_result(paths)
    r["table"] = os.path.abspath(csv_path)
    return r


def plot_feature_importance_subtasks(
    data: pd.DataFrame,
    feature_cols: list,
    subtask_glob: str,
    task_type: str = "classification",
    top_n: int = 10,
    random_state: int = 1412,
    exclude_zero_target: bool = False,
    aggregate: str = "mean",
    save_figure_dir: str = "output/figures/",
    save_figure_name: str = "feature_importance_subtasks",
    title: str = "",
    formats=("png",)) -> dict:
    """Per-subtask feature importance via mutual information.

    For datasets organised as many parallel subtasks that share ONE feature set
    but each have their own target column — e.g. ProtCrown's 178 proteins, where
    every protein is a binary classification (``type_*``) or an RPA regression
    (``rpa_*``) task solved over the same samples. A single-target MI estimator
    cannot express this structure, so we:

      1. Resolve the subtask target columns with ``subtask_glob`` (fnmatch,
         e.g. ``"type_*"`` / ``"rpa_*"``).
      2. For each subtask column ``t``, compute MI between ``feature_cols`` and
         ``t`` on the rows where ``t`` is valid. For regression with
         ``exclude_zero_target=True`` (zero-inflated targets such as RPA) rows
         with ``t == 0`` are dropped first — i.e. "process RPA after removing
         zeros".
      3. Stack the per-subtask MI vectors into an (n_subtasks x n_features)
         matrix and aggregate across subtasks (``mean`` | ``median``).
      4. Plot the top-N features by aggregated MI as a horizontal bar chart with
         +/-1 SD across subtasks, and write the full per-subtask MI matrix to CSV.

    ``feature_cols`` is passed EXPLICITLY so subtask target columns are never
    mistaken for features (no leakage). The function is dataset-agnostic: it
    works for any wide table with repeated subtask targets, not just ProtCrown.
    """
    import fnmatch
    if aggregate not in ("mean", "median"):
        raise ValueError(f"aggregate must be 'mean' or 'median', got '{aggregate}'")
    if task_type not in ("classification", "regression"):
        raise ValueError(f"Unsupported task type '{task_type}'")

    subtask_cols = [c for c in data.columns if fnmatch.fnmatch(c, subtask_glob)]
    if not subtask_cols:
        raise ValueError(f"no columns match subtask_glob={subtask_glob!r}")
    missing = [c for c in feature_cols if c not in data.columns]
    if missing:
        raise ValueError(f"feature_cols not found in data: {missing}")
    # Leakage guard: a feature column must never also be a subtask target.
    overlap = [c for c in feature_cols if c in set(subtask_cols)]
    if overlap:
        raise ValueError(
            f"feature_cols overlap with subtask target columns (data leakage): "
            f"{overlap}. feature_cols and subtask_glob must be disjoint.")

    X = data[feature_cols].apply(pd.to_numeric, errors="coerce")
    # Clean numeric pre-check: a feature column that is entirely non-numeric
    # (e.g. a string / categorical column) would silently become all-NaN and
    # only fail deep inside sklearn — surface it with a readable error instead.
    non_numeric = [c for c in feature_cols if X[c].notna().sum() == 0]
    if non_numeric:
        raise ValueError(
            f"feature_cols contain non-numeric (string-type) columns: "
            f"{non_numeric}. Encode or drop non-numeric features first.")
    mi_rows, used = [], []
    for t in subtask_cols:
        yt = pd.to_numeric(data[t], errors="coerce")
        mask = yt.notna()
        if exclude_zero_target:
            mask &= (yt != 0)
        Xs, ys = X[mask], yt[mask]
        if Xs.shape[0] < 2 or ys.nunique() < 2:
            continue  # skip degenerate subtasks (too few rows / constant label)
        if task_type == "classification":
            imp = mutual_info_classif(Xs, ys, random_state=random_state)
        else:
            imp = mutual_info_regression(Xs, ys)
        mi_rows.append(imp)
        used.append(t)

    if not mi_rows:
        raise ValueError("no valid subtask produced a MI vector "
                         "(check subtask_glob / exclude_zero_target / data)")

    mi_matrix = np.array(mi_rows)  # (n_subtasks, n_features)
    agg = mi_matrix.mean(axis=0) if aggregate == "mean" else np.median(mi_matrix, axis=0)
    spread = mi_matrix.std(axis=0)
    fi = pd.DataFrame({
        "feature": feature_cols,
        "importance": agg,
        "std_across_subtasks": spread,
    }).sort_values("importance", ascending=False).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(7, max(3, 0.45 * top_n)))
    top = fi.head(top_n)
    sns.barplot(x="importance", y="feature", hue="feature", data=top,
                palette="viridis", ax=ax, legend=False)
    for i, (_, row) in enumerate(top.iterrows()):
        ax.errorbar(row["importance"], i, xerr=row["std_across_subtasks"],
                    fmt="none", ecolor="#333333", capsize=3, alpha=0.7)
    _title = title or f"Top {top_n} features by MI across {len(used)} subtasks"
    ax.set_title(_title, fontsize=12, fontweight="bold", wrap=True)
    ax.set_xlabel(f"Mutual information ({aggregate}, +/-1 SD across subtasks)",
                  fontsize=10)
    ax.set_ylabel("")
    ax.tick_params(labelsize=10)
    fig.subplots_adjust(bottom=0.18)
    paths = save_figures(fig, save_figure_dir, save_figure_name, formats)

    os.makedirs(save_figure_dir, exist_ok=True)
    csv_path = os.path.join(save_figure_dir, f"{save_figure_name}.csv")
    # Rows = features, columns = subtask names, values = per-subtask MI, with
    # aggregated mean / std appended as trailing columns (matches the reference
    # contract in feature-importance.md).
    mi_df = pd.DataFrame(mi_matrix.T, index=feature_cols, columns=used)
    mi_df["mean"] = agg
    mi_df["std"] = spread
    mi_df.index.name = "feature"
    mi_df.to_csv(csv_path)

    r = _as_result(paths)
    r["table"] = os.path.abspath(csv_path)
    r["n_subtasks"] = len(used)
    return r


def plot_correlation(X: pd.DataFrame,
                     save_figure_dir: str = "output/figures/",
                     save_figure_name: str = "correlation",
                     method: str = "pearson",
                     formats=("png",)) -> dict:
    """Plot a masked correlation heatmap of the numeric features.

    ``method``: ``pearson`` (linear) | ``spearman`` (rank) | ``kendall``.
    """
    corr_matrix = X.corr(method=method)
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)

    n = len(corr_matrix)
    # Scale figure with feature count: baseline 6×6 for few features, grow linearly
    per_cell = 0.55
    figsize = (max(6, n * per_cell), max(5.5, n * per_cell))
    # Annotation size: large for few features, small for many. Coefficients are
    # annotated only for small matrices (≤ 12 features); larger matrices are left
    # blank to keep the heatmap readable.
    annot = n <= 12
    annot_size = max(4, 14 - int(n / 5))
    label_size = max(4, 11 - int(n / 8))

    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(corr_matrix, cmap="coolwarm", mask=mask, ax=ax,
                vmin=-1, vmax=1, square=True, linewidths=0.5,
                annot=annot, fmt=".2f", annot_kws={"size": annot_size},
                cbar_kws={"shrink": 0.75})
    ax.set_title(f"Feature Correlation ({method})", fontsize=14, fontweight="bold")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right",
                       fontsize=label_size)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0,
                       fontsize=label_size)

    plt.tight_layout(pad=0.5)
    paths = save_figures(fig, save_figure_dir, save_figure_name, formats)

    os.makedirs(save_figure_dir, exist_ok=True)
    csv_path = os.path.join(save_figure_dir, f"{save_figure_name}.csv")
    corr_matrix.index.name = "feature"
    corr_matrix.to_csv(csv_path)

    r = _as_result(paths)
    r["table"] = os.path.abspath(csv_path)
    return r


# ---------------------------------------------------------------------------
# New publication-grade analyses
# ---------------------------------------------------------------------------


def plot_distribution_grid(X: pd.DataFrame,
                           save_figure_dir: str = "output/figures/",
                           save_figure_name: str = "dist_grid",
                           kind: str = "hist",
                           max_features: int = 20,
                           formats=("png",)) -> dict:
    """Small-multiple distribution grid for the first ``max_features`` columns.

    ``kind``: ``hist`` (individual histograms) | ``box`` | ``violin``.
    Box and violin render as a single combined plot (all features side by side,
    standardized for comparable scales).
    """
    feats = X.select_dtypes(include=[np.number]).columns.tolist()[:max_features]
    n = len(feats)
    if kind not in ("hist", "box", "violin"):
        raise ValueError(
            f"kind must be 'hist', 'box', or 'violin', got '{kind}'")

    if kind == "hist":
        # Individual histograms in a grid
        ncols, nrows = _grid(n, 4)
        fig, axes = plt.subplots(nrows, ncols,
                                 figsize=(4 * ncols, 3.2 * nrows))
        axes = np.atleast_1d(axes).flatten()
        for ax, col in zip(axes, feats):
            s = X[col].replace([np.inf, -np.inf], np.nan).dropna()
            if len(s) == 0:
                ax.set_title(f"{col}\n(no data)", fontsize=10)
                ax.set_xticks([]); ax.set_yticks([])
                continue
            # Fixed bin count: seaborn's default bins="auto" (Freedman-Diaconis)
            # explodes to ~1e10 bins when a column has an extreme value range
            # (e.g. a stray 1e18), allocating hundreds of GiB. 30 bins is
            # robust and readable for EDA sample sizes.
            sns.histplot(s, ax=ax, bins=30, kde=True, color=CB_PALETTE[1],
                         edgecolor="black", linewidth=0.5)
            ax.set_title(col, fontsize=10)
            ax.set_xlabel("")
            ax.set_ylabel("")
        for ax in axes[n:]:
            ax.set_visible(False)
        fig.suptitle("Feature Distributions (hist)", fontsize=13)
    else:
        # Box or violin — combined single plot, standardized. Guard constant
        # columns (std == 0) so standardization cannot divide by zero.
        X_std = (X[feats] - X[feats].mean()) / X[feats].std(ddof=0).replace(0, 1.0)
        X_long = X_std.melt(var_name="feature", value_name="zscore")
        fig, ax = plt.subplots(figsize=(max(8, 0.7 * n), 5))
        if kind == "box":
            sns.boxplot(data=X_long, x="feature", y="zscore",
                        color=CB_PALETTE[1], ax=ax, width=0.6)
        else:
            sns.violinplot(data=X_long, x="feature", y="zscore",
                           color=CB_PALETTE[1], ax=ax)
        ax.set_title(f"Feature Distributions ({kind}, standardized)", fontsize=13)
        ax.set_xlabel("")
        ax.set_ylabel("Z-score")
        ax.tick_params(axis="x", rotation=45)
        ax.axhline(y=0, color="gray", linestyle="--", linewidth=0.5)

    plt.tight_layout()
    paths = save_figures(fig, save_figure_dir, save_figure_name, formats)

    stats_rows = []
    for col in feats:
        s = X[col].dropna()
        if len(s) == 0:
            stats_rows.append((col, 0, np.nan, np.nan, np.nan,
                               np.nan, np.nan, np.nan, np.nan))
            continue
        stats_rows.append((
            col, len(s), float(s.mean()), float(s.std()),
            float(s.min()), float(s.quantile(0.25)),
            float(s.median()), float(s.quantile(0.75)), float(s.max()),
        ))
    stats_df = pd.DataFrame(
        stats_rows,
        columns=["feature", "count", "mean", "std", "min",
                 "25%", "50%", "75%", "max"])
    os.makedirs(save_figure_dir, exist_ok=True)
    csv_path = os.path.join(save_figure_dir, f"{save_figure_name}.csv")
    stats_df.to_csv(csv_path, index=False)

    r = _as_result(paths)
    r["table"] = os.path.abspath(csv_path)
    return r


def plot_grouped_box(X: pd.DataFrame, y: pd.Series,
                     save_figure_dir: str = "output/figures/",
                     save_figure_name: str = "grouped_box",
                     top_n: int = 6, kind: str = "box",
                     formats=("png",)) -> dict:
    """Classification: top-N features by MI, box/violin per class combined.

    All features are standardized and rendered in a single plot for direct
    cross-feature comparison. X-axis = feature name, grouped by class.
    """
    feats = _top_features(X, y, "classification", top_n)
    n = len(feats)
    if kind not in ("box", "violin"):
        raise ValueError(f"kind must be 'box' or 'violin', got '{kind}'")
    classes = y.astype(str)

    # Standardize for comparable scales across features. Guard constant columns
    # (std == 0) so standardization cannot divide by zero.
    X_std = (X[feats] - X[feats].mean()) / X[feats].std(ddof=0).replace(0, 1.0)
    X_long = X_std.melt(var_name="feature", value_name="zscore")
    X_long["class"] = pd.concat([classes] * n, ignore_index=True)

    fig, ax = plt.subplots(figsize=(max(8, 1.5 * n), 5))
    if kind == "violin":
        sns.violinplot(data=X_long, x="feature", y="zscore", hue="class",
                       palette=CB_PALETTE[:len(classes.unique())], ax=ax,
                       inner="quartile")
    else:
        sns.boxplot(data=X_long, x="feature", y="zscore", hue="class",
                    palette=CB_PALETTE[:len(classes.unique())], ax=ax,
                    width=0.6)

    ax.set_title(f"Top-{n} Features by Class ({kind})", fontsize=14)
    ax.set_xlabel("")
    ax.set_ylabel("Z-score")
    ax.tick_params(axis="x", rotation=45)
    ax.axhline(y=0, color="gray", linestyle="--", linewidth=0.5)
    ax.legend(title="Class", fontsize=9)
    plt.tight_layout(pad=0.8)
    paths = save_figures(fig, save_figure_dir, save_figure_name, formats)

    group_rows = []
    for col in feats:
        for cls in classes.unique():
            s = X.loc[classes == cls, col].dropna()
            if len(s) == 0:
                group_rows.append((col, cls, 0, np.nan, np.nan, np.nan,
                                   np.nan, np.nan, np.nan, np.nan))
                continue
            group_rows.append((
                col, cls, len(s), float(s.mean()), float(s.std()),
                float(s.min()), float(s.quantile(0.25)),
                float(s.median()), float(s.quantile(0.75)), float(s.max()),
            ))
    group_df = pd.DataFrame(
        group_rows,
        columns=["feature", "class", "count", "mean", "std", "min",
                 "25%", "50%", "75%", "max"])
    os.makedirs(save_figure_dir, exist_ok=True)
    csv_path = os.path.join(save_figure_dir, f"{save_figure_name}.csv")
    group_df.to_csv(csv_path, index=False)

    r = _as_result(paths)
    r["table"] = os.path.abspath(csv_path)
    return r


def plot_regression_scatter(X: pd.DataFrame, y: pd.Series,
                             save_figure_dir: str = "output/figures/",
                             save_figure_name: str = "reg_scatter",
                             top_n: int = 6, formats=("png",)) -> dict:
    """Regression: top-N features by MI, scatter + OLS fit with 95% CI."""
    from scipy import stats as sps

    ylabel = y.name if (y.name not in (None, "")) else "Target"
    feats = _top_features(X, y, "regression", top_n)
    n = len(feats)
    ncols, nrows = _grid(n, 3)
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(4.8 * ncols, 3.8 * nrows))
    axes = np.atleast_1d(axes).flatten()
    fit_rows = []
    for ax, col in zip(axes, feats):
        sns.regplot(x=X[col], y=y, ax=ax,
                    scatter_kws={"s": 16, "alpha": 0.4, "color": CB_PALETTE[1]},
                    line_kws={"color": CB_PALETTE[5], "linewidth": 1.5})
        ax.set_title(col, fontsize=12)
        ax.set_xlabel("")
        ax.set_ylabel(ylabel, fontsize=10)
        ax.tick_params(labelsize=9)
        # OLS fit statistics over the valid (non-NaN) pairs. Skip when x has no
        # variance (e.g. a constant column) — linregress cannot fit it.
        mask = X[col].notna() & y.notna()
        xs = X[col][mask].to_numpy(dtype=float)
        ys = y[mask].to_numpy(dtype=float)
        if len(xs) >= 2 and np.std(xs) > 0:
            lr = sps.linregress(xs, ys)
            fit_rows.append((col, float(lr.slope), float(lr.intercept),
                             float(lr.rvalue ** 2), float(lr.pvalue)))
        else:
            fit_rows.append((col, np.nan, np.nan, np.nan, np.nan))
    for ax in axes[n:]:
        ax.set_visible(False)
    plt.tight_layout(pad=0.8)
    paths = save_figures(fig, save_figure_dir, save_figure_name, formats)

    fit_df = pd.DataFrame(
        fit_rows,
        columns=["feature", "slope", "intercept", "r_squared", "p_value"])
    os.makedirs(save_figure_dir, exist_ok=True)
    csv_path = os.path.join(save_figure_dir, f"{save_figure_name}.csv")
    fit_df.to_csv(csv_path, index=False)

    r = _as_result(paths)
    r["table"] = os.path.abspath(csv_path)
    return r


def plot_normality_tests(X: pd.DataFrame,
                         save_figure_dir: str = "output/figures/",
                         save_figure_name: str = "normality",
                         max_features: int = 20, formats=("png",)) -> dict:
    """Per-feature normality test + Q-Q grid.

    Uses Shapiro-Wilk for n<=5000, D'Agostino K² otherwise. Returns a CSV of
    (feature, test=["shapiro"|"dagostino"], statistic, p_value, normal_at_0.05
    as bool) plus a Q-Q plot grid.
    """
    from scipy import stats as sps
    feats = X.select_dtypes(include=[np.number]).columns.tolist()[:max_features]
    rows = []
    n = len(feats)
    ncols, nrows = _grid(n, 4)
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(4 * ncols, 3.6 * nrows))
    axes = np.atleast_1d(axes).flatten()
    for ax, col in zip(axes, feats):
        s = X[col].dropna().values
        if len(s) > 5000:
            stat, p = sps.normaltest(s)
            test = "dagostino"
        else:
            stat, p = sps.shapiro(s)
            test = "shapiro"
        rows.append((col, test, stat, p, bool(p > 0.05)))
        sps.probplot(s, dist="norm", plot=ax)
        ax.set_title(f"{col}\n{test}: p={p:.1e}", fontsize=10)
        ax.set_xlabel("")
        ax.set_ylabel("")
    for ax in axes[n:]:
        ax.set_visible(False)
    plt.tight_layout(pad=0.8)
    paths = save_figures(fig, save_figure_dir, save_figure_name, formats)

    res = pd.DataFrame(rows, columns=["feature", "test", "statistic",
                                      "p_value", "normal_at_0.05"])
    os.makedirs(save_figure_dir, exist_ok=True)
    csv_path = os.path.join(save_figure_dir, f"{save_figure_name}.csv")
    res.to_csv(csv_path, index=False)

    r = _as_result(paths)
    r["table"] = os.path.abspath(csv_path)
    return r


def plot_group_difference_tests(X: pd.DataFrame, y: pd.Series,
                                save_figure_dir: str = "output/figures/",
                                save_figure_name: str = "group_diff",
                                method: str = "auto",
                                formats=("png",)) -> dict:
    """Per-feature group-difference test for classification targets.

    ``method``: ``anova`` | ``kruskal`` | ``auto`` (picks by normality +
    variance-homogeneity, falls back to Kruskal-Wallis). Returns a CSV of
    (test, statistic, p-value, significance stars) and a -log10(p) bar chart.
    """
    from scipy import stats as sps
    classes = [c for c in y.astype(str).unique()]
    rows = []
    for col in X.columns:
        groups = [X.loc[y.astype(str) == c, col].dropna().values
                  for c in classes]
        groups = [g for g in groups if len(g) > 0]
        if len(groups) < 2:
            continue

        # A constant feature (no variance within/across groups) cannot be
        # tested for group difference and crashes scipy's tests — skip it.
        if np.std(np.concatenate(groups)) == 0:
            continue

        if method == "anova":
            stat, p = sps.f_oneway(*groups)
            test = "anova"
        elif method == "kruskal":
            stat, p = sps.kruskal(*groups)
            test = "kruskal"
        else:  # auto
            normal = True
            for g in groups:
                if len(g) > 5000:
                    normal = False
                    break
                if sps.shapiro(g).pvalue <= 0.05:
                    normal = False
                    break
            if normal and len(groups) >= 2 and sps.levene(*groups).pvalue > 0.05:
                stat, p = sps.f_oneway(*groups)
                test = "anova"
            else:
                stat, p = sps.kruskal(*groups)
                test = "kruskal"

        if p < 0.001:
            stars = "***"
        elif p < 0.01:
            stars = "**"
        elif p < 0.05:
            stars = "*"
        else:
            stars = "ns"
        rows.append((col, test, stat, p, stars))

    res = pd.DataFrame(rows, columns=["feature", "test", "statistic",
                                      "p_value", "significance_stars"])
    res["significant"] = res["p_value"] < 0.05
    res = res.sort_values("p_value").reset_index(drop=True)
    res = res[["feature", "test", "statistic", "p_value",
               "significant", "significance_stars"]]

    fig, ax = plt.subplots(figsize=(10, max(0.35 * len(res), 4)))
    colors = [CB_PALETTE[2] if s != "ns" else "#999999"
              for s in res["significance_stars"]]
    ax.barh(res["feature"][::-1], -np.log10(res["p_value"])[::-1],
            color=colors[::-1])
    ax.axvline(-np.log10(0.05), color="red", ls="--", lw=1, label="p=0.05")
    ax.axvline(-np.log10(0.01), color="orange", ls="--", lw=1, label="p=0.01")
    ax.axvline(-np.log10(0.001), color="green", ls="--", lw=1, label="p=0.001")
    ax.set_xlabel("-log10(p-value)")
    ax.set_title("Group-Difference Significance (per feature)")
    ax.legend(fontsize=8)
    plt.tight_layout()
    paths = save_figures(fig, save_figure_dir, save_figure_name, formats)

    os.makedirs(save_figure_dir, exist_ok=True)
    csv_path = os.path.join(save_figure_dir, f"{save_figure_name}.csv")
    res.to_csv(csv_path, index=False)

    r = _as_result(paths)
    r["table"] = os.path.abspath(csv_path)
    return r


# ---------------------------------------------------------------------------
# Type-consistency bar chart (data-exploration: per-column string-cell rate)
# ---------------------------------------------------------------------------

C_STRING = "#D55E00"    # vermillion = non-numeric string cell


def type_bar(data_path, out_dir, formats=("png", "pdf", "svg")) -> dict:
    """Render the per-column type-consistency bar chart.

    Every column gets a horizontal bar whose length is the fraction of its
    cells that do NOT parse as a number (string-cell rate). The table is read
    in streaming chunks (constant memory), so it scales to 1 GB+ CSV / CSV.GZ
    files; Excel is loaded in full (no chunked reader, rare at that scale).
    Returns ``{fmt: path}`` for every requested format, or ``{}`` when no
    column carries any string cell.
    """
    p = str(data_path)
    low = p.lower()
    if low.endswith((".xlsx", ".xls")):
        df = read_table(p, keep_default_na=False, dtype="string")
        cols = list(df.columns)
        n_rows = len(df)
        string_counts = {c: int(pd.to_numeric(df[c].str.strip(),
                                              errors="coerce").isna().sum())
                         for c in cols}
    else:
        cols = list(pd.read_csv(p, nrows=0, keep_default_na=False,
                                dtype="string").columns)
        n_rows = 0
        string_counts = {c: 0 for c in cols}
        reader = pd.read_csv(p, chunksize=200_000, keep_default_na=False,
                             dtype="string")
        for chunk in reader:
            n_rows += len(chunk)
            for c in cols:
                coerced = pd.to_numeric(chunk[c].str.strip(), errors="coerce")
                string_counts[c] += int(coerced.isna().sum())

    items = [(c, string_counts[c] / n_rows) for c in cols if string_counts[c] > 0]
    if not items:
        return {}
    items.sort(key=lambda kv: kv[1])
    names = [sanitize_label(c) for c, _ in items]
    rates = [r * 100.0 for _, r in items]

    apply_publication_style()
    n = len(items)
    fig, ax = plt.subplots(figsize=(10, max(0.42 * n, 3)))
    ax.barh(range(n), rates, color=C_STRING, height=0.7)
    ax.set_yticks(range(n))
    ax.set_yticklabels(names, fontsize=9)
    ax.set_xlabel("String-cell rate (%)", fontsize=11)
    ax.set_xlim(0, max(rates) * 1.18)
    for i, r in enumerate(rates):
        ax.text(r + max(rates) * 0.01, i, f"{r:.1f}%", va="center",
                fontsize=8, color=MUTED)
    ax.set_title(
        f"Per-column string-cell rate \u2014 {n}/{len(cols)} columns have "
        f"\u22651 string cell", fontsize=11, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", color=GRID_COLOR, linewidth=0.8)
    ax.set_axisbelow(True)
    plt.tight_layout()
    paths = save_figures(fig, out_dir, "type_bar", formats)
    plt.close(fig)
    return paths


# Public entry-point map (used by aki_agent.tools.registry).
_plot = {
    "balance_ratio": plot_balance_ratio,
    "feature_importance": plot_feature_importance,
    "feature_importance_subtasks": plot_feature_importance_subtasks,
    "correlation": plot_correlation,
    "distribution_grid": plot_distribution_grid,
    "grouped_box": plot_grouped_box,
    "regression_scatter": plot_regression_scatter,
    "normality_tests": plot_normality_tests,
    "group_difference_tests": plot_group_difference_tests,
    "type_bar": type_bar,
}
