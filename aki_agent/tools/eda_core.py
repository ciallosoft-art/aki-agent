"""data-exploration — core type-profiling logic.

Scans a raw table and REPORTS per-column value TYPES WITHOUT modifying anything.

This module is an interface for STATISTICS OF FEATURE DATA TYPES: it only
observes how each value is TYPED, never what it SEMANTICALLY means. The same
raw string may be a categorical label in one feature and a numeric-with-unit
token in another, so interpretation is left entirely to the calling agent.
Concretely the profiler:

  1. Reads the table as raw strings (every original value is preserved verbatim).
  2. Tries to parse every cell as a number with ``pandas.to_numeric``.
  3. Classifies each column as numeric / string / mixed / empty by the parse
     outcome.
  4. Reports the full value distribution of every string cell, so the agent can
     interpret each feature's typing for itself.

Two signals are reported per column:

  * inferred_kind — dominant type among the column's cells:
      - ``numeric`` : every cell parses as a number
      - ``string``  : no cell parses as a number (a categorical / text column)
      - ``mixed``   : both numeric and non-numeric cells coexist
      - ``empty``   : every cell is blank (no value at all)
  * string_value_distribution — value -> count over all cells that did NOT
    parse as a number (truncated to ``max_string_values``). This is the raw
    material the agent uses to interpret each feature's typing.

Numeric detection uses ``pandas.to_numeric(errors="coerce")`` so it is fully
vectorised and dtype-aware (already-numeric columns short-circuit to numeric).
"""

from __future__ import annotations

from pathlib import Path
import gzip
from collections import Counter

import pandas as pd

from .common.data import read_table, save_json


def _read_raw(data_path: str) -> "pd.DataFrame":
    """Read the table as raw strings, preserving every original value.

    ``keep_default_na=False`` stops pandas from silently turning ``"None"``,
    ``"NA"``, ``""``, etc. into NaN — those are legitimate string values that
    the agent must be allowed to interpret per feature. ``dtype="string"``
    keeps every column comparable so the number-parse step is uniform across
    numeric and text columns.
    """
    return read_table(data_path, keep_default_na=False, dtype="string")


def _count_rows(data_path: str) -> int:
    """Count data rows (excluding the header) without loading the file.

    Streams line-by-line for CSV / CSV.GZ (O(1) memory, fast even at 1 GB+),
    and uses openpyxl's row count for Excel. May over-count when a quoted CSV
    field embeds a literal newline — acceptable for a preliminary peek.
    """
    p = str(data_path)
    low = p.lower()
    if low.endswith((".xlsx", ".xls")):
        from openpyxl import load_workbook
        wb = load_workbook(p, read_only=True)
        try:
            ws = wb.active or wb.worksheets[0]
            n = (ws.max_row or 0) - 1
        finally:
            wb.close()
        return max(n, 0)
    if low.endswith(".csv.gz"):
        opener = lambda: gzip.open(p, "rt", encoding="utf-8",
                                   errors="replace", newline="")
    else:
        opener = lambda: open(p, "r", encoding="utf-8",
                              errors="replace", newline="")
    with opener() as f:
        return max(sum(1 for _ in f) - 1, 0)


def _accumulate_column(acc: dict, s: "pd.Series") -> None:
    """Fold one column chunk into the running ``acc`` accumulator.

    ``acc`` holds ``n_num``, ``n_str``, a ``dist`` Counter of non-numeric
    string values, and up to 5 ``samples`` numeric examples. The parse rule is
    identical to the full-table version (``pd.to_numeric`` after ``.str.strip()``),
    so chunked and non-chunked runs produce byte-identical reports.
    """
    coerced = pd.to_numeric(s.str.strip(), errors="coerce")
    m = coerced.notna()
    acc["n_num"] += int(m.sum())
    acc["n_str"] += int((~m).sum())
    non_num = s[~m].dropna()
    acc["dist"].update(non_num.tolist())
    need = 5 - len(acc["samples"])
    if need > 0:
        acc["samples"] += [_repr_cell(v) for v in coerced[m].head(need).tolist()]


class DataProfiler:
    """Profiles a raw table: per-column numeric vs string classification."""

    def profile_types(self, data_path: str, columns: list | None = None,
                      out_dir: str | None = None,
                      max_string_values: int = 50) -> dict:
        in_path = Path(data_path)
        low = str(in_path).lower()

        # Resolve target columns from a header-only read (no full load).
        header = read_table(in_path, nrows=0, keep_default_na=False,
                            dtype="string")
        all_cols = list(header.columns)
        target_cols = (all_cols if not columns
                       else [c for c in columns if c in all_cols])

        # Constant-memory accumulators — one per column.
        acc = {c: {"n_num": 0, "n_str": 0, "dist": Counter(), "samples": []}
               for c in target_cols}
        n_rows = 0

        if low.endswith((".xlsx", ".xls")):
            # No chunked reader for Excel; load in full (rare at 1 GB+ scale).
            df = _read_raw(in_path)
            n_rows = df.shape[0]
            for c in target_cols:
                _accumulate_column(acc[c], df[c])
        else:
            reader = pd.read_csv(in_path, chunksize=200_000,
                                 keep_default_na=False, dtype="string")
            for chunk in reader:
                n_rows += len(chunk)
                for c in target_cols:
                    _accumulate_column(acc[c], chunk[c])

        cols_numeric, cols_string, cols_mixed = [], [], []
        total_string = 0
        col_reports = []
        for c in target_cols:
            a = acc[c]
            n_numeric, n_string = a["n_num"], a["n_str"]
            if n_numeric > 0 and n_string > 0:
                inferred = "mixed"; cols_mixed.append(c)
            elif n_numeric > 0:
                inferred = "numeric"; cols_numeric.append(c)
            elif n_string > 0:
                inferred = "string"; cols_string.append(c)
            else:
                inferred = "empty"
            if n_string > 0:
                total_string += n_string
            distinct_string = len(a["dist"])
            distribution = dict(sorted(a["dist"].items(), key=lambda kv: -kv[1])
                                [:max_string_values])
            col_reports.append({
                "name": c,
                "n_total": n_rows,
                "n_numeric": n_numeric,
                "n_string": n_string,
                "inferred_kind": inferred,
                "string_value_distribution": distribution,
                "string_distribution_truncated": distinct_string > max_string_values,
                "sample_numeric_values": a["samples"],
            })

        report = {
            "summary": {
                "columns_numeric": cols_numeric,
                "columns_string": cols_string,
                "columns_mixed": cols_mixed,
                "total_string_cells": total_string,
            },
            "columns": col_reports,
        }

        if out_dir:
            report_path = Path(out_dir) / "profile.json"
            save_json(report, str(report_path))
            report["report_path"] = str(report_path.resolve())

        return report

    def preview_table(self, data_path: str, n_preview: int = 5) -> dict:
        """Lightweight first-look at a dataset — columns, row count, and a few
        sample rows. Deliberately cheap: the header + first ``n_preview`` rows
        are read for the sample, and the row count is a streaming line tally, so
        it scales to 1 GB+ CSV / CSV.GZ / Excel files without loading them into
        memory. The table is never modified. For full per-column type
        statistics, use :meth:`profile_types`.
        """
        in_path = Path(data_path)
        n_rows = _count_rows(in_path)
        head = read_table(in_path, nrows=n_preview, keep_default_na=False,
                          dtype="string")
        n_cols = head.shape[1]
        preview = head.fillna("").to_dict(orient="records")
        return {
            "n_rows": n_rows,
            "n_cols": n_cols,
            "columns": list(head.columns),
            "preview": preview,
            "preview_n": len(preview),
        }


    # =======================================================================
    #  Missing-value diagnosis (indicator matrix + Little's MCAR)
    # =======================================================================

    def missingness_matrix(self, data_path: str, columns: list | None = None,
                           out_dir: str | None = None,
                           compute_predictability: bool = True) -> dict:
        """Build the missing-value indicator matrix and (optionally) diagnose
        whether missingness is predictable from other features.

        The indicator matrix ``M`` has the same shape as the input table:
        ``M[i, j] == 1`` when cell ``(i, j)`` is missing (NaN), ``0`` otherwise.
        Each column is classified ``complete`` / ``partial`` / ``all_missing`` by
        its missing count. When ``compute_predictability`` is true, every
        partially-missing column is scored by fitting a logistic-regression
        classifier that predicts its missingness from the other numeric columns;
        the resulting AUC is a shadow-matrix (MAR) signal — AUC near 0.5 implies
        missingness is nearly random, AUC well above 0.5 implies it is
        systematic. The table is never modified.

        Args:
            data_path: input table (``.csv`` / ``.csv.gz`` / ``.xlsx`` / ``.xls``).
            columns: restrict to these columns; omit for all columns.
            out_dir: if set, write ``missing_matrix.csv`` (the 0/1 indicator
                matrix) and, when ``compute_predictability`` is true,
                ``missingness_predictability.csv``.
            compute_predictability: fit the per-column missingness-predictability
                logistic model (needs at least one numeric predictor column).

        Returns:
            ``{summary, columns, matrix_path?, missingness_predictability?,
            predictability_path?}``. ``summary`` holds row/column counts, the
            overall missing rate, and per-class column tallies; ``columns`` is a
            per-column report (name / missing_count / missing_rate / kind);
            ``missingness_predictability`` lists ``{column, missing_rate,
            missingness_auc}`` sorted by AUC descending.
        """
        df = read_table(data_path, columns=columns)
        cols = list(df.columns)
        n_rows, n_cols = df.shape
        M = df.isna().astype(int)

        col_reports = []
        for c in cols:
            mc = int(M[c].sum())
            if mc == 0:
                kind = "complete"
            elif mc == n_rows:
                kind = "all_missing"
            else:
                kind = "partial"
            col_reports.append({
                "name": c,
                "missing_count": mc,
                "missing_rate": round(mc / n_rows, 6) if n_rows else 0.0,
                "kind": kind,
            })

        total_cells = n_rows * n_cols
        total_missing = int(M.values.sum())
        summary = {
            "n_rows": n_rows,
            "n_cols": n_cols,
            "total_cells": total_cells,
            "total_missing": total_missing,
            "overall_missing_rate": round(total_missing / total_cells, 6)
            if total_cells else 0.0,
            "n_complete": sum(1 for r in col_reports if r["kind"] == "complete"),
            "n_partial": sum(1 for r in col_reports if r["kind"] == "partial"),
            "n_all_missing": sum(1 for r in col_reports
                                 if r["kind"] == "all_missing"),
        }

        result: dict = {"summary": summary, "columns": col_reports}

        if out_dir:
            out_dir = Path(out_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            matrix_path = out_dir / "missing_matrix.csv"
            M.to_csv(matrix_path, index=False)
            result["matrix_path"] = str(matrix_path.resolve())

        if compute_predictability:
            pred = _missingness_predictability(df, cols)
            if pred:
                pred.sort(key=lambda r: (r["missingness_auc"]
                                          if r["missingness_auc"] is not None
                                          else -1.0), reverse=True)
                result["missingness_predictability"] = pred
                if out_dir:
                    pred_path = out_dir / "missingness_predictability.csv"
                    pd.DataFrame([{
                        "column": r["column"],
                        "missing_rate": r["missing_rate"],
                        "missingness_auc": r["missingness_auc"],
                    } for r in pred]).to_csv(pred_path, index=False)
                    result["predictability_path"] = str(pred_path.resolve())

        return result

    def littles_mcar(self, data_path: str, numeric_only: bool = True) -> dict:
        """Little's MCAR test (Little, 1988, JASA).

        Tests the null hypothesis that the data are Missing Completely At Random
        (MCAR) against the alternative that they are not (MAR / MNAR). Numeric
        columns with *partial* missingness (some observed, some missing) are
        used; fully-observed and fully-missing columns are excluded.

        Algorithm:
            1. Group rows by their missingness pattern (which cells are observed).
            2. Estimate the multivariate-normal mean/covariance under MCAR via an
               EM algorithm (mean imputation of missing cells given observed ones).
            3. For each pattern, accumulate the squared Mahalanobis-style
               discrepancy between the pattern's observed means and the EM means,
               weighted by the pattern's sample size. The sum is ``chi2_statistic``.
            4. Degrees of freedom = (sum of observed-variable counts across
               patterns) - (number of variables), floored at 1.
            5. ``p_value = 1 - Chi2.cdf(chi2_statistic, df)``.

        A small ``p_value`` (e.g. < 0.05) rejects MCAR, i.e. missingness depends
        on observed or unobserved values (likely MAR/MNAR). A per-variable t-test
        addendum compares other variables' means between the observed and missing
        subsets of each partially-missing column. The table is never modified.

        Args:
            data_path: input table (``.csv`` / ``.csv.gz`` / ``.xlsx`` / ``.xls``).
            numeric_only: keep only numeric columns before testing (the test
                assumes multivariate normality).

        Returns:
            ``{tested, chi2_statistic, df, p_value, significant,
            n_valid_columns, n_patterns, interpretation, per_variable_tests}``.
            When no column has partial missingness, ``tested`` is ``False`` and a
            ``reason`` explains why (not an error).
        """
        import numpy as np
        from scipy.stats import chi2, ttest_ind
        from scipy import linalg

        df = read_table(data_path)
        if numeric_only:
            df = df.select_dtypes(include=[np.number])

        miss_counts = df.isnull().sum()
        valid_cols = miss_counts[(miss_counts > 0) & (miss_counts < len(df))
                                 ].index.tolist()
        if not valid_cols:
            return {
                "tested": False,
                "reason": ("No columns with partial missingness — every column "
                           "is either fully observed or fully missing, so "
                           "Little's MCAR test has nothing to test."),
                "n_valid_columns": 0,
                "per_variable_tests": [],
            }

        X = df[valid_cols].values.astype(float)
        n, p = X.shape
        R = (~np.isnan(X)).astype(int)
        pattern_str = ["".join(r.astype(str)) for r in R]
        unique_patterns = list(dict.fromkeys(pattern_str))
        pattern_to_idx = {pat: i for i, pat in enumerate(unique_patterns)}
        group_ids = np.array([pattern_to_idx[pat] for pat in pattern_str])
        n_patterns = len(unique_patterns)

        mu_em, Sigma_em = _em_estimate(X)

        d2 = 0.0
        df_test = 0
        for g in range(n_patterns):
            mask_g = group_ids == g
            n_g = int(mask_g.sum())
            if n_g <= 1:
                continue
            pattern = np.array([int(c) for c in unique_patterns[g]])
            obs_mask = pattern == 1
            p_obs = int(obs_mask.sum())
            if p_obs == 0:
                continue
            X_g_obs = X[mask_g][:, obs_mask]
            mu_g_obs = np.nanmean(X_g_obs, axis=0)
            mu_em_obs = mu_em[obs_mask]
            Sigma_obs = Sigma_em[np.ix_(obs_mask, obs_mask)]
            diff = mu_g_obs - mu_em_obs
            try:
                Sigma_inv = linalg.inv(Sigma_obs)
                q = float(diff @ Sigma_inv @ diff)
                if np.isfinite(q) and q > 0:
                    d2 += n_g * q
                    df_test += p_obs
            except linalg.LinAlgError:
                try:
                    Sigma_inv = linalg.pinv(Sigma_obs)
                    q = float(diff @ Sigma_inv @ diff)
                    if np.isfinite(q) and q > 0:
                        d2 += n_g * q
                        df_test += p_obs
                except Exception:
                    pass

        df_test = max(df_test - p, 1)
        if d2 <= 0 or np.isnan(d2):
            p_val = 1.0
        else:
            p_val = float(1 - chi2.cdf(d2, df_test))

        per_var = []
        for j, var in enumerate(valid_cols):
            missing = R[:, j] == 0
            if int(missing.sum()) == 0 or int(missing.sum()) == n:
                continue
            obs = ~missing
            other_vars = [k for k in range(p)
                          if k != j and R[obs, k].sum() > 1
                          and R[missing, k].sum() > 1]
            if not other_vars:
                continue
            k = other_vars[0]
            val_obs = X[obs, k][~np.isnan(X[obs, k])]
            val_miss = X[missing, k][~np.isnan(X[missing, k])]
            if len(val_obs) > 1 and len(val_miss) > 1:
                _, pv = ttest_ind(val_obs, val_miss)
                per_var.append({
                    "column": var,
                    "t_test_pval": float(pv),
                    "mean_observed": float(np.mean(val_obs)),
                    "mean_missing": float(np.mean(val_miss)),
                })
        per_var.sort(key=lambda r: r["t_test_pval"])

        return {
            "tested": True,
            "chi2_statistic": round(float(d2), 4),
            "df": int(df_test),
            "p_value": p_val,
            "significant": bool(p_val < 0.05),
            "n_valid_columns": len(valid_cols),
            "n_patterns": int(n_patterns),
            "interpretation": ("Reject MCAR -> data are NOT MCAR "
                               "(likely MAR or MNAR)"
                               if p_val < 0.05 else
                               "Cannot reject MCAR at alpha=0.05 "
                               "(data may be MCAR)"),
            "per_variable_tests": per_var,
        }


def _em_estimate(X, max_iter: int = 500, tol: float = 1e-4):
    """EM estimate of the multivariate-normal mean/covariance with missing data.

    ``X`` is an ``(n, p)`` float array with NaN at missing cells. Initialises
    from pairwise-complete means/covariances, then iterates E-step (impute
    missing cells by their conditional mean given observed cells) and M-step
    (re-estimate mean/covariance from the imputed data) until convergence or
    ``max_iter``. Returns ``(mu, Sigma)``. Heavy deps (numpy, scipy) are imported
    lazily so the module imports without them.
    """
    import numpy as np
    from scipy import linalg

    n, p = X.shape
    R = ~np.isnan(X)

    mu = np.nanmean(X, axis=0)
    Sigma = np.zeros((p, p))
    for i in range(p):
        for j in range(p):
            mask = R[:, i] & R[:, j]
            if mask.sum() > 1:
                Sigma[i, j] = np.cov(X[mask, i], X[mask, j])[0, 1]
            else:
                Sigma[i, j] = 0.0 if i != j else (
                    np.nanvar(X[:, i]) if R[:, i].any() else 1.0)
    Sigma = np.nan_to_num(Sigma, nan=0.0)
    Sigma += np.eye(p) * 1e-6

    for _ in range(max_iter):
        mu_old = mu.copy()
        Sigma_old = Sigma.copy()
        X_imp = X.copy()
        for i in range(n):
            missing = ~R[i]
            # Rows with every cell missing carry no conditional information;
            # leave them at the current mean so the M-step stays finite.
            if missing.all():
                X_imp[i, :] = mu
                continue
            if missing.any() and missing.sum() < p:
                obs = R[i]
                Sigma_mo = Sigma[np.ix_(missing, obs)]
                Sigma_oo = Sigma[np.ix_(obs, obs)]
                # Ridge-regularised solve: with few missing patterns the
                # observed covariance can be singular / near-singular, and a
                # raw inverse propagates inf/NaN into mu and Sigma.
                try:
                    n_obs = int(obs.sum())
                    cond = linalg.solve(
                        Sigma_oo + 1e-8 * np.eye(n_obs), X[i, obs] - mu[obs],
                        assume_a="sym")
                    mu_m_given_o = mu[missing] + Sigma_mo @ cond
                    if np.all(np.isfinite(mu_m_given_o)):
                        X_imp[i, missing] = mu_m_given_o
                    else:
                        X_imp[i, missing] = mu[missing]
                except linalg.LinAlgError:
                    X_imp[i, missing] = mu[missing]
        mu = np.mean(X_imp, axis=0)
        centered = X_imp - mu
        Sigma = (centered.T @ centered) / n
        if (np.max(np.abs(mu - mu_old)) < tol
                and np.max(np.abs(Sigma - Sigma_old)) < tol):
            break
    return mu, Sigma


def _missingness_predictability(df: "pd.DataFrame", cols: list) -> list:
    """Shadow-matrix missingness predictability per partially-missing column.

    For each column whose missingness is neither 0% nor 100%, fit a logistic
    regression that predicts the column's missingness indicator from the other
    numeric columns (median-imputed). The ROC-AUC is returned as
    ``missingness_auc``. AUC ~ 0.5 => missingness nearly random; AUC >> 0.5 =>
    missingness is systematic (MAR/MNAR signal). Returns a list of
    ``{column, missing_rate, missingness_auc}`` (AUC ``None`` when the target has
    a single class after subsetting). Needs at least one numeric predictor.
    """
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline
    from sklearn.metrics import roc_auc_score

    M = df.isna().astype(int)
    X_num = df.select_dtypes(include=[np.number]).copy()
    if X_num.shape[1] == 0:
        return []
    X_num = X_num.fillna(X_num.median())
    # Drop columns that are still all-NaN after the median fill (e.g. a
    # fully-missing numeric column) — they carry no signal and would break
    # the logistic fit.
    X_num = X_num.dropna(axis=1, how="all")

    results = []
    for col in cols:
        y = M[col]
        if float(y.mean()) == 0.0 or float(y.mean()) == 1.0:
            continue
        pred_cols = [c for c in X_num.columns if c != col]
        if not pred_cols:
            continue
        predictors = X_num[pred_cols]
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000)),
        ])
        pipe.fit(predictors, y)
        if len(np.unique(y)) > 1:
            auc = float(roc_auc_score(y, pipe.predict_proba(predictors)[:, 1]))
        else:
            auc = None
        results.append({
            "column": col,
            "missing_rate": round(float(y.mean()), 6),
            "missingness_auc": round(auc, 6) if auc is not None else None,
        })
    return results


def _repr_cell(val) -> str:
    """Compact string repr of a numeric cell example."""
    if isinstance(val, float) and val.is_integer():
        return str(int(val))
    return str(val)
