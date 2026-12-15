# Missing-Value Handling

This module groups everything related to missing values in a feature table.
It currently covers **diagnosis** — assessing missingness before any cleaning
or modelling — with **imputation** to be added later. Three diagnosis
capabilities are covered so far. `profile_types` scans a **raw, uncleaned**
table and classifies each column by value type — an `empty` column (every
cell blank) is the strongest missingness signal at the type level.
`missingness_matrix` builds the 0/1 missing-value indicator matrix and scores,
per partially-missing column, how predictable its missingness is from the
other numeric features (a shadow-matrix / MAR signal). `littles_mcar` runs
Little's MCAR test (Little, 1988) to judge whether the data can be assumed
Missing Completely At Random. All three read the table without modifying it.

---

## profile_types

### Task

Scan a raw feature table (CSV, CSV.GZ or XLSX) and return a JSON report of
per-column data-type statistics. The table is never modified.

`profile_types` is an interface for STATISTICS OF FEATURE DATA TYPES: it only
observes how each value is TYPED, never what it semantically means. It:

1. Reads the table as raw strings — every original value is preserved verbatim,
   so a `None` string stays the literal string `"None"`.
2. Tries to parse every cell as a number with `pandas.to_numeric`.
3. Classifies each column as `numeric` / `string` / `mixed` / `empty` by the
   parse outcome.
4. Reports the full value distribution of every string cell, so the agent can
   interpret each feature's typing for itself (a category label, a
   unit-suffixed number to clean, ...).

A column classified `empty` (every cell blank) is, at the type level, a fully
missing column — a primary input to missing-value diagnosis.

### Input

| Param | Type | Required | Description |
|-------|------|----------|-------------|
| `data_path` | path | Yes | Input table: `.csv`, `.csv.gz` or `.xlsx`/`.xls` (header row; CSV inputs comma-separated) |
| `columns` | JSON list / CSV | No | Restrict profiling to these columns; omit for all columns |
| `out_dir` | path | No | If set, also writes the report to `<out_dir>/profile.json` |
| `max_string_values` | int | No (default `50`) | Cap on distinct string values listed in `string_value_distribution` per column; beyond it the map is truncated and `string_distribution_truncated` is set |
| `plot` | bool | No (default `false`) | When `true` (and `out_dir` is set), render the per-column type-consistency bar chart (string-cell rate per column) |
| `formats` | CSV str | No (default `png,pdf,svg`) | Figure formats to emit for the bar chart when `plot=True` |

**Data structure — `data_path`**: a table file — `.csv`, `.csv.gz`
(gzip-compressed CSV) or `.xlsx`/`.xls` (Excel). Header row required; CSV inputs
are comma-separated. One row per sample. Mixed numeric and categorical columns
are supported. Identifier and target columns can be excluded via `columns`.

**Parameter effects**

- `columns` narrows the scope; omit it to profile the whole table. A `columns`
  entry that is not an actual column name is silently skipped.
- Numeric detection uses `pandas.to_numeric(errors="coerce")`, so an
  already-numeric column short-circuits to numeric and reports no string cells.

### Output

Returns a JSON report (and writes `<out_dir>/profile.json` when `out_dir` is
set). Top-level keys:

| Field | Meaning |
|-------|---------|
| `summary` | Type-grouped column lists + total string-cell count (see below) |
| `columns` | Per-column reports (see below) |
| `figure` | When `plot=True`, `{"name": "type_bar", "paths": {fmt: abs_path}}` |
| `report_path` | When `out_dir` is set, absolute path of the written `profile.json` |

**`summary`**

| Field | Meaning |
|-------|---------|
| `columns_numeric` | Columns where every cell parses as a number |
| `columns_string` | Columns where no cell parses as a number (categorical / text) |
| `columns_mixed` | Columns where numeric and string cells coexist |
| `total_string_cells` | String cells across all profiled columns |

**`columns[]`** (one object per profiled column)

| Field | Meaning |
|-------|---------|
| `name` | Column name |
| `n_total` | Row count |
| `n_numeric` / `n_string` | Cells that parse as a number vs do not |
| `inferred_kind` | `numeric`, `string`, `mixed`, or `empty` |
| `string_value_distribution` | `value -> count` over non-numeric cells (sorted by count, capped by `max_string_values`) |
| `string_distribution_truncated` | `true` when distinct non-numeric values exceed `max_string_values` |
| `sample_numeric_values` | A few parsed numeric values for context |

**Downstream** — the agent reads `string_value_distribution` to decide, per
column, what each string means. Cells that need cleaning can be located by value
and re-exported; only paths are shared between skills, not content.

### Details

- A cell is **numeric** iff `pandas.to_numeric` parses it; everything else is a
  **string** cell. This makes the detection pattern-agnostic: any un-parseable
  numeric-looking cell (unit suffix, `±`/`+/-`, comparator, Unicode minus, stray
  letters, thousands comma) surfaces as a string cell in a numeric-dominant
  column.
- `inferred_kind` is `empty` when every cell is blank — i.e. a fully missing
  column at the type level.
- `inferred_kind` is `mixed` only when both `n_numeric > 0` and `n_string > 0`.
  Pure numeric and pure categorical/text columns are therefore `numeric` and
  `string` respectively — never `mixed`.
- The optional bar chart (`plot=True`) reads the table in streaming chunks and
  plots the string-cell rate of every column, so the figure and the JSON report
  never disagree about which columns carry string cells — and the memory cost
  stays constant even at 1 GB+ CSV / CSV.GZ.
- The table is read with `keep_default_na=False`, so `"None"`, `"NA"`, `""`
  etc. are preserved as literal strings — the agent, not this skill, interprets
  what each string denotes in a given column's context.

### Examples

**Profile a whole raw sheet (numeric/string split + string distributions):**
```
profile_types(data_path="<ds>/PROT_Data.xlsx", out_dir="<ds>/profile_out")
```
What it surfaces: numeric columns stay grey; a surface-modification column shows
`"None"` (count N) in `string_value_distribution` — the agent interprets this as
a categorical label; a size column polluted with `value±std` or `12 nm` shows
those forms as string cells, flagging rows to clean.

**Profile only the feature columns (skip id / target):**
```
profile_types(data_path="<ds>/raw.csv",
              columns=["SizeTEM (nm)","SizeDLS (nm)","PDI","Zeta potential"])
```

**See more distinct string values per column:**
```
profile_types(data_path="<ds>/raw.csv", max_string_values=100)
```

**Also render the per-column type-consistency bar chart:**
```
profile_types(data_path="<ds>/PROT_Data.xlsx", out_dir="<ds>/profile_out",
              plot=True, formats="png,svg")
```
What it surfaces: a horizontal bar per column whose length is the string-cell
rate (`#D55E00`). Numeric-only columns (rate 0) are omitted, so only columns
that carry string cells appear — a quick read of which features need cleaning.

### Errors

| Condition | Error |
|-----------|-------|
| `data_path` omitted / unsupported format | file-not-found, or `ValueError: unsupported table format` (supported: .csv, .csv.gz, .xlsx, .xls) |
| `columns` lists a non-existent column | silently skipped (no error) |

---

## missingness_matrix

### Task

Build the missing-value indicator matrix for a table and (optionally) score how
predictable each column's missingness is from the other numeric features.

The indicator matrix `M` has the same shape as the table: `M[i, j] = 1` when
cell `(i, j)` is missing (NaN), `0` otherwise. Every column is classified
`complete` (0 missing), `partial` (some missing), or `all_missing` (every cell
missing) by its missing count, and an `overall_missing_rate` is reported.

When `compute_predictability=true` (default), each `partial` column is scored by
fitting a logistic-regression classifier that predicts the column's
missingness indicator from the other numeric columns (median-imputed). The
returned ROC-AUC — the **shadow-matrix / MAR signal** — says whether missingness
looks random or systematic:

- `missingness_auc ≈ 0.5` → missingness is nearly random; MCAR cannot be ruled
  out on this evidence.
- `missingness_auc > 0.7` → missingness is predictable from other features
  (likely MAR or MNAR).
- `missingness_auc > 0.9` → strong, systematic missingness.

The table is read with default NA handling (standard tokens like `""`, `NA`,
`NaN` become NaN, so they count as missing), and is never modified.

### Input

| Param | Type | Required | Description |
|-------|------|----------|-------------|
| `data_path` | path | Yes | Input table: `.csv`, `.csv.gz` or `.xlsx`/`.xls` (header row; CSV inputs comma-separated) |
| `columns` | JSON list / CSV | No | Restrict to these columns; omit for all columns |
| `out_dir` | path | No | If set, write `<out_dir>/missing_matrix.csv` (0/1 indicator matrix); also `<out_dir>/missingness_predictability.csv` when `compute_predictability=true` |
| `compute_predictability` | bool | No (default `true`) | Fit the per-column missingness-predictability logistic model (requires ≥1 numeric predictor column) |

**Data structure — `data_path`**: a table file — `.csv`, `.csv.gz` or
`.xlsx`/`.xls`. Header row required; CSV inputs are comma-separated. One row per
sample. Mixed numeric and categorical columns are supported — the indicator
matrix covers every column, while the predictability model uses only numeric
columns as predictors.

### Output

Returns a JSON report. Top-level keys:

| Field | Meaning |
|-------|---------|
| `summary` | Row/column counts, `total_cells`, `total_missing`, `overall_missing_rate`, and per-class column tallies (see below) |
| `columns` | Per-column report (see below) |
| `matrix_path` | When `out_dir` is set, absolute path of the written `missing_matrix.csv` |
| `missingness_predictability` | When `compute_predictability=true` and ≥1 numeric predictor exists: list of `{column, missing_rate, missingness_auc}` sorted by AUC descending |
| `predictability_path` | When `out_dir` is set and the list above is non-empty, absolute path of `missingness_predictability.csv` |

**`summary`**

| Field | Meaning |
|-------|---------|
| `n_rows` / `n_cols` | Table dimensions |
| `total_cells` | `n_rows × n_cols` |
| `total_missing` | Count of missing cells |
| `overall_missing_rate` | `total_missing / total_cells` |
| `n_complete` / `n_partial` / `n_all_missing` | Column tallies by missingness kind |

**`columns[]`** (one object per column)

| Field | Meaning |
|-------|---------|
| `name` | Column name |
| `missing_count` | Number of missing cells |
| `missing_rate` | `missing_count / n_rows` |
| `kind` | `complete`, `partial`, or `all_missing` |

**`missingness_predictability[]`** (one object per `partial` column, when computed)

| Field | Meaning |
|-------|---------|
| `column` | Column whose missingness was modelled |
| `missing_rate` | That column's missing rate |
| `missingness_auc` | ROC-AUC of predicting its missingness from other numeric columns; `null` when the target collapses to one class after subsetting |

### Details

- The indicator matrix is written as a headerless-in-columns CSV of `0`/`1`
  (one row per sample, one column per table column) — suitable for direct
  downstream use (e.g. as a shadow-matrix feature set) without re-parsing.
- `compute_predictability` needs at least one numeric **predictor** column
  (any numeric column other than the target). When none exist, the
  `missingness_predictability` key is simply omitted (not an error).
- Predictor columns are median-imputed inside the model only; the input table
  is never written back.
- `missingness_auc` above ~0.7 is a practical flag that missingness is
  informative — pair it with `littles_mcar` for a formal MCAR assessment.

### Examples

**Full missingness report + indicator-matrix CSV:**
```
missingness_matrix(data_path="<ds>/features.csv", out_dir="<ds>/missing_out")
```
→ `summary` (overall missing rate + per-class tallies), `columns[]` (per-column
missing count / rate / kind), `missingness_predictability[]` (AUC per partial
column, sorted desc), and the two CSVs under `<ds>/missing_out`.

**Only the indicator matrix, skip the predictability model:**
```
missingness_matrix(data_path="<ds>/features.csv", out_dir="<ds>/missing_out",
                    compute_predictability=false)
```
→ `summary` + `columns[]` + `missing_matrix.csv` only (lighter; no sklearn fit).

**Restrict to a feature subset:**
```
missingness_matrix(data_path="<ds>/features.csv",
                   columns=["SizeTEM (nm)","PDI","Zeta potential"])
```

### Errors

| Condition | Error |
|-----------|-------|
| `data_path` omitted / unsupported format | file-not-found, or `ValueError: unsupported table format` (supported: .csv, .csv.gz, .xlsx, .xls) |
| `compute_predictability=true` but no numeric predictor column | not an error — `missingness_predictability` is omitted from the result |
| `scikit-learn` not installed | `ImportError` from the lazy import (install the skill dependency) |

---

## littles_mcar

### Task

Run Little's MCAR test (Little, 1988, JASA) on the numeric columns.

The test assesses the null hypothesis **H0: data are Missing Completely At
Random (MCAR)** against **H1: data are not MCAR** (i.e. MAR or MNAR). Only
numeric columns with *partial* missingness (some observed, some missing) enter
the test; fully-observed and fully-missing columns are excluded.

Algorithm:
1. Group rows by their missingness pattern (which cells are observed).
2. Estimate the multivariate-normal mean/Σ under MCAR via an EM algorithm
   (mean-impute missing cells conditional on observed ones).
3. For each pattern, accumulate the sample-size-weighted squared Mahalanobis
   discrepancy between the pattern's observed means and the EM means. The sum
   is `chi2_statistic`.
4. `df` = (sum of observed-variable counts across patterns) − (number of
   variables), floored at 1.
5. `p_value = 1 − Chi2.cdf(chi2_statistic, df)`.

A small `p_value` (e.g. < 0.05) **rejects MCAR** — missingness depends on
observed or unobserved values (likely MAR/MNAR). A per-variable t-test addendum
(`per_variable_tests`) compares other variables' means between the observed and
missing subsets of each partially-missing column. The table is never modified.

### Input

| Param | Type | Required | Description |
|-------|------|----------|-------------|
| `data_path` | path | Yes | Input table: `.csv`, `.csv.gz` or `.xlsx`/`.xls` (header row; CSV inputs comma-separated) |
| `numeric_only` | bool | No (default `true`) | Keep only numeric columns before testing (the test assumes multivariate normality) |

**Data structure — `data_path`**: a table file — `.csv`, `.csv.gz` or
`.xlsx`/`.xls`. Header row required; CSV inputs are comma-separated. One row per
sample. When `numeric_only=true` (default) only numeric columns are used; a raw
mixed table is fine — categorical/string columns are dropped before testing.

### Output

Returns a JSON report. When at least one column has partial missingness:

| Field | Meaning |
|-------|---------|
| `tested` | `true` |
| `chi2_statistic` | The accumulated discrepancy (Little's D²) |
| `df` | Degrees of freedom |
| `p_value` | `1 − Chi2.cdf(chi2_statistic, df)` |
| `significant` | `true` when `p_value < 0.05` |
| `n_valid_columns` | Number of partially-missing numeric columns used |
| `n_patterns` | Number of distinct missingness patterns among the rows |
| `interpretation` | Plain-language conclusion |
| `per_variable_tests` | List of `{column, t_test_pval, mean_observed, mean_missing}` (see below) |

When **no** column has partial missingness, the test has nothing to run:

| Field | Meaning |
|-------|---------|
| `tested` | `false` |
| `reason` | Why the test was skipped (not an error) |
| `n_valid_columns` | `0` |
| `per_variable_tests` | `[]` |

**`per_variable_tests[]`** — sorted by `t_test_pval` ascending. For each
partially-missing column, the first other variable with enough observed and
missing values is compared between the observed subset and the missing subset
of that column.

| Field | Meaning |
|-------|---------|
| `column` | The partially-missing column being examined |
| `t_test_pval` | Welch t-test p-value for mean difference of the comparison variable |
| `mean_observed` | Mean of the comparison variable where the column is observed |
| `mean_missing` | Mean of the comparison variable where the column is missing |

### Details

- `numeric_only=true` (default) is recommended: the test assumes multivariate
  normality, so non-numeric columns are dropped before testing.
- A non-significant result (`p_value ≥ 0.05`) does **not prove** MCAR — it only
  fails to reject it. Combine with `missingness_matrix`'s AUC for a fuller read.
- `chi2_statistic` is floored to a non-negative value; when it is ≤ 0 (patterns
  already agree with the EM estimate) `p_value` is reported as `1.0`.
- `per_variable_tests` is a quick directional probe (one comparison variable per
  column), not a multiple-comparison-corrected panel.

### Examples

**Test a feature matrix for MCAR:**
```
littles_mcar(data_path="<ds>/features.csv")
```
→ e.g. `chi2_statistic=42.17, df=18, p_value=0.0008, significant=true` with
`interpretation: "Reject MCAR -> data are NOT MCAR (likely MAR or MNAR)"`, plus
`per_variable_tests` flagging which columns' missingness tracks another variable.

**Force all columns (incl. non-numeric) into the test:**
```
littles_mcar(data_path="<ds>/features.csv", numeric_only=false)
```
→ Non-numeric columns are coerced to numeric where possible; use only when the
table is already a clean numeric matrix.

**No partial missingness (nothing to test):**
```
littles_mcar(data_path="<ds>/complete_table.csv")
```
→ `{tested: false, reason: "No columns with partial missingness ...",
n_valid_columns: 0, per_variable_tests: []}`. Not an error.

### Errors

| Condition | Error |
|-----------|-------|
| `data_path` omitted / unsupported format | file-not-found, or `ValueError: unsupported table format` (supported: .csv, .csv.gz, .xlsx, .xls) |
| No numeric column (with `numeric_only=true`) and no partial missingness | not an error — `tested=false` with a `reason` |
| `scipy` not installed | `ImportError` from the lazy import (install the skill dependency) |

### Fix note (v0.2.2)

`littles_mcar` 的 EM 初始化现在对所有单元格缺失的行按当前均值填充，并对条件协方差求逆改为岭正则求解；少量缺失（3–4 格）且存在全缺失行时不再把 NaN 传播进均值/协方差，避免 `linalg.inv` 报 `array must not contain infs or NaNs`。
