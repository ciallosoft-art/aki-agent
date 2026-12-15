# Feature Importance

Compute and visualize mutual information (MI) between features and target.
Two endpoints: single-target ranking and multi-subtask aggregated ranking.

---

## viz_feature_importance

### Task

Compute mutual information between every numeric feature and a single target,
then render a horizontal bar chart of the top-N features ranked by MI score
(descending). The `task_type` controls how MI is discretised
(classification bins by class label; regression bins by quantile).
`random_state` fixes the seed for reproducible scores. MI has no fixed upper
bound — compare scores within the same call, not across datasets. Also writes
a CSV of per-feature MI scores for downstream feature selection.

### Input

| Param | Type | Required | Description |
|-------|------|----------|-------------|
| `X_path` | path | Yes | Feature matrix CSV |
| `y_path` | path | When `separate_y=true` | Target CSV (first column used) |
| `separate_y` | bool | No (default `true`) | `true`: target from `y_path`; `false`: target is `y_col` inside `X_path` |
| `y_col` | str | When `separate_y=false` | Column name for target within `X_path` |
| `task_type` | str | Yes | `"classification"` or `"regression"` |
| `top_n` | int | No (default `10`) | Number of top features to display |
| `random_state` | int | No (default `1412`) | Seed for MI estimator |
| `title` | str | No | Override auto-generated title |

**Data structure — `X_path`**: CSV with header row, comma-separated. One row
per sample. All columns must be numeric (int/float). Row count must match
`y_path`.

**Data structure — `y_path`**: CSV with header row. One row per sample. First
column = target. Classification: integer labels. Regression: continuous
float. When `separate_y=false`: `y_col` names the target column inside
`X_path`, auto-dropped from X.

`random_state` ensures reproducible MI scores across calls. MI ranges from 0
(no relationship) upward with no fixed upper bound — compare scores
relatively within the same call rather than across different datasets.

### Output

- `{name}.png|pdf|svg` — horizontal bar chart, top-N features by MI score
  (sorted descending).
- `{name}.csv` — columns: `feature` (str), `importance` (float).

### Examples

**Normal usage — classification MI**:
```
viz_feature_importance(X_path="<workspace>/<dataset>/X.csv",
                       y_path="<workspace>/<dataset>/y.csv",
                       task_type="classification", top_n=15)
```
→ Top-15 features ranked by MI score, horizontal bar chart + CSV.

**Wrong file format — non-numeric features**:
```
viz_feature_importance(X_path="<workspace>/<dataset>/metadata.csv",
                       y_path="<workspace>/<dataset>/y.csv")
```
→ `ValueError: feature matrix must contain only NUMERIC columns, but these are non-numeric: [...]`
→ Cause: `X_path` contains string/categorical columns. MI requires numeric
data — select only numeric feature columns or pre-encode categoricals first.

**Missing interdependent parameter**:
```
viz_feature_importance(X_path="<workspace>/<dataset>/data.csv", separate_y=False)
```
→ `ValueError: y_col is required when separate_y=false`
→ Cause: `separate_y=false` tells the server to find the target inside `X_path`,
but `y_col` was not provided — the server doesn't know which column to use.

**Row count mismatch**:
```
viz_feature_importance(X_path="<workspace>/<dataset>/X_100.csv",
                       y_path="<workspace>/<dataset>/y_200.csv")
```
→ `ValueError` — row counts don't match.
→ Cause: X has 100 rows, y has 200 rows. The MI computation requires
one-to-one correspondence between X rows and target values.

### Errors

| Symptom | Cause | Action |
|---------|-------|--------|
| `feature matrix contains non-numeric columns` | X has categorical/string columns | Drop or encode non-numeric columns |
| `y_col is required when separate_y=false` | Missing target column name | Pass `y_col` |
| All-zero MI scores | Target may be constant or random | Check target distribution first |
| Row count mismatch | X and y have different number of rows | Align the two files |

---

## viz_feature_importance_subtasks

### Task

For datasets with many parallel subtask targets sharing one feature set
(e.g. 178 protein columns in ProtCrown, each a separate classification or
regression target), compute MI per subtask and aggregate across them. The
result is a single bar chart ranking features by their mean (or median) MI
across all subtasks, with error bars showing ±1 SD. `feature_cols` must be
explicitly listed — they are never matched by `subtask_glob`, preventing
data leakage. Use `exclude_zero_target=true` for zero-inflated regression
targets to drop zero rows before MI. The full per-subtask MI matrix is
written as a CSV.

### Input

| Param | Type | Required | Description |
|-------|------|----------|-------------|
| `data_path` | path | Yes | Wide CSV with features + all subtask target columns |
| `feature_cols` | str | Yes | Comma-separated feature column names (never treated as targets) |
| `subtask_glob` | str | Yes | fnmatch glob for subtask target columns (e.g. `"type_*"`, `"rpa_*"`) |
| `task_type` | str | Yes | `"classification"` or `"regression"` |
| `top_n` | int | No (default `10`) | Number of top features to display |
| `random_state` | int | No (default `1412`) | Seed for MI estimator |
| `exclude_zero_target` | bool | No (default `false`) | For regression: drop rows where subtask target == 0 |
| `aggregate` | str | No (default `"mean"`) | `"mean"` or `"median"` across per-subtask MI |
| `title` | str | No | Override auto-generated title |

**Data structure — `data_path`**: CSV with header row, comma-separated. One
row per sample. Contains feature columns (named in `feature_cols`) AND
subtask target columns (matched by `subtask_glob`). Feature columns must be
numeric. Subtask targets: integer for classification, continuous float for
regression.

`feature_cols` is explicitly listed — never treated as targets (no leakage).
`subtask_glob` selects targets by fnmatch pattern. For zero-inflated
regression targets: `exclude_zero_target=true` drops zero rows before MI.

### Output

- `{name}.png|pdf|svg` — horizontal bar chart with error bars (MI mean ± 1 SD
  across subtasks), top-N features.
- `{name}.csv` — matrix: rows = features, columns = subtask names, values =
  per-subtask MI. Additional `mean` and `std` columns appended.

### Examples

**Normal usage — multi-protein classification**:
```
viz_feature_importance_subtasks(data_path="<workspace>/<dataset>/all.csv",
                                feature_cols="feat_a,feat_b,feat_c,feat_d",
                                subtask_glob="type_*", task_type="classification",
                                aggregate="median")
```
→ Top-N features ranked by median MI across all `type_*` columns, with error
bars showing ±1 SD.

**Normal usage — zero-inflated RPA regression**:
```
viz_feature_importance_subtasks(data_path="<workspace>/<dataset>/all.csv",
                                feature_cols="feat_a,feat_b",
                                subtask_glob="rpa_*", task_type="regression",
                                exclude_zero_target=True)
```
→ MI computed only on non-zero rows per subtask; `exclude_zero_target` prevents
zero-inflation from dominating the MI signal.

**Glob mismatch — no columns matched**:
```
viz_feature_importance_subtasks(data_path="<workspace>/<dataset>/all.csv",
                                feature_cols="feat_a,feat_b",
                                subtask_glob="nonexistent_*")
```
→ `ValueError` — no subtask columns found.
→ Cause: `subtask_glob="nonexistent_*"` matches zero columns in `data_path`.
fnmatch patterns must match actual column names — verify with `grep` or
check the CSV header.

**Leakage — feature_cols overlaps with subtask_glob**:
```
viz_feature_importance_subtasks(data_path="<workspace>/<dataset>/all.csv",
                                feature_cols="type_a,type_b",
                                subtask_glob="type_*")
```
→ `ValueError` — `feature_cols` overlaps with subtask target columns.
→ Cause: `type_a` and `type_b` are listed in both `feature_cols` (treated as X)
and matched by `subtask_glob` (treated as targets). This creates data leakage —
the feature set and target set must be disjoint.

### Errors

| Symptom | Cause | Action |
|---------|-------|--------|
| No matching subtask columns | `subtask_glob` matches nothing | Verify glob against column names |
| `feature_cols` overlaps with `subtask_glob` | Feature column matched as target (leakage) | Ensure `feature_cols` and `subtask_glob` are disjoint |
| Non-numeric feature col | A `feature_cols` entry has string type | Encode or drop non-numeric features |
