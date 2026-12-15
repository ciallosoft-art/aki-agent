# Correlation

Produce a masked lower-triangle correlation heatmap for the numeric feature
matrix. Supports Pearson, Spearman, and Kendall methods.

---

## viz_correlation

### Task

Compute pairwise correlations between all numeric columns and render a
lower-triangle heatmap. Each cell is colored on a coolwarm (blue-red)
diverging colormap centered at 0. The upper triangle is masked to avoid
redundancy; the diagonal is kept visible to anchor each feature's row.
The `method` parameter chooses the correlation type: Pearson for linear
relationships, Spearman (rank-based) for monotonic / non-normal data,
Kendall for small samples with ties. Also writes the full symmetric matrix
as a CSV for downstream use.

### Input

| Param | Type | Required | Description |
|-------|------|----------|-------------|
| `X_path` | path | Yes | Feature matrix CSV |
| `method` | str | No (default `"pearson"`) | `"pearson"`, `"spearman"`, or `"kendall"` |

**Data structure — `X_path`**: CSV with header row, comma-separated. One row
per sample. All columns must be numeric (int/float). At least 2 numeric
columns required (single-column produces a meaningless 1×1 heatmap).

| Method | Suitable for | Notes |
|--------|-------------|-------|
| `pearson` | Linear relationships, normal-ish data | Default; fast |
| `spearman` | Monotonic relationships, ordinal data | Rank-based, robust to outliers |
| `kendall` | Small samples, many ties | More conservative than Spearman |

### Output

- `{name}.png|pdf|svg` — lower-triangle masked heatmap. Rows = columns =
  feature names. The diagonal is kept visible to anchor each feature's row;
  cells are annotated with the correlation coefficient (2 decimals) when the
  matrix has ≤ 12 features, otherwise left blank to avoid clutter. Colormap:
  coolwarm diverging, centered at 0. Upper triangle masked.
- `{name}.csv` — full symmetric correlation matrix. Rows and columns =
  feature names, values = correlation coefficients.

### Examples

**Normal usage — Spearman for non-normal data**:
```
viz_correlation(X_path="<workspace>/<dataset>/X.csv", method="spearman")
```
→ Masked lower-triangle heatmap with rank-based coefficients.

**Wrong file format — non-numeric columns**:
```
viz_correlation(X_path="<workspace>/<dataset>/labels.csv")
```
→ `ValueError: feature matrix must contain only NUMERIC columns, but these are non-numeric: [...]`
→ Cause: `X_path` contains string/categorical columns. Correlation requires
numeric data — select only numeric feature columns or pre-encode categoricals first.

**Invalid parameter value**:
```
viz_correlation(X_path="<workspace>/<dataset>/X.csv", method="cosine")
```
→ `ValueError` — method not recognized.
→ Cause: only `"pearson"`, `"spearman"`, `"kendall"` are valid.

### Errors

| Symptom | Cause | Action |
|---------|-------|--------|
| `no numeric columns found` | X has zero numeric columns | Verify CSV contains numeric features |
| Heatmap blank / single-cell | Only one numeric column | Need ≥ 2 numeric columns |
| `method` not recognized | Invalid correlation method | Use `pearson`, `spearman`, or `kendall` |
