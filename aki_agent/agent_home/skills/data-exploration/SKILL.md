---
name: data-exploration
description: Exploratory data analysis of a tabular dataset with the mcp__aki__ EDA tools — preview, column types, missingness (matrix, Little's MCAR), target balance, mutual-information importance, correlation heatmap, distribution grids, grouped box plots, normality and group-difference tests. Use before modelling or whenever the user asks to explore, describe or visualise a dataset.
---

# Data exploration (from 作业2 `data-exploration`)

All tools are called as `mcp__aki__<tool>`. Paths are workspace-relative (e.g. `uploads/data.csv`);
outputs are written automatically to `outputs/<tool>/` — you only choose the file stem with `name`.

| Goal | Tool | Key arguments |
|---|---|---|
| What files exist | `list_files` | `subdir` |
| First look | `preview_table` | `data_path`, `n_preview` |
| Column types (numeric/string/mixed) | `profile_types` | `data_path`, `plot=true` for a bar chart |
| Missingness | `missingness_matrix`, `littles_mcar` | `data_path` |
| Target balance | `viz_balance_ratio` | `target_path`, `y_col`, `task_type` |
| Feature ranking (mutual information) | `viz_feature_importance` | `X_path`, `y_col`, `top_n`, `features` |
| Correlation heatmap | `viz_correlation` | `X_path`, `features`, `method` |
| Distributions | `viz_distribution_grid` | `X_path`, `features`, `kind` |
| Per-class comparison | `viz_grouped_box`, `viz_group_difference_tests` | `X_path`, `y_col` |
| Regression target | `viz_regression_scatter` | `X_path`, `y_col` |
| Normality | `viz_normality_tests` | `X_path`, `features` |

Rules:
1. Start with `list_files` and `preview_table`; identify the target column, ID columns and non-numeric columns.
2. Feature tools need numeric columns only. If the table has text/ID columns, pass `features` (comma-separated numeric columns). The target column is removed automatically when given as `y_col`.
3. When the target lives in a separate file, pass `y_path` instead of `y_col` (its first column is used).
4. Report the actual numbers returned (rates, p-values, top features) and show figures with `![...](outputs/...png)`.

Detailed parameter notes from the original 作业2 skill are in `references/` (their `out_dir` and absolute-path
conventions do not apply here: outputs are always `outputs/<tool>/` and paths are workspace-relative).
