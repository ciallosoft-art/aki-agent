# Distribution & Group Comparison

Visualize variable distributions and compare groups. Covers the target
variable's distribution / class balance, feature univariate grids, per-class
grouped comparisons, regression scatter with fit lines, plus statistical tests
(normality, group differences).

---

## viz_balance_ratio

### Task

Read the target CSV and render a distribution chart. For classification:
count per-class samples and draw a bar chart. For regression: bin the values
into a histogram, overlay the mean (dashed line) and an n/median/stats
annotation box. The `x_scale`/`y_scale`/`cdf` parameters handle skewed or
zero-inflated data by switching to log axes or an empirical CDF view.

### Input

| Param | Type | Required | Description |
|-------|------|----------|-------------|
| `target_path` | path | Yes | CSV containing the target variable |
| `separate_y` | bool | No (default `true`) | `true`: target is first column of `target_path`; `false`: target is column `y_col` inside `target_path` |
| `y_col` | str | When `separate_y=false` | Column name for the target within `target_path` |
| `task_type` | str | Yes | `"classification"` or `"regression"` |
| `x_scale` | str | No (default `"linear"`) | `"log"` for log-spaced value axis (regression only) |
| `y_scale` | str | No (default `"linear"`) | `"log"` for log count axis (regression only) |
| `cdf` | bool | No (default `false`) | `true` for empirical CDF instead of histogram (regression only) |
| `title` | str | No | Chart title override (empty = auto-generated) |
| `xlabel` | str | No (default `"Value"`) | X-axis label (regression only) |
| `color` | str | No (default `"#4472C4"`) | Fill color hex (regression only) |

**Data structure — `target_path`**: CSV with header row, comma-separated.
One row per sample. `separate_y=true`: first column = target values.
`separate_y=false`: column `y_col` = target. Classification: integer labels.
Regression: continuous float.

Axis transforms are for skewed / zero-inflated regression targets:
- `x_scale="log"`: log-spaced bins (positives only).
- `y_scale="log"`: log count axis (zero-spike + tail both visible).
- `cdf=true`: percentage ≤ x curve.

### Output

Directory layout: `<out_dir>/<name>.{png,pdf,svg}` + optional CSV.

- Classification: `{name}.png|pdf|svg` — bar chart of per-class counts.
  `{name}.csv` — columns: `class` (int), `count` (int), `percentage` (float).
- Regression: `{name}.png|pdf|svg` — histogram or CDF with dashed mean line
  and n/median annotation box. No CSV output.

### Examples

**Normal usage — classification**:
```
viz_balance_ratio(target_path="<workspace>/<dataset>/y.csv",
                  task_type="classification")
```
→ Bar chart of per-class sample counts.

**Normal usage — regression with log axis**:
```
viz_balance_ratio(target_path="<workspace>/<dataset>/target.csv",
                  task_type="regression", x_scale="log", cdf=True)
```
→ Log-spaced histogram with CDF overlay.

**Normal usage — custom style**:
```
viz_balance_ratio(target_path="<workspace>/<dataset>/metric.csv",
                  task_type="regression", title="Binding Affinity Distribution",
                  xlabel="logK", color="#ED7D31")
```
→ Histogram with orange fill, custom title, and custom x-axis label.

**Missing interdependent parameter**:
```
viz_balance_ratio(target_path="<workspace>/<dataset>/data.csv", separate_y=False)
```
→ `ValueError: y_col is required when separate_y=false`
→ Cause: `separate_y=false` tells the server to read the target from inside
`target_path`, but `y_col` was not provided — the server doesn't know which
column is the target.

**Invalid parameter value**:
```
viz_balance_ratio(target_path="<workspace>/<dataset>/y.csv",
                  task_type="regression", x_scale="sqrt")
```
→ `ValueError: x_scale must be 'linear' or 'log'`
→ Cause: `x_scale` only accepts `"linear"` or `"log"`; arbitrary strings are
rejected.

**Task type mismatch**:
```
viz_balance_ratio(target_path="<workspace>/<dataset>/y.csv",
                  task_type="classification")
```
→ (when `y.csv` is continuous float) bar chart may show hundreds of bars, or
→ `ValueError` if the target range is unsuitable for classification.
→ Cause: `task_type="classification"` expects discrete integer class labels;
continuous floats produce unusable results.

### Errors

| Symptom | Cause | Action |
|---------|-------|--------|
| `y_col is required when separate_y=false` | Missing target column name | Pass `y_col` |
| `x_scale must be 'linear' or 'log'` | Invalid axis scale | Use `"linear"` or `"log"` |
| Class bar chart on continuous target | `task_type="classification"` but target is float | Switch to `"regression"` |

---

## viz_distribution_grid

### Task

Render a small-multiple grid of per-feature distribution plots — one subplot
per numeric column. The `kind` parameter switches between histogram (frequency
bars), box (quartiles + outlier dots), and violin (density shape + quartile
markers). Use `hist` for initial exploration, `box` to spot skewness and range
differences, `violin` to detect multi-modal distributions. `max_features` caps
how many columns (first N) are drawn; if the CSV has fewer columns, all are
plotted without error. A CSV of per-feature summary stats is also written.

### Input

| Param | Type | Required | Description |
|-------|------|----------|-------------|
| `X_path` | path | Yes | Feature matrix CSV |
| `kind` | str | No (default `"hist"`) | `"hist"`, `"box"`, or `"violin"` |
| `max_features` | int | No (default `20`) | Cap on how many first-N features are plotted |

**Data structure — `X_path`**: CSV with header row, comma-separated. One row
per sample. All columns must be numeric (int/float).

| `kind` | Shows | When to use |
|--------|-------|-------------|
| `hist` | Frequency distribution per feature | Initial exploration |
| `box` | Quartiles + outliers | Spot skewness, range differences |
| `violin` | Density shape + quartiles | Multi-modal detection |

### Output

- `{name}.png|pdf|svg` — grid of subplots, one per feature. Each subplot is
  a histogram / box / violin depending on `kind`.
- `{name}.csv` — columns: `feature` (str), `count` (int), `mean` (float),
  `std` (float), `min`, `25%`, `50%`, `75%`, `max` (all float).

### Examples

**Normal usage — violin grid**:
```
viz_distribution_grid(X_path="<workspace>/<dataset>/X.csv", kind="violin",
                      max_features=12)
```
→ Grid of violin plots for the first 12 numeric columns.

**max_features exceeds column count — not an error**:
```
viz_distribution_grid(X_path="<workspace>/<dataset>/X_3col.csv", max_features=20)
```
→ All 3 available columns are plotted; no error is raised.
→ Cause: `max_features` is a cap, not a requirement. If the CSV has fewer
columns than requested, the server plots all available ones.

**Invalid `kind` value**:
```
viz_distribution_grid(X_path="<workspace>/<dataset>/X.csv", kind="density")
```
→ `ValueError` — kind not recognized.
→ Cause: only `"hist"`, `"box"`, `"violin"` are valid. `"density"` is not
supported.

### Errors

| Symptom | Cause | Action |
|---------|-------|--------|
| `kind` not in `("hist","box","violin")` | Invalid grid type | Use one of the three valid values |
| `max_features` > column count | No error — all columns plotted | Reduce if needed |
| `feature matrix must contain only NUMERIC columns, but these are non-numeric: [...]` | X has string/categorical columns | Select only numeric feature columns (or pre-encode categoricals) |

---

## viz_grouped_box

### Task

For classification datasets, first compute MI between every numeric feature
and the class labels, then render a grid of the top-N features — each subplot
showing the feature's distribution split by class. The `kind` parameter picks
the visual style: `"box"` shows quartile boxes with outlier dots (better for
spotting range differences between classes); `"violin"` overlays density
curves (better for detecting multi-modal class distributions). `top_n`
controls how many of the highest-MI features appear. Only works with discrete
class labels; for continuous targets use `viz_regression_scatter` instead.

### Input

| Param | Type | Required | Description |
|-------|------|----------|-------------|
| `X_path` | path | Yes | Feature matrix CSV |
| `y_path` | path | When `separate_y=true` | Target CSV (first column used) |
| `separate_y` | bool | No (default `true`) | `true`: target from `y_path`; `false`: target is `y_col` inside `X_path` |
| `y_col` | str | When `separate_y=false` | Column name for target within `X_path` |
| `task_type` | str | Yes | `"classification"` |
| `top_n` | int | No (default `6`) | Top features by MI to plot |
| `kind` | str | No (default `"box"`) | `"box"` or `"violin"` |

**Data structure — `X_path`**: CSV, header row, one row per sample. All
columns numeric. **`y_path`**: CSV, header row, one row per sample. First
column = integer class labels. When `separate_y=false`: `y_col` in `X_path`.

`top_n` and `kind` together determine the chart's content and appearance:
increase `top_n` for broader coverage, switch `kind="violin"` when class
distributions may be multi-modal. `task_type` must be `"classification"` —
passing a continuous target creates hundreds of "class" groups and breaks the
visualisation.

### Output

- `{name}.png|pdf|svg` — grid of top-N features, each split into per-class
  boxes/violins. X-axis = class label, Y-axis = feature value.
- `{name}.csv` — columns: `feature` (str), `class` (int), `count` (int),
  `mean`, `std`, `min`, `25%`, `50%`, `75%`, `max` (all float).

### Examples

**Normal usage — top-8 grouped box**:
```
viz_grouped_box(X_path="<workspace>/<dataset>/X.csv",
                y_path="<workspace>/<dataset>/y.csv", task_type="classification",
                top_n=8)
```
→ Grid of top-8 MI-ranked features, each split into per-class box plots.

**Task type mismatch — regression data with classification endpoint**:
```
viz_grouped_box(X_path="<workspace>/<dataset>/X.csv",
                y_path="<workspace>/<dataset>/y_continuous.csv",
                task_type="classification")
```
→ Chart may show hundreds of unique "class" values or fail entirely.
→ Cause: `viz_grouped_box` is for classification only. A continuous y
produces too many unique groups. Use `viz_regression_scatter` instead.

### Errors

| Symptom | Cause | Action |
|---------|-------|--------|
| `kind` not in `("box","violin")` | Invalid plot type | Use `"box"` or `"violin"` |
| Too many unique classes | Task type or target mismatch | Switch to regression endpoints |
| `y_col is required when separate_y=false` | Missing target column | Pass `y_col` |
| `feature matrix must contain only NUMERIC columns, but these are non-numeric: [...]` | X has string/categorical columns | Select only numeric feature columns (or pre-encode categoricals) |

---

## viz_regression_scatter

### Task

For regression datasets, compute MI between every numeric feature and the
continuous target, then render a grid of the top-N features — each subplot
shows a scatter plot (X = feature value, Y = target) with an OLS regression
line and 95% confidence interval band (translucent). The accompanying CSV
reports slope, intercept, R², and p-value per feature, so you can identify
which features have statistically significant linear relationships with the
target. `top_n` selects how many of the highest-MI features are drawn.

### Input

| Param | Type | Required | Description |
|-------|------|----------|-------------|
| `X_path` | path | Yes | Feature matrix CSV |
| `y_path` | path | When `separate_y=true` | Target CSV (first column used) |
| `separate_y` | bool | No (default `true`) | Standard contract |
| `y_col` | str | When `separate_y=false` | Column name for target within `X_path` |
| `top_n` | int | No (default `6`) | Top features by MI to plot |

**Data structure — `X_path`**: CSV with header row, comma-separated. One row
per sample. All columns numeric. **`y_path`**: CSV with header row. One row
per sample. First column = continuous float target. Row count must match
`X_path`. When `separate_y=false`: `y_col` names the target column inside
`X_path`, auto-excluded from X.

### Output

- `{name}.png|pdf|svg` — grid of top-N features. Each subplot: scatter points
  (X = feature value, Y = target) + OLS regression line + 95% CI band
  (translucent fill).
- `{name}.csv` — columns: `feature` (str), `slope` (float), `intercept`
  (float), `r_squared` (float), `p_value` (float).

### Examples

**Normal usage — top-8 regression scatter**:
```
viz_regression_scatter(X_path="<workspace>/<dataset>/X.csv",
                       y_path="<workspace>/<dataset>/y.csv", top_n=8)
```
→ Grid of top-8 MI-ranked features, each as scatter + OLS fit + 95% CI.

**Missing required file — y_path omitted**:
```
viz_regression_scatter(X_path="<workspace>/<dataset>/X.csv", separate_y=True)
```
→ `ValueError: y_path is required when separate_y=true`
→ Cause: `separate_y=true` (the default) tells the server to read y from a
separate file, but `y_path` was not provided. Either pass `y_path` or switch
to `separate_y=false` + `y_col`.

### Errors

| Symptom | Cause | Action |
|---------|-------|--------|
| `y_path is required when separate_y=true` | y file not provided | Pass `y_path` or set `separate_y=false` + `y_col` |
| Row count mismatch | X and y have different lengths | Align files |
| `y_col is required when separate_y=false` | Missing target column | Pass `y_col` |
| `feature matrix must contain only NUMERIC columns, but these are non-numeric: [...]` | X has string/categorical columns | Select only numeric feature columns (or pre-encode categoricals) |

---

## viz_normality_tests

### Task

Test each numeric feature for normality and render a Q-Q plot grid (feature
quantiles vs theoretical normal quantiles, with a red y=x reference line).
The test method is auto-selected by sample size (stricter for n ≤ 5000,
faster approximation for larger n) — no parameter needed. The CSV reports the
test name, statistic, p-value, and a `normal_at_0.05` boolean per feature.
Use this before choosing parametric vs non-parametric downstream methods;
features that fail normality may need transformation or non-parametric tests.

### Input

| Param | Type | Required | Description |
|-------|------|----------|-------------|
| `X_path` | path | Yes | Feature matrix CSV |
| `max_features` | int | No (default `20`) | Cap on features tested |

**Data structure — `X_path`**: CSV with header row, comma-separated. One row
per sample. All columns must be numeric (int/float). No target column needed.

Test selection is automatic by sample size: n ≤ 5000 uses a stricter test;
larger n uses a faster approximation. No parameter needed.

### Output

- `{name}.png|pdf|svg` — grid of Q-Q plots. X-axis = theoretical normal
  quantiles, Y-axis = feature quantiles. Reference line (y=x) in red.
- `{name}.csv` — columns: `feature` (str), `test` (str, `"shapiro"` or
  `"dagostino"`), `statistic` (float), `p_value` (float), `normal_at_0.05`
  (bool).

### Examples

**Normal usage — normality sweep**:
```
viz_normality_tests(X_path="<workspace>/<dataset>/X.csv", max_features=15)
```
→ Q-Q grid + CSV for the first 15 features. The test method is auto-selected
by sample size (n ≤ 5000 vs larger).

**Discrete / ordinal features — strong Q-Q deviation**:
```
viz_normality_tests(X_path="<workspace>/<dataset>/X_ordinal.csv")
```
→ Q-Q plots show strong deviation from the reference line; p-values near 0.
→ Cause: normality tests assume continuous data. Discrete or ordinal features
(integer scores, ranks) will reliably fail normality. This is expected — use
non-parametric downstream methods (e.g. `kruskal` for group comparisons).

### Errors

| Symptom | Cause | Action |
|---------|-------|--------|
| `max_features` > column count | No error — all columns tested | Reduce if needed |
| Q-Q plots show strong deviation | Features may be discrete | Consider non-parametric downstream methods |
| `feature matrix must contain only NUMERIC columns, but these are non-numeric: [...]` | X has string/categorical columns | Select only numeric feature columns (or pre-encode categoricals) |

---

## viz_group_difference_tests

### Task

For classification datasets, test whether each numeric feature differs
significantly between class groups and render a horizontal bar chart of
-log10(p) with significance stars (\*\*\* p<0.001, \*\* p<0.01, \* p<0.05)
and a dashed threshold line at p=0.05. The `method` parameter controls how:
`"auto"` checks normality per group and variance homogeneity, then picks
ANOVA (parametric) or Kruskal-Wallis (non-parametric) accordingly;
`"anova"` or `"kruskal"` forces a specific test. The CSV reports per-feature
test name, statistic, p-value, significance boolean, and star annotation.
Use this to identify features that best separate your classes — high
-log10(p) means strong group difference.

### Input

| Param | Type | Required | Description |
|-------|------|----------|-------------|
| `X_path` | path | Yes | Feature matrix CSV |
| `y_path` | path | When `separate_y=true` | Target CSV (class labels) |
| `separate_y` | bool | No (default `true`) | Standard contract |
| `y_col` | str | When `separate_y=false` | Column name for target within `X_path` |
| `method` | str | No (default `"auto"`) | `"auto"`, `"anova"`, or `"kruskal"` |

**Data structure — `X_path`**: CSV with header row, comma-separated. One row
per sample. All columns numeric. **`y_path`**: CSV with header row. One row
per sample. First column = integer class labels (≥ 2 classes). Row count
must match `X_path`. When `separate_y=false`: `y_col` names the target
column inside `X_path`, auto-excluded from X.

`"auto"` flow: normality check per group → Levene variance homogeneity →
ANOVA if both pass, Kruskal-Wallis otherwise. `"anova"` / `"kruskal"` force
a specific test.

### Output

- `{name}.png|pdf|svg` — horizontal bar chart. Y-axis = feature names (sorted
  by -log10(p) descending), X-axis = -log10(p). Significance stars: `***`
  p<0.001, `**` p<0.01, `*` p<0.05. Dashed line at p=0.05.
- `{name}.csv` — columns: `feature` (str), `test` (str, `"anova"` or
  `"kruskal"`), `statistic` (float), `p_value` (float), `significant` (bool),
  `significance_stars` (str).

### Examples

**Normal usage — auto-selected group test**:
```
viz_group_difference_tests(X_path="<workspace>/<dataset>/X.csv",
                           y_path="<workspace>/<dataset>/y.csv", method="auto")
```
→ Bar chart of -log10(p) with significance stars. The test method (ANOVA or
Kruskal-Wallis) is auto-selected per feature based on normality and variance
checks.

**Invalid `method` value**:
```
viz_group_difference_tests(X_path="<workspace>/<dataset>/X.csv",
                           y_path="<workspace>/<dataset>/y.csv", method="ttest")
```
→ `ValueError` — method not recognized.
→ Cause: only `"auto"`, `"anova"`, `"kruskal"` are valid. Student's t-test
is not supported because it only handles two groups; use `"anova"` for
multi-class scenarios or `"auto"` to let the server decide.

### Errors

| Symptom | Cause | Action |
|---------|-------|--------|
| `method` not in `("auto","anova","kruskal")` | Invalid test method | Use a valid method |
| ANOVA fails silently, Kruskal used | Normality/homogeneity violated in `"auto"` | Expected behavior; force `"anova"` if needed |
| `y_col is required when separate_y=false` | Missing target column | Pass `y_col` |
| `feature matrix must contain only NUMERIC columns, but these are non-numeric: [...]` | X has string/categorical columns | Select only numeric feature columns (or pre-encode categoricals) |
